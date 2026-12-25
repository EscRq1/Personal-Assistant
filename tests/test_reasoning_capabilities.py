"""CPU-only tests of discovery, capability flooring, and request normalization."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.agent_control import AgentControl, LEVELS
from resources.reasoning_capabilities import (EffortCapabilities, EffortDiscovery, EFFORT_RANK,
                                    MENU_EFFORTS, RANK, apply_effort_policy, load_overrides)


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status = body, status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        if self.status != 200:
            import requests
            raise requests.HTTPError(str(self.status))

    def json(self):
        return self.body


class Http:
    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, params, timeout))
        endpoint = url.removeprefix("http://engine")
        value = self.replies.get(endpoint, Reply({}, 404))
        return value


def router(name, replies, *, active=None, model_id=None):
    return SimpleNamespace(name=name, http=Http(replies), url="http://engine",
                           process=object(), active=active, model_id=model_id)


class CapabilityTests(unittest.TestCase):
    def test_user_examples_and_phase_floor(self):
        c = AgentControl("Think carefully")
        c.begin_round()
        sparse = EffortCapabilities(("low", "medium", "xhigh"), "test")
        nano = EffortCapabilities(("low", "high", "max"), "test")
        self.assertEqual(c.decision("high", 8192, capabilities=sparse)["reasoning_effort"], "medium")
        self.assertEqual(c.decision("xhigh", 8192, capabilities=nano)["reasoning_effort"], "high")
        c.begin_round()
        c.phase = "implement"
        self.assertEqual(c.decision("xhigh", 8192, capabilities=nano)["reasoning_effort"], "low")
        self.assertEqual(c.effective_effort_ceiling, "high")
        self.assertEqual(c.last_policy["thinking_budget_tokens"], 1792)

    def test_all_nonempty_subsets_and_menu_caps(self):
        for size in range(1, len(EFFORT_RANK)+1):
            for allowed in combinations(EFFORT_RANK, size):
                caps = EffortCapabilities(allowed, "test")
                for menu, phase in product(MENU_EFFORTS, LEVELS):
                    c = AgentControl("Work", worker=True)
                    c.phase = phase
                    policy = c.decision(menu, 8192, capabilities=caps)
                    effort = policy.get("reasoning_effort")
                    expected = [v for v in allowed if v != "none" and RANK[v] <= RANK[menu]]
                    self.assertEqual(c.effective_effort_ceiling, max(expected, key=RANK.get, default=None))
                    if expected:
                        self.assertIn(effort, expected)
                        self.assertLessEqual(RANK[effort], RANK[menu])
                    else:
                        self.assertIn(effort, ("none", None))
                        self.assertEqual(policy["thinking_budget_tokens"], 0)
                    self.assertLessEqual(policy["thinking_budget_tokens"], 8192)

    def test_zero_unknown_and_no_unsupported_none(self):
        c = AgentControl("Work")
        nano = EffortCapabilities(("low", "high", "max"), "test")
        payload = apply_effort_policy({"reasoning_effort": "xhigh",
                                        "chat_template_kwargs": {"reasoning_effort": "xhigh", "keep": 1}},
                                       c.decision("xhigh", 0, capabilities=nano))
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False, "keep": 1})
        self.assertEqual(payload["thinking_budget_tokens"], 0)
        unknown = EffortCapabilities(None, "unavailable")
        p = c.decision("high", 8192, capabilities=unknown)
        self.assertEqual(p, {"thinking_budget_tokens": 0})
        self.assertIn("reasoning_capabilities_unknown", c.flags)
        mandatory = EffortCapabilities(("high", "max"), "test")
        self.assertEqual(c.decision("low", 8192, capabilities=mandatory), {"thinking_budget_tokens": 0})
        self.assertIn("no_supported_effort_under_ceiling", c.flags)
        off = EffortCapabilities(("none", "high"), "test")
        self.assertEqual(c.decision("low", 8192, capabilities=off)["reasoning_effort"], "none")

    def test_llama_metadata_cached_and_refresh(self):
        r = router("llama", {"/props": Reply({"chat_template_caps": {
            "reasoning_effort_levels": ["low", "medium", "xhigh", "max"],
            "reasoning_effort_rejected": ["max"]}})})
        discovery = EffortDiscovery(r)
        with ThreadPoolExecutor(8) as pool:
            all_caps = list(pool.map(discovery.get, ["assistant"]*8))
        self.assertTrue(all(x.levels == ("low", "medium", "xhigh") for x in all_caps))
        self.assertEqual(r.http.calls, [("http://engine/props", {"model": "assistant"}, 2)])
        self.assertEqual(all_caps[0].rejected, ("max",))
        discovery.invalidate("assistant")
        discovery.get("assistant")
        r.process = object()
        discovery.get("assistant")
        self.assertEqual(len(r.http.calls), 3)

    def test_basalt_exact_alias_and_strata_actual_id(self):
        body = {"data": [{"id": "observer", "reasoning": {"supported_efforts": ["max"]}},
                         {"id": "assistant", "reasoning": {"supported_efforts": ["max", "high", "low"]}}]}
        basalt = router("basalt", {"/v1/models": Reply(body)})
        self.assertEqual(EffortDiscovery(basalt).get("assistant").levels, ("low", "high", "max"))
        self.assertEqual(len(basalt.http.calls), 1)
        strata = router("strata", {"/props": Reply({}), "/v1/models": Reply({
            "data": [{"id": "actual-id", "reasoning": {"supported_efforts": ["xhigh", "medium", "low"]}}]})},
            active="assistant", model_id="actual-id")
        self.assertEqual(EffortDiscovery(strata).get("assistant").levels, ("low", "medium", "xhigh"))
        self.assertEqual(strata.http.calls[0][1], {"model": "actual-id"})
        wrong = router("basalt", {"/v1/models": Reply({"data": [body["data"][0]]})})
        self.assertIsNone(EffortDiscovery(wrong).get("assistant").levels)

    def test_engine_template_and_overrides_and_family_fallback(self):
        template = "{% if eff not in ['low','high','max'] %}{{ raise_exception('bad') }}{% endif %}"
        model = router("strata", {"/props": Reply({"chat_template": template})},
                       active="custom", model_id="actual")
        self.assertEqual(EffortDiscovery(model).get("custom").levels, ("low", "high", "max"))
        ambiguous = router("strata", {"/props": Reply({"chat_template": "{% if effort in ['low','high'] %}x{% endif %}"})},
                           active="custom", model_id="actual")
        self.assertIsNone(EffortDiscovery(ambiguous).get("custom").levels)
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder)/"models.json"
            Path(str(config)+".reasoning.json").write_text(json.dumps({"custom": ["xhigh", "medium"]}))
            overrides = load_overrides(config)
            self.assertEqual(EffortDiscovery(model, overrides).get("custom").levels, ("medium", "xhigh"))
            explicit = router("strata", {"/props": Reply({"chat_template_caps": {
                "reasoning_effort_levels": ["low"]}})}, active="custom", model_id="actual")
            self.assertEqual(EffortDiscovery(explicit, overrides).get("custom").levels, ("low",))
        nano = router("strata", {}, active="custom", model_id="NemoChonk-Nano-95B-A7B")
        self.assertEqual(EffortDiscovery(nano).get("custom").levels, ("low", "high", "max"))
        qwen = router("strata", {}, active="custom", model_id="Qwen4 35B-A3B")
        self.assertEqual(EffortDiscovery(qwen).get("custom").levels, ("low", "medium", "high", "xhigh"))

    def test_worker_role_ceiling_and_budget(self):
        c = AgentControl("Worker", worker=True)
        c.phase = "diagnose"
        caps = EffortCapabilities(("low", "medium", "xhigh"), "test")
        # WorkerRuntime already chooses the smaller menu/worker effort and budget.
        policy = c.decision("high", 1024, capabilities=caps)
        self.assertEqual(policy, {"reasoning_effort": "medium", "thinking_budget_tokens": 1024})
        p = apply_effort_policy({}, policy)
        self.assertEqual(p["chat_template_kwargs"], {"reasoning_effort": "medium", "enable_thinking": True})
        self.assertEqual(c.snapshot()["reasoning_capabilities"]["source"], "test")

    def test_real_worker_http_payload_with_metadata_discovery(self):
        import requests
        from swarm.shared_model_client import SharedModelClient

        requests_seen = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests_seen.append(("GET", self.path))
                data = json.dumps({"chat_template_caps": {
                    "reasoning_effort_levels": ["low", "medium", "xhigh"]}}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests_seen.append(("POST", data))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = "http://127.0.0.1:" + str(server.server_address[1])
                with requests.Session() as http, tempfile.TemporaryDirectory() as folder:
                    r = SimpleNamespace(name="llama", url=url, http=http, process=object(),
                                        sessions=SimpleNamespace(request=lambda body, slot: body))
                    r.reasoning_capabilities = EffortDiscovery(r).get
                    config = SimpleNamespace(shared_model=SimpleNamespace(alias="assistant"),
                        enable_thinking=True, reasoning_effort="max", request_timeout=3,
                        max_transcript_bytes=100000)
                    spec = SimpleNamespace(slot=1, context_size=65536)
                    client = SharedModelClient(config, spec, Path(folder)/"log", router_url=url, router=r)
                    try:
                        client.adaptive_control = AgentControl("Worker", worker=True)
                        client.adaptive_control.phase = "diagnose"
                        client.adaptive_effort = "high"
                        client.adaptive_budget = 1024
                        history = [{"role": "user", "content": "Task"},
                            {"role": "assistant", "tool_calls": [{"id": "old",
                                "function": {"name": "sandbox_exec", "arguments": "{}"}}]},
                            {"role": "tool", "tool_call_id": "old", "content": "long output\n" * 6000}]
                        history.extend({"role": "assistant", "content": str(i)} for i in range(8))
                        originals = []
                        for _ in range(2):
                            client.adaptive_control.begin_round()
                            originals.append(json.loads(json.dumps(history)))
                            message, finish = client.complete(history, [], threading.Event(), 512)
                            self.assertEqual((message["content"], finish), ("OK", "stop"))
                            self.assertGreater(client.adaptive_control.context_estimate, 24000)
                            history.append({"role": "user", "content": "Continue"})
                        self.assertEqual([kind for kind, _ in requests_seen], ["GET", "POST", "POST"])
                        for (_, request), original in zip(requests_seen[1:], originals):
                            self.assertEqual(request["messages"], original)
                            self.assertEqual(request["reasoning_effort"], "medium")
                            self.assertEqual(request["thinking_budget_tokens"], 1024)
                            self.assertEqual(request["chat_template_kwargs"]["reasoning_effort"], "medium")
                        # Non-adaptive clients must also preserve complete history.
                        client.adaptive_control = None
                        client.complete(history, [], threading.Event(), 512)
                        self.assertEqual(requests_seen[-1][1]["messages"], history)
                        spec.context_size = 1024
                        count = len(requests_seen)
                        with self.assertRaisesRegex(ValueError, "context capacity"):
                            client.complete(history, [], threading.Event(), 512)
                        self.assertEqual(len(requests_seen), count)
                    finally:
                        client.close()
            finally:
                server.shutdown()
                thread.join()

    def test_explicit_no_effort_support_overrides_family_guess(self):
        nano = router("strata", {"/props": Reply({"chat_template_caps": {
            "supports_reasoning_effort": False}})}, active="custom", model_id="NemoChonk-Nano")
        self.assertEqual(EffortDiscovery(nano).get("custom").levels, ())


if __name__ == "__main__":
    unittest.main()
