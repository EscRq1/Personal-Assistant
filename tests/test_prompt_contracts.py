"""Check model-facing prompts and schemas without a running engine."""
import itertools
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
import common.model_prompts as prompts
from swarm.agent_protocol import FINISH_SCHEMA
from swarm.agent_runtime import PROGRESS_SCHEMA
from swarm.live_swarm import CONTROL_NAMES, live_tools
from sandbox.package_requests import REQUEST_PACKAGE_SCHEMA
from tools.repo_tool import normalize
from sandbox.tools import SANDBOX_EXEC_SCHEMA
from tools.tool_registry import TOOLS
from common.user_approvals import TOOL_ACCESS, filter_desktop_tools, permission_snapshot, tool_access_error
from swarm.worker_chat import PEER_TOOLS


def index(tools):
    return {t["function"]["name"]: t["function"] for t in tools}


class PromptContracts(unittest.TestCase):
    def test_nested_required_fields(self):
        def check(node):
            if isinstance(node, list):
                for child in node:
                    check(child)
            elif isinstance(node, dict):
                for key in node.get("required", []):
                    self.assertIn(key, node.get("properties", {}))
                for child in node.values():
                    check(child)

        check(TOOLS + live_tools() + PEER_TOOLS + [PROGRESS_SCHEMA, FINISH_SCHEMA])
        params = index(TOOLS)["repo_inspect"]["parameters"]
        self.assertIn("summary", params["required"])
        self.assertEqual(params["properties"]["operations"]["items"]["required"], ["operation"])
        batch = normalize({"operation": "batch", "path": "main.py",
                           "operations": [{"operation": "outline"}, {"operation": "read", "limit": 5}]})
        self.assertEqual([op["path"] for op in batch["operations"]], ["main.py", "main.py"])

    def test_role_boundaries(self):
        controls = index(live_tools())
        self.assertEqual(set(controls), CONTROL_NAMES)
        worker = index([SANDBOX_EXEC_SCHEMA, REQUEST_PACKAGE_SCHEMA, PROGRESS_SCHEMA,
                        FINISH_SCHEMA, *PEER_TOOLS])
        self.assertTrue(set(controls).isdisjoint(worker))
        self.assertIn("worker_messages", controls)
        for name in ("ask_worker", "reply_worker", "peer_assignment"):
            self.assertIn(name, worker)
            self.assertNotIn(name, index(TOOLS))
        for name in ("request_package", "sandbox_exec"):
            self.assertNotIn("summary", worker[name]["parameters"]["properties"])
            self.assertIn("summary", index(TOOLS)[name]["parameters"]["required"])

    def test_explorers_are_for_overlapped_not_immediate_retrieval(self):
        direct = index(TOOLS)
        for name in ("web_call", "memory_call"):
            description = direct[name]["description"]
            self.assertIn("need results now", description)
            self.assertIn("independent useful work", description)
            self.assertIn("later in this task", description)
        swarm = index(live_tools())
        for name in ("delegate_worker", "delegate_workers"):
            description = swarm[name]["description"]
            self.assertIn("more expensive than direct web_call or memory_call", description)
            self.assertIn("independent useful work", description)
            self.assertIn("rather than immediately waiting", description)
            self.assertIn("results are needed now",
                          swarm[name]["parameters"]["properties"]["worker_type"]["description"])
        self.assertIn("need facts immediately", prompts._MAIN_SUFFIX)
        self.assertIn("need the findings later", prompts._MAIN_SUFFIX)

    def test_explorers_offload_multi_source_synthesis(self):
        swarm = index(live_tools())
        for name in ("delegate_worker", "delegate_workers"):
            for description in (swarm[name]["description"],
                                swarm[name]["parameters"]["properties"]["worker_type"]["description"]):
                self.assertIn("several web/memory calls", description)
                self.assertIn("compare sources", description)
                self.assertIn("compact cited answer", description)
                self.assertIn("evidence accumulation and synthesis", description)
        for name in ("web_call", "memory_call"):
            description = index(TOOLS)[name]["description"]
            self.assertIn("several retrieval calls", description)
            self.assertIn("compact cited answer", description)
        self.assertIn("several web/memory calls", prompts._MAIN_SUFFIX)
        self.assertIn("offload evidence accumulation and synthesis", prompts._MAIN_SUFFIX)

    def test_swarm_delegation_examples_and_cost_tradeoff(self):
        swarm = index(live_tools())
        for name in ("delegate_worker", "delegate_workers"):
            description = swarm[name]["description"]
            self.assertIn("Proactively delegate", description)
            self.assertIn("GPU workers share model throughput", description)
            self.assertIn("Example:", description)
            self.assertIn("worker_type=explorer", description)
            self.assertIn("research_questions", description)
            self.assertIn("prefer solo execution", description)
        self.assertIn("Consider delegation early", prompts._MAIN_SUFFIX)
        self.assertIn("GPU swarming shares generation throughput", prompts._MAIN_SUFFIX)

    def test_access_choices(self):
        for flags in itertools.product([False, True], repeat=3):
            ctx = SimpleNamespace(cancel_event=threading.Event(), extended_rag=True)
            for kind, allowed in zip(TOOL_ACCESS, flags):
                setattr(ctx, kind + "_access", allowed)
            available = set(index(filter_desktop_tools(TOOLS, ctx)))
            for kind, (actual, ask) in TOOL_ACCESS.items():
                allowed = getattr(ctx, kind + "_access")
                self.assertEqual(available & (actual | {ask}), actual if allowed else {ask})
                self.assertEqual(set(permission_snapshot(TOOLS, ctx)[kind]["allowed"]),
                                 actual if allowed else {ask})
                self.assertEqual(tool_access_error(ctx, ask) is None, not allowed)
                for name in actual:
                    self.assertEqual(tool_access_error(ctx, name) is None, allowed)
        ctx.extended_rag = False
        self.assertEqual(permission_snapshot(TOOLS, ctx)["memory"], {"state": "granted", "allowed": ["memory_call"]})
        self.assertIsNotNone(tool_access_error(ctx, "ask_memory_access"))
        self.assertIsNone(tool_access_error(ctx, "memory_call"))
        ctx.cancel_event.set()
        self.assertTrue(all(item["state"] == "disabled" for item in permission_snapshot(TOOLS, ctx).values()))

    def test_context(self):
        data = ["PROFILE1", "NOTES2", "HISTORY3", "CURRENT4"]
        context = prompts.assistant_context("TIME", *data)
        for item in data:
            self.assertEqual(context.count(item), 1)
        self.assertNotIn("None", prompts.assistant_context("TIME", None, "", None, ""))

    def test_observer_examples(self):
        def example(text):
            return json.JSONDecoder().raw_decode(text[text.index("{"):])[0]

        self.assertEqual(set(example(prompts.chat_summary("sample"))), {"title", "snippet"})
        facts = prompts.profile_facts("sample", {"Location", "Career_Goal"})
        self.assertIn("Career_Goal, Location", facts)
        self.assertEqual(set(example(facts)["facts"][0]), {"field", "value", "confidence"})
        self.assertIn("selected", example(prompts.SELECT_MEMORY))
