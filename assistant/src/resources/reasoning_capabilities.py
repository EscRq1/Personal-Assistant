"""Model effort discovery from read-only engine metadata, with explicit fallbacks.

No generation or model load is performed here. Query only after the caller owns
a resident model lease. All ranks share the control menu's global order.
"""
import ast
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import threading
import time

# Module policy and limits (preserve defaults unless intentionally tuning).
MAX_TEMPLATE_CHARS = 512000
CAPABILITY_PROBE_TIMEOUT_SECONDS = 2


log = logging.getLogger(__name__)
MENU_EFFORTS = ("low", "medium", "high", "xhigh", "max")
EFFORT_RANK = ("none", "minimal", *MENU_EFFORTS)
RANK = {level: index for index, level in enumerate(EFFORT_RANK)}


@dataclass(frozen=True)
class EffortCapabilities:
    # None means unavailable metadata, not a declaration of no support.
    levels: tuple[str, ...] | None
    source: str
    rejected: tuple[str, ...] = ()

    def snapshot(self):
        return {"supported_efforts": list(self.levels) if self.levels is not None else None,
                "source": self.source, "rejected_efforts": list(self.rejected)}

    def ceiling(self, menu):
        if self.levels is None:
            return None
        return max((v for v in self.levels if v != "none" and RANK[v] <= RANK.get(menu, RANK["low"])),
                   key=RANK.get, default=None)

    def choose(self, desired, menu):
        """Floor to a supported tier under both limits where possible.

        If the desired phase is below every available tier, use the lowest
        feasible tier within the user's ceiling. Never round the ceiling up.
        """
        maximum = self.ceiling(menu)
        if maximum is None:
            return None
        feasible = [v for v in self.levels if v != "none" and RANK[v] <= RANK[maximum]]
        return max((v for v in feasible if RANK[v] <= RANK.get(desired, RANK["low"])),
                   key=RANK.get, default=min(feasible, key=RANK.get))

    def off_fields(self):
        # Not every template accepts the literal "none". Suppress it unless
        # explicitly advertised; the caller also requests enable_thinking=false.
        fields = {"thinking_budget_tokens": 0}
        if self.levels is not None and "none" in self.levels:
            fields["reasoning_effort"] = "none"
        return fields


def _levels(value):
    if not isinstance(value, (list, tuple)):
        return None
    if any(not isinstance(v, str) for v in value):
        return None
    # Do not treat a list of entirely unknown names as a negative declaration.
    normalized = {"none" if v.strip().lower() in ("off", "disabled") else v.strip().lower() for v in value}
    valid = tuple(v for v in EFFORT_RANK if v in normalized)
    return valid if valid or not value else None


def _advertised(document, source):
    if not isinstance(document, dict):
        return None
    # Search only recognized capability containers/keys, not default values,
    # arbitrary enum text, or the prompt template itself.
    scopes = [document]
    for key in ("meta", "metadata", "capabilities", "chat_template_caps", "reasoning", "thinking"):
        obj = document.get(key)
        if isinstance(obj, dict):
            scopes.append(obj)
            for subkey in ("reasoning", "thinking", "chat_template_caps", "capabilities"):
                sub = obj.get(subkey)
                if isinstance(sub, dict):
                    scopes.append(sub)
    for scope in scopes:
        for key in ("reasoning_effort_levels", "supported_efforts",
                    "supported_reasoning_efforts", "reasoning_effort_values", "reasoning_efforts"):
            if key not in scope:
                continue
            levels = _levels(scope[key])
            if levels is None:
                continue
            rejected = _levels(scope.get("reasoning_effort_rejected", [])) or ()
            return EffortCapabilities(tuple(v for v in levels if v not in rejected), source, rejected)
    if (document.get("reasoning") is False or
            any(scope.get("supports_reasoning_effort") is False for scope in scopes) or
            any(isinstance(document.get(key), dict) and document[key].get("supported") is False
                for key in ("reasoning", "thinking"))):
        return EffortCapabilities((), source + " (no effort tiers advertised)")
    return None


def _matching_model(data, model_id):
    if not isinstance(data, dict):
        return None
    rows = data.get("data")
    if not isinstance(rows, list):
        rows = data.get("models")
    if isinstance(rows, list):
        return next((row for row in rows if isinstance(row, dict) and row.get("id") == model_id), None)
    if data.get("id") == model_id:
        return data
    return None


def load_overrides(config):
    """Optional app-owned sidecar. Native engine config is untouched."""
    path = Path(str(config) + ".reasoning.json")
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path} must map model aliases to lists of effort names")
    result = {}
    for alias, values in doc.items():
        if not isinstance(values, list) or any(not isinstance(v, str) or v not in RANK for v in values):
            raise ValueError(f"Invalid reasoning effort list for {alias} in {path}")
        result[alias] = EffortCapabilities(_levels(values), "configured fallback")
    return result


def _template_guard(document):
    """Conservative fallback for engines exposing a template but not an enum.

    Read a literal allow-list only when the Jinja guard explicitly rejects
    unsupported reasoning-effort values. Never execute untrusted templates.
    """
    template = document.get("chat_template")
    if not isinstance(template, str) or len(template) > MAX_TEMPLATE_CHARS:
        return None
    for match in re.finditer(
            r"\b(?:reasoning_effort|effort|eff)\s+not\s+in\s*(\[[^\]\n]{1,256}\])",
            template):
        if not re.search(r"raise_exception\s*\(", template[match.end():match.end()+400]):
            continue
        try:
            levels = _levels(ast.literal_eval(match.group(1)))
        except (ValueError, SyntaxError):
            continue
        if levels:
            return EffortCapabilities(levels, "inferred from engine template guard")
    return None


def family_fallback(engine, identities):
    # Only the exact families discussed/supported in this local deployment.
    # Do not guess the capabilities of every model merely named Qwen or Mistral.
    for identity in identities:
        text = str(identity or "").lower()
        if re.search(r"nemochonk|mistral[ _.-]*5[ _.-]*nano", text):
            return EffortCapabilities(("none", "low", "high", "max") if engine == "strata" else ("low", "high", "max"), "inferred Nano family fallback")
        if re.search(r"qwen[ _.-]*4(?:\b|[-_.])", text):
            return EffortCapabilities(("none", "low", "high", "xhigh") if engine == "strata" else ("low", "medium", "high", "xhigh"), "inferred Qwen family fallback")
    return EffortCapabilities(None, "unavailable (engine did not advertise effort tiers)")


class EffortDiscovery:
    """One bounded, cached query per resident alias/process. Shared by all slots."""

    def __init__(self, router, overrides=None):
        self.router = router
        self.overrides = overrides or {}
        self.lock = threading.Lock()
        self.cache = {}
        self.retry_after = {}
        self.process_token = None

    def invalidate(self, alias=None):
        with self.lock:
            if alias is None:
                self.cache.clear()
                self.retry_after.clear()
            else:
                self.cache.pop(alias, None)
                self.retry_after.pop(alias, None)

    def get(self, alias):
        router = self.router
        with self.lock:
            # A Strata profile swap replaces the server; llama/Basalt may reuse it.
            proc = router.process
            if proc is not self.process_token:
                self.cache.clear()
                self.retry_after.clear()
                self.process_token = proc
            if alias not in self.cache or time.monotonic() >= self.retry_after.get(alias, float("inf")):
                self.cache[alias] = self._discover(alias)
                info = self.cache[alias]
                # A transient HTTP failure must not permanently suppress thinking.
                self.retry_after[alias] = time.monotonic() + 30 if info.levels is None else float("inf")
                log.info("Reasoning capabilities for %s/%s: %s", router.name, alias, info.snapshot())
                print(f"[REASONING CAPS] engine={router.name} model={alias} "
                      f"source={info.source} supported={info.levels}", flush=True)
            return self.cache[alias]

    def preview(self, alias, *, resident=False, query=True):
        """Read-only menu discovery. Caller holds the GPU lease if querying."""
        router = self.router
        if resident and query:
            return self.get(alias)
        if self.process_token is router.process and alias in self.cache:
            cached = self.cache.get(alias)
            if cached is not None and cached.levels is not None:
                return cached
        if query and router.running() and (router.name != "strata" or router.active == alias):
            import requests
            try:
                with router.http.get(router.url + "/v1/models", params={}, timeout=CAPABILITY_PROBE_TIMEOUT_SECONDS) as response:
                    response.raise_for_status()
                    row = _matching_model(response.json(), router.model_id if router.name == "strata" else alias)
                info = _advertised(row, "/v1/models")
                if info is not None:
                    return info
                if isinstance(row, dict):
                    hint = _template_guard(row)
                    if hint is not None:
                        return hint
            except (requests.RequestException, ValueError, TypeError, OSError):
                pass
        # The catalog cannot expose an inactive Strata profile's live metadata.
        # Its configured model identity is useful for the existing narrow family fallback.
        identities = [alias]
        profile = getattr(router, "profiles", {}).get(alias)
        if profile is not None:
            try:
                doc = json.loads(Path(profile).read_text(encoding="utf-8-sig"))
                identities.extend(doc.get(k) for k in ("model", "model_name", "title", "family"))
                hint = _advertised(doc, "configured profile")
                if hint is not None:
                    return hint
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        return self.overrides.get(alias) or family_fallback(router.name, identities)

    def _discover(self, alias):
        import requests

        router = self.router
        template_hint = None
        # Strata exposes the actual profile model ID instead of the app alias.
        model_id = router.model_id if router.name == "strata" and router.active == alias else alias
        identities = [model_id] if router.name == "strata" else []
        endpoints = ("/v1/models", "/props") if router.name == "basalt" else ("/props", "/v1/models")
        for endpoint in endpoints:
            try:
                params = {"model": model_id} if endpoint == "/props" else {}
                with router.http.get(router.url + endpoint, params=params, timeout=CAPABILITY_PROBE_TIMEOUT_SECONDS) as response:
                    response.raise_for_status()
                    body = response.json()
            except (requests.RequestException, ValueError, TypeError, OSError):
                continue
            if endpoint == "/v1/models":
                body = _matching_model(body, model_id)
            if not isinstance(body, dict):
                continue
            # Avoid using a listing for the wrong model. /props is queried with
            # the resident ID while the resource lease prevents a model switch.
            identities.extend(body.get(key) for key in ("id", "model_path", "model", "model_name", "architecture"))
            info = _advertised(body, endpoint)
            if info is not None:
                return info
            template_hint = template_hint or _template_guard(body)
        return self.overrides.get(alias) or template_hint or family_fallback(router.name, [*identities, alias])


def apply_effort_policy(body, policy):
    """Apply the decision to API fields and template kwargs without stale levels."""
    body.pop("reasoning_effort", None)
    body.update(policy)
    kwargs = dict(body.get("chat_template_kwargs") or {})
    kwargs.pop("reasoning_effort", None)
    level = policy.get("reasoning_effort")
    kwargs["enable_thinking"] = level != "none" and policy["thinking_budget_tokens"] > 0
    if level is not None:
        kwargs["reasoning_effort"] = level
    body["chat_template_kwargs"] = kwargs
    return body
