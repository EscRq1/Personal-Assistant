"""Operator settings for conversations on one resident model.

Model paths, GPU allocation, KV allocation, and MTP belong to the inference engine profile.
agents.json controls worker slots/inference policy and orchestration budgets.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from swarm.worker_types import EXPLORER_CONTEXT_SIZE


def object_values(raw, cls, label):
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must contain an object")
    unknown = set(raw) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {label} settings: {', '.join(sorted(unknown))}. "
                         "Model/GPU/MTP settings belong to the inference engine profile; only the shared agent architecture is supported.")
    return dict(raw)


def integers(config, names, label):
    for name in names:
        if type(getattr(config, name)) is not int:
            raise ValueError(f"{label}.{name} must be an integer")


def inference_policy(config, label):
    if type(config.enable_thinking) is not bool:
        raise ValueError(f"{label}.enable_thinking must be a boolean")
    if not isinstance(config.reasoning_effort, str) or config.reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError(f"{label}.reasoning_effort must be low, medium, high, xhigh, or max")


@dataclass(frozen=True)
class WorkerSpec:
    slot: int
    context_size: int = 65536

    @classmethod
    def load(cls, raw):
        value = cls(**object_values(raw, cls, "worker"))
        validate_slot(value, "worker")
        return value


def validate_slot(spec, label):
    integers(spec, ("slot", "context_size"), label)
    if spec.slot < 0:
        raise ValueError(f"{label}.slot must be nonnegative")


@dataclass(frozen=True)
class OrchestratorConfig:
    slot: int = 0
    max_iterations: int = 128
    max_tasks: int = 24
    status_wait_seconds: int = 180
    supervision_interval: int = 5
    slow_task_seconds: int = 300
    no_progress_seconds: int = 180
    interrupt_timeout: int = 30

    @classmethod
    def load(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("orchestrator must contain an object")
        # Accept existing operator files without reviving coordinator inference.
        # These settings applied only to the removed standalone conversation.
        raw = {key: value for key, value in raw.items() if key not in {
            "context_size", "max_tokens", "enable_thinking", "reasoning_effort", "slow_task_factor"}}
        value = cls(**object_values(raw, cls, "orchestrator"))
        integers(value, ("slot", "max_iterations", "max_tasks", "status_wait_seconds",
                         "supervision_interval", "slow_task_seconds", "no_progress_seconds",
                         "interrupt_timeout"), "orchestrator")
        if value.slot != 0:
            raise ValueError("The main assistant reserves slot 0; set orchestrator.slot=0")
        return value


@dataclass(frozen=True)
class SharedModelConfig:
    alias: str = "assistant"
    slots: int = 9
    drain_timeout: int = 30

    @classmethod
    def load(cls, raw):
        value = cls(**object_values(raw, cls, "shared_model"))
        if not isinstance(value.alias, str) or not value.alias.strip():
            raise ValueError("shared_model.alias must be a nonempty string")
        integers(value, ("slots", "drain_timeout"), "shared_model")
        return value


# Launcher environment overrides are applied centrally (CLI > env > saved
# launcher.conf > agents.json). Keep the fixed 2 x 64K topology invariant.
EXPLORER_SLOT_COUNT = 2
EXPLORER_ENV_FIELDS = {
    "ENABLED": ("enabled", bool), "ENABLE_THINKING": ("enable_thinking", bool), "SLOTS": ("slots", int),
    "CONTEXT_SIZE": ("context_size", int), "PORT": ("port", int),
    "MODEL_ALIAS": ("model_alias", str), "SERVER": ("server_binary", str),
    "MODEL": ("model_path", str), "THREADS": ("threads", int),
    "THREADS_BATCH": ("threads_batch", int), "MAX_ITERATIONS": ("max_iterations", int),
    "MAX_TOOL_CALLS": ("max_tool_calls", int),
    "MAX_RETRIEVAL_TOKENS": ("max_retrieval_tokens", int), "MAX_REPORT_ATTEMPTS": ("max_report_attempts", int),
    "MAX_REPORT_TOKENS": ("max_report_tokens", int),
    "REQUEST_TIMEOUT": ("request_timeout", int), "STARTUP_TIMEOUT": ("startup_timeout", int),
    "SPECULATION": ("speculation", str), "DRAFT_MODEL": ("draft_model_path", str),
    "DRAFT_TOKENS": ("draft_tokens", int),
}
EXPLORER_PATH_FIELDS = {"server_binary", "model_path", "draft_model_path"}


def explorer_overrides(raw):
    values = object_values(raw, ExplorerConfig, "explorers")
    for suffix, (field_name, kind) in EXPLORER_ENV_FIELDS.items():
        key = "ASSISTANT_EXPLORER_" + suffix
        if key not in os.environ:
            continue
        value = os.environ[key]
        if kind is bool:
            if value not in {"true", "false"}:
                raise ValueError(f"{key} must be true or false")
            value = value == "true"
        elif kind is int:
            if not value.isascii() or not value.isdecimal():
                raise ValueError(f"{key} must be an integer")
            value = int(value)
        elif field_name in EXPLORER_PATH_FIELDS and value == "none":
            value = ""
        values[field_name] = value
    return values


@dataclass(frozen=True)
class ExplorerConfig:
    enabled: bool = True
    enable_thinking: bool = False
    slots: int = EXPLORER_SLOT_COUNT
    context_size: int = EXPLORER_CONTEXT_SIZE
    port: int = 8099
    model_alias: str = "LFM3-1.7B"
    server_binary: str = ""
    model_path: str = ""
    threads: int = 8
    threads_batch: int = 12
    max_iterations: int = 12
    max_tool_calls: int = 8
    max_retrieval_tokens: int = 1024
    max_report_attempts: int = 3
    max_report_tokens: int = 4096
    request_timeout: int = 120
    startup_timeout: int = 90
    speculation: str = "off"
    draft_model_path: str = ""
    draft_tokens: int = 7

    @classmethod
    def load(cls, raw):
        config = cls(**explorer_overrides(raw))
        integers(config, ("slots", "context_size", "port", "threads", "threads_batch",
                         "max_iterations", "max_tool_calls", "max_retrieval_tokens", "max_report_attempts", "max_report_tokens",
                         "request_timeout", "startup_timeout", "draft_tokens"), "explorers")
        if type(config.enable_thinking) is not bool:
            raise ValueError("explorers.enable_thinking must be a boolean")
        if type(config.enabled) is not bool or config.slots != EXPLORER_SLOT_COUNT or config.context_size != EXPLORER_CONTEXT_SIZE:
            raise ValueError(f"explorers requires two {EXPLORER_CONTEXT_SIZE}-token slots")
        if not 1024 <= config.port <= 65535 or min(config.threads, config.threads_batch,
                config.max_iterations, config.max_tool_calls, config.max_retrieval_tokens, config.max_report_attempts, config.max_report_tokens,
                config.request_timeout, config.startup_timeout) < 1:
            raise ValueError("Invalid explorer resource limits")
        if (max(config.max_retrieval_tokens, config.max_report_tokens) >= config.context_size
                or config.max_iterations < config.max_tool_calls or not 1 <= config.max_report_attempts <= 5):
            raise ValueError("Invalid explorer inference budget")
        if any(not isinstance(getattr(config, key), str) or "\n" in getattr(config, key)
               for key in ("model_alias", "server_binary", "model_path", "speculation", "draft_model_path")) or not config.model_alias.strip():
            raise ValueError("Explorer model and server settings must be single-line strings")
        if config.speculation not in {"off", "dflash2"} or not 1 <= config.draft_tokens <= 15:
            raise ValueError("Explorer speculation must be off or dflash2, with 1–15 draft tokens")
        if config.enabled:
            if bool(config.server_binary) != bool(config.model_path):
                raise ValueError("Configure both explorer server and model, or neither for an external server")
            if config.speculation == "dflash2" and not (config.server_binary and config.model_path and config.draft_model_path):
                raise ValueError("DFlash2 requires a managed explorer server and a draft model")
            if str(config.port) in {os.environ.get("ASSISTANT_ROUTER_PORT", "8080"), os.environ.get("API_PORT", "5000")}:
                raise ValueError("Explorer port must differ from main router and API ports")
        return config

    def validate_paths(self):
        if not self.enabled:
            return
        if self.server_binary and not (Path(self.server_binary).is_file() and os.access(self.server_binary, os.X_OK)):
            raise ValueError("Explorer server is not executable: " + self.server_binary)
        for path in (self.model_path, self.draft_model_path if self.speculation == "dflash2" else ""):
            if path and not (Path(path).is_file() and os.access(path, os.R_OK)):
                raise ValueError("Explorer model is not readable: " + path)


@dataclass(frozen=True)
class AgentConfig:
    workers: tuple[WorkerSpec, ...]
    shared_model: SharedModelConfig = field(default_factory=SharedModelConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    explorers: ExplorerConfig = field(default_factory=ExplorerConfig)
    max_agents: int = 8
    max_iterations: int = 64
    default_iterations: int = 16
    heartbeat_interval: int = 5
    max_tokens: int = -1
    enable_thinking: bool = True
    reasoning_effort: str = "low"
    request_timeout: int = 300
    batch_timeout: int = 1800
    max_transcript_bytes: int = 16_000_000

    @classmethod
    def load(cls):
        path = Path(os.environ.get("ASSISTANT_AGENT_CONFIG", str(Path(__file__).with_name("agents.json"))))
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            raw.pop("thinking_budget", None)  # Legacy setting; backend now owns budgets.
        values = object_values(raw, cls, "agents")
        entries = values.get("workers")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Configure a nonempty workers array")
        values["workers"] = tuple(WorkerSpec.load(entry) for entry in entries)
        values["orchestrator"] = OrchestratorConfig.load(values.get("orchestrator", {}))
        values["shared_model"] = SharedModelConfig.load(values.get("shared_model", {}))
        values["explorers"] = ExplorerConfig.load(values.get("explorers", {}))
        config = cls(**values)
        # Operator numeric values are preserved, including max_tokens=-1.
        # Structural slot constraints ensure conversations cannot collide.
        integers(config, ("max_agents", "max_iterations", "default_iterations", "heartbeat_interval",
                         "max_tokens", "request_timeout", "batch_timeout", "max_transcript_bytes"), "agents")
        inference_policy(config, "agents")
        slots = [spec.slot for spec in config.workers] + [config.orchestrator.slot]
        if len(set(slots)) != len(slots):
            raise ValueError("Coordinator and workers must use distinct slots")
        if any(slot >= config.shared_model.slots for slot in slots):
            raise ValueError("Agent slot IDs must fit shared_model.slots")
        return config
