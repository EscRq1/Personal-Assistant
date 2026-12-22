"""Operator settings for conversations on one resident model.

Model paths, GPU allocation, KV allocation, and MTP belong to the inference engine profile.
agents.json controls worker slots/inference policy and orchestration budgets.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path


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


@dataclass(frozen=True)
class AgentConfig:
    workers: tuple[WorkerSpec, ...]
    shared_model: SharedModelConfig = field(default_factory=SharedModelConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    max_agents: int = 8
    max_iterations: int = 64
    default_iterations: int = 16
    heartbeat_interval: int = 5
    max_tokens: int = -1
    enable_thinking: bool = True
    reasoning_effort: str = "low"
    thinking_budget: int = -1
    request_timeout: int = 300
    batch_timeout: int = 1800
    max_transcript_bytes: int = 16_000_000

    @classmethod
    def load(cls):
        path = Path(os.environ.get("ASSISTANT_AGENT_CONFIG", str(Path(__file__).with_name("agents.json"))))
        values = object_values(json.loads(path.read_text()), cls, "agents")
        entries = values.get("workers")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Configure a nonempty workers array")
        values["workers"] = tuple(WorkerSpec.load(entry) for entry in entries)
        values["orchestrator"] = OrchestratorConfig.load(values.get("orchestrator", {}))
        values["shared_model"] = SharedModelConfig.load(values.get("shared_model", {}))
        config = cls(**values)
        # Operator numeric values are preserved, including max_tokens=-1.
        # Structural slot constraints ensure conversations cannot collide.
        integers(config, ("max_agents", "max_iterations", "default_iterations", "heartbeat_interval",
                         "max_tokens", "request_timeout", "batch_timeout", "max_transcript_bytes", "thinking_budget"), "agents")
        if config.thinking_budget < -1:
            raise ValueError("thinking_budget must be -1 or nonnegative")
        inference_policy(config, "agents")
        slots = [spec.slot for spec in config.workers] + [config.orchestrator.slot]
        if len(set(slots)) != len(slots):
            raise ValueError("Coordinator and workers must use distinct slots")
        if any(slot >= config.shared_model.slots for slot in slots):
            raise ValueError("Agent slot IDs must fit shared_model.slots")
        return config
