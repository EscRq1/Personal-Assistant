# Source module index

[README](../README.md) · [Configuration](Configuration.md)

The repository is organized by policy and execution ownership. Each directory below has its own design guide; this index identifies the concrete source files for navigation. All Python paths are relative to `assistant/src/` unless stated otherwise. Package `__init__.py` files mark import namespaces.

## Main application — [Runtime](Application_Runtime.md)

| Source | Responsibility |
| --- | --- |
| main.py | FastAPI lifecycle, /ask, stream bridge, session reservation, chat/history, graph API, settings, append/stop, save/finalization and shutdown |
| assistant.py | Controller, ExecutionContext, model streaming and tool rounds; combined static catalog and domain-specific dispatch |
| common/model_prompts.py | Static role policies and dynamic context construction |
| common/run_settings.py | Run setting validation and atomic persistence |
| common/user_approvals.py | Request-scoped permissions, approval decisions and broker |

## Adaptive routing — [Adaptive Harness](Adaptive_Harness.md)

| Source | Responsibility |
| --- | --- |
| adaptive_routing/agent_control.py | AgentControl: adaptive inference, weighted routing, convergence, tool admission, receipts, completion, checkpoints, restore and task-control schemas |
| adaptive_routing/routing_intent.py | Classify tool/shell intent and weighted routing evidence |
| adaptive_routing/task_plan.py | Sequential stages, phase/priority budget caps, stable stage tool metadata |
| adaptive_routing/dag_plan.py | Validate explicit stage-constrained DAG, node budgets, topology and recovery ledgers, retry/decomposition, persistence |
| adaptive_routing/task_cache.py | Bounded current/previous task observations, scoped file fingerprints, final known-file manifests and stale evidence reporting |
| adaptive_routing/dag_execution.py | Earlier experimental parallel DAG execution adapter; not the main sequential DAG path |

The active DAG path is sequential in this snapshot. The historical parallel DAG/fork helper modules and some fork-specific tests refer to earlier removed runtime constants/hooks and are not evidence of working automatic parallel DAG scheduling. Ordinary live worker delegation remains supported separately. Do not enable the experimental adapters just by importing them.

## Memory — [Layered Memory](Layered_Memory.md)

| Source | Responsibility |
| --- | --- |
| memory/memory_manager.py | Persistent chat/turn collections, SQLite FTS5, indexes, RRF, profile/notebook and graph manager |
| memory/rag_gates.py | Intent signals and adaptive route preconditions |
| memory/layered_retrieval.py | Route controller, structured/episodic fallback, reranking, dedup and budgeted context packing |
| memory/chat_finalization.py | Durable per-chat finalization/retry and shutdown-only redundancy preparation |
| memory/working_memory.py | Bounded recent raw turns; preserve archived turns without Observer compaction |
| memory/preparation.py | Join concurrent prompt-time retrieval and model load |

### [Knowledge Graph](Knowledge_Graph.md)

| Source | Responsibility |
| --- | --- |
| memory/graph_traversal.py | Bounded read-only seed/path expansion, topical/semantic ranking and traversal diagnostics |
| memory/knowledge_graph.py | Validated SQLite graph storage, evidence, current/historical assertions and browse/inspect APIs |
| memory/observer_graph.py | Observer tool-assisted source-anchored entity/assertion extraction and bounded recovery |
| memory/graph_maintenance.py | Redundancy candidate discovery, versioned review queue, Observer decisions, canonical projection |

## Resources — [Inference Engines](Inference_Engines.md)

| Source | Responsibility |
| --- | --- |
| resources/inference_router.py | Engine selection and Strata/Basalt adapters, model catalog/control endpoints |
| resources/llama_server_manager.py | Native llama.cpp router launch and environment |
| resources/router_process.py | Owned subprocess session, readiness, stop and restart |
| resources/model_catalog.py | Parse catalog/preset aliases |
| resources/resource_manager.py | Serialize model ownership, load/unload, shared-agent lease and recovery |
| resources/reasoning_capabilities.py | Engine-supported effort discovery, caching and model-compatible policy mapping |
| resources/background_model_manager.py | Resident CPU reranker independent of GPU resource locks |
| resources/ettin_reranker.py | Cached INT8 ONNX backbone and scoring head, offline benchmark |
| resources/resource_monitor.py | Asynchronous per-model/per-configuration metrics, hardware sampling, robust statistical learning, persistent profiles and resource_status |
| resources/generation_health.py | Main text/reasoning stream repetition and mixed-script degradation guard |
| resources/semantic_review.py | Final task-level CPU review, bounded actual evidence, verdict/citation validation and lifecycle reuse |
| resources/explorer_service.py | Shared on-demand LFM3 CPU inference service, independent 64K sequences, engine capability probes and reservation locks |
| resources/router_smoke.py | Opt-in real engine load/switch/restart and response checks |

## Workers — [Live Swarm](Live_Swarm.md)

| Source | Responsibility |
| --- | --- |
| swarm/agents.json | Operator-facing worker/slot limits and inference settings |
| swarm/agent_config.py | Load and validate configuration dataclasses |
| swarm/live_swarm.py | Request-scoped coordinator/command queue and live tools |
| swarm/agent_orchestrator.py | WorkerPool, dispatch validation, health board, review/collect and candidate lifecycle |
| swarm/agent_runtime.py | Worker conversation loop, adaptive policy, preflight/acceptance, reports, interruption and checkpointing |
| swarm/agent_protocol.py | Assignment/completion/check contracts and sandbox file-check script |
| swarm/agent_workspace.py | Snapshot isolation, manifests, candidate merge, journal/artifact publication |
| swarm/shared_model_client.py | Worker completion request/transport and context trimming |
| swarm/swarm_sessions.py | Slot discovery, lease admission/drain and engine-specific mappings |
| swarm/swarm_telemetry.py | Bounded worker telemetry to request stream |
| swarm/worker_chat.py | Peer assignment, questions/replies, bounded inbox and transcript |
| swarm/worker_types.py | Standard/forked/explorer worker types; logical capacity, parent transcript and structured admission errors |
| swarm/explorer_runtime.py | Permission-checked CPU research, retrieval/report budgets and evidence-tiered acceptance |
| swarm/fork_context.py | Historical prototype logical context-pool/snapshot helper |
| swarm/fork_workers.py | Historical prototype DAG-fork controller, not wired into active sequential DAG |

## Sandbox — [Sandbox](Sandbox.md)

| Source | Responsibility |
| --- | --- |
| sandbox/config.py | Trusted SandboxConfig defaults and validation |
| sandbox/manager.py | Context session lifecycle, execution locks, imports, cache install, reset, audit, cleanup |
| sandbox/session.py | Session identity/state data |
| sandbox/workspace.py | Bounded safe filesystem copy/import |
| sandbox/docker_exec.py | Restricted container command construction and cleanup |
| sandbox/executor.py | Subprocess output/time/cancel handling |
| sandbox/result.py | Execution result and bounded/truncated text |
| sandbox/git_baseline.py | Bounded source baseline initialization |
| sandbox/uploads.py | Multipart byte caps, attachment validation, staging and import |
| sandbox/tools.py | Tool schemas/facades and manual approval tokens |
| sandbox/package_requests.py | Approved dependency download orchestration |
| sandbox/package_cache.py | Wheel request/cache validation, publishing |
| sandbox/packages.py | Offline install command construction |
| assistant/images/repo_inspect.py | Sandboxed syntax/query helper |
| assistant/images/sandbox.Dockerfile | Reproducible sandbox image and helper installation |
| assistant/scripts/download_sandbox_wheels.sh | Approved wheel-only external download subprocess |
| catalog.json | Package wheel catalog and hashes |

## Desktop — [Desktop Control](Desktop_Control.md)

| Source | Responsibility |
| --- | --- |
| desktop/manager.py | Backend-owned private worker lifecycle and permission/reference checks |
| desktop/runtime.py | Current/virtual display and worker entry/runtime |
| desktop/desktop.py | Capture, observe, action implementation, frame and visual convergence |
| desktop/grounding.py | OCR/accessibility target extraction and filtering |
| desktop/atspi_probe.py | System-Python AT-SPI probe |
| desktop/windows.py | Window/application operations |
| desktop/models.py | Pydantic wire schemas and desktop settings |
| desktop/protocol.py | IPC framing with size bounds |
| desktop/state.py | Target tracking, scene changes and repetition signals |
| desktop/workflows.py | Bounded compound navigation workflows |

## General tools — [Tools](Tools.md)

| Source | Responsibility |
| --- | --- |
| tools/tool_registry.py | Ordinary tool registration and static schema catalog |
| tools/execute.py | Parse/execute general registered tool calls; ordered parallel independent reads and results |
| tools/web_evidence.py | Bounded source-preserving extractive CPU web packing |
| tools/retrieval_limits.py | Shared explicit recall token defaults and bounds |
| tools/current_chat_search.py | Live-turn indexing and retrieval |
| tools/estimate_tokens.py | Token estimates with optional tokenizer |
| tools/repo_tool.py | Validate/translate repo inspection args into sandbox invocation |
| tools/web_search.py | Search, bounded safe fetch, text extraction and evidence wrapping |
| tools/desktop_tools.py | Desktop tool schema, result formatting and frame history handling |

## Launch and interface — [Frontend](Frontend.md)

- Root `setup.sh` / `start.sh`: stable entry wrappers.
- `bash/setup.sh`: active shared launcher functions, settings validation, install/configure paths.
- `bash/start.sh`: active launcher waits for FastAPI and starts Electron; signal cleanup.
- `bash/engine.sh`: earlier launcher helper retained in repository; the current start script sources bash/setup.sh, not this helper.
- `config/examples/`: example native engine catalogs, not automatically installed model profiles.
- `electron-gui/src/javascript/`: index (renderer), main (Electron lifecycle/IPC), preload (restricted bridge/render), swarm-graph (telemetry), memory-graph (knowledge browser).
- `electron-gui/src/html/`, styles and assets: interface markup and presentation.
- `requirements.txt` and Electron package manifests: host dependencies; sandbox image dependencies are separate.
- `tests/`: regression tests for the domain contracts, mocks and integration helpers. Some historical tests may be stale relative to runtime changes; verify against the baseline rather than interpreting every failure as a new regression.

## Development principle

Keep static configuration/schema declarations near imports or their small construction helpers, before the implementation. Keep each domain's execution, convergence, checkpoints and validation where state is owned; do not unify them through another IPC service merely for consistency. If creating a new tunable, choose a descriptive name and units, preserve existing defaults, and maintain tests for boundary behavior and schema agreement.


For the CPU service and related execution policies, see [Semantic Review](Semantic_Review.md), [Live Swarm](Live_Swarm.md#cpu-explorer-workers), and [Resource Monitor](Resource_Monitor.md).
