# Configuration and tuning reference

[README](../README.md) · [Module index](Module_Index.md)

Prefer configuring the operator-facing JSON/environment options rather than editing runtime code. The source-level settings exist for developers extending/tuning the harness. Defaults here refer to this checkout, not a universal hardware recommendation.

## Ownership and precedence

| Scope | File or settings | Precedence / responsibility |
| --- | --- | --- |
| Launcher | CLI options; per-engine `<engine>.paths`; `launcher.conf` | CLI > environment > saved paths at launch, under XDG_CONFIG_HOME or ~/.config/personal-assistant |
| Native inference | llama.cpp INI, Strata catalog + native profiles, Basalt v2 JSON | Model weights, device visibility/placement, actual context, KV format, parallel slots, MTP/speculative configuration |
| Swarm | `assistant/src/swarm/agents.json` or ASSISTANT_AGENT_CONFIG | Logical slots, worker contexts/limits, inference and supervision policy |
| Main UI | `run-settings.json` under XDG config | Saved model and effort, manual tool budget, adaptive routing, permissions, Extended RAG, defer Observer |
| Desktop | Optional `assistant/src/desktop_config.json` | Current/virtual display and navigation |
| Package catalog | `catalog.json` | Wheel versions/hashes and approved cache |
| Code-level policy | Named constants and config dataclasses in each owning source file | Backend bounds and domain-specific contracts |

CLI launcher flags include `--dir`, `--config`, `--configure-only`, `--sandbox-dir`, `--agent-config`, `--wheel-cache`, `--router-port`, `--load-timeout`, and engine-specific CUDA visibility flags. Use `./start.sh --<engine> --check` after edits. Check [Inference Engines](Inference_Engines.md) for mapping native profiles; [Live Swarm](Live_Swarm.md) for correct worker/engine combinations.

`API_PORT` defaults to 5000; the current Electron client also has fixed loopback API settings, so leave the default unless all clients are coordinated. `ASSISTANT_ROUTER_PORT` defaults to 8080; `ASSISTANT_LOAD_TIMEOUT` defaults to 600 seconds for native control requests. `ASSISTANT_STARTUP_TIMEOUT` defaults to zero (no deadline). Native profiles may independently set their launch flags and GPU visibility. Avoid sharing a router instance with unrelated applications.

## Runtime constants by subsystem

Paths below are relative to `assistant/src/` unless indicated.

| File / symbols | What to tune |
| --- | --- |
| `adaptive_routing/agent_control.py`: LEVELS, MAX_REASONING_BUDGET, Thresholds, COMPLETION_VALIDATION_ATTEMPTS, context and inspection caps | Main/worker adaptive budget selection; phase limits, convergence signals, completion window |
| `adaptive_routing/routing_intent.py`: WEIGHTS, command classes | Weighted tool-intent classification (not a security parser) |
| `adaptive_routing/task_plan.py`: GLOBAL_TOOL_BUDGET, BUDGETS, PHASE_CAPS, MIN/MAX_PLAN_STAGES | Sequential plans: total 100; priority allocations 30/18/10/5, additionally phase capped |
| `adaptive_routing/dag_plan.py`: DAG_NORMAL_TOOL_BUDGET, DAG_RETRY_TOOL_BUDGET, DECOMPOSITION_TOOL_BUDGET, MAX_NODES_PER_STAGE, MAX_RETRIES, COMPLEXITY_WEIGHT, IMPORTANCE_WEIGHT | DAG ordinary 100 + retry 25 + decomposition 20 = 145; two retries/node, one decomposition; allocation and dependency policy |
| `main.py`: MAX_TURN_TOKENS, MAX_LAST_TURNS, MAX_MEMORY_TOKENS, MAX_LAST_TURNS_FOR_SUMMARY, timeouts | Current-chat and prompt preparation, summary, stop/switch |
| `assistant.py`: DEFAULT_MEMORY_TOKENS, web compression limits, final reporting and stop validation | Main tool/result handling |
| `common/run_settings.py`: DEFAULTS | UI/back-end persistent setting defaults |
| `common/user_approvals.py`: APPROVAL_SECONDS, MAX_APPROVAL_REASON_CHARS | Approval TTL and reason length |
| `memory/memory_manager.py`: vector/lexical/fusion limits, RRF_RANK_CONSTANT, RRF_LEXICAL_WEIGHT, profile controls | Default Chroma/FTS5/fusion candidate limits (30/30/40; episodic path overrides fusion to 30), weighting, profile merging |
| `memory/rag_gates.py`: intent thresholds | Prompt-time memory route signals |
| `memory/layered_retrieval.py`: recall token allotments, layer weights, RERANK_TOP_N, MAX_RERANK_CANDIDATES, MAX_PACKED_EPISODES, EXPLICIT_MEMORY_TOKEN_CAP | Candidate cap 24; 8 reranked; layer-specific context budgets; explicit cap 10K tokens |
| `memory/graph_traversal.py`: POLICIES, MAX_CANDIDATES_PER_ENTITY, MAX_RESULTS, MAX_ALIAS_NAMES, MAX_CANONICAL_VECTORS, MAX_QUERY_TERMS | Per-route hop/seeds/fanout/visits/result/threshold policies, bounded graph traversal |
| `memory/knowledge_graph.py`: browse and lookup limits | Graph API page sizes, entity alias and evidence bounds |
| `memory/observer_graph.py`: MAX_ROUNDS, MAX_TOOL_CALLS, MAX_ERRORS, GRAPH_CHUNK_CHARS, MAX_BATCH_ENTITIES, MAX_BATCH_ASSERTIONS | Extraction task limits, source and chunk caps |
| `memory/graph_maintenance.py`: MAX_REVIEWS_PER_SHUTDOWN, REVIEW_BATCH, MAX_EMBEDDINGS_PER_SHUTDOWN, similarity thresholds | Shutdown maintenance candidates/review batching; durable queue |
| `resources/ettin_reranker.py`: MODEL_ID, MODEL_REVISION, DEFAULT_THRESHOLD, thread/batch/length bounds | INT8 CPU reranker; environment overrides described below |
| `resources/reasoning_capabilities.py`: MENU_EFFORTS, probe limits | Supported effort ordering and engine metadata limits |
| `resources/router_process.py`, `inference_router.py`, `resource_manager.py`, `swarm/swarm_sessions.py` | Engine startup, readiness, switching and drain/probe timeouts |
| `sandbox/config.py`: SandboxConfig | Containers, timeouts, output/import/Git limits, execution identity and cache |
| `sandbox/uploads.py`: MAX_FILES, MAX_FILE_BYTES, MAX_TOTAL_BYTES, MAX_BODY_BYTES, image bounds | Backend multipart/upload limits |
| `sandbox/package_cache.py`, `package_requests.py`, `tools.py` | Package limits, manual approval TTL, schemas |
| `swarm/agent_config.py`: WorkerSpec, SharedModelConfig, AgentConfig, OrchestratorConfig | Agent JSON defaults and validation; prefer JSON |
| `swarm/worker_types.py`: STANDARD_CONTEXT_SIZE, FORKED_CONTEXT_SIZE | Required logical worker context sizes (64K/128K) |
| `swarm/agent_protocol.py`: TASK_SCHEMA, CHECK_SCHEMA, FINISH_SCHEMA, FILE_CHECK_SCRIPT, text/check caps | Assignment/check/result validation and model schemas |
| `swarm/agent_orchestrator.py`, `agent_workspace.py`, `live_swarm.py`, `agent_runtime.py` | Result previews, journal truncation, progress, recovery, dispatch and inspection |
| `swarm/worker_chat.py`: brief/message limits, page size | Peer messages and shared briefings |
| `tools/web_search.py`: REQUEST_TIMEOUT, FETCH_DEADLINE, MAX_RESULTS, byte/URL/rate/cache limits | Web fetch latency/load/security bounds |
| `tools/repo_tool.py`, `assistant/images/repo_inspect.py` | Repo schema/backend batching, scan/page/result limits, parser hints; rebuild sandbox image |
| `desktop/models.py`, `desktop/desktop.py`, `desktop/grounding.py`, `desktop/manager.py`, `desktop/state.py` | Native action/target/time/visual policy and process bounds |
| `electron-gui/src/javascript/index.js`, `main.js`, `memory-graph.js` | Client upload/presentation/approval limits; match actual backend limits |

Effort ordering is low < medium < high < xhigh < max. Model-specific support is discovered and clamped; an unsupported tier should not be sent just because it was selected in UI. Source policies are also bounded by configured controls and actual context capacity. Some generated schema descriptions/error messages contain illustrative defaults; when changing limits check the corresponding schema and wording as well.

### CPU retrieval options

| Environment variable | Default |
| --- | --- |
| ASSISTANT_RERANK_VARIANT | avx512_vnni |
| ASSISTANT_RERANK_THREADS | 4 |
| ASSISTANT_RERANK_BATCH_SIZE | 8 |
| ASSISTANT_RERANK_MAX_LENGTH | 512 |
| ASSISTANT_RERANK_THRESHOLD | 5.0 (raw score) |

See [Layered Memory](Layered_Memory.md#cpu-resident-models). Select the artifact matching your CPU and cache it with `ettin_reranker.py --download`. More threads can contend with CPU-offloaded inference. Measure latency during cold loading and during warm conversation; do not interpret raw cross-encoder scores as probabilities.

## Safe tune-and-test workflow

1. Save the original configs. Change one subsystem at a time. Start from conservative worker count, adequate context and modest reasoning effort.
2. Restart the appropriate service after changes. Rebuild the sandbox image after editing image helpers. Do not reset memory or task journals as part of normal tuning.
3. Confirm `--check`, then run `--smoke` with actual model files. Test single direct reply, one tool, sequential plan, small DAG recovery, and one worker independently.
4. Record timing, prefill and total tokens; compare task artifact quality and acceptance evidence. Watch terminal routing, convergence, RAG and worker notices for rejected actions.
5. Preserve budget invariants, user permissions, exact completion validation, static schemas and source provenance. Raising a cap is not a substitute for fixing a loop. Do not change OS permissions or security constraints to work around validation.

The cleanup groups tunable constants near imports and existing top-of-module schemas; configuration models whose fields were already grouped remain configuration models. Helper-dependent schemas stay near their construction helper. It intentionally does not turn every mathematical factor, enum, HTTP status, parsing delimiter or CSS pixel into a knob, move domain policies to a central dispatcher, or change default values. For cross-layer caps, keep GUI/runtime, schema/validation, and both repo-inspection implementations in agreement.
