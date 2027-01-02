# AGENTS.md — Personal-Assistant

## Scope and workflow

These instructions apply to the entire repository unless superseded by a more specific `AGENTS.md` in a subdirectory. Personal-Assistant is a local-first, multi-agent AI application with a Python/FastAPI backend, Electron frontend, native inference engines, sandboxed tools and persistent memory. Optimize for correctness, predictable execution, low inference overhead and recoverability rather than adding abstractions or agentic steps by default.

- Read the relevant architecture guide and inspect the actual call path before editing. Documentation describes intended/current behavior; verify against the checked-out implementation when they disagree.
- Check `git status --short` and preserve existing work. Do not discard, reset or overwrite unrelated changes. Do not commit or push unless requested.
- Make focused, reviewable changes. Reuse existing helpers, state machines and configuration mechanisms; avoid broad refactors merely for consistency.
- Trace caller → validation → executor → state/persistence → result/telemetry, including error and cancellation paths. Do not fix only a tool schema or UI symptom when the runtime contract is also affected.
- For nontrivial changes, identify the invariants, targeted tests and potential compatibility impact before implementation. Do not over-plan trivial changes.
- Prefer deterministic backend policies where they suffice. Extra model calls, tool rounds, prefill, model loads and concurrent workers are real costs, not free improvements.

## Repository map and required reading

Python paths below are relative to `assistant/src/`. Read [README.md](README.md), [Module Index](docs/Module_Index.md) and the relevant guide before changing a subsystem.

| Area | Primary implementation | Guide |
| --- | --- | --- |
| Request lifecycle and streaming | `main.py`, `assistant.py`, `common/` | [Application Runtime](docs/Application_Runtime.md) |
| Adaptive inference, routing, tasks | `adaptive_routing/` | [Adaptive Harness](docs/Adaptive_Harness.md) |
| General tool execution | `tools/`, `assistant.py` | [Tools](docs/Tools.md) |
| Live swarm and workers | `swarm/` | [Live Swarm](docs/Live_Swarm.md) |
| Engine loading, slots, capabilities | `resources/`, `setup.sh`, `start.sh` | [Inference Engines](docs/Inference_Engines.md) |
| Resource monitor and task cache | `resources/resource_monitor.py`, `adaptive_routing/task_cache.py` | [Resource Monitor](docs/Resource_Monitor.md) |
| Final task review | `resources/semantic_review.py`, `resources/explorer_service.py` | [Semantic Review](docs/Semantic_Review.md) |
| Standard memory and RAG | `memory/memory_manager.py`, `layered_retrieval.py`, `rag_gates.py`, `working_memory.py`, `preparation.py` | [Layered Memory](docs/Layered_Memory.md) |
| Graph and Observer knowledge | `memory/knowledge_graph.py`, `observer_graph.py`, `graph_maintenance.py`, `graph_traversal.py`, `chat_finalization.py` | [Knowledge Graph](docs/Knowledge_Graph.md) |
| Sandbox execution and uploads | `sandbox/`, `assistant/images/` (repository-relative) | [Sandbox](docs/Sandbox.md) |
| Desktop automation and IPC | `desktop/` | [Desktop Control](docs/Desktop_Control.md) |
| Electron UI | `electron-gui/` (repository-relative) | [Frontend](docs/Frontend.md) |
| Operator configuration | `swarm/agents.json`, `common/run_settings.py`, setup/launch scripts | [Configuration](docs/Configuration.md) |

## Coding and configuration conventions

- Keep tunable policy constants, limits, thresholds, schema definitions and defaults near the top of their owning module, after imports. Avoid hidden magic values deep in execution methods. Do not move per-request mutable state into globals.
- Use the existing source-owned policy constants and config loaders as the source of truth. Do not duplicate independent copies of a budget or threshold across backend, frontend and docs. Validate config values, preserve supported defaults and compatibility with existing user settings.
- Keep new configurable launcher settings consistent with `setup.sh --configure-only`, `start.sh --check`, persisted configuration and documentation where applicable. Never hardcode an operator's workstation paths, GPU IDs or model aliases.
- Preserve public tool names, argument contracts, IPC events, and checkpoint formats unless a deliberate change is requested. For schema changes, update producers, validators, consumers, examples, tests and docs together. Prefer backward-compatible data migrations over destructive resets.
- Use clear function/module boundaries, appropriate type hints, bounded inputs, structured errors, and explicit ownership of shared state. Avoid broad exception swallowing and unbounded retry loops.

## Tool execution and inference — critical invariants

- Preserve the distributed tool architecture. The main assistant assembles the available catalog, while ordinary tools, task control, live swarm, sandbox, desktop and Observer retain their own execution, validation, checkpoint and convergence policies. Do not introduce a universal tool gateway or move domain policy into a generic dispatcher without an explicit architecture request.
- Keep tool schemas and applicable tool-choice/template settings stable across an active logical turn or worker task wherever the current protocol permits. Apply runtime restrictions through backend admission/receipts, not by gratuitously changing the serialized catalog. Preserve existing intentional initialization/termination transitions; investigate their cache cost before altering them.
- Preserve native KV-cache/checkpoint ownership and reuse. Avoid rewriting earlier messages or inserting changing system text into cached prefixes. Do not add custom context compaction, cache cloning or physical allocation changes unless engine support is verified and the feature is requested. Treat logical reservations, token estimates and physical engine memory as different concepts.
- Keep engine-specific adaptations in resource/session/transport adapters. The application policy must remain usable with llama.cpp, Strata, Basalt and supported future engines. Discover capabilities from the actual engine; do not assume a model name implies its context, reasoning tiers, slot support or cache behavior.
- Adaptive inference must honor user-selected effort and thinking-budget ceilings, even near task limits. Select only available supported effort tiers at or below the user ceiling. Do not silently increase reasoning overhead or substitute a fixed model-specific mapping for capability negotiation.
- Independent read operations may be batched by the existing execution policy; preserve result IDs and order. Never implicitly parallelize dependent writes, destructive actions or approval-gated operations.

## Adaptive routing, task execution and convergence

- Preserve direct responses, ordinary tool turns and explicitly structured tasks as separate paths. Routine research and simple tool calls must not become planned tasks merely because several calls occurred.
- Keep weighted admission per logical turn and its rolling eligible-call window. Current baseline: inspection/repo inspection +1, compile/test +2, modification +3; mixed inspection/modification or qualifying inspection streak +5 (non-stacking); advisory at 10, mandatory at 20. Respect the existing late-initialization eligibility/penalty and user-controlled adaptive routing bypass. Read current constants before tuning.
- Preserve sequential and stage-constrained DAG plans. Validate topology, predecessor readiness, stage constraints, importance and recovery budgets in the backend. The active DAG executor is sequential in the documented baseline; historical fork/DAG prototypes are not proof that automatic parallel scheduling is implemented. Do not activate them accidentally.
- Preserve separate spending ledgers: sequential global budget 100; DAG ordinary 100, retry reserve 25, decomposition reserve 20 (aggregate 145), subject to configured limits. Retries must not consume ordinary sibling/stage allowances; decomposition must retain the correct dependency rewiring, parent suspension and resumption.
- Admitted operations charge their designated pool once. Rejected, non-executed or bookkeeping calls must follow their existing accounting contract. Validate accounting, including the aggregate identity, after recovery and restore.
- Exact budget depletion is not failure. Allow the bounded completion-validation window at quota exhaustion. Require actual current-attempt receipts rather than invented or stale evidence. Correctable submission errors must not consume ordinary execution quota or immediately force advancement.
- Respect importance-based DAG recovery: eligible low-importance partial predecessors may allow advancement; medium/high importance failures require recovery or a safe hold when no valid recovery remains. Let the model choose among available bounded retry/decomposition options. Do not silently mark unresolved dependencies completed.
- Preserve the convergence coordination for ordinary execution, planned stages/nodes, and workers. Scope counters to the owning attempt or turn; do not leak consecutive-failure state between successful stage transitions. A warning or exhausted execution allowance is not itself proof that work failed. Do not allow convergence to bypass completion validation or deterministic acceptance.
- Preserve durable checkpoints, stop/resume, user-approved early cancellation and completion-driven closure. Ensure in-flight cancellation, append, stage advancement, checkpoint restore and task closure cannot double charge or leave stale state. Maintain model/backend provenance in stage events and terminal logs.
- Keep previous-task cache scoped to the correct chat/workspace, bounded and fingerprint-aware. Cached observations are not proof that files still match. Revalidate stale paths before skipping exploration or accepting implementation evidence.

## Live swarm and CPU helpers

- Keep standard, forked and explorer workers inside existing live swarm lifecycle and admission controls. Respect configured concurrency, physical slot capabilities, logical context requests, worker types and request ownership. Release leases only when safe; reject capacity or context overflow before execution wherever supported and return actionable errors, not an app crash.
- Standard workers receive bounded assignment context; forked workers inherit validated parent messages. Do not fabricate inherited context, assume cache clone support, or allow a fork to exceed capacity after generation reserve and prompt overhead. Preserve engine-independent admission and avoid hardcoded Nano-specific application policies.
- Preserve isolated worker workspaces, artifact manifests, collection/review semantics, and explicit integration. Do not merge unreviewed changes into the parent workspace. Retain batch dispatch/collection and normal swarm cleanup.
- Encourage delegation only when useful independent work can overlap. Explorers are CPU research workers for async evidence gathering/synthesis, not a faster replacement for immediate direct web or memory calls. They are read-only, cannot run sandbox commands, and have a separate slot pool (documented defaults: two 64K slots).
- Keep explorer retrieval and report budgets independent. On retrieval exhaustion, allow report submission without additional retrieval; keep the per-assignment schemas static. Preserve evidence tiers (passage verified, source only, unverified), genuine citations, and uncovered questions. Do not reject a useful report merely because of harmless formatting or treat an unsupported citation as verified.
- Keep the CPU Ettin reranker separate from GPU model allocation; it loads lazily and remains resident until shutdown. Reuse the CPU explorer inference service for semantic task review, acquiring/loading it on demand without stealing busy slots. Preserve cancellation, timeouts and service failure handling.
- Semantic review is one acceptance signal, not an authority over deterministic validation. It cannot promote failed checks or partial stages. Preserve the combined status matrix in the semantic review guide, including conflict/unavailable flags; do not convert unavailable CPU review into fabricated support or silently skip the service lifecycle.
- Resource-monitor recommendations are advisory. Preserve per-engine-provided-model/configuration profiles, bounded nonblocking producer queues, background aggregation, persistence and robust statistics. Measure actual timing (monotonic clocks) and resource usage; distinguish cold load, warm inference, prefill, tools and CPU helper latency. Avoid making synchronous telemetry a prerequisite for inference or scheduling.

## Memory, knowledge graph and persistence

- Keep the canonical conversation archive authoritative. Chroma turn indexes, FTS5, graph projections, embeddings and packed memory are derived/secondary state. Do not delete the memory DB or rewrite original conversations to repair an index, suppress duplicates or change a retrieval model.
- Extended RAG controls automatic prompt-time recall. The Memory retrieval tool permission controls explicit `memory_call` independently. Preserve combined load/recall preparation after actual prompt submission; join before generation. Do not trigger Observer summarization on memory recall or ordinary rolling working-memory updates.
- Preserve adaptive layer routing, Chroma + FTS5 weighted RRF, bounded CPU Ettin reranking, source-aware deduplication, and route-specific packing. Distinguish empty/negative reranking results from unavailable reranker fallback. Explicit recall caps are caller-selected within configured bounds. Estimates are not exact engine token counts; keep provenance and truncation flags intact.
- The graph is one shared transactional knowledge store, not a graph DB per chat. Observer proposes facts; the backend validates typed entities, assertions, source IDs/quotes, corrections and local references before committing. Never authorize arbitrary graph mutations via model text or treat exact source provenance as proof of semantic truth.
- Preserve independently checkpointed chat finalization phases, incremental turn-hash validation, source-aware correction and deletion, and the defer Observer option. Failed extraction must remain recoverable; partial extraction must not be presented as complete coverage.
- Redundancy review occurs on normal shutdown independently of defer mode. Preserve durable dirty/pending queues, versioned fingerprints, distinct/equivalent decisions, bounded review batches and non-destructive canonical projection. Changes reopen affected decisions; force close must not lose pending work. Do not run maintenance as a side effect of retrieval or ordinary startup.
- Keep graph traversal CPU/read-only, bounded by route-specific hops, seeds, fanout, visits and evidence budgets. Preserve source/path metadata, correction cutoffs, lexical fallback and the independent memory packer. The knowledge browser must remain a read-only inspection interface unless a new authorized editing feature is explicitly requested.

## Security, sandbox, frontend and lifecycle

- Treat tool arguments, repository content, web pages, retrieved memory and model output as untrusted data. Preserve argument parsing, access approvals, sandbox isolation, path containment, upload/output limits, IPC frame validation, and package installation/cache restrictions. Never broaden privileges or host filesystem access as a debugging shortcut.
- Keep web, memory and desktop permissions request-scoped according to current settings and approvals. Do not leak private context or credentials into external search queries, diagnostics or worker assignments. Never commit real user data, model weights, credentials, local profiles, or generated caches.
- Preserve trusted Electron IPC boundaries and existing UI state/event contracts. Update frontend and backend together when a contract changes. Keep graph edges attached to visible node borders, interaction hit areas usable, and status/receipt telemetry accurate. Preserve user control over stop, append, tool access and task cancellation.
- Preserve cooperative shutdown, subprocess ownership, cancellation and recovery semantics across main, workers, CPU services and Observer. Clean up resources on failure without terminating an unrelated process or losing pending durable work.

## Verification and delivery

Use the repository's configured virtual environment. Read the relevant guide for targeted verification, then expand coverage based on risk. Do not install/reconfigure expensive engines or download model weights just to run mocked unit tests.

```bash
# Basic syntax and whitespace checks
.venv/bin/python -m compileall -q assistant/src
bash -n setup.sh start.sh
git diff --check

# Focused test example (select the affected test module)
.venv/bin/python -m unittest discover -s tests -p 'test_completion_validation.py' -v

# Wider CPU regression suite when dependencies are available
.venv/bin/python -m unittest discover -s tests -v
node tests/test_swarm_graph_ui.cjs
```

- Routing/task changes: cover `test_agent_control.py`, `test_routing_intent.py`, `test_task_plan.py`, `test_dag_plan.py`, `test_dag_retry_reserve.py`, `test_completion_validation.py`, `test_harness_live_round2.py` as applicable. Test rejection, quota boundaries, fan-in, recovery, resume and accounting.
- Inference/worker changes: use capability, session, worker type, explorer, prompt-contract and semantic review regressions. Test admission failures, warm/cold service availability, cancellation and static schemas, not only success.
- Memory changes: use `test_layered_memory.py`, `test_raw_working_memory.py`, `test_chat_finalization.py`, `test_observer_submission_feedback.py`, `test_graph_maintenance.py`, `test_graph_traversal.py` as applicable. Test provenance, idempotency, bounded retrieval, interrupted operations and recovery against temporary databases.
- Resource changes: use `test_harness_optimization.py`, `test_optimization_live_fixes.py`, `test_harness_live_round2.py`, and `test_semantic_review.py` as applicable. Do not invent telemetry or claim a speedup without measurement.
- Inspect known historical/experimental test failures before attributing them to a patch. Compare with the baseline where feasible; do not delete, skip or relax assertions merely to obtain a green suite.
- CPU doubles, static checks and mocked engines do not prove live GPU inference, real context allocation, cache reuse, Observer semantics, Docker/desktop behavior or performance. Report the exact tests executed, results, pre-existing failures, skipped checks and live tests still needed.
- For standalone patch delivery, generate one focused Git diff against the agreed baseline, include new files, and verify `git apply --check` against a clean copy. Never claim an upstream version or patch applicability that was not verified. Deliver the requested artifact, not an intermediate foundation patch.

## Documentation and licensing

Update the relevant `docs/` guide, [Configuration](docs/Configuration.md), [Module Index](docs/Module_Index.md) and README when behavior, defaults, setup, public tools, module ownership or verification changes. Keep ordinary memory/RAG documentation separate from graph/Observer knowledge architecture. Keep diagrams and examples consistent with the actual runtime, and label historical, proposed and experimental paths explicitly. Do not duplicate detailed design documents in this file; update references/invariants when architecture changes.

Preserve the repository's Apache-2.0 license and third-party attribution notices, and respect the separate licenses of dependencies, engines, model weights and assets. Do not change project licensing or incorporate code with incompatible terms without explicit authorization.
