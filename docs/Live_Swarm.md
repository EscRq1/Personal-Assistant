# Live swarm and worker execution

[README](../README.md) · [Engine sessions](Inference_Engines.md#session-allocation) · [Sandbox](Sandbox.md) · [Harness](Adaptive_Harness.md)

## What the live swarm is

The existing main assistant **is** the orchestrator. There is no extra coordinator model or separate GPU weight copy per worker. A swarm is request-scoped; its scheduler/board own a set of leased worker conversations. Each worker executes an assignment in an isolated snapshot and reports evidence. This is distinct from DAG planning: the main DAG runtime activates one node at a time. Ordinary live delegation can be used where task admission allows; workers are not automatically spawned for each DAG node.

```mermaid
flowchart TD
  M[Main assistant - slot 0] --> Q[LiveSwarm command queue]
  Q --> P[WorkerPool: validate, reserve and freeze snapshot]
  P --> W1[Worker slot 1]
  P --> W2[Worker slot 2]
  P --> WN[Other eligible slots]
  W1 --> B[Status, progress, checks, workspace]
  W2 --> B
  WN --> B
  B --> M
  M --> R[Review / collect]
  R --> C[Separate combined candidate]
  C --> F[finish_swarm: publish artifacts]
```

`live_swarm.py` serializes commands and supervises the board without inference of its own. `agent_orchestrator.py` owns worker admission, assignment validation, leases, timeouts, candidate integration and review. `agent_runtime.py` executes worker rounds, preflight, acceptance, progress, adaptive inference and final reporting. `shared_model_client.py` sends completions; `swarm_sessions.py` maps logical to engine slots. `agent_workspace.py` handles immutable snapshots, writable clones, safe collection and checkpoints. Telemetry is emitted through the active request; the graph in Electron renders it.


## When to delegate

Consider independent work early, before doing every task yourself. GPU workers share the resident model's throughput and incur snapshot, context and integration overhead. Prefer solo work for a small edit, a single dependent chain, or immediately needed retrieval. Delegate one useful branch first rather than filling every slot.

- **Standard worker:** assign backend tests for an existing interface while the main assistant implements an independent module. Give explicit paths, edit boundaries and executable acceptance checks.
- **Forked worker:** assign a diagnosis or design branch that needs the parent transcript; forked workers inherit context as of dispatch, not later updates.
- **Multiple GPU workers:** use `delegate_workers` for independent backend and frontend changes with nonoverlapping paths, keeping integration for the main assistant.
- **CPU explorer:** obtain web/memory access, set `worker_type=explorer` on the delegation call or batch, and include focused `research_questions`. For example, research API compatibility while the main assistant writes an independent component. Direct `web_call` or `memory_call` remains preferable if the result is needed immediately. Explorer research adds CPU inference and report synthesis overhead.

Continue independent work after dispatch. Collect finished results, run integration checks in the candidate when necessary, and close the session using `finish_swarm`. Ordinary delegation by itself does not require `begin_task`.

## Configuration: two layers must agree

### 1. Application agent configuration

Choose a file with `ASSISTANT_AGENT_CONFIG` or persist it using `./setup.sh --configure-only --agent-config /absolute/path/agents.json`. Default is `assistant/src/swarm/agents.json`. The code validates known keys and unique slots; slot 0 is reserved.

Example for **one main plus two workers**, one standard-capable and one forked-capable slot:

```json
{
  "shared_model": {"alias": "assistant", "slots": 3, "drain_timeout": 30},
  "max_agents": 2,
  "max_iterations": 64,
  "default_iterations": 16,
  "heartbeat_interval": 5,
  "max_tokens": -1,
  "enable_thinking": true,
  "reasoning_effort": "low",
  "request_timeout": 300,
  "batch_timeout": 3600,
  "max_transcript_bytes": 16000000,
  "workers": [
    {"slot": 1, "context_size": 65536},
    {"slot": 2, "context_size": 196608}
  ],
  "orchestrator": {
    "slot": 0, "max_iterations": 128, "max_tasks": 24,
    "status_wait_seconds": 180, "supervision_interval": 5,
    "slow_task_seconds": 300, "no_progress_seconds": 180,
    "interrupt_timeout": 30
  }
}
```

- `shared_model.alias` is a default config value. A live session replaces it with the alias selected by the main assistant. The engine catalog must expose that actual alias.
- `shared_model.slots` bounds declared IDs; the runtime also discovers the actual engine capacity and selects eligible IDs. `max_agents` is a concurrency ceiling. For one worker use slots=2, max_agents=1 and only worker slot 1.
- `context_size` is a logical worker capacity used in admission/history trimming; it does not alter the physical engine allocation.
- `max_iterations` bounds individual worker assignments; `default_iterations` applies to default/legacy assignment forms. These are worker model rounds, not weighted task routing points.
- `max_tokens=-1` preserves the configured unbounded generation setting subject to engine/context controls. `reasoning_effort` and `enable_thinking` constrain worker inference independently of main reasoning.
- `request_timeout`, `batch_timeout` and `drain_timeout` are seconds. The shipped JSON uses batch_timeout=3600; the dataclass fallback when omitted is 1800. Heartbeat and supervision intervals control reporting/checks. `max_transcript_bytes` bounds persistent worker transcript size.
- The orchestrator fields govern board supervision, task count and interruption. There is no model/GPU/MTP field per worker. Compatibility fields for the removed separate coordinator are ignored.

The shipped file has slots=5, max_agents=4, and slots 1–4 at 196,608. A standard assignment uses a 65,536-token logical conversation budget even on a larger eligible slot; a fork requires 196,608. These capacities do not dynamically resize physical contexts. It is not necessary to use all four workers. On bandwidth-limited systems try one or two workers first; compare total time, total generated tokens, decode speed per worker, aggregate throughput, prefill and actual artifact quality. More logical concurrency may mean less throughput per conversation.

### 2. Native engine model profile

| Engine | Where to configure | Session behavior |
| --- | --- | --- |
| llama.cpp | Selected alias in native `models.ini`: `parallel`, `slots=true`, context, KV and GPU placement | Explicit `id_slot`; model must expose /props and /slots |
| Strata | Selected native profile, not its alias catalog: `parallel` and profile-specific context/memory | Server schedules physical slots; optional Nano extension reports a worker context pool |
| Basalt | Selected model in native v2 JSON: `max-running` and engine-specific context/placement | Server schedules physical slots and checks full-pool drain |

For the sample agents file, configure at least three actual slots. The code validates `/props.total_slots` and `/slots` and ensures they are idle at open. The effective eligible count can be lower than the operator file's max_agents if the engine has fewer slots. A one-slot model cannot open a swarm. Keep the `observer` alias separate; it does not need the main model's swarm capacity.

**Context sizing:** for a concrete first test, target one main context appropriate to your workload, plus a usable 64K standard worker or 192K forked worker window. For an engine that partitions a fixed total context across slots, configure the total with those per-slot requirements in mind; do not assume a 192K total context means 192K per slot. For engines that reserve separate contexts or allocate dynamically, follow the native profile's semantics instead. Some model formats/speculative modes cannot supply multiple slots or may disable vision/MTP; verify with the actual engine build. Slot count, KV precision and max context affect memory usage even with idle workers.

Only the implemented Strata Nano capability adapter recognizes `nano_worker_ctx`, `max_context` and `nano_main_used` and checks worker reservations against main usage + 4096 tokens. It supplies `nano_worker` / `nano_reserved` metadata to supported builds. Other engines retain native context allocation semantics. No native cache cloning or generic physical resize is promised.

## Worker types

| Type | Initial context | Logical minimum |
| --- | --- | --- |
| `standard` | Worker policy, explicit assignment and optional shared briefing; no parent transcript | 64K |
| `forked` | Backend-validated snapshot of the main messages plus the worker task/policy | 192K |
| `explorer` | Explicit research assignment, questions and optional briefing; no parent transcript | 64K (separate CPU pool) |

**Fork context admission:** before attaching GPU clients or copying worker workspaces, the dispatcher estimates the inherited worker prompt, including the parent messages, worker policy/tool schemas, task, checks, continuation and shared briefing. It reserves generation headroom (4,096 tokens for unlimited generation) plus a 1,024-token margin. An oversized fork returns `fork_context_capacity_exceeded` with the estimated/required token counts, current limit, rejected assignment index and a suggestion to use a focused standard worker. The entire batch remains unstarted if any fork fails this preflight. Parent history is not truncated. The shared client still rechecks capacity before every inference call, and the worker runtime surfaces context-capacity stops through the task report. The estimator is approximate; engine-native allocation policies and worker context sizes remain unchanged.


The scheduler prefers the smallest adequate idle slot; a standard worker should not waste a scarce larger slot. Forked workers inherit the supplied conversation at dispatch, not live parent updates or another worker's messages. They have their own model rounds, completion contract and filesystem snapshot. This is transcript inheritance, not a cloned physical KV cache. The prototype DAG-specific fork modules are not wired into the current sequential DAG path.

## Assignment and artifact lifecycle

1. Main uses `delegate_worker` or `delegate_workers` with independent objectives, iterations, checks and optional shared context. A batch validates the entire submission before opening leases. One frozen candidate/manifest is the base for a batch.
2. Worker preflight checks use structured command/file checks in its own Docker workspace. The worker executes local tools; no recursive delegation/web/memory access.
3. Iterations are bounded; progress events and adaptive controller signals guide the worker. Acceptance failures get bounded repair opportunities, malformed tool/completion calls have recovery limits; timeout, cancellation and unsuccessful finish produce honest partial/blocked reports rather than invented success.
4. Main can continue work while workers run. Inspect journals or files at safe boundaries; use the board for status, slow/no-progress alerts and cancellation. Explicitly review/collect finished tasks. Concurrent writes to common paths can conflict; do not blindly accept overlapping changes.
5. `collect_worker` or `collect_workers` integrates selected output into the **candidate** workspace with manifest/conflict checks. `swarm_exec` tests the candidate, not the original parent. `refresh_candidate` merges later parent changes with conflict checks, without changing running snapshots.
6. `finish_swarm` requires no unresolved/running tasks unless cancellation is requested. It publishes `/workspace/agent-results-<batch_id>/` with worker journals and candidate under `orchestrator/workspace`. The main original workspace is not silently replaced; inspect or explicitly adopt files.
7. Resume using the returned `resume_from` (batch ID + agent ID), which restores persistent work/checkpoint data, not a native cached session. Finished/aborted slots are reused only after lease/drain rules are satisfied.

Standard/fork workers can also read the parent's current and previous task observations through `inspect_previous_task_cache`. This is bounded historical evidence scoped to the parent chat/workspace, not another worker's full transcript or filesystem. Workers have their own convergence and health supervision; the planned main task's stage completion window is not the worker's iteration budget. Main `web_call` and `memory_call` use CPU retrieval/evidence packing without draining workers or changing the GPU lease. See [Resource monitor](Resource_Monitor.md) for measured overhead and the advisory tool.

## CPU explorer workers

Explorers are an independent read-only worker class inside the same LiveSwarm board, not a second orchestrator or a new main-task DAG executor. Two logical slots (`explorer1`–`explorer2`) each have exactly 65,536 tokens; the CPU engine uses 131,072 total context with two independent sequences. Standard/forked capacity and main context reservations are unchanged. Explorer-only swarms do not acquire the shared GPU lease. A mixed swarm attaches GPU slots lazily at the first standard/forked dispatch. All tasks still contribute to the existing per-swarm task/time limits.

### Setup

Use a recent llama.cpp build supporting LFM3-1.7B, native tool calling with Jinja templates, independent context slots, and the /slots, /apply-template and /tokenize endpoints. The recommended starting quantization is Q4_K_M; download a compatible GGUF yourself:

```bash
hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q4_K_M.gguf --local-dir /path/to/models/lfm3
./setup.sh --configure-only \
  --explorer-server /path/to/llama-server \
  --explorer-model /path/to/models/lfm3/LFM3-1.7B-Q4_K_M.gguf
./start.sh --strata --check
./start.sh --strata  # or --llama / --basalt
```

The setup command saves paths in the per-user launcher.conf. Alternatively use environment overrides or set `explorers.server_binary` and `explorers.model_path` in agents.json. The managed child process prepends the server executable directory to its own LD_LIBRARY_PATH to resolve colocated llama.cpp shared libraries; the main engine environment is unchanged. The backend starts the local service on first use (explorer retrieval or eligible final semantic review), keeps it resident between swarms and task reviews, and terminates its owned process at backend shutdown. It does not download a model itself. For an externally managed process, clear both paths (`./setup.sh --configure-only --explorer-server none --explorer-model none --explorer-speculation off`) and run:

```bash
CUDA_VISIBLE_DEVICES="" llama-server -m /path/to/LFM3-1.7B-Q4_K_M.gguf \
  --alias LFM3-1.7B --host 127.0.0.1 --port 8099 -ngl 0 \
  -c 131072 -np 2 --no-kv-unified --no-context-shift --slots --jinja -t 8 -tb 12
curl http://127.0.0.1:8099/slots
curl http://127.0.0.1:8099/v1/models
```

The slot probe requires exactly IDs 0–1, each reporting `n_ctx=65536`, and the configured model alias. This port must belong exclusively to the explorer service; do not expose it publicly or point it at the main router. The externally managed process is not terminated on app closure. Set `explorers.enabled=false` to disable explorer scheduling and make the shared CPU semantic reviewer unavailable. Tune CPU threads in the explorers section (the defaults are 8 decode, 12 batch threads shared by the service). Two sequences share bandwidth; they are not two copies of the model. On a workstation offloading main-model experts to CPU RAM, measure contention during two simultaneous researchers.

### Launcher tuning and optional speculative decoding

All explorer launcher settings can be configured without touching the main inference engine. For example:

```bash
./setup.sh --configure-only \
  --explorer-threads 8 --explorer-threads-batch 12 \
  --explorer-max-iterations 12 --explorer-max-tool-calls 8 \
  --explorer-max-report-tokens 4096 --explorer-request-timeout 120 \
  --explorer-startup-timeout 90
```

If an older launcher.conf explicitly sets four slots or 32K context, run `./setup.sh --configure-only --explorer-slots 2 --explorer-context-size 65536` before restarting. Stop any old external server with the former topology and relaunch with the new parameters.

The fixed 2 × 65536 slot contract is enforced even if passed explicitly. `--explorer-enabled false` disables scheduling. Use `./start.sh --strata --check` to see the effective configuration; pass the same options to start.sh for one-run overrides. See the full [configuration table](Configuration.md#cpu-explorer-configuration).

DFlash2 is experimental and disabled by default. With a compatible CPU llama-server build and a separately downloaded drafter:

```bash
./setup.sh --configure-only \
  --explorer-draft-model /path/to/LFM3-1.7B-DFlash2-Q4_K_M.gguf \
  --explorer-speculation dflash2 --explorer-draft-tokens 7
```

The app-managed server checks that its help output advertises DFlash2 before launching, passes CPU-only target and draft layer settings, and retains the two-slot probe. This is not proof of real multi-slot speculative correctness or speed; test concurrent slot isolation, tool calls and main-model contention on the actual engine. No automatic single-slot fallback or claim of physical speedup is made. Disable with `./setup.sh --configure-only --explorer-speculation off`; the saved draft path is retained for future experiments.

### Dispatch and acceptance

Use direct web or memory calls when the assistant needs evidence immediately. Explorers add CPU inference and report synthesis, so their advantage is overlapping research with independent useful work already available to the main assistant. Delegate only when the findings are needed later in the same task, not when the next action depends on them. This is model-facing scheduling guidance, not a backend prohibition or a change to permission rules.

Grant the normal web or memory permission first. Set `worker_type: "explorer"` at batch level (items inherit it unless explicitly overridden) or for each explorer assignment. Automatic placement is preferred; explicit `worker_id: "explorer1"` or `"explorer2"` requires the matching explorer type. A mismatched CPU slot/type is rejected before GPU workers are attached. A typical tool submission:

```json
{
  "worker_type": "explorer",
  "assignments": [
    {"task": "Research engine slot isolation", "iterations": 8, "research_questions": ["How are slots isolated?", "What are the documented limits?"]},
    {"task": "Recall the previous benchmark", "iterations": 6, "research_questions": ["What throughput was observed?"]}
  ]
}
```

Each worker runs its own inference and retrieval loop; it can call only `web_call`, `memory_call`, `begin_report` and `finish_exploration`. Retrieval reuses the existing web fetcher or layered memory controller, with permission and cancellation checks. It never invokes Observer for online summaries, nor swaps the main model. Web content and memory are untrusted evidence; do not send private memory to public queries. No sandbox, workspace fork, peer messages, recursive delegation, file integration or snapshot continuation is available to explorers.

The backend allocates eight retrieval calls (web and memory combined), up to 12 retrieval decision rounds, and three independent report attempts, regardless of the explorer assignment's `iterations` value. The retrieval limit counts admitted calls including failed retrievals, not malformed arguments, repeated queries or rejected submissions. Retrieval generation is capped at 1,024 tokens and reporting at 4,096. During retrieval, the model should issue brief search calls or the zero-argument `begin_report` transition once ready to synthesize. The transition consumes one retrieval decision round, but no retrieval calls or report attempts; the next inference has the 4,096-token output allowance. A valid early report is still accepted for compatibility. At exact exhaustion, repeated queries, three consecutive unsuccessful actions, or context pressure, retrieval closes irreversibly; only `finish_exploration` is accepted. A truncated retrieval generation closes retrieval immediately if any evidence has been collected (not a claim that the evidence covers every question). With no evidence, one consecutive truncation repair is allowed before closing retrieval. No incomplete calls are executed. Further retrieval calls are rejected before execution and consume a report attempt, not retrieval quota. Invalid reports, truncated generations and plain-text responses during reporting also consume one attempt. The same four schemas stay attached throughout; the backend freezes the assignment-specific question IDs in the report schema before the first inference and never changes tool selection or schema mid-task. Rendered prompt tokens plus the full report-output reserve are checked before inference. The serialized-prompt safety ceiling is 180,000 bytes; it is not a token count. Individual retrieval caps remain unchanged. If needed, context is rebuilt from shorter evidence excerpts while retaining original evidence and an archived transcript. The UI and journals separate admitted retrieval calls from report attempts. The runtime logs the reason for closing retrieval and the outcome of every report attempt. Unaccepted reports remain partial and never receive a fabricated research summary.

Thinking is requested off by default via the LFM3 chat-template parameter `enable_thinking=false`, passed identically to token counting and inference throughout the task. The model may not consistently honor it; the generation-limit fallback still applies. Use `./setup.sh --configure-only --explorer-enable-thinking true` to restore thinking if the report quality suffers. The inference log includes requested thinking mode, output cap, finish reason and token counts when reported by the engine.

The backend divides retrieved evidence into exact passages of at most 600 characters with stable IDs such as `e2:p3`. The worker submits a summary and findings with assigned question IDs, preferably an evidence ID and optional passage ID. The backend attaches the exact source slice as `quote` rather than trusting model-generated quotations. Ascending contiguous ranges of any length within a retrieved source (up to 4,000 characters) are accepted; both `e11:p4-e11:p7` and `e11:p4-p7` canonicalize identically. Context compaction retains complete passages. Question IDs are enumerated in a schema fixed for the assignment; the validator also accepts exact question text and normalizes a uniquely implied single question.

The acceptance gate is permissive: useful reports are accepted immediately, even with citation or formatting defects. A correct span is tagged `passage_verified`; a recognized source with an absent or invalid span is tagged `source_only` with no quote. Findings with missing/unrecognized sources or ambiguous question IDs are preserved separately as `unverified_findings` and do not establish coverage. Duplicate findings are deduplicated; malformed rows are omitted and reported in `acceptance_warnings`. The combined cap is 16 findings/leads. The backend derives uncovered questions and completion status, respecting an explicit partial/blocked report. A report can be completed with source-only citations, but verification is partial; uncovered questions yield partial status, not another mandatory generation. Only empty/unusable reports and invalid report actions require another submission from the three-attempt reserve. Summary text is explicitly not verified. The orchestrator should treat unverified findings as research leads and check source-only claims when material; even exact passage provenance does not prove semantic entailment or truth. Permission checks, retrieval gates, independent report reserve and static per-task schemas remain unchanged.

Use `workers_status`, `inspect_worker` (including evidence, acceptance and transcript journals), and `collect_worker` or `collect_workers` with `action: "reference"` and a reason. Collection returns the actual summary and cited findings. `discard` is supported; `integrate` is rejected. Journals are published by normal `finish_swarm`, without explorer filesystem snapshots. Interruption is cooperative; an outstanding HTTP request is bounded by its timeout, and the physical slot must report idle before reuse. Existing LiveSwarm watchdog and health review apply to explorers.

### CPU service reuse for final acceptance

The same CPU inference service also handles [semantic review](Semantic_Review.md) at the end of a main planned task. Review is not an explorer assignment, does not open a swarm or count against worker/task call budgets, and cannot steal a busy CPU slot. The backend closes remaining worker sessions and completes deterministic acceptance checks first; only then does it acquire or start the CPU service for eligible tasks. This can add cold-start latency even when no explorer was used earlier. Existing explorer report validation remains a separate policy.

## Batch dispatch

For read-heavy analysis, the main assistant traces the repository first. For independent writing or testing, it can submit several tasks in one `delegate_workers` call.

```json
{
  "shared_context": "Use Python 3.12. The public parser API is parse(text) and raises ValueError for invalid input.",
  "assignments": [
    {"task": "Write parser edge-case tests in tests/test_parser.py.", "iterations": 8},
    {"task": "Document the parser input format in docs/parser.md.", "iterations": 5}
  ]
}
```

Each item also accepts `worker_id`, `source_task`, `acceptance`, `preflight` and `resume_from`. Omit worker IDs for automatic placement. The scheduler validates assignments, available slots and task limits and acquires all leases before launching work. Ordinary assignments share one frozen candidate snapshot and manifest. Each gets its own writable workspace. A startup failure after some launches returns accepted IDs and zero-based `unstarted_indices`. Retry only unstarted work. Single-task `delegate_worker` still works.

Batching saves assistant round trips. Worker prompts still require prefill, so keep assignments short and avoid simultaneous large reads.

## Worker communication

Both dispatch tools accept an optional `shared_context` of up to 6,000 characters. Each new worker in that call receives the briefing once. Standard/forked workers see updates to the active task list, including a 320-character preview of each assignment. A worker can request a longer description using `peer_assignment(task_id)`. Keep private information out of task text and peer messages.

Direct messages use task IDs like `agent2`. A replacement on the same slot gets a new ID and cannot inherit pending messages. For example, the API worker can call `ask_worker(task_id="agent2", question="Which field do the tests expect?")`. The recipient sees the question on its next model round and can call `reply_worker(question_id=1, answer="Use user_id.")`. Each tool call consumes one normal worker round. Workers continue independently and never block on an answer.

- Each task can send eight questions and replies combined. Each message allows 640 characters. A recipient can have four queued messages. Only the intended recipient may reply to a question, once.
- Only the recipient gets message text automatically. The main assistant sees recent IDs, endpoints and delivery state on the board. It can call `worker_messages` with optional `task_id` and `after` filters, following `next_after` for six-message pages.
- A message marked `presented` was included in the recipient's round preparation. This does not guarantee a model response. A task that finishes or is interrupted before another round leaves queued messages marked `undelivered`. Messages never restart a task.
- The published swarm folder includes `orchestrator/peer_messages.json` if messages were sent. The log contains explicit exchanges. No extra inference calls, shared writable workspaces or cross-worker transcript access are introduced.
## Troubleshooting and verification

- Check `./start.sh --<engine> --check` (configuration) and `--smoke` (actual engine calls). Check native model logs for reported slot count and drain failures.
- Use `workers_status` to inspect capacity, leased worker slots, task IDs and pending reviews. A worker allocation rejection can be configuration, capacity, context size, or existing lease; increasing max_agents alone cannot fix it.
- Test one worker on a toy file, then two disjoint assignments followed by batch collection and `swarm_exec`. Test interruption, continuation and a deliberately failing acceptance check separately.
- Prefer small edit/test assignments, concise briefings, and independent work. If model generation bandwidth is saturated or the task is intrinsically sequential, use no workers.

CPU regressions: `test_explorer_workers`, `test_swarm_defaults`, `test_swarm_sessions`, `test_worker_types`, `test_worker_chat`, `test_dispatch_batch`, `test_prompt_contracts`; UI: `node tests/test_swarm_graph_ui.cjs`. These validate backend contracts and mock sessions, not live GPU throughput.
