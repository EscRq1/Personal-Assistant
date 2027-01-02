# Application runtime and lifecycle

[README](../README.md) · [Inference](Inference_Engines.md) · [Harness](Adaptive_Harness.md) · [Module index](Module_Index.md)

The application consists of an Electron renderer/main process, a local FastAPI backend, a selected inference engine, a persistent memory service, and on-demand desktop, Docker and worker runtimes. It is designed for one trusted Linux user. The FastAPI service is not a permission boundary between remote users.

## From launcher to ready state

1. Root `setup.sh` and `start.sh` forward to `bash/`. Setup validates paths, writes the engine path file and supported launcher settings, installs Python/Node dependencies and prepares the CPU reranker.
2. Start selects a single engine, validates its catalog, activates the environment, checks the API port, and runs `assistant/src/main.py`. The router is managed by the backend, not by Electron.
3. FastAPI's lifespan starts the persistent CPU resource monitor before recovering pending Observer work, reconciles abandoned sandbox execution containers and retries pending chat finalization before readiness. The launcher waits for the API port before starting Electron.
4. The renderer loads models, run settings and history from the backend; model weights may still be cold. The backend selects the alias for the turn. Changing engines requires restarting the app.

## Request pipeline

```mermaid
flowchart TD
  UI[Electron composer] --> A[POST /ask: reserve request]
  A --> U[Validate uploads and permissions]
  U --> P[Prepare existing memory and live turns]
  P --> L[Load selected model]
  P --> R[Automatic CPU retrieval if extended RAG enabled]
  L --> J[Join load and retrieval]
  R --> J
  J --> C[Controller.callAssistant]
  C --> S[Adaptive effort and tool catalog]
  S --> G[Stream model generation]
  G --> D{Tool calls?}
  D -->|Yes| T[Admission and domain execution]
  T -->|Continue execution| G
  D -->|Final response| E[Commit completed turn / SSE final]
  T -->|Final stage resolved| V[Checking: deterministic acceptance and eligible CPU semantic review]
  V --> C2[Persist final task status and workspace manifest]
  C2 --> E
  E --> F[Checkpoint chat and metadata]
```

`main.ask` / `_ask_reserved` own the request reservation, form/attachment normalization and request-local `ExecutionContext`. `memory.preparation.prepare_turn` joins the model load and CPU recall tasks, including cancellation cleanup. These operations run concurrently; automatic retrieval does not wait for the assistant to decide to call a tool. `Controller.ask` and `callAssistant` manage model rounds, streamed text/reasoning/tool deltas, runtime tool admission and results. `ToolController` merges fragmented tool calls, freezes the tools for the logical turn, and invokes the relevant path. It does not own all domain policies.

The main conversation reserves slot 0. `ExecutionContext` carries cancellation, model, permissions, stream state and append messages. `AgentControl` maintains adaptive policy, stage/dependency state, receipts and task journals. CPU memory models are independent of the GPU resource lock. The ordinary executor can overlap contiguous independent web/memory reads and report their timings. Main planned tasks always enter a resumable checking state before final closure; the CPU reviewer reuses or starts the explorer service on demand. See [Semantic Review](Semantic_Review.md).

## Streaming, appends and cancellation

- `/ask` emits stream events through the async-generation/queue bridge; the renderer renders thinking, answer text, status, approval cards and swarm events.
- `/append` accepts an update for the active request. The model receives it in order at a safe continuation boundary. Stop/restart handling prevents an outdated response from being treated as new work. An append does not automatically invalidate already verified implementation work.
- `/stop` signals the active generation. Socket closure interrupts decoding; a stuck prefill or undrained engine can require process restart and reloading the alias. Sandboxes and workers must also be cancelled/drained.
- Main reasoning and text streams have bounded repetition/mixed-script degradation detection. It interrupts an unhealthy response, never executes incomplete calls, and pauses active work with a checkpoint; already streamed text is not retracted. This does not rewrite native KV state.
- Generation has a single logical reservation. Chat transitions and shutdown wait for the request to stop; incomplete turns are not committed as completed.
- Tool access flags are independent, and approvals have a request lifetime. Do not expose the API publicly.

## Saved state

| Owner | What survives |
| --- | --- |
| Memory manager | Archived chats, metadata, turn indexes, profile, notebook and graph database in `assistant/memory_db/`; images in `assistant/memory_images/` |
| Chat finalization | Dirty `notSaved` records, separate summary/profile/graph checkpoints; pending metadata work retried on startup |
| Agent control | Atomic task journal under `${XDG_STATE_HOME:-$HOME/.local/state}/personal-assistant/tasks/`, plan/dependencies, stage budgets, completion receipts and checkpoints; resume explicitly after a new turn |
| Worker workspaces | Assignment and progress journals, transcripts, check reports, collected workspace/artifacts for continuation (not a native KV dump) |
| Sandbox manager | Context-to-session associations, imported files, workspace changes and execution audit |
| Run settings | Atomic JSON under XDG config; model selection and user toggles |
| Task knowledge | Bounded prior-task observations and terminal file manifests in the XDG state `personal-assistant/task_knowledge/` directory, scoped to chat/workspace |
| Resource monitor | Per-model/engine/configuration performance profiles in XDG state `personal-assistant/resource_profiles/`; bounded asynchronous samples flushed periodically |
| Engine | Resident weights and KV cache are runtime state, not durable task/chat state |

Do not treat a task checkpoint as a chat save. It tracks task execution. A chat save persists conversation records; a worker checkpoint preserves its assignment workspace and reports. Engine process restart invalidates native caches without deleting these files.

## Close and recovery

Normal Electron close coordinates save/finalization and `/shutdown`, rather than immediately killing the backend. For deferred Observer, process pending chats with one resident Observer. Shutdown additionally invokes graph redundancy review. The two pipelines have different triggers. FastAPI lifespan drains delegations, terminates the owned router and explorer service, closes CPU background models, and drains and flushes resource telemetry last. Externally managed CPU servers retain their operator-owned lifecycle. If forcibly interrupted, completed atomic checkpoints survive; unfinished metadata/review work remains pending. Keep the terminal alive until shutdown finishes.

## Key files

- `assistant/src/main.py` — API, session state, memory injection, finalization, public endpoints.
- `assistant/src/assistant.py` — Controller, model streaming, ToolController, ExecutionContext.
- `common/model_prompts.py` — role policies, task/worker instructions, contextual prompt construction.
- `common/run_settings.py` — validated persistent run settings.
- `common/user_approvals.py` — request-bound access and approval broker.
- `memory/preparation.py` — overlapping preparation and cancellation-safe join.

Use [Resource Monitor](Resource_Monitor.md) and terminal timing logs to separate cold model load, acquisition waits, prompt preparation/prefill, native decoding, tool overlap, and final acceptance. Do not infer native throughput from coalesced stream arrivals. The harness can reduce wasted model tokens/round trips, but cannot manufacture engine throughput.
