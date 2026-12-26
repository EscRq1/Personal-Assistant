# Personal Assistant

A Linux desktop assistant that runs language models locally. The Electron interface connects to a FastAPI backend that manages inference, conversation memory, tool access and background workers.

- **Local inference** — Choose an engine at startup and switch models from the sidebar.
- **Shared workers** — Delegate tasks to independent conversations that share the assistant's model weights.
- **Memory** — Layered recall using Chroma, SQLite FTS5, a source-backed knowledge graph and a CPU-resident Ettin 32M INT8 (ONNX) reranker.
- **Tools** — Search the web, inspect the desktop and run code in isolated Docker workspaces.
- **Adaptive harness** — [Phase-dependent thinking limits, task routing, convergence signals, verification and checkpoints](docs/Adaptive_Harness.md).
- **Streaming** — Follow reasoning and tool calls, stop a response or add instructions while the assistant is working.

Keep `setup.sh` and `start.sh` together in the repository root. The scripts support the original llama.cpp backend. Strata, Basalt and `--smoke` require the multi-engine backend in `assistant/src/resources/inference_router.py`.

## Quick start

Use Linux, Bash, Git, Python 3.12 with `venv`, and a running Docker daemon accessible to your regular user. Install at least one inference engine and its model files separately. The setup script creates the Python environment and installs Node.js through nvm and the Electron dependencies through npm.

Run from the repository root. Replace the two example paths with your llama.cpp checkout and existing preset. This installs the app dependencies and saves the paths for subsequent launches.

```bash
chmod +x setup.sh start.sh
PYTHON=python3.12 ./setup.sh --llama \
  --dir "$HOME/llama.cpp" \
  --config "$HOME/models/models.ini"

docker build -t assistant-sandbox:latest -f assistant/images/sandbox.Dockerfile .
./start.sh --llama --check
./start.sh --llama
```

For an existing installation, add `--configure-only` to skip dependency installation. The sandbox image includes TeX Live and requires several GB of disk space.

For Strata or Basalt, use the corresponding setup instructions below. The app starts its own inference server. Leave `127.0.0.1:8080` free for inference and `127.0.0.1:5000` free for FastAPI.

## Choose an inference engine

Select **one engine per launch**. The sidebar lists models from that engine's configuration. Restart the app to change engines.

| Engine | Launch | Configuration | Model switching |
| --- | --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `./start.sh --llama` | `models.ini` | Native llama.cpp router |
| [Strata](https://github.com/Niko1221/Strata) | `./start.sh --strata` | `strata_models.json` | One native server profile at a time |
| [Basalt](https://github.com/jesdga95/basalt) | `./start.sh --basalt` | `basalt_config.json` | Native Basalt v2 router |

Running `./start.sh` uses llama.cpp unless `ASSISTANT_ENGINE` is set. A command-line engine flag takes precedence.

Every configuration must include an alias named **`observer`**. The first other alias becomes the default assistant. Observer handles supporting tasks such as summarization. Choose a vision-capable model for any role that needs to inspect images.

### llama.cpp

Use the same `--dir` and `--config` flags as Strata and Basalt. Pass the root containing `build/bin/llama-server` and the path to an existing `models.ini`. Setup checks the executable and parses the model aliases before saving the paths. It leaves the contents of your preset untouched.

```bash
./setup.sh --llama --configure-only \
  --dir "$HOME/llama.cpp" \
  --config "$HOME/models/models.ini"

./start.sh --llama --check
./start.sh --llama
```

The equivalent long options `--llama-dir` and `--llama-config` select llama.cpp automatically. To persist a different preset while keeping the saved engine directory, run `./setup.sh --llama --config "/path/to/other.ini" --configure-only`. To try a preset once, use `./start.sh --llama --config "/path/to/other.ini"`.

No manual exports are needed. If your shell still exports `LLAMA_DIR` or `LLAMA_CONFIG`, those values override the saved paths. Run `unset LLAMA_DIR LLAMA_CONFIG` to use the saved settings.

A minimal preset for the default worker configuration looks like this. Replace the GGUF paths with your own.

```ini
[assistant]
model = /path/to/assistant.gguf
parallel = 9
slots = true
jinja = true

[observer]
model = /path/to/observer.gguf
jinja = true
```

Keep model-specific GPU placement, context size, KV cache, vision and speculative decoding settings in the preset.

### Strata

In the Strata source checkout, run `./setup.sh --no-start` to generate a native profile. Keep one profile per model. The assistant expects `terminal/.venv/bin/python` and `terminal/serve/server.py` under the Strata root.

Create `strata_models.json` alongside your generated profiles. This catalog maps sidebar aliases to profile files. Relative paths resolve from the catalog's directory.

```json
{
  "profiles": {
    "Flash-Next": "strata-flash-next.json",
    "observer": "strata-observer.json"
  }
}
```

Set `"parallel": 9` in the main **native profile** if the model supports nine simultaneous conversations. Then return to the Personal Assistant repository.

```bash
./setup.sh --strata --configure-only \
  --dir "$HOME/Strata" \
  --config "$HOME/Strata/strata_models.json"

./start.sh --strata --check
./start.sh --strata
```

The server starts on first use. Switching profiles replaces the foreground server at the same address, so its PID changes and the new model must load.

### Basalt

The launcher expects `bin/basalt` under `BASALT_DIR`. Use compatible `.basalt` packs and a native version 2 configuration. Model paths are relative to the configuration file unless absolute.

```json
{
  "version": 2,
  "models": [
    {
      "alias": "Flash-Next",
      "model": "models/flash-next.basalt",
      "gpu": "0",
      "max-running": 9
    },
    {
      "alias": "observer",
      "model": "models/observer.basalt",
      "gpu": "0"
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8080,
    "lazy": true,
    "max-loaded-models": 1
  }
}
```

```bash
"$HOME/basalt/bin/basalt" config check "$HOME/basalt/basalt_config.json"

./setup.sh --basalt --configure-only \
  --dir "$HOME/basalt" \
  --config "$HOME/basalt/basalt_config.json"

./start.sh --basalt --check
./start.sh --basalt
```

Basalt keeps the router running across model switches. For multi-GPU inference, check [Basalt's GPU placement guide](https://github.com/jesdga95/basalt/blob/main/docs/configuration/gpus.md) before selecting the primary and peer cards. Device numbers are relative to the GPUs visible to the engine.

## Configuration and diagnostics

`--configure-only` saves paths without reinstalling dependencies. Paths supplied to `start.sh` override environment variables, which override saved paths in `${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant/<engine>.paths`.

| Setting | Purpose |
| --- | --- |
| `LLAMA_DIR`, `LLAMA_CONFIG` | llama.cpp root and INI preset |
| `STRATA_DIR`, `STRATA_CONFIG` | Strata root and JSON profile catalog |
| `BASALT_DIR`, `BASALT_CONFIG` | Basalt root and native JSON configuration |
| `BASALT_PYTHON` | Optional Python interpreter for the Basalt server |
| `LLAMA_CUDA_VISIBLE_DEVICES`, `STRATA_CUDA_VISIBLE_DEVICES`, `BASALT_CUDA_VISIBLE_DEVICES` | GPU visibility for each engine |
| `ASSISTANT_ROUTER_PORT` | Local inference port, default `8080` |
| `ASSISTANT_LOAD_TIMEOUT` | Strata and Basalt control request timeout in seconds, default `600` |
| `ASSISTANT_AGENT_CONFIG` | Worker settings, default [agents.json](assistant/src/swarm/agents.json) |
| `ASSISTANT_SANDBOX_DIR` | Workspace storage, default `~/.assistant/sandbox` |
| `SANDBOX_WHEEL_CACHE` | Approved Python wheels, default `~/.assistant/sandbox-wheels` |

With the multi-engine backend installed, use any engine flag with the following checks.

**To setup optional paths**
```bash
./setup.sh --configure-only \
    --sandbox-dir /path/to/sandbox_dir \
    --agent-config /path/to/agents.json \
    --wheel-cache /path/to/wheel_cache_dir
```

```bash
./start.sh --strata --check
./start.sh --strata --smoke
```

- **`--check`** validates launcher paths and reads model aliases without loading weights.
- **`--smoke`** starts the engine, streams a short reply, checks slots, switches to Observer, restarts the engine and verifies another reply. It loads real weights and exits without starting Electron.
- **CPU tests** run with `.venv/bin/python -m unittest discover -s tests -v`. They use local test servers and require no model files.

The integration includes additional configuration examples under `config/examples/` and a lifecycle guide in `docs/Inference_Engines.md`.

## Repository inspection

Rebuild the sandbox image using the Docker command in setup, restart the backend and start a fresh sandbox session. Extract uploaded archives before searching. The main assistant explores its original workspace. Use `swarm_exec` for the combined worker candidate. Workers retain their shell tools.

- Use `sandbox_exec` for discovery, regex searches, targeted text reads and history. For example, run `rg --files assistant/src | head -60` or `rg -n 'cancel_event|stop_active_generation' assistant/src/main.py`. Ripgrep respects ignore files by default. Limit output before returning it to the model.
- Use `repo_inspect` for syntax queries. Keep reading on the main conversation and give workers focused implementation or test assignments with relevant findings.

| Operation | Result |
| --- | --- |
| `outline`, `imports` | Declarations with ranges or import statements |
| `definition`, `references` | Candidate definitions or identifier occurrences for a bare name |
| `callers`, `callees` | Call sites with scope and target. Callees default to focused filtering and report how many calls were hidden |
| `read` | Numbered lines from a file. Use offset 40 and limit 10 for lines 41–50 |
| `tree`, `search` | File paths or literal matches with line numbers |
| `batch` | One to six independent operations in one sandbox invocation, returned in order |

For example, this retrieves a definition, filters its calls and reads two ranges.

```json
{
  "operation": "batch",
  "operations": [
    {"operation": "definition", "path": "assistant/src/main.py", "query": "process_query", "include_source": true},
    {"operation": "callees", "path": "assistant/src/main.py", "query": "process_query", "exclude_calls": ["append", "json.loads"]},
    {"operation": "read", "path": "assistant/src/main.py", "offset": 40, "limit": 10},
    {"operation": "read", "path": "assistant/src/assistant.py", "offset": 120, "limit": 8}
  ]
}
```

Use `operation: "batch"` with an `operations` array. Set `path`, `query`, `offset` or `limit` on the batch to supply defaults. Each item can override them. Paths always start at the workspace root, including overrides. For compatibility the backend accepts `action` or `op` for `operation`, infers batch from `operations`, and accepts a single operation object or a JSON-encoded array. Conflicting aliases and nested batches are rejected.

For `callees`, the default `callee_filter: "focused"` hides common calls such as Python `print`, `len`, `json.loads` and collection methods such as `items.append`. Filtering uses names and can hide user-defined calls. Use `callee_filter: "all"` to disable automatic filtering. Optional `exclude_calls` applies in either mode and accepts exact targets or bare names. The `filtered` count reflects matches skipped during the scan, including any traversal before the requested page.

Use workspace-relative paths. Pages default to 50 rows and accept 1–100. Use `next_offset` to continue the same query. With `include_source`, definition rows append an object with `source` and `read_offset`. If the latter is non-null, use it as the offset of a new `read` on that file. Source previews contain whole lines. Use a targeted shell command for very long lines.

Single queries return up to 8,000 bytes, or 12,000 with source. A batch shares 24,000 bytes and passes unused space to later queries. Inspection JSON gets first use of the sandbox output allowance. Regular shell commands retain the even split between stdout and stderr. Adjacent lookups of the same file reuse its contents and syntax tree within the call. Invalid arguments reject the batch before execution. A missing file produces an error for that item only. Narrow the path or retry separately if `scan_limit` is true. A call can visit 10,000 files and read 64 MiB. Recursive scans skip links and common generated directories. Content queries skip binary files and files over 2 MiB.

Tree-sitter supports Python, JavaScript/JSX, TypeScript/TSX, C and C++. Verify dynamic calls, aliases and overloaded names in source. The inspection helper runs inside the sandbox without importing project code.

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

Both dispatch tools accept an optional `shared_context` of up to 6,000 characters. Each new worker in that call receives the briefing once. Other workers see updates to the active task list, including a 320-character preview of each assignment. A worker can request a longer description using `peer_assignment(task_id)`. Keep private information out of task text and peer messages.

Direct messages use task IDs like `agent2`. A replacement on the same slot gets a new ID and cannot inherit pending messages. For example, the API worker can call `ask_worker(task_id="agent2", question="Which field do the tests expect?")`. The recipient sees the question on its next model round and can call `reply_worker(question_id=1, answer="Use user_id.")`. Each tool call consumes one normal worker round. Workers continue independently and never block on an answer.

- Each task can send eight questions and replies combined. Each message allows 640 characters. A recipient can have four queued messages. Only the intended recipient may reply to a question, once.
- Only the recipient gets message text automatically. The main assistant sees recent IDs, endpoints and delivery state on the board. It can call `worker_messages` with optional `task_id` and `after` filters, following `next_after` for six-message pages.
- A message marked `presented` was included in the recipient's round preparation. This does not guarantee a model response. A task that finishes or is interrupted before another round leaves queued messages marked `undelivered`. Messages never restart a task.
- The published swarm folder includes `orchestrator/peer_messages.json` if messages were sent. The log contains explicit exchanges. No extra inference calls, shared writable workspaces or cross-worker transcript access are introduced.

## Workers, memory and cancellation

Logical slot 0 belongs to the main conversation. The default `agents.json` allows up to eight workers. A four-slot model can run three of those workers without changing the file. One-slot models can still chat. Set `max_agents` to lower the worker limit and keep each worker ID unique and below `shared_model.slots`. The `workers_status` board lists the engine capacity and leased worker IDs under `sessions`.

The router owns slot discovery, request routing and drain checks. The [engine guide](docs/Inference_Engines.md) explains when dynamic context allocation is available.

| Event | Runtime behaviour |
| --- | --- |
| Change the assistant model | Load the selected alias on the next request after workers drain. |
| Run a Ettin rerank | Run independently on CPU; preserve the resident inference model and its cache. |
| Stop during decoding | Close the request socket and keep the model resident when the request drains. |
| Stop during prefill | Stop the managed process group, restart the engine and restore the active alias. |
| Interrupt a worker | Close its connection. Strata and Basalt wait for the full pool to drain before reusing the worker because the engines assign physical slots. |
| Exit the app | Stop the managed server and clean up remaining processes in its Linux session. |

Conversation history and retrieval indexes are stored under `assistant/memory_db/`. Desktop access and package downloads can require an **Allow** or **Decline** decision in the composer. Desktop access granted for a turn expires with that turn.

## Optional sandbox wheel cache

The sandbox runs without network access. To prepare the approved wheel cache from [catalog.json](catalog.json), use the app's Python 3.12 environment on a compatible Linux x86-64 host. The command checks the downloaded packages against the catalog's SHA-256 hashes and publishes a new cache for the sandbox image.

```bash
(
  set -euo pipefail
  source .venv/bin/activate
  work="$(mktemp -d)"
  trap 'rm -rf -- "$work"' EXIT

  python - <<'PY' > "$work/requirements.txt"
import json
from pathlib import Path

catalog = json.loads(Path("catalog.json").read_text())
for wheel in catalog["wheels"]:
    print(f"{wheel['name']}=={wheel['version']} --hash=sha256:{wheel['sha256']}")
PY

  python -m pip download --only-binary=:all: --no-deps --require-hashes \
    --index-url https://pypi.org/simple \
    --requirement "$work/requirements.txt" --dest "$work/wheels"

  PYTHONPATH=assistant/src python -m sandbox.package_cache \
    --wheel-dir "$work/wheels" \
    --cache "${SANDBOX_WHEEL_CACHE:-$HOME/.assistant/sandbox-wheels}" \
    --image assistant-sandbox:latest
)
```

The cache publisher refuses to overwrite an existing directory. To refresh the cache, export `SANDBOX_WHEEL_CACHE` with a new directory path before publishing and launching the app.


### Memory and chat-saving policies

See [Layered memory architecture](docs/Layered_Memory.md) for adaptive memory packing, Observer graph extraction and shutdown-only redundancy maintenance, and the CPU model service.

- **Extended RAG** controls automatic prompt-time graph/hybrid/RRF search and CPU Ettin INT8 reranking. See [model setup and tuning](docs/Layered_Memory.md#cpu-resident-models).
  **Memory retrieval tool** separately grants per-turn explicit `memory_call` access
  (or the model can request approval). Profile, notebook and current-chat context
  stay available even with both switches off. Terminal RAG logs explain all automatic decisions.
- **Defer Observer until shutdown** checkpoints completed turns immediately under
  `New Chat N` (or the chat's existing title). In standard mode, leaving a chat
  finalizes it immediately; in deferred mode, leaving only checkpoints it. Explicit
  Save checkpoints in both modes. Normal close processes all pending chats sequentially
  with the same resident Observer.
- Each checkpoint retains `notSaved=1` and unprocessed user input until summary, profile and graph
  processing succeed. Completed metadata phases are checkpointed independently. On startup, pending records are retried before the API
  opens; failures remain flagged for retry. An interrupted, unfinished generation is
  not a committed turn. Current-chat memory compaction remains independent.
- Startup waits for recovery (set `ASSISTANT_STARTUP_TIMEOUT` in seconds to bound
  the wait; 0 means no launcher deadline). Keep the terminal running until shutdown
  completes. If the process is killed, the last successful checkpoint remains saved.

### Persistent Run settings

All fields in the right-hand Run settings panel are stored atomically in
`${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant/run-settings.json`.
The saved working model is restored if the active engine exposes the alias;
otherwise the current engine's default is used. Tool permissions selected
in Run settings persist; one-turn approvals do not. Edits are written on
field changes, not on app exit.
