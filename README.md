# Personal Assistant

A local-first Linux desktop assistant built with Electron, FastAPI, and interchangeable inference engines. It combines ordinary chat with a controlled tool-execution harness, an isolated code workspace, shared-model workers, and persistent layered memory. Models and their weights are managed by the selected inference engine; the application provides the orchestration, tools, user interface and memory.

## What it supports

- **Local inference:** llama.cpp, Strata or Basalt; streaming, mid-turn append, cancellation and model switching.
- **Adaptive execution:** direct conversation, lightweight tool calls, sequential plans and stage-constrained DAGs with separate retry/decomposition allowances.
- **Live swarm:** the original assistant coordinates independent worker conversations on the same resident model. Standard/forked workers can be delegated, inspected, interrupted, checked, resumed and batch-collected. Two independent CPU explorer slots produce evidence-grounded web/memory research reports.
- **Memory:** current-chat search, profile/notebook, Chroma vector recall, FTS5, RRF, CPU Ettin INT8 reranking, graph retrieval and Observer-managed source-backed knowledge.
- **Resource-aware execution:** persistent per-model telemetry, independent read batches, prior-task workspace observations, generation-health detection, and CPU semantic acceptance after planned tasks.
- **Tools:** web research, repository navigation, persistent Docker workspaces, approved package installation and optional desktop observation/control.

No cloud inference API is required. Web research, installation and the initial model downloads still need network access. Keep the backend and inference endpoints on loopback: they are intended for a trusted local desktop, not an authenticated multi-user service.

## Installation

### Prerequisites

- Linux, Bash, Git, curl or wget, Python **3.12** with venv/pip, and standard build/runtime dependencies for your chosen engine.
- An installed inference engine, compatible model weights, and sufficient RAM/VRAM for the *weights plus context/KV cache and runtime scratch space*. The application does not compile the engines or download the assistant model for you.
- Docker with a working daemon accessible to your non-root account for sandbox/worker file operations. Do not run the whole assistant as root.
- A graphical Linux session for Electron; optional X11 dependencies for desktop tools. See [Desktop Control](docs/Desktop_Control.md).
- Internet access for initial Python/npm dependencies and cached embedding/reranker models; subsequent inference and sandbox execution can be local.

On Debian/Ubuntu-family systems, install the OS packages appropriate to your release (for example `git`, `curl`, `python3.12`, `python3.12-venv`, and Docker). Verify `docker info` and `python3.12 --version`. Docker group access is effectively privileged host access; only grant it to trusted users.

### Quick start (llama.cpp)

From a local checkout of this repository:

```bash
git clone https://github.com/EscRq1/Personal-Assistant.git
cd Personal-Assistant
chmod +x setup.sh start.sh
PYTHON=python3.12 ./setup.sh --llama \
  --dir "$HOME/llama.cpp" \
  --config "$HOME/models/models.ini"

docker build -t assistant-sandbox:latest -f assistant/images/sandbox.Dockerfile .
./start.sh --llama --check
./start.sh --llama
```

Replace the paths with your actual engine checkout and model catalog. Setup creates `.venv`, installs `requirements.txt`, prepares the cached CPU INT8 Ettin reranker, and installs Node through nvm and Electron dependencies through npm. The Docker image is a separate build (including TeX and OCR tooling; allow several GB of disk space).

Use the root wrappers; the implementation lives in `bash/`. For Strata or Basalt use the matching engine flag and paths below during the initial install (omit `--configure-only` until dependencies are installed). Leave FastAPI at port 5000 and the inference router at 8080 unless you intentionally configure all corresponding clients. Do not start a competing inference server.

`--configure-only` updates launcher paths/settings without reinstalling. If Python dependency resolution fails, use a clean Python 3.12 environment and inspect the first real dependency conflict; do not let pip silently backtrack to an ancient Chroma release. The project does not ship a fully locked Python dependency graph. For an already working environment, install only missing dependencies instead of repeatedly reinstalling everything. Check Ettin separately:

```bash
.venv/bin/python assistant/src/resources/ettin_reranker.py --download
.venv/bin/python assistant/src/resources/ettin_reranker.py
```

If the reranker is unavailable, bounded RRF fallback remains available. The default ONNX artifact targets AVX512 VNNI; select a supported CPU variant before downloading, as described in [Layered Memory](docs/Layered_Memory.md#cpu-resident-models).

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
parallel = 5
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

Set `"parallel": 5` in the main **native profile** if the model supports five simultaneous conversations (the shipped worker configuration). Use fewer slots for a smaller workspace or model; context allocation follows the engine profile. Then return to the Personal Assistant repository.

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
      "max-running": 5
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

## Configure live swarms before delegating

The shipped [agents.json](assistant/src/swarm/agents.json) allows four shared-model workers plus the main assistant (five slots), with four 196,608-token logical slot capacities. Standard workers need 65,536 tokens; forked workers need 196,608. Two 65,536-token CPU explorers are separate from that GPU pool. These are **logical limits**, not a guarantee that the selected model can provide the required physical context. The engine must actually advertise idle slots, and the selected model must support the required concurrent context.

For first use, start with two native slots and one worker. A three-slot model can run the assistant and two workers; choose that only if you have enough context capacity and it improves your workload. A single-slot profile supports ordinary conversation, sequential/DAG planning and CPU explorer swarms (no GPU worker lease). The active model alias overrides the worker file's default alias for a live session. Never configure one GPU model per worker in agents.json.

**CPU explorers:** configure a compatible LFM3-1.7B GGUF and llama-server without modifying your main engine profile or reinstalling dependencies:

```bash
./setup.sh --configure-only \
  --explorer-server /path/to/llama-server \
  --explorer-model /path/to/LFM3-1.7B-Q8_0.gguf
./start.sh --strata --check
```

The dedicated CPU service provides two independent 64K research slots and on-demand [task semantic acceptance](docs/Semantic_Review.md). It starts for the first eligible explorer assignment or final task review, reuses its loaded model between requests, and shuts down with the backend. Semantic review needs no experimental startup flag; deterministic acceptance remains authoritative. See [Live Swarm](docs/Live_Swarm.md#cpu-explorer-workers) for setup, tuning, permissions and optional experimental DFlash2.

See the [Live Swarm guide](docs/Live_Swarm.md) for a complete two-worker config, per-engine requirements, context sizing, standard versus forked workers, workspace merge/review and troubleshooting. The native engine owns physical session/KV allocation; the worker context fields do not magically create more KV memory.

## Module setup and tuning

| Module | Start here |
| --- | --- |
| Inference and resource management | [Engine lifecycle](docs/Inference_Engines.md) |
| Main assistant and application runtime | [Runtime](docs/Application_Runtime.md) |
| Adaptive inference, routing and planned execution | [Adaptive Harness](docs/Adaptive_Harness.md) |
| Live swarms and workers | [Live Swarm](docs/Live_Swarm.md) |
| Docker workspace, uploads and package cache | [Sandbox](docs/Sandbox.md) |
| Tool registry, web, repository and convergence ownership | [Tools](docs/Tools.md) |
| Working/personal/episodic memory, RAG and CPU reranking | [Layered Memory](docs/Layered_Memory.md) |
| Entity/knowledge graph, Observer extraction, maintenance and traversal | [Knowledge Graph](docs/Knowledge_Graph.md) |
| Desktop worker and approvals | [Desktop Control](docs/Desktop_Control.md) |
| Electron UI, streaming and settings | [Frontend](docs/Frontend.md) |
| Cost telemetry, task observation cache and resource-aware guidance | [Resource Monitor](docs/Resource_Monitor.md) |
| Task-level semantic acceptance and CPU-service lifecycle | [Semantic Review](docs/Semantic_Review.md) |
| Tunable settings, limits and source map | [Configuration](docs/Configuration.md) · [Module index](docs/Module_Index.md) |

### Recommended first run

1. Check the model catalog and run `--smoke` with a small model. Verify normal conversation, model switching and Stop before enabling workers.
2. Keep adaptive routing enabled. The manual tool-round input is disabled in that mode. Simple questions and research do not need a task plan. Set the thinking effort ceiling conservatively for slow models. Plans have their own bounded budgets; see the harness document.
3. Build the sandbox and try one harmless `sandbox_exec` with a distinct uploaded test file. Then test worker dispatch, result review and collection using disjoint paths.
4. Keep **Extended RAG** on for automatic retrieval; **Memory retrieval tool** controls explicit recall independently. Choose whether Observer performs chat finalization on departure or shutdown.
5. Leave web/desktop permissions off unless needed. A persistent tool setting or explicit turn approval controls access. Close normally and wait for Observer and graph maintenance, especially after changing memory settings.

### Data and shutdown

Back up `assistant/memory_db/`, `assistant/memory_images/`, the configured sandbox directory and `${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant/` while the app is stopped. Include `${XDG_STATE_HOME:-$HOME/.local/state}/personal-assistant/tasks/` for planned-task checkpoints. Keep weights, native engine catalogs and custom agents config separately. Do not delete the memory database to change reranker or graph settings; the persisted sources and derived indexes are different layers. See [memory persistence and indexing](docs/Layered_Memory.md#persistence-source-ownership-and-indexing) and [graph storage and finalization](docs/Knowledge_Graph.md#graph-storage-and-finalization).

### Memory and chat-saving policies

See [Layered memory architecture](docs/Layered_Memory.md) for ordinary memory, adaptive retrieval, packing and CPU reranking. The separate [Knowledge Graph architecture](docs/Knowledge_Graph.md) explains Observer extraction, source-backed entities and assertions, shutdown-only redundancy maintenance and graph traversal.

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
  not a committed turn. Current-chat working memory uses a bounded raw window, with older turns searchable without Observer compaction.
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

## Troubleshooting and contribution

- **Startup waits for Observer:** pending durable chat metadata is recovered before the API accepts prompts. Set `ASSISTANT_STARTUP_TIMEOUT` only if you need a launcher deadline; killing recovery can leave work pending.
- **No worker slots:** first confirm the native model supports slots and advertises capacity. Compare `workers_status` to your agents file; lower worker count or choose a compatible profile. Do not raise context sizes blindly.
- **Slow first prompt:** distinguish weight loading, prefill, CPU retrieval and decode in terminal timing logs. Prompt-time recall overlaps model loading; the model starts generation only after both have joined.
- **Docker execution unavailable:** run `docker info`, validate the image tag and storage permissions. Rebuild the image after changing sandbox helpers.
- **RAG relevance/latency:** start with the existing threshold and inspect `[RAG GATE]`, `[RAG RRF]`, `[RAG RERANK]`, traversal and packing logs. Use the CPU-only smoke command above.
- **Configuration edits:** change the environment/JSON settings where offered. Source-owned constants are at the top of their respective modules or in a configuration dataclass; restart the backend after changing them. Respect schema/runtime limits and rebuild the image when changing its embedded repository-inspection helper.

Run syntax checks and CPU regression tests before opening a PR. From the root, with dependencies installed:

```bash
.venv/bin/python -m compileall -q assistant
.venv/bin/python -m unittest discover -s tests -v
node tests/test_swarm_graph_ui.cjs
```

Some historical fork/engine tests target earlier experimental runtime paths; see the module index and focused verification commands in the relevant guides. The CPU suite does not substitute for real model, GPU, Docker and desktop integration tests. Include the actual test results and any skipped live checks when publishing changes.

See [Resource monitor and execution overhead](docs/Resource_Monitor.md) for runtime profiling, cost-aware delegation advice, prior-task observations and CPU web evidence packing. See [Semantic Review](docs/Semantic_Review.md) for final-status policy, setup and known validation limits.

## License

Copyright © 2026–2027 Ilya Kolesnikov.

Personal-Assistant is licensed under the Apache License, Version 2.0.
See [LICENSE](LICENSE) for details.

Third-party dependencies, inference engines, and model weights
are subject to their respective licenses.
