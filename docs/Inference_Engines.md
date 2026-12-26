# Running Personal Assistant with llama.cpp, Strata or Basalt

This patch targets [Personal Assistant at a16fa3a](https://github.com/EscRq1/Personal-Assistant/tree/a16fa3aaba909daeafff7e99a30fd765a0b4e091) on Linux. Select one engine per app launch. The main conversation, workers and Observer all use that engine. Ettin now runs in an independent CPU-resident service.

## Apply and configure

Run from the repository root with Python 3.12 or later. Keep your local configuration files outside the checkout. If your own root-level launchers already exist, see the next paragraph before applying.

```bash
git apply --check /path/to/inference-engines.patch
git apply /path/to/inference-engines.patch
```

The patch adds small root wrappers for the tracked scripts under `bash/`. To keep existing personal root scripts, pass `--exclude=start.sh --exclude=setup.sh` to both commands, then use `bash bash/start.sh` and `bash bash/setup.sh` in place of the wrappers below. If you changed the tracked scripts as well, review the reported conflicts first.

For a new checkout, run `./setup.sh` to install the app dependencies. Install each inference engine separately. For an existing app environment, `--configure-only` validates and saves paths without reinstalling dependencies. It requires Python with requests.

```bash
./setup.sh --llama --configure-only \
  --dir /mnt/linux-data/llama.cpp --config "/path/to/models.ini"

./setup.sh --strata --configure-only \
  --dir /path/to/Strata --config "/path/to/strata_models.json"

./setup.sh --basalt --configure-only \
  --dir /path/to/basalt --config "/path/to/basalt_config.json"
```

Configure only the engines you plan to use. Prepare each file as described below. A full setup also accepts the same flags without `--configure-only`.

| Launch | Root variable | Config variable | Model source |
| --- | --- | --- | --- |
| `./start.sh --llama` | `LLAMA_DIR` | `LLAMA_CONFIG` | Existing INI sections |
| `./start.sh --strata` | `STRATA_DIR` | `STRATA_CONFIG` | Assistant catalog pointing at native Strata profiles |
| `./start.sh --basalt` | `BASALT_DIR` | `BASALT_CONFIG` | Native Basalt v2 models array |

The engine flag overrides `ASSISTANT_ENGINE`, which defaults to `llama`. For paths, the launcher prefers `--dir` and `--config`, then environment variables, then the two lines saved in `${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant/<engine>.paths`. Run with `--check` to see the selected file and aliases. Direct Python startup uses exported variables only.

Every catalog needs a lowercase `observer` alias. The first other alias becomes the default. The model picker can change the assistant alias between requests. Choose a vision-capable profile when using screenshots. A text-only model cannot inspect images.

## Engine settings

### llama.cpp

Keep your existing `models.ini`, including the `[observer]` section. The app starts `build/bin/llama-server` with the preset and a one-model limit. It uses the [llama.cpp model management API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md). Enable slot monitoring and expose nine slots to run all eight workers. The original four-GPU visibility default remains. Use `LLAMA_CUDA_VISIBLE_DEVICES` to change it.

### Strata

Use the [Niko1221/Strata source installation](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/LLAMA_SWAP.md). In the Strata checkout, run `./setup.sh --no-start` to prepare a native JSON profile with the model, executable, tokenizer and hardware settings. Keep a working profile for each model. Confirm that `terminal/.venv/bin/python` and `terminal/serve/server.py` exist.

Copy `config/examples/strata_models.json` and edit the paths. For example, place the following file alongside your actual profiles.

```json
{
  "profiles": {
    "Flash-Next": "strata-flash-next.json",
    "observer": "strata-observer.json"
  }
}
```

This small catalog belongs to the assistant. Only the selected profile is passed to Strata. Relative profile paths resolve against the catalog directory. The server runs from the Strata root. Preserve the native profile's own working directory and engine arguments. Use `"parallel": 9` at the top level of the main profile for eight workers when supported. See [Strata batching](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/docs/BATCHING.md).

The app starts the [foreground Python server](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/terminal/serve/server.py) on first use, reads its real model name from `/health` and sends that name in all requests. It uses `/v1/load` and `/v1/unload` within one profile. Ettin can run while the server loads or remains resident. Changing profiles closes the old server and starts the new one at the same address. Its PID and PGID change. Expect a cold start when switching to Observer and back.

### Basalt

Install [jesdga95/basalt](https://github.com/jesdga95/basalt/tree/2b42b327e67deb95cd03e1c3a9a112e4c1fcfd3c) with its server dependencies. The manager starts `bin/basalt serve --config FILE`. Set `BASALT_PYTHON` to an absolute interpreter path if Basalt needs a separate Python environment. The reviewed server requires Python 3.12 or later.

Copy `config/examples/basalt_config.json` and replace both model paths with compatible **.basalt** packs. The llama.cpp GGUF paths and draft settings cannot be copied straight across. Basalt resolves relative pack paths against its configuration file. Explicit aliases are required by this integration. The server stays up across model switches. The manager waits for registration in `/v1/models`, uses the [native controls](https://github.com/jesdga95/basalt/blob/2b42b327e67deb95cd03e1c3a9a112e4c1fcfd3c/serve/handler.py), and checks inference-model residency independently of Ettin. Startup enforces lazy loading, one resident model and no parked model cache.

The example uses Flash-Next with nine slots and a 65,536-token context, plus Inkling 2 Mini as an illustrative Observer. These are starting values. Actual capacity depends on the pack, KV format and available VRAM. Use dynamic vision with a compatible pack. Validate settings with the engine itself.

```bash
/path/to/basalt/bin/basalt config check /path/to/basalt_config.json
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id --format=csv
```

For a machine with three RTX 5060 Ti cards and an RTX 3060, start with the three Blackwell cards. Set `BASALT_CUDA_VISIBLE_DEVICES` to their comma-separated UUIDs in the intended order. The sample uses logical `0,1,2` after masking. Keep the first GPU Blackwell. A 3060 requires the optional Ampere peer build and a compatible model and mode. Test it separately. See [GPU placement](https://github.com/jesdga95/basalt/blob/2b42b327e67deb95cd03e1c3a9a112e4c1fcfd3c/docs/configuration/gpus.md) and [model routing](https://github.com/jesdga95/basalt/blob/2b42b327e67deb95cd03e1c3a9a112e4c1fcfd3c/docs/configuration/models.md).

## What happens during a turn

- `create_router()` selects one manager. `Controller` sends OpenAI chat requests directly to the selected server. The app exposes the same model picker to Electron. The default inference address is `127.0.0.1:8080`. Override the port with `ASSISTANT_ROUTER_PORT`. Use a dedicated, unauthenticated loopback listener. Split web and API listeners, TLS and API keys are outside this patch. Use trusted config files because native profiles can run local programs.
- `ResourceManager.acquire()` serializes changes of GPU owner and consults the server about loaded models. Ettin does not acquire the GPU owner lock or unload the inference engine. Native control requests allow up to 600 seconds by default, adjustable with `ASSISTANT_LOAD_TIMEOUT`. The new engines inherit CUDA visibility unless their own `STRATA_CUDA_VISIBLE_DEVICES` or `BASALT_CUDA_VISIBLE_DEVICES` is set. Check native profile environment overrides too.
- `RouterProcess` starts a dedicated session whose leader PID equals its PGID. Graceful shutdown sends TERM and escalates to KILL if needed. On Linux, it checks for surviving processes in the same session, including workers in separate groups. Both [Strata](https://github.com/Niko1221/Strata/blob/eb6613fa60b2cf8ce565bd240950988ff67baf22/terminal/serve/lifeline.py) and [Basalt](https://github.com/jesdga95/basalt/blob/2b42b327e67deb95cd03e1c3a9a112e4c1fcfd3c/serve/engine/lifeline.py) have their own child-lifetime handling. A separately daemonized server is outside this ownership model.
- During decode, Stop shuts down the response socket. With no workers, the new engines also have to report idle slots to keep the process. A stuck request or prefill abort triggers process recovery and reloads the active alias. A cancelled native cold load ends the owned process and leaves loading to the next request. Appended prompts keep the existing update and restart flow.
- Workers share one resident model. A swarm needs at least two observable, idle slots. The router reads `/props` and `/slots` and limits the eligible workers by the available IDs and `max_agents`. Chat works independently of swarm admission.

## Session allocation

The assistant owns logical slot 0. Each dispatch holds a positive slot through workspace preparation, inference and tool calls. Finishing a task returns its reservation even if its report awaits collection. On interruption, the client must also pass a drain check before reuse. A failed final drain blocks model switching until recovery.

| Adapter | Request mapping | Interrupted worker |
| --- | --- | --- |
| llama.cpp | Explicit `id_slot` for main and workers | Check that slot |
| Basalt and standard Strata | Leave physical scheduling to the server | Wait for the entire pool to drain |
| Strata with the Nano pool extension | Send `nano_worker` on workers and `nano_reserved` on main requests | Wait for the entire pool to drain |

Only Strata checks for a positive `nano_worker_ctx` on `/health`. The extension supplies the worker size. Each new main request gets a budget of `max_context - active_workers * nano_worker_ctx`. Admission keeps 4,096 tokens above the last reported main usage. A larger future prompt can still exceed the remaining budget. No live stream is resized. The worker's configured `context_size` is a history trimming hint. Other engines retain their native context policies. No alias flag or changes to model weights are required.

## Verification

Run these from the app root. Substitute any of the three flags.

```bash
./start.sh --basalt --check
./start.sh --basalt --smoke
./start.sh --basalt
```

The config check reads the catalog and checks launcher paths. The smoke test starts the engine, streams one short chat, reports slots, releases the model, makes an Observer request, releases it, restarts the engine, streams again and shuts down. It loads real weights when run against a real installation. Use an idle inference port.

The CPU suite runs with `python3 -m unittest discover -s tests -v`. It exercises process ownership, startup cleanup, CLI selection, model switching, a simulated independent CPU reranker, shared workers and cancellation. Both upstream Python servers were also exercised with scripted engines. Basalt's mock normally treats every model as loaded, so the lifecycle smoke test supplied simulated residency transitions. The Basalt sample passed upstream JSON Schema validation.

Hardware validation remains open. On the workstation, check the GPU process list during an Observer switch and a Ettin rerank (reranking must not switch GPU ownership). Interrupt a long prompt, then stop a response mid-decode. Verify recovery, inspect a screenshot, run a tool call, delegate eight workers, interrupt one and close the app. Confirm that no managed inference worker remains. The CPU results establish neither model quality nor throughput, VRAM fit or actual CUDA release.

## Related configuration

See [Live Swarm](Live_Swarm.md) for a working agents.json example, actual slot admission, worker context sizes and logical versus native allocation. [Configuration](Configuration.md) lists source-owned limits and launcher overrides; [Application Runtime](Application_Runtime.md) traces startup and per-turn loading.
