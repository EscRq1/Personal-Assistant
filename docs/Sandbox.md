# Sandbox, uploads and packages

[README](../README.md) · [Tools](Tools.md) · [Live Swarm](Live_Swarm.md)

## Build and check

The assistant performs filesystem/code tools in Docker, not directly on the host. Install Docker, ensure the current non-root backend user can access the daemon, and build the image from the repository root:

```bash
docker info
docker build -t assistant-sandbox:latest -f assistant/images/sandbox.Dockerfile .
docker image inspect assistant-sandbox:latest
```

The image supplies Bash, Python 3.12, Node/TypeScript, Git, ripgrep, tree-sitter syntax inspection, TeX and OCR utilities (see the Dockerfile for exact versions installed by this checkout). Rebuild when its embedded helpers or dependencies change. Keep disk headroom for image layers, imported files, Git baselines and worker snapshots.

Default workspace storage is `~/.assistant/sandbox`; persist an alternate directory with `./setup.sh --configure-only --sandbox-dir /path/to/sandbox`. The default approved wheel cache is `~/.assistant/sandbox-wheels` (environment `SANDBOX_WHEEL_CACHE`, launcher `--wheel-cache`).

## One execution

```mermaid
flowchart LR
  A[Tool or uploaded files] --> V[Backend validation]
  V --> S[Persistent context workspace]
  S --> D[Fresh restricted Docker execution]
  D --> O[Bounded stdout, stderr and status]
  D --> S
  O --> M[Assistant or worker]
```

- `sandbox/uploads.py` bounds the multipart request, stages files, validates names/types and moves approved data into a workspace. It never extracts archives or runs uploads on the host. Extract archives inside the sandbox. Vision attachments follow their own byte/type limits and are normalized for inference.
- `sandbox/manager.py` creates/reuses a session tied to the chat/draft context, binds it to a saved chat, controls locking, cancellation, reconciliation, reset, deletion and audit. `session.py` holds the session model. `workspace.py` controls safe file import/copy.
- `sandbox/docker_exec.py` constructs constrained Docker execution; `executor.py` captures bounded output and handles process cancellation/timeouts. Each call starts a fresh container, no network, no arbitrary host mounts. Only the workspace and approved runtime/cache mounts persist according to policy. The workspace remains writable for the next call; shell state, background processes and /tmp do not.
- `git_baseline.py` initializes bounded Git tracking of imported source so changes can be reviewed/exported. `result.py` defines execution result and output truncation.
- `sandbox/tools.py` defines schemas/facades, checks context, manages approved manual-package tokens and invokes the manager. `repo_inspect` is translated into a read-only helper invocation in this same sandbox.

### Timing, final acceptance and task observations

Sandbox lock waits and command execution duration are recorded separately by the
[resource monitor](Resource_Monitor.md). This avoids confusing queue time with
Docker execution time. Planned-task final acceptance runs configured file or
command checks in the task workspace, then (when eligible) a bounded
[CPU semantic review](Semantic_Review.md) of receipts. The CPU reviewer does not
execute shell commands or receive unrestricted filesystem access.

After closure, the backend captures a bounded known-file manifest under the
existing session lock. It records size, mtime and SHA-256 for eligible files,
does not follow symlinks, and caps scanning to 2,048 entries, 12 directory
levels, 128 hashed files, 2 MB per file and 8 MB total. Later task-cache
queries distinguish historical observation hashes from final snapshots.
Unscanned or unreadable files remain unverified; no complete Git diff or
semantic correctness is implied. The cache never bypasses the Docker
workspace boundary or the task execution budget.

## Default limits and tuning

| Setting | Default | Owner |
| --- | --- | --- |
| RAM / CPU / PID cap | 2g / 2 CPUs / 128 | SandboxConfig |
| tmpfs | 256m | SandboxConfig |
| Command timeout / max | 30s / 300s | SandboxConfig |
| Package install timeout | 120s | SandboxConfig |
| stdout / stderr capture | 1,000,000 bytes each | SandboxConfig |
| Tool result allowance | 24,000 bytes | SandboxConfig |
| Command length cap | 65,536 bytes | SandboxConfig |
| Git tracked file / total cap | 2,000,000 / 32,000,000 bytes | SandboxConfig |
| Import file / total size bounds | 20,000 files / 512,000,000 bytes | SandboxConfig |
| Multipart individual / combined attachments | 32 / 128 MiB | uploads.py |
| Vision individual / combined | 16 / 32 MiB | uploads.py |
| Multipart request body | 129 MiB (includes overhead) | uploads.py |
| UI attachments count | 20 | Electron index.js |
| Backend multipart max files | 20 * 1024 | uploads.py |

The GUI is intentionally stricter for some fields than the backend. If tuning caps, inspect both sides and the separate workspace-import caps. Uploading a file does not mean a complete archive extraction fits the workspace/import policy. Keep byte units distinct from token limits. Do not disable path, symlink, ownership, container or approval checks just to make a task pass.

For longer computation increase the relevant timeout within the configured bound (and adjust RAM/CPU if demonstrably needed), instead of running arbitrary host commands. Keep sandbox results small; read lines or pages with `rg`/`sed` or `repo_inspect`. Test the actual output file, not merely a successful shell exit.

## Approved Python packages

`sandbox_install` installs from a validated offline wheel cache into the workspace environment. `request_package` checks cached requirements and uses the approval broker for missing dependencies. The backend's download subprocess uses isolated pip download of wheels, not host installation or source builds. Package names, sizes, wheel metadata and the catalog are checked; the manager then installs in the restricted sandbox. `package_requests.py`, `package_cache.py` and `packages.py` own this workflow.

The manual-wheel upload alternative uses an approval token scoped to the sandbox session, expiry and one-time consumption. Treat the downloaded wheels as executable code inside the sandbox; approve only dependencies you trust. Workers do not inherit a parent .venv/node_modules through a source snapshot; use the workflow again where necessary.

## Optional sandbox wheel cache

The sandbox runs without network access. To prepare the approved wheel cache from [catalog.json](../catalog.json), use the app's Python 3.12 environment on a compatible Linux x86-64 host. The command checks the downloaded packages against the catalog's SHA-256 hashes and publishes a new cache for the sandbox image.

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
## Diagnostics

- `docker info` fails: fix daemon access, not the application permission model.
- Image not found or helper missing: rebuild with the exact tag above and restart backend.
- Exit nonzero, timeout, killed process and truncated output are distinct; inspect status, output and task receipts before reporting completion.
- Missing dependency: use approved cached wheels or request a download; network remains disabled for normal tools.
- Worker writes are isolated from the main workspace until explicit integration into a separate candidate.

See `tests/test_repo_inspect.py` for bounded inspection tests. Docker isolation, resource limits, upload and live package installation should additionally be tested on the actual Linux installation.
