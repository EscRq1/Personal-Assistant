#!/usr/bin/env bash
# Shared launcher functions. Sourcing this file never runs installation.
# Read only known keys as literal data. Never source user settings.
launcher_settings() {
  SETTINGS_DIR="$(realpath -m -- "${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant")" || return 1
  SETTINGS_FILE="$SETTINGS_DIR/launcher.conf"
  SETTING_KEYS=(ASSISTANT_SANDBOX_DIR ASSISTANT_AGENT_CONFIG SANDBOX_WHEEL_CACHE
    ASSISTANT_ROUTER_PORT ASSISTANT_LOAD_TIMEOUT BASALT_PYTHON
    LLAMA_CUDA_VISIBLE_DEVICES STRATA_CUDA_VISIBLE_DEVICES BASALT_CUDA_VISIBLE_DEVICES
    ASSISTANT_EXPLORER_ENABLED ASSISTANT_EXPLORER_ENABLE_THINKING ASSISTANT_EXPLORER_SLOTS ASSISTANT_EXPLORER_CONTEXT_SIZE
    ASSISTANT_EXPLORER_SERVER ASSISTANT_EXPLORER_MODEL ASSISTANT_EXPLORER_MODEL_ALIAS
    ASSISTANT_EXPLORER_PORT ASSISTANT_EXPLORER_THREADS ASSISTANT_EXPLORER_THREADS_BATCH
    ASSISTANT_EXPLORER_MAX_ITERATIONS ASSISTANT_EXPLORER_MAX_TOOL_CALLS ASSISTANT_EXPLORER_MAX_RETRIEVAL_TOKENS ASSISTANT_EXPLORER_MAX_REPORT_ATTEMPTS ASSISTANT_EXPLORER_MAX_REPORT_TOKENS
    ASSISTANT_EXPLORER_REQUEST_TIMEOUT ASSISTANT_EXPLORER_STARTUP_TIMEOUT
    ASSISTANT_EXPLORER_SPECULATION ASSISTANT_EXPLORER_DRAFT_MODEL ASSISTANT_EXPLORER_DRAFT_TOKENS)
  declare -gA CHANGES=() SAVED=()
  [[ -e "$SETTINGS_FILE" ]] || return 0
  local line key
  while IFS= read -r line || [[ -n "$line" ]]; do
    for key in "${SETTING_KEYS[@]}"; do
      if [[ "$line" == "$key="* ]]; then SAVED[$key]="${line#*=}"; break; fi
    done
  done < "$SETTINGS_FILE" || return 1
}

set_option() {
  local option="$1" value="$2" key
  [[ -n "$value" && "$value" != --* && "$value" != *$'\n'* ]] || {
    echo "$option needs a single-line value" >&2; return 2; }
  case "$option" in
    --sandbox-dir) key=ASSISTANT_SANDBOX_DIR ;;
    --agent-config) key=ASSISTANT_AGENT_CONFIG ;;
    --wheel-cache) key=SANDBOX_WHEEL_CACHE ;;
    --basalt-python) key=BASALT_PYTHON ;;
    --router-port) key=ASSISTANT_ROUTER_PORT ;;
    --load-timeout) key=ASSISTANT_LOAD_TIMEOUT ;;
    --explorer-*)
      key="ASSISTANT_${option#--}"; key="${key^^}"; key="${key//-/_}" ;;
    --*-cuda-visible-devices)
      key="${option#--}"; key="${key^^}"; key="${key//-/_}" ;;
  esac
  CHANGES[$key]="$value"
}

apply_settings() {
  local mode="$1" target="$2" key value
  for key in "${SETTING_KEYS[@]}"; do
    if [[ "$key" == BASALT_PYTHON && "$mode" == start && "$target" != basalt && ! -v CHANGES[$key] ]]; then continue; fi
    if [[ -v CHANGES[$key] ]]; then
      value="${CHANGES[$key]}"
    elif [[ "$mode" == setup ]]; then
      continue
    elif [[ -v $key ]]; then
      value="${!key}"
    elif [[ -v SAVED[$key] ]]; then
      value="${SAVED[$key]}"
    else
      continue
    fi
    case "$key" in
      ASSISTANT_ROUTER_PORT)
        [[ "$value" =~ ^[1-9][0-9]{0,4}$ && "$value" -le 65535 ]] || {
          echo "Router port must be 1-65535" >&2; return 2; } ;;
      ASSISTANT_LOAD_TIMEOUT)
        [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive timeout in seconds" >&2; return 2; } ;;
      ASSISTANT_EXPLORER_ENABLED|ASSISTANT_EXPLORER_ENABLE_THINKING)
        [[ "$value" == true || "$value" == false ]] || { echo "$key must be true or false" >&2; return 2; } ;;
      ASSISTANT_EXPLORER_SPECULATION)
        [[ "$value" == off || "$value" == dflash2 ]] || { echo "Explorer speculation must be off or dflash2" >&2; return 2; } ;;
      ASSISTANT_EXPLORER_MODEL_ALIAS)
        [[ -n "$value" && "$value" != *$'\n'* ]] || return 2 ;;
      ASSISTANT_EXPLORER_SERVER|ASSISTANT_EXPLORER_MODEL|ASSISTANT_EXPLORER_DRAFT_MODEL)
        if [[ "$value" != none ]]; then
          if [[ "$value" == '~/'* ]]; then value="$HOME/${value:2}"; fi
          # Defer existence checks to the complete config validator, so a
          # disabled pool does not require model files to remain mounted.
          value="$(realpath -m -- "$value")" || return 2
        fi ;;
      ASSISTANT_EXPLORER_*)
        [[ "$value" =~ ^[1-9][0-9]{0,8}$ ]] || { echo "Expected positive integer for $key" >&2; return 2; } ;;
      *_CUDA_VISIBLE_DEVICES) ;; # Pass CUDA device lists and UUIDs through unchanged.
      *)
        [[ -n "$value" && "$value" != *$'\n'* ]] || { echo "Invalid path for $key" >&2; return 2; }
        if [[ "$value" == '~/'* ]]; then value="$HOME/${value:2}"; fi
        # Resolve storage path aliases for the sandbox's no-follow directory walk.
        # Keep the venv Python symlink so the interpreter detects its environment.
        if [[ "$key" == BASALT_PYTHON ]]; then
          value="$(realpath -ms -- "$value")" || return 1
        else
          value="$(realpath -m -- "$value")" || return 1
        fi
        case "$key" in
          ASSISTANT_AGENT_CONFIG)
            [[ -f "$value" && -r "$value" ]] || { echo "Unreadable agent config: $value" >&2; return 2; } ;;
          BASALT_PYTHON)
            [[ -f "$value" && -x "$value" ]] || { echo "Missing executable: $value" >&2; return 2; } ;;
          *)
            [[ ! -e "$value" || -d "$value" ]] || { echo "Expected directory: $value" >&2; return 2; } ;;
        esac ;;
    esac
    export "$key=$value"
    if [[ -v CHANGES[$key] ]]; then SAVED[$key]="$value"; fi
  done
}

check_agent_settings() {
  local py="${PYTHON:-python3}"
  if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
  "$py" - "${1:-}" <<'PYTHON'
import json
import sys
from dataclasses import asdict
sys.path.insert(0, "assistant/src")
from swarm.agent_config import AgentConfig
try:
    config = AgentConfig.load().explorers
    config.validate_paths()
    if sys.argv[1] == "--show":
        print("[explorers] " + json.dumps(asdict(config)))
except (ValueError, OSError, TypeError) as exc:
    raise SystemExit(f"Invalid agent configuration: {exc}") from exc
PYTHON
}

save_settings() {
  local tmp key validate=0
  for key in "${!CHANGES[@]}"; do
    case "$key" in ASSISTANT_AGENT_CONFIG|ASSISTANT_ROUTER_PORT|ASSISTANT_EXPLORER_*) validate=1 ;; esac
  done
  if (( validate )); then
    # Validate the complete effective configuration before saving any changes,
    # including previously stored paths and the currently selected agents.json.
    ( apply_settings start "${ASSISTANT_ENGINE:-llama}" && check_agent_settings ) || return 1
  fi
  if [[ -n "$ENGINE_SETTINGS" ]]; then save_engine || return 1; fi
  (( ${#CHANGES[@]} )) || return 0
  mkdir -p -- "$SETTINGS_DIR" || return 1
  tmp="$(mktemp "$SETTINGS_FILE.XXXXXX")" || return 1
  for key in "${SETTING_KEYS[@]}"; do
    if [[ -v SAVED[$key] ]]; then
      printf '%s=%s\n' "$key" "${SAVED[$key]}" >> "$tmp" || { rm -f -- "$tmp"; return 1; }
    fi
  done
  mv -T -- "$tmp" "$SETTINGS_FILE" || { rm -f -- "$tmp"; return 1; }
  echo "Saved launcher settings in $SETTINGS_FILE"
}

# Sourced by setup and start before changing directories. Saved paths are data,
# never shell code. CLI > environment > per-engine saved paths.
parse_engine() {
  launcher_settings || return 1
  local llama_paths=0 mode="$1" engine="" root="" config="" option
  shift
  ENGINE_SETTINGS=""
  CHECK_ONLY=0
  CONFIGURE_ONLY=0
  while (( $# )); do
    option="$1"
    shift
    case "$option" in
      --llama|--strata|--basalt)
        [[ -z "$engine" ]] || { echo "Select one inference engine" >&2; return 2; }
        engine="${option#--}" ;;
      --dir|--config|--llama-dir|--llama-config)
        if [[ "$option" == --llama-* ]]; then
          [[ -z "$engine" || "$engine" == llama ]] || { echo "$option requires llama.cpp" >&2; return 2; }
          llama_paths=1
          option="--${option#--llama-}"
        fi
        [[ $# -gt 0 && -n "$1" && "$1" != --* ]] || { echo "$option needs a path" >&2; return 2; }
        if [[ "$option" == --dir ]]; then root="$1"; else config="$1"; fi
        shift ;;
      --sandbox-dir|--agent-config|--wheel-cache|--basalt-python|--router-port|--load-timeout|--llama-cuda-visible-devices|--strata-cuda-visible-devices|--basalt-cuda-visible-devices|--explorer-enabled|--explorer-enable-thinking|--explorer-slots|--explorer-context-size|--explorer-server|--explorer-model|--explorer-model-alias|--explorer-port|--explorer-threads|--explorer-threads-batch|--explorer-max-iterations|--explorer-max-tool-calls|--explorer-max-retrieval-tokens|--explorer-max-report-attempts|--explorer-max-report-tokens|--explorer-request-timeout|--explorer-startup-timeout|--explorer-speculation|--explorer-draft-model|--explorer-draft-tokens)
        set_option "$option" "${1-}" || return 2
        shift ;;
      --check|--smoke)
        [[ "$mode" == start && "$CHECK_ONLY" == 0 ]] || return 2
        if [[ "$option" == --check ]]; then CHECK_ONLY=1; else CHECK_ONLY=2; fi ;;
      --configure-only) [[ "$mode" == setup ]] || return 2; CONFIGURE_ONLY=1 ;;
      -h|--help)
        echo "setup.sh [--llama|--strata|--basalt] [--dir ROOT] [--config FILE] [--configure-only]"
        echo "start.sh [--llama|--strata|--basalt] [--dir ROOT] [--config FILE] [--check|--smoke]"
        echo "Example: ./setup.sh --llama --dir /path/to/llama.cpp --config /path/to/models.ini --configure-only"
        echo "Aliases: --llama-dir ROOT --llama-config FILE (implies --llama)"
        echo "Shared: --sandbox-dir DIR --agent-config FILE --wheel-cache DIR"
        echo "Runtime: --router-port PORT --load-timeout SECONDS --basalt-python FILE"
        echo "GPUs: --llama-cuda-visible-devices LIST --strata-cuda-visible-devices LIST --basalt-cuda-visible-devices LIST"
        echo "CPU explorers: --explorer-server FILE --explorer-model GGUF --explorer-enabled true|false"
        echo "  --explorer-model-alias NAME --explorer-port PORT --explorer-threads N --explorer-threads-batch N"
        echo "  --explorer-enable-thinking true|false (default false)"
        echo "  --explorer-slots 2 --explorer-context-size 65536 (fixed topology)"
        echo "  --explorer-max-iterations N --explorer-max-tool-calls N --explorer-max-retrieval-tokens N"
        echo "  --explorer-max-report-attempts N --explorer-max-report-tokens N"
        echo "  --explorer-request-timeout SECONDS --explorer-startup-timeout SECONDS"
        echo "  --explorer-speculation off|dflash2 --explorer-draft-model GGUF --explorer-draft-tokens N"
        echo "  Use none for a server/model/draft path to clear it. Both server and model must be set together."
        echo "Setup saves supplied settings. Start overrides them for one run. CLI > environment > saved > backend defaults."
        exit 0 ;;
      *) echo "Unknown argument: $option" >&2; return 2 ;;
    esac
  done
  apply_settings "$mode" "${engine:-${ASSISTANT_ENGINE:-llama}}" || return $?
  if [[ "$mode" == setup && -z "$engine$root$config" ]] && (( ! CONFIGURE_ONLY || ${#CHANGES[@]} )); then
    return 0
  fi
  if (( llama_paths )); then
    [[ -z "$engine" || "$engine" == llama ]] || { echo "Conflicting engine options" >&2; return 2; }
    engine=llama
  fi
  engine="${engine:-${ASSISTANT_ENGINE:-llama}}"
  case "$engine" in llama|strata|basalt) ;; *) echo "Unknown engine: $engine" >&2; return 2 ;; esac
  export ASSISTANT_ENGINE="$engine"
  local dir_var="${engine^^}_DIR" config_var="${engine^^}_CONFIG"
  local -a saved=()
  ENGINE_SETTINGS="$(realpath -m -- "${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant/$engine.paths")" || return 1
  if [[ -f "$ENGINE_SETTINGS" ]]; then mapfile -t saved < "$ENGINE_SETTINGS" || return 1; fi
  root="${root:-${!dir_var:-${saved[0]:-}}}"
  config="${config:-${!config_var:-${saved[1]:-}}}"
  if [[ ! -d "$root" || ! -f "$config" || "$root$config" == *$'\n'* ]]; then
    echo "Run ./setup.sh --$engine --dir ROOT --config FILE --configure-only or set $dir_var and $config_var" >&2
    return 2
  fi
  ENGINE_DIR="$(realpath -e -- "$root")" || return 1
  ENGINE_CONFIG="$(realpath -e -- "$config")" || return 1
  [[ "$ENGINE_DIR$ENGINE_CONFIG" != *$'\n'* ]] || return 2
  export "$dir_var=$ENGINE_DIR" "$config_var=$ENGINE_CONFIG"
}

check_engine() {
  local py="${PYTHON:-python3}"
  if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
  if [[ "$ASSISTANT_ENGINE" == llama ]]; then
    local server="$LLAMA_DIR/build/bin/llama-server"
    [[ -f "$server" && -x "$server" ]] || { echo "Missing executable: $server" >&2; return 1; }
    "$py" - "$LLAMA_CONFIG" <<'PYTHON'
import configparser
import sys
sys.path.insert(0, "assistant/src")
from resources.model_catalog import read_models
try:
    print(f"[llama] {sys.argv[1]} | aliases: {', '.join(read_models(sys.argv[1]))}")
except (OSError, ValueError, configparser.Error) as exc:
    raise SystemExit(f"Invalid llama.cpp configuration: {exc}") from exc
PYTHON
  elif [[ -f assistant/src/resources/inference_router.py ]]; then
    "$py" assistant/src/resources/inference_router.py
  else
    echo "Install the multi-engine backend before selecting $ASSISTANT_ENGINE." >&2
    return 1
  fi
}

save_engine() {
  local tmp
  check_engine || return 1
  mkdir -p -- "$(dirname "$ENGINE_SETTINGS")" || return 1
  tmp="$(mktemp "$ENGINE_SETTINGS.XXXXXX")" || return 1
  printf '%s\n%s\n' "$ENGINE_DIR" "$ENGINE_CONFIG" > "$tmp" && mv -- "$tmp" "$ENGINE_SETTINGS" || return 1
  echo "Saved $ASSISTANT_ENGINE paths in $ENGINE_SETTINGS"
}

enter_assistant_repo() {
  local root="$1"
  if [[ ! -f "$root/assistant/src/main.py" ]]; then root="$root/.."; fi
  [[ -f "$root/assistant/src/main.py" ]] || { echo "Place the scripts in the repository root or bash/." >&2; return 1; }
  cd "$root" || return 1
}

[[ "${BASH_SOURCE[0]}" == "$0" ]] || return 0
# One-time setup: Python venv + Node/npm for the Electron frontend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
parse_engine setup "$@" || exit $?
enter_assistant_repo "$SCRIPT_DIR" || exit 1

if (( CONFIGURE_ONLY )); then
  save_settings
  exit 0
fi
# Installation defaults (only evaluated in executable, non-configure-only mode).
PY_BIN="${PYTHON:-python3}"
NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
NVM_INSTALL_VERSION="v0.39.7"
echo "==> Personal-Assistant setup"

# ---------------------------------------------------------------- Python
if ! command -v "$PY_BIN" >/dev/null 2>&1; then
  echo "ERROR: $PY_BIN not found. Install Python 3.12+ first." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "==> Creating virtual environment (.venv)"
  "$PY_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "==> Upgrading pip"
python -m pip install --upgrade pip

if [ -f requirements.txt ]; then
  echo "==> Installing Python dependencies (requirements.txt)"
  python -m pip install -r requirements.txt
else
  echo "WARNING: requirements.txt not found at repo root; skipping pip install." >&2
fi

# Cache only the selected ONNX INT8 reranker and its scoring modules. Failure
# leaves the existing bounded RRF fallback available (e.g. offline install).
echo "==> Preparing CPU Ettin INT8 reranker"
if ! python assistant/src/resources/ettin_reranker.py --download; then
  echo "WARNING: Ettin preparation failed; rerun the command when online. RRF fallback remains available." >&2
fi

# ---------------------------------------------------------------- Node
if [ ! -s "$NVM_DIR/nvm.sh" ]; then
  echo "==> nvm not found; installing to $NVM_DIR"
  if command -v curl >/dev/null 2>&1; then
    curl -o- "https://raw.githubusercontent.com/nvm-sh/nvm/${NVM_INSTALL_VERSION}/install.sh" | bash
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- "https://raw.githubusercontent.com/nvm-sh/nvm/${NVM_INSTALL_VERSION}/install.sh" | bash
  else
    echo "ERROR: need curl or wget to install nvm." >&2
    exit 1
  fi
fi
# shellcheck disable=SC1091
export NVM_DIR
set +u
source "$NVM_DIR/nvm.sh" --no-use

# Pick Node version: .nvmrc > default LTS
if [ -f .nvmrc ]; then
  echo "==> Installing Node from .nvmrc: $(cat .nvmrc)"
  nvm install "$(cat .nvmrc)"
else
  echo "==> Installing Node LTS"
  nvm install --lts
fi
if [[ -f .nvmrc ]]; then nvm use --silent; else nvm use --lts --silent; fi

set -u

# Frontend deps: workspaces-root aware
if grep -Eq '"workspaces"[[:space:]]*:' package.json 2>/dev/null; then
  echo "==> Root package.json declares workspaces; running npm install at root"
  npm install
else
  echo "==> Installing frontend dependencies in electron-gui/"
  ( cd electron-gui && npm install )
fi

echo
save_settings
echo "==> Setup complete. Start the app with: ./start.sh --${ASSISTANT_ENGINE:-llama}"
