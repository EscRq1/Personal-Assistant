#!/usr/bin/env bash
# Shared launcher functions. Sourcing this file never runs installation.
# Sourced by setup and start before changing directories. Saved paths are data,
# never shell code. CLI > environment > per-engine saved paths.
parse_engine() {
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
      --check|--smoke)
        [[ "$mode" == start && "$CHECK_ONLY" == 0 ]] || return 2
        if [[ "$option" == --check ]]; then CHECK_ONLY=1; else CHECK_ONLY=2; fi ;;
      --configure-only) [[ "$mode" == setup ]] || return 2; CONFIGURE_ONLY=1 ;;
      -h|--help)
        echo "setup.sh [--llama|--strata|--basalt] [--dir ROOT] [--config FILE] [--configure-only]"
        echo "start.sh [--llama|--strata|--basalt] [--dir ROOT] [--config FILE] [--check|--smoke]"
        echo "Example: ./setup.sh --llama --dir /path/to/llama.cpp --config /path/to/models.ini --configure-only"
        echo "Aliases: --llama-dir ROOT --llama-config FILE (implies --llama)"
        exit 0 ;;
      *) echo "Unknown argument: $option" >&2; return 2 ;;
    esac
  done
  if [[ "$mode" == setup && -z "$engine$root$config" && "$CONFIGURE_ONLY" == 0 ]]; then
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
from model_catalog import read_models
try:
    print(f"[llama] {sys.argv[1]} | aliases: {', '.join(read_models(sys.argv[1]))}")
except (OSError, ValueError, configparser.Error) as exc:
    raise SystemExit(f"Invalid llama.cpp configuration: {exc}") from exc
PYTHON
  elif [[ -f assistant/src/inference_router.py ]]; then
    "$py" assistant/src/inference_router.py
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
  save_engine
  exit 0
fi
echo "==> Personal-Assistant setup"

# ---------------------------------------------------------------- Python
PY_BIN="${PYTHON:-python3}"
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

# ---------------------------------------------------------------- Node
NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
if [ ! -s "$NVM_DIR/nvm.sh" ]; then
  echo "==> nvm not found; installing to $NVM_DIR"
  if command -v curl >/dev/null 2>&1; then
    curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
  else
    echo "ERROR: need curl or wget to install nvm." >&2
    exit 1
  fi
fi
# shellcheck disable=SC1091
export NVM_DIR
source "$NVM_DIR/nvm.sh"

# Pick Node version: .nvmrc > default LTS
if [ -f .nvmrc ]; then
  echo "==> Installing Node from .nvmrc: $(cat .nvmrc)"
  nvm install "$(cat .nvmrc)"
else
  echo "==> Installing Node LTS"
  nvm install --lts
fi
if [[ -f .nvmrc ]]; then nvm use --silent; else nvm use --lts --silent; fi

# Frontend deps: workspaces-root aware
if grep -Eq '"workspaces"[[:space:]]*:' package.json 2>/dev/null; then
  echo "==> Root package.json declares workspaces; running npm install at root"
  npm install
else
  echo "==> Installing frontend dependencies in electron-gui/"
  ( cd electron-gui && npm install )
fi

echo
if [[ -n "${ENGINE_SETTINGS:-}" ]]; then save_engine; fi
echo "==> Setup complete. Start the app with: ./start.sh --${ASSISTANT_ENGINE:-llama}"
