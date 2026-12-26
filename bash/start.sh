#!/usr/bin/env bash
# Launch backend (FastAPI) + frontend (Electron). Ctrl+C / kill stops both.
set -uo pipefail

STARTUP_POLL_SECONDS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup.sh" || exit 1
parse_engine start "$@" || exit $?
enter_assistant_repo "$SCRIPT_DIR" || exit 1

check_engine || exit 1
if (( CHECK_ONLY == 1 )); then
  check_agent_settings --show || exit 1
  for key in "${SETTING_KEYS[@]}"; do
    if [[ -v $key ]]; then printf '%s=%s\n' "$key" "${!key}"; fi
  done
  exit 0
fi
check_agent_settings || exit 1
if (( CHECK_ONLY == 2 )); then
  [[ -f assistant/src/resources/router_smoke.py ]] || { echo "--smoke requires the multi-engine patch" >&2; exit 1; }
  if [[ -x .venv/bin/python ]]; then exec .venv/bin/python assistant/src/resources/router_smoke.py; fi
  exec "${PYTHON:-python3}" assistant/src/resources/router_smoke.py
fi

export API_PORT="${API_PORT:-5000}"
API_HOST="127.0.0.1"
NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
BACKEND_DIR="assistant/src"
FRONTEND_DIR="electron-gui"

log()  { printf '\033[1;36m[start]\033[0m %s\n' "$*"; }
err()  { printf '\033[1;31m[start]\033[0m %s\n' "$*" >&2; }

# Optional env passthrough
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && export CUDA_VISIBLE_DEVICES
[ -n "${WEB_FETCH_CA_BUNDLE:-}" ]  && export WEB_FETCH_CA_BUNDLE

# ---------------------------------------------------------------- preflight
fail() { err "$1"; err "Run ./setup.sh first."; exit 1; }

[ -f "$BACKEND_DIR/main.py" ] || fail "Missing $BACKEND_DIR/main.py"
[ -f "$FRONTEND_DIR/package.json" ] || fail "Missing $FRONTEND_DIR/package.json"
[ -f ".venv/bin/activate" ] || fail "Missing .venv (run ./setup.sh)"
[ -s "$NVM_DIR/nvm.sh" ] || fail "Missing nvm (run ./setup.sh)"

# NVM can read unset variables. Select Node before launching either process.
export NVM_DIR
set +u
# shellcheck disable=SC1091
source "$NVM_DIR/nvm.sh" --no-use || fail "Could not initialize NVM"
if [[ -f .nvmrc ]]; then
  nvm use || fail "Install the Node version specified in .nvmrc"
else
  nvm use --lts || nvm use default || fail "No installed Node LTS or default version"
fi
set -u
node --version || fail "Node is unavailable"
npm --version || fail "npm is unavailable"

# ---------------------------------------------------------------- helpers
port_up() {
  if command -v nc >/dev/null 2>&1; then
    nc -z "$API_HOST" "$API_PORT" >/dev/null 2>&1
  else
    ( exec 3<>"/dev/tcp/$API_HOST/$API_PORT" ) >/dev/null 2>&1
  fi
}

BACKEND_PID=""
FRONTEND_PID=""
cleanup() {
  log "Shutting down..."
  [ -n "$FRONTEND_PID" ] && kill "$FRONTEND_PID" 2>/dev/null
  [ -n "$BACKEND_PID" ]  && kill "$BACKEND_PID"  2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
port_up && { err "Backend port $API_PORT is in use."; exit 1; }

# ---------------------------------------------------------------- backend
# shellcheck disable=SC1091
source .venv/bin/activate
log "Starting backend (FastAPI) on http://$API_HOST:$API_PORT"
python "$BACKEND_DIR/main.py" &
BACKEND_PID=$!

log "Waiting for backend startup and pending Observer recovery on port $API_PORT..."
startup_timeout=${ASSISTANT_STARTUP_TIMEOUT:-0}
startup_start=$SECONDS
while :; do
  if (( startup_timeout > 0 && SECONDS - startup_start >= startup_timeout )); then break; fi
  if port_up; then log "Backend is up."; break; fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    err "Backend process exited early."
    wait "$BACKEND_PID"
    exit 1
  fi
  sleep "$STARTUP_POLL_SECONDS"
done
port_up || { err "Backend did not come up before startup timeout."; exit 1; }

# ---------------------------------------------------------------- frontend
log "Starting frontend (Electron) in $FRONTEND_DIR/"
( cd "$FRONTEND_DIR" && exec npm start ) &
FRONTEND_PID=$!

log "Running. Press Ctrl+C to stop both."
# Either process exiting tears down its companion.
wait -n "$FRONTEND_PID" "$BACKEND_PID"
