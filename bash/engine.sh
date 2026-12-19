# Sourced by setup and start before changing directories. Saved paths are data,
# never shell code. CLI > environment > per-engine saved paths.
parse_engine() {
  local mode="$1" engine="" root="" config="" option
  shift
  CHECK_ONLY=0
  CONFIGURE_ONLY=0
  while (( $# )); do
    option="$1"
    shift
    case "$option" in
      --llama|--strata|--basalt)
        [[ -z "$engine" ]] || { echo "Select one inference engine" >&2; return 2; }
        engine="${option#--}" ;;
      --dir|--config)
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
        exit 0 ;;
      *) echo "Unknown argument: $option" >&2; return 2 ;;
    esac
  done
  if [[ "$mode" == setup && -z "$engine$root$config" && "$CONFIGURE_ONLY" == 0 ]]; then
    return 0
  fi
  engine="${engine:-${ASSISTANT_ENGINE:-llama}}"
  case "$engine" in llama|strata|basalt) ;; *) echo "Unknown engine: $engine" >&2; return 2 ;; esac
  export ASSISTANT_ENGINE="$engine"
  local dir_var="${engine^^}_DIR" config_var="${engine^^}_CONFIG"
  local -a saved=()
  ENGINE_SETTINGS="${XDG_CONFIG_HOME:-$HOME/.config}/personal-assistant/$engine.paths"
  if [[ -f "$ENGINE_SETTINGS" ]]; then mapfile -t saved < "$ENGINE_SETTINGS" || return 1; fi
  root="${root:-${!dir_var:-${saved[0]:-}}}"
  config="${config:-${!config_var:-${saved[1]:-}}}"
  if [[ ! -d "$root" || ! -f "$config" || "$root$config" == *$'\n'* ]]; then
    echo "Provide --dir ROOT --config FILE or set $dir_var and $config_var" >&2
    return 2
  fi
  ENGINE_DIR="$(realpath -e -- "$root")" || return 1
  ENGINE_CONFIG="$(realpath -e -- "$config")" || return 1
  export "$dir_var=$ENGINE_DIR" "$config_var=$ENGINE_CONFIG"
}

check_engine() {
  local py="${PYTHON:-python3}"
  if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
  "$py" assistant/src/inference_router.py
}

save_engine() {
  local tmp
  check_engine || return 1
  mkdir -p -- "$(dirname "$ENGINE_SETTINGS")" || return 1
  tmp="$(mktemp "$ENGINE_SETTINGS.XXXXXX")" || return 1
  printf '%s\n%s\n' "$ENGINE_DIR" "$ENGINE_CONFIG" > "$tmp" && mv -- "$tmp" "$ENGINE_SETTINGS" || return 1
  echo "Saved $ASSISTANT_ENGINE paths in $ENGINE_SETTINGS"
}
