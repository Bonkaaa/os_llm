# Shared helpers for OS-LLM-Agent Bash pipelines.
# Sourced by scripts/steps/*.sh and scripts/run_*.sh.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT
export REPO_LOCAL_BIN="${REPO_ROOT}/.tools/bin"
export PATH="${REPO_LOCAL_BIN}:${REPO_ROOT}/.venv-eval/bin:${PATH}"
export LC_ALL=C

# Keep all tool installations, Python caches, and XDG state strictly inside the repo.
export UV_CACHE_DIR="${UV_CACHE_DIR:-${REPO_ROOT}/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${REPO_ROOT}/.cache/uv/python}"
export UV_TOOL_DIR="${UV_TOOL_DIR:-${REPO_ROOT}/.tools/uv-tools}"
export UV_TOOL_BIN_DIR="${UV_TOOL_BIN_DIR:-${REPO_LOCAL_BIN}}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${REPO_ROOT}/.cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"
export XDG_DATA_HOME="${XDG_DATA_HOME:-${REPO_ROOT}/.local/share}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-${REPO_ROOT}/.config}"

_trim_ws() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

if [[ -f "${REPO_ROOT}/.env" ]]; then
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    line="${raw_line%$'\r'}"
    [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" != *"="* ]] && continue

    line="$(_trim_ws "$line")"
    if [[ "$line" == export[[:space:]]* ]]; then
      line="$(_trim_ws "${line#export}")"
    fi
    [[ "$line" != *"="* ]] && continue

    key="$(_trim_ws "${line%%=*}")"
    val="$(_trim_ws "${line#*=}")"

    if [[ ${#val} -ge 2 ]]; then
      if [[ "${val:0:1}" == '"' && "${val: -1}" == '"' ]]; then
        val="${val:1:${#val}-2}"
      elif [[ "${val:0:1}" == "'" && "${val: -1}" == "'" ]]; then
        val="${val:1:${#val}-2}"
      fi
    fi

    if [[ -n "$key" && -z "${!key+x}" ]]; then
      if [[ "$key" == "CUDA_VISIBLE_DEVICES" && -z "$val" ]]; then
        continue
      fi
      export "${key}=${val}"
    fi
  done < "${REPO_ROOT}/.env"
fi

export VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
export VLLM_PORT="${VLLM_PORT:-8000}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/hf_cache}"
if [[ "${HF_HOME}" != /* ]]; then
  export HF_HOME="${REPO_ROOT}/${HF_HOME}"
fi
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TORCH_HOME="${TORCH_HOME:-${REPO_ROOT}/.cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/.cache/triton}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${REPO_ROOT}/.cache/vllm}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${REPO_ROOT}}"
if [[ -z "${TMPDIR:-}" || "${TMPDIR}" == "/tmp" ]]; then
  export TMPDIR="${REPO_ROOT}/.tmp"
fi
mkdir -p "${TMPDIR}"

EVAL_PYTHON="${REPO_ROOT}/.venv-eval/bin/python"
if [[ ! -x "$EVAL_PYTHON" ]]; then
  EVAL_PYTHON="$(command -v python3 || command -v python)"
fi
export EVAL_PYTHON

PIPELINE_LOG_FILE=""

init_logging() {
  local server="$1"
  mkdir -p "${REPO_ROOT}/logs"
  PIPELINE_LOG_FILE="${REPO_ROOT}/logs/pipeline_${server}_$(date +%Y%m%d).log"
  export PIPELINE_LOG_FILE
}

_log() {
  local level="$1"
  shift
  local msg
  msg="[$(date '+%Y-%m-%d %H:%M:%S')] [${level}] $*"
  if [[ "$level" == "ERROR" ]]; then
    echo "$msg" >&2
  else
    echo "$msg"
  fi
  if [[ -n "${PIPELINE_LOG_FILE:-}" ]]; then
    echo "$msg" >> "$PIPELINE_LOG_FILE"
  fi
}

log_info() { _log "INFO" "$@"; }
log_warn() { _log "WARN" "$@"; }
log_error() { _log "ERROR" "$@"; }

cleanup_on_exit() {
  local exit_code=$?
  trap - EXIT
  if [[ -f "${REPO_ROOT}/.pids/vllm.pid" ]]; then
    log_warn "Cleanup trap triggered (exit=${exit_code}); stopping active vLLM process..."
    bash "${REPO_ROOT}/scripts/steps/04_stop_vllm.sh" < /dev/null || true
  fi
  return "$exit_code"
}

register_cleanup_trap() {
  trap cleanup_on_exit EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
}

run_server_pipeline() {
  local server="$1"
  shift

  local mode="smoke"
  local only_model=""
  local force_flag=""

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --mode)
        [[ $# -ge 2 ]] || { log_error "Missing value for --mode"; exit 1; }
        mode="$2"
        shift 2
        ;;
      --only-model)
        [[ $# -ge 2 ]] || { log_error "Missing value for --only-model"; exit 1; }
        only_model="$2"
        shift 2
        ;;
      --force)
        force_flag="--force"
        shift
        ;;
      *)
        log_error "Unknown argument: $1"
        exit 1
        ;;
    esac
  done

  init_logging "$server"
  register_cleanup_trap

  log_info "Starting pipeline on server=${server} mode=${mode} only_model=${only_model:-ALL}"
  bash "${REPO_ROOT}/scripts/steps/01_preflight.sh" --server "$server" < /dev/null

  local queue_args=(
    -m os_llm_agent.cli list-queue
    --config-dir "${REPO_ROOT}/configs"
    --server "$server"
    --mode "$mode"
  )
  if [[ -n "$only_model" ]]; then
    queue_args+=(--only-model "$only_model")
  fi

  local queue_lines
  queue_lines="$("$EVAL_PYTHON" "${queue_args[@]}")"
  if [[ -z "$queue_lines" ]]; then
    log_warn "No jobs matched server=${server} mode=${mode} only_model=${only_model:-ALL}"
    exit 0
  fi

  local active_model=""
  while IFS=$'\t' read -r -u 3 job_id model_key suite agent thinking k; do
    [[ -z "$job_id" ]] && continue
    local run_id="${server}_${suite}_${agent}_${model_key}_think-${thinking}_k${k}"
    if [[ -z "$force_flag" && -f "${REPO_ROOT}/.checkpoints/${run_id}.done" ]]; then
      log_info "SKIPPING (already completed): ${run_id}"
      continue
    fi

    log_info "=== Job ${job_id}: model=${model_key} suite=${suite} agent=${agent} thinking=${thinking} k=${k} ==="

    if [[ "$model_key" != "$active_model" ]]; then
      if [[ -n "$active_model" ]]; then
        bash "${REPO_ROOT}/scripts/steps/04_stop_vllm.sh" < /dev/null
      fi
      bash "${REPO_ROOT}/scripts/steps/02_start_vllm.sh" --server "$server" --model "$model_key" < /dev/null
      active_model="$model_key"
    fi

    local harbor_args=(
      --server "$server"
      --model "$model_key"
      --suite "$suite"
      --agent "$agent"
      --thinking "$thinking"
      --k "$k"
    )
    if [[ -n "$force_flag" ]]; then
      harbor_args+=("$force_flag")
    fi
    bash "${REPO_ROOT}/scripts/steps/03_run_harbor.sh" "${harbor_args[@]}" < /dev/null
  done 3<<< "$queue_lines"

  if [[ -n "$active_model" ]]; then
    bash "${REPO_ROOT}/scripts/steps/04_stop_vllm.sh" < /dev/null
  fi

  bash "${REPO_ROOT}/scripts/steps/05_export_sync.sh" --server "$server" < /dev/null
  log_info "[PIPELINE COMPLETE] server=${server} mode=${mode}"
}
