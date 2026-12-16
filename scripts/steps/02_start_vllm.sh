#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"

SERVER=""
MODEL=""
TIMEOUT_S="${VLLM_READY_TIMEOUT:-900}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --server)
      [[ $# -ge 2 ]] || { log_error "Missing value for --server"; exit 1; }
      SERVER="$2"
      shift 2
      ;;
    --model)
      [[ $# -ge 2 ]] || { log_error "Missing value for --model"; exit 1; }
      MODEL="$2"
      shift 2
      ;;
    --timeout)
      [[ $# -ge 2 ]] || { log_error "Missing value for --timeout"; exit 1; }
      TIMEOUT_S="$2"
      shift 2
      ;;
    *)
      log_error "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$SERVER" || -z "$MODEL" ]]; then
  log_error "Usage: $0 --server <neptune|saturn> --model <model_key>"
  exit 1
fi

init_logging "$SERVER"
mkdir -p "${REPO_ROOT}/logs" "${REPO_ROOT}/.pids"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -f "${REPO_ROOT}/.pids/env_runtime.sh" ]]; then
  source "${REPO_ROOT}/.pids/env_runtime.sh"
fi

bash "${REPO_ROOT}/scripts/steps/04_stop_vllm.sh" < /dev/null

model_json="$("$EVAL_PYTHON" -m os_llm_agent.cli model-info --config-dir "${REPO_ROOT}/configs" --model "$MODEL")"
is_gated="$("$EVAL_PYTHON" -c "import json,sys; print(str(json.loads(sys.argv[1])['gated']).lower())" "$model_json")"
served_name="$("$EVAL_PYTHON" -c "import json,sys; print(json.loads(sys.argv[1])['served_model_name'])" "$model_json")"

if [[ "$is_gated" == "true" && -z "${HF_TOKEN:-}" ]]; then
  log_error "Model ${MODEL} is gated and requires HF_TOKEN to be set in .env or environment."
  exit 1
fi

vllm_cmd="$("$EVAL_PYTHON" -m os_llm_agent.cli build-vllm-cmd --config-dir "${REPO_ROOT}/configs" --server "$SERVER" --model "$MODEL" --host "$VLLM_HOST" --port "$VLLM_PORT" --format shell)"
vllm_log="${REPO_ROOT}/logs/vllm_${MODEL}.log"

nvcc_bin="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
nvcc_needs_triton=0
if [[ -x "$nvcc_bin" ]]; then
  nvcc_ver="$("$nvcc_bin" --version 2>/dev/null | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n 1 || true)"
  if [[ -n "$nvcc_ver" ]] && "$EVAL_PYTHON" -c "import sys; maj, min_ = map(int, sys.argv[1].split('.')); sys.exit(0 if (maj, min_) < (12, 4) else 1)" "$nvcc_ver"; then
    nvcc_needs_triton=1
  fi
else
  nvcc_needs_triton=1
fi

if [[ "$nvcc_needs_triton" -eq 1 ]]; then
  export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
  if [[ "$vllm_cmd" != *"--attention-backend"* ]]; then
    vllm_cmd="${vllm_cmd} --attention-backend TRITON_ATTN"
  fi
  log_info "CUDA toolkit < 12.4 (or missing nvcc); bypassing FlashInfer JIT (VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER}, --attention-backend TRITON_ATTN)."
fi

log_info "Starting vLLM for ${MODEL} (served_model_name=${served_name})..."
log_info "Command: ${vllm_cmd}"

vllm_bin_dir="${REPO_ROOT}/.venv-vllm/bin"
if [[ ! -d "$vllm_bin_dir" ]]; then
  log_error "Missing .venv-vllm at ${vllm_bin_dir}. Run scripts/steps/00_bootstrap.sh first."
  exit 1
fi

pid_file="${REPO_ROOT}/.pids/vllm.pid"
rm -f "$pid_file"
PATH="${vllm_bin_dir}:${PATH}" setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$pid_file" bash -c "exec ${vllm_cmd}" > "$vllm_log" 2>&1 < /dev/null &

for _ in $(seq 1 50); do
  if [[ -s "$pid_file" ]]; then
    break
  fi
  sleep 0.1
done

if [[ ! -s "$pid_file" ]]; then
  log_error "Failed to capture vLLM PID in ${pid_file}."
  exit 1
fi
vllm_pid="$(cat "$pid_file")"

cat > "${REPO_ROOT}/.pids/current_model.env" <<EOF
export CURRENT_MODEL_KEY=${MODEL}
export SERVED_MODEL_ID=${served_name}
EOF

if ready_out="$("$EVAL_PYTHON" -m os_llm_agent.cli wait-vllm-ready --host 127.0.0.1 --port "$VLLM_PORT" --timeout "$TIMEOUT_S" --poll-interval 2 --pid "$vllm_pid")"; then
  log_info "vLLM ready (PID=${vllm_pid}): ${ready_out}"
  exit 0
fi

log_error "vLLM (${MODEL}, PID=${vllm_pid}) failed readiness check. Last 40 lines of ${vllm_log}:"
tail -n 40 "$vllm_log" >&2 || true
bash "${REPO_ROOT}/scripts/steps/04_stop_vllm.sh" < /dev/null || true
exit 1
