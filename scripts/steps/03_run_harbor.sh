#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"

SERVER=""
MODEL=""
SUITE=""
AGENT=""
THINKING="default"
K=""
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --server)   [[ $# -ge 2 ]] || { log_error "Missing value for $1"; exit 1; }; SERVER="$2"; shift 2 ;;
    --model)    [[ $# -ge 2 ]] || { log_error "Missing value for $1"; exit 1; }; MODEL="$2"; shift 2 ;;
    --suite)    [[ $# -ge 2 ]] || { log_error "Missing value for $1"; exit 1; }; SUITE="$2"; shift 2 ;;
    --agent)    [[ $# -ge 2 ]] || { log_error "Missing value for $1"; exit 1; }; AGENT="$2"; shift 2 ;;
    --thinking) [[ $# -ge 2 ]] || { log_error "Missing value for $1"; exit 1; }; THINKING="$2"; shift 2 ;;
    --k)        [[ $# -ge 2 ]] || { log_error "Missing value for $1"; exit 1; }; K="$2"; shift 2 ;;
    --force)    FORCE=1; shift ;;
    *)
      log_error "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$SERVER" || -z "$MODEL" || -z "$SUITE" || -z "$AGENT" || -z "$K" ]]; then
  log_error "Usage: $0 --server <neptune|saturn> --model <key> --suite <suite> --agent <agent> --thinking <on|off|default> --k <n> [--force]"
  exit 1
fi

init_logging "$SERVER"
mkdir -p "${REPO_ROOT}/.checkpoints" "${REPO_ROOT}/jobs"

RUN_ID="${SERVER}_${SUITE}_${AGENT}_${MODEL}_think-${THINKING}_k${K}"
CHECKPOINT_FILE="${REPO_ROOT}/.checkpoints/${RUN_ID}.done"

if [[ "$FORCE" -eq 0 && -f "$CHECKPOINT_FILE" ]]; then
  log_info "SKIPPING (already completed): ${RUN_ID}"
  exit 0
fi

if [[ -f "${REPO_ROOT}/.pids/env_runtime.sh" ]]; then
  source "${REPO_ROOT}/.pids/env_runtime.sh"
fi
N_CONCURRENT="${N_CONCURRENT:-2}"

if [[ -n "${HARBOR_API_BASE_OVERRIDE:-}" ]]; then
  export OPENAI_API_BASE="${HARBOR_API_BASE_OVERRIDE}"
elif [[ "$AGENT" == "mini-swe-agent" ]]; then
  export OPENAI_API_BASE="http://host.docker.internal:${VLLM_PORT}/v1"
else
  export OPENAI_API_BASE="http://127.0.0.1:${VLLM_PORT}/v1"
fi
export OPENAI_BASE_URL="${OPENAI_API_BASE}"
export OPENAI_API_KEY="local-vllm"
export MSWEA_COST_TRACKING="${MSWEA_COST_TRACKING:-ignore_errors}"

harbor_cmd="$("$EVAL_PYTHON" -m os_llm_agent.cli build-harbor-cmd \
  --config-dir "${REPO_ROOT}/configs" \
  --server "$SERVER" \
  --model "$MODEL" \
  --suite "$SUITE" \
  --agent "$AGENT" \
  --thinking "$THINKING" \
  --k "$K" \
  --n-concurrent "$N_CONCURRENT" \
  --run-id "$RUN_ID" \
  --jobs-dir "${REPO_ROOT}/jobs" \
  --format shell)"

job_dir="${REPO_ROOT}/jobs/${RUN_ID}"
if [[ -d "$job_dir" ]]; then
  log_warn "Cleaning stale incomplete job directory: ${job_dir}"
  rm -rf "$job_dir"
fi

git_commit="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
gpu_model="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | awk 'NR==1{print}' || echo unknown)"
start_time="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

log_info "Running Harbor: ${RUN_ID} (OPENAI_API_BASE=${OPENAI_API_BASE})"
log_info "Command: ${harbor_cmd}"

set +e
bash -c "${harbor_cmd}" < /dev/null
harbor_rc=$?
set -e

end_time="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
mkdir -p "$job_dir"

"$EVAL_PYTHON" - "$job_dir/run_manifest.json" "$RUN_ID" "$SERVER" "$MODEL" "$SUITE" "$AGENT" "$THINKING" "$K" "$N_CONCURRENT" "$git_commit" "$gpu_model" "$start_time" "$end_time" "$harbor_rc" "$harbor_cmd" <<'PY'
import json, socket, sys
from pathlib import Path

out_path = Path(sys.argv[1])
payload = {
    "run_id": sys.argv[2],
    "server": sys.argv[3],
    "model_key": sys.argv[4],
    "suite": sys.argv[5],
    "agent": sys.argv[6],
    "thinking": sys.argv[7],
    "k": int(sys.argv[8]),
    "n_concurrent": int(sys.argv[9]),
    "git_commit": sys.argv[10],
    "hostname": socket.gethostname(),
    "gpu_model": sys.argv[11],
    "start_time": sys.argv[12],
    "end_time": sys.argv[13],
    "exit_code": int(sys.argv[14]),
    "command": sys.argv[15],
}
out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY

if [[ "$harbor_rc" -ne 0 ]]; then
  log_error "Harbor exited with code ${harbor_rc} for ${RUN_ID}"
  exit "$harbor_rc"
fi

if [[ ! -f "${job_dir}/result.json" ]]; then
  log_error "Harbor finished with code 0 but ${job_dir}/result.json is missing."
  exit 1
fi

touch "$CHECKPOINT_FILE"
log_info "Completed and checkpointed: ${RUN_ID}"
