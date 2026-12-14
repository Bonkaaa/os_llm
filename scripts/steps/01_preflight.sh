#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"

SERVER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --server)
      [[ $# -ge 2 ]] || { log_error "Missing value for --server"; exit 1; }
      SERVER="$2"
      shift 2
      ;;
    *)
      log_error "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$SERVER" ]]; then
  log_error "Usage: $0 --server <neptune|saturn>"
  exit 1
fi

init_logging "$SERVER"
mkdir -p "${REPO_ROOT}/.pids" "${REPO_ROOT}/.checkpoints" "${REPO_ROOT}/jobs"

log_info "Running preflight checks for server=${SERVER}"
"$EVAL_PYTHON" -m os_llm_agent.cli validate-configs --config-dir "${REPO_ROOT}/configs"

if ! command -v harbor >/dev/null 2>&1; then
  log_error "harbor CLI not found on PATH (${PATH}). Run scripts/steps/00_bootstrap.sh first."
  exit 1
fi
if [[ ! -x "${REPO_ROOT}/.venv-vllm/bin/vllm" ]]; then
  log_error "vllm binary not found at ${REPO_ROOT}/.venv-vllm/bin/vllm. Run scripts/steps/00_bootstrap.sh first."
  exit 1
fi
log_info "CLI binaries verified (harbor + .venv-vllm/bin/vllm)."

expected_gpus="$("$EVAL_PYTHON" -c "from pathlib import Path; from os_llm_agent.utils.config_loader import load_server_config; print(load_server_config('${SERVER}', Path('${REPO_ROOT}/configs')).gpu_count)")"
smi_args=(--query-gpu=memory.used --format=csv,noheader,nounits)
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  smi_args+=(-i "$CUDA_VISIBLE_DEVICES")
fi
smi_out="$(nvidia-smi "${smi_args[@]}")"
mapfile -t gpu_mem_used <<< "$smi_out"
actual_gpus="${#gpu_mem_used[@]}"

if [[ "$actual_gpus" -lt "$expected_gpus" ]]; then
  log_error "Expected at least ${expected_gpus} GPUs on ${SERVER}, detected ${actual_gpus}."
  exit 1
fi

for idx in "${!gpu_mem_used[@]}"; do
  used_mb="${gpu_mem_used[$idx]// /}"
  [[ -z "$used_mb" ]] && continue
  if [[ "$used_mb" -gt 2048 ]]; then
    log_error "GPU ${idx} currently has ${used_mb} MiB in use (>2048 MiB). Free VRAM or set CUDA_VISIBLE_DEVICES."
    exit 1
  fi
done
log_info "GPU check passed (${actual_gpus} GPUs clean)."

if [[ -z "${HF_TOKEN:-}" ]]; then
  log_warn "HF_TOKEN is not set. Non-gated models will work, but gated models (e.g. Llama) will fail."
else
  log_info "HF_TOKEN is set."
fi

check_disk_gb() {
  local target_dir="$1"
  local label="$2"
  local probe_dir="$target_dir"
  while [[ ! -d "$probe_dir" && "$probe_dir" != "/" ]]; do
    probe_dir="$(dirname "$probe_dir")"
  done
  local avail_kb
  avail_kb="$(df -Pk "$probe_dir" | awk 'NR==2 {print $4}')"
  local avail_gb=$((avail_kb / 1024 / 1024))
  if [[ "$avail_gb" -lt 150 ]]; then
    log_error "${label} (${probe_dir}) has only ${avail_gb} GB free (< 150 GB required)."
    exit 1
  fi
  log_info "Disk check passed for ${label} (${probe_dir}): ${avail_gb} GB free."
}

check_disk_gb "${HF_HOME}" "HF_HOME"
docker_root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo "/var/lib/docker")"
check_disk_gb "${docker_root}" "DockerRootDir"

if ! docker info >/dev/null 2>&1; then
  log_error "docker info failed without sudo."
  exit 1
fi
if ! docker run --rm hello-world >/dev/null 2>&1; then
  log_error "docker run --rm hello-world failed."
  exit 1
fi
if ! docker run --rm alpine getent hosts host.docker.internal >/dev/null 2>&1; then
  log_warn "Containers cannot resolve host.docker.internal automatically; for mini-swe-agent, set HARBOR_API_BASE_OVERRIDE=http://<docker0-gw>:${VLLM_PORT}/v1 in .env if needed."
fi
log_info "Docker execution check passed."

avail_ram_kb="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
avail_ram_gb="$(awk -v kb="$avail_ram_kb" 'BEGIN {printf "%.1f", kb / 1024 / 1024}')"
n_concurrent="$("$EVAL_PYTHON" -m os_llm_agent.cli compute-concurrency --avail-ram-gb "$avail_ram_gb")"

cat > "${REPO_ROOT}/.pids/env_runtime.sh" <<EOF
export N_CONCURRENT=${n_concurrent}
export AVAIL_RAM_GB=${avail_ram_gb}
EOF
log_info "System RAM available: ${avail_ram_gb} GB -> N_CONCURRENT=${n_concurrent}"
