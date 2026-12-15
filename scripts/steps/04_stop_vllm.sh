#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -f "${REPO_ROOT}/.pids/env_runtime.sh" ]]; then
  source "${REPO_ROOT}/.pids/env_runtime.sh"
fi

is_vllm_alive() {
  local pid="$1"
  kill -0 "-${pid}" 2>/dev/null || kill -0 "$pid" 2>/dev/null
}

pid_file="${REPO_ROOT}/.pids/vllm.pid"
if [[ -f "$pid_file" ]]; then
  vllm_pid="$(cat "$pid_file")"
  if [[ -n "$vllm_pid" ]] && is_vllm_alive "$vllm_pid"; then
    log_info "Stopping vLLM process group (PGID/PID=${vllm_pid})..."
    kill -TERM "-${vllm_pid}" 2>/dev/null || kill -TERM "$vllm_pid" 2>/dev/null || true

    for _ in $(seq 1 15); do
      if ! is_vllm_alive "$vllm_pid"; then
        break
      fi
      sleep 1
    done

    if is_vllm_alive "$vllm_pid"; then
      log_warn "vLLM process group still alive after 15s; sending SIGKILL..."
      kill -KILL "-${vllm_pid}" 2>/dev/null || kill -KILL "$vllm_pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pid_file"
fi
rm -f "${REPO_ROOT}/.pids/current_model.env"

if command -v nvidia-smi >/dev/null 2>&1; then
  smi_args=(--query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    smi_args+=(-i "$CUDA_VISIBLE_DEVICES")
  fi

  vram_cleared=0
  last_max_used=0
  for _ in $(seq 1 30); do
    smi_out="$(nvidia-smi "${smi_args[@]}")"
    max_used=0
    while IFS= read -r mem_val; do
      mem_clean="${mem_val// /}"
      [[ -z "$mem_clean" ]] && continue
      if [[ "$mem_clean" -gt "$max_used" ]]; then
        max_used="$mem_clean"
      fi
    done <<< "$smi_out"

    last_max_used="$max_used"
    if [[ "$max_used" -lt 1024 ]]; then
      log_info "GPU VRAM cleared (max used=${max_used} MiB)."
      vram_cleared=1
      break
    fi
    sleep 1
  done

  if [[ "$vram_cleared" -eq 0 && "$last_max_used" -ge 2048 ]]; then
    log_error "GPU VRAM did not clear after stopping vLLM (max used=${last_max_used} MiB >= 2048 MiB)."
    exit 1
  fi
fi

# Never run global Docker container/image prune on shared servers, as it would
# delete stopped containers belonging to other users on the same Docker daemon.
