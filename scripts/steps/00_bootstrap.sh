#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../lib/common.sh"

init_logging "bootstrap"
log_info "Bootstrapping OS-LLM-Agent environment strictly inside ${REPO_ROOT}"

mkdir -p \
  "${REPO_LOCAL_BIN}" \
  "${UV_TOOL_DIR}" \
  "${UV_CACHE_DIR}" \
  "${XDG_DATA_HOME}" \
  "${XDG_CONFIG_HOME}" \
  "${HF_HOME}" \
  "${REPO_ROOT}/logs" \
  "${REPO_ROOT}/.pids" \
  "${REPO_ROOT}/.checkpoints" \
  "${REPO_ROOT}/jobs" \
  "${REPO_ROOT}/results/exported/neptune" \
  "${REPO_ROOT}/results/exported/saturn"

if [[ ! -x "${REPO_LOCAL_BIN}/uv" ]] && ! command -v uv >/dev/null 2>&1; then
  log_info "Installing uv into ${REPO_LOCAL_BIN}..."
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="${REPO_LOCAL_BIN}" UV_NO_MODIFY_PATH=1 sh
fi
log_info "uv version: $(uv --version)"

if [[ ! -d "${REPO_ROOT}/.venv-vllm" ]]; then
  log_info "Creating .venv-vllm (Python 3.12)..."
  uv venv --python 3.12 "${REPO_ROOT}/.venv-vllm"
fi
log_info "Installing vLLM and HF transfer dependencies into .venv-vllm..."
uv pip install --python "${REPO_ROOT}/.venv-vllm/bin/python" vllm "huggingface_hub[cli]" hf_transfer

if [[ ! -d "${REPO_ROOT}/.venv-eval" ]]; then
  log_info "Creating .venv-eval (Python 3.12)..."
  uv venv --python 3.12 "${REPO_ROOT}/.venv-eval"
fi
log_info "Installing os-llm-agent package into .venv-eval..."
uv pip install --python "${REPO_ROOT}/.venv-eval/bin/python" -e "${REPO_ROOT}"

log_info "Installing/updating Harbor CLI via uv tool..."
uv tool install --upgrade harbor || uv tool install harbor
harbor --help >/dev/null
log_info "Harbor CLI verified."

if ! docker info >/dev/null 2>&1; then
  log_error "Docker daemon is not accessible without sudo. Add user to docker group or start dockerd."
  exit 1
fi
log_info "Docker daemon verified."
log_info "Bootstrap complete (all tools, venvs, and caches are isolated inside ${REPO_ROOT})."
