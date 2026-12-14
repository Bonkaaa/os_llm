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
log_info "Exporting run summary for server=${SERVER}..."
"$EVAL_PYTHON" -m os_llm_agent.cli export-summary \
  --server "$SERVER" \
  --jobs-dir "${REPO_ROOT}/jobs" \
  --out-dir "${REPO_ROOT}/results/exported"
log_info "Summary written to ${REPO_ROOT}/results/exported/${SERVER}/runs_index.json"

log_info "Exporting compact ATIF trajectories & FM1-FM6 diagnostics for server=${SERVER}..."
"$EVAL_PYTHON" -m os_llm_agent.cli export-atif \
  --server "$SERVER" \
  --jobs-dir "${REPO_ROOT}/jobs" \
  --out-dir "${REPO_ROOT}/results/exported" \
  --config-dir "${REPO_ROOT}/configs"
log_info "Compact ATIF archives written under ${REPO_ROOT}/results/exported/${SERVER}/"
