# AGENTS.md

Instructions for AI coding agents working in **OS-LLM-Agent** — a controlled empirical study and agentic enhancement framework for mid-to-large open-source LLMs (27B–120B) on **Terminal-Bench 4.1 & 2.1** (`Harbor` + `vLLM`).

## Workflow Model (Windows Dev -> Linux GPU Servers)

- **Local machine (Windows):** Write code, edit YAML configs, run unit tests (`pytest`), validate configs, and generate paper tables/plots from synced summaries.
- **Remote GPU servers (Linux Bash over SSH, no IDE):** Pull changes and run 1-click Bash pipelines inside `tmux`:
  - `neptune`: `1x NVIDIA H100` (`sm90`, `TP=1`, native FP8/MXFP4).
  - `saturn`: `2x NVIDIA 6000` (`sm89`/`sm86`, `TP=2`, BF16 / AWQ-INT4).

## Tech Stack & Environments

- **Python:** `>=3.11`, packaged via `pyproject.toml` (`setuptools`, src-layout at `src/os_llm_agent`).
- **Core libraries:** `pydantic>=2.0`, `pyyaml>=6.0`, `httpx>=0.27`, `rich>=13.0`; dev/test: `pytest>=8.0`, `pytest-mock>=3.14`.
- **Shell:** Bash (`set -euo pipefail`) on Linux servers; PowerShell on Windows local dev.
- **Virtual environments:**
  - `.venv-dev` — local Windows development & test environment.
  - `.venv-vllm` & `.venv-eval` — remote Linux server environments (provisioned by `scripts/steps/00_bootstrap.sh`).

## Repository Map

- `src/os_llm_agent/` — Python control plane (`cli.py` + `utils/`). Planned Sprint 2 & 4 packages: `analysis/` and `agents/`.
- `scripts/` — 1-click entrypoints (`run_neptune.sh`, `run_saturn.sh`), shared helpers (`lib/common.sh`), and modular step scripts (`steps/00_bootstrap.sh` .. `05_export_sync.sh`).
- `configs/` — Server configs (`servers/`), model specs (`models/model_registry.yaml`), benchmark task lists (`benchmarks/`), and leaderboard references (`baselines/`).
- `tests/` — `pytest` unit test suite (must stay fast and runnable on Windows without GPUs/Docker).
- `results/exported/` & `results/summary/` — Git-tracked compact `.jsonl.gz`/`.csv`/LaTeX/PDF outputs synced from servers.
- `docs/plan/` — Authoritative research & sprint specifications (written in Vietnamese). **Read `docs/plan/IMPLEMENTATION_PLAN.md` and the relevant `docs/plan/sprint_*.md` before implementing Sprint 2–5 features.**

## Key Commands

### Local Development (Windows / `.venv-dev`)

```powershell
# Editable install with dev dependencies
.venv-dev\Scripts\pip.exe install -e ".[dev]"

# Run full unit test suite
.venv-dev\Scripts\pytest.exe -q

# Run a single test file
.venv-dev\Scripts\pytest.exe tests\test_config_loader.py -q

# Validate all YAML/TXT configs against Pydantic schemas
.venv-dev\Scripts\os-llm-agent.exe validate-configs
```

### Remote GPU Servers (Linux SSH + `tmux` only)

```bash
# One-time server setup
bash scripts/steps/00_bootstrap.sh

# Run smoke test or Phase 1 pipeline
bash scripts/run_neptune.sh --mode smoke
bash scripts/run_neptune.sh --mode phase1
bash scripts/run_saturn.sh --mode smoke
bash scripts/run_saturn.sh --mode phase1
```

## Verification Workflow

Before finishing any code or configuration change, **both** checks must pass cleanly:

1. `.venv-dev\Scripts\pytest.exe -q`
2. `.venv-dev\Scripts\os-llm-agent.exe validate-configs`

- Add or update unit tests in `tests/` whenever adding or modifying CLI subcommands, config schemas, helper functions, or Bash pipeline wiring.

## Coding Conventions

- **Python:** Use `from __future__ import annotations`, explicit type hints, and Pydantic v2 models for config validation. Keep `os-llm-agent` CLI outputs script-friendly (`--format shell|json` where applicable).
- **Bash:** Start scripts with `#!/usr/bin/env bash` and `set -euo pipefail`, source `scripts/lib/common.sh`, and delegate YAML parsing / command building to `os-llm-agent` instead of ad-hoc `jq`/`awk`.
- **Line endings:** Always preserve LF (`\n`, never CRLF) for `*.sh`, `*.yaml`, `*.yml`, and `*.txt` (enforced by `.gitattributes`).

## Boundaries & Guardrails

### Always
- Keep `src/` and `tests/` runnable on Windows without requiring CUDA, vLLM, or Docker.
- Consult `docs/plan/sprint_*.md` before building planned modules (`analysis/`, `agents/`, paper tables/plots) so CLI flags and schemas match the spec.

### Ask First
- Before modifying frozen benchmark task lists (`configs/benchmarks/*.txt`) or reference baselines (`configs/baselines/`).
- Before adding new dependencies to `pyproject.toml`.
- Before changing YAML config schemas or existing public `os-llm-agent` CLI subcommands/flags.
- Before editing research/sprint plans in `docs/plan/*.md`.

### Never
- Never commit secrets or heavy/raw artifacts (`.env`, `jobs/`, `logs/`, `results/raw/`, model weights, `.tar*`). Only compact synced outputs under `results/exported/` and `results/summary/` belong in Git.
- Never run real GPU, `vLLM`, or `Harbor` execution commands locally on Windows.
- Never write CRLF line endings into `*.sh`, `*.yaml`, `*.yml`, or `*.txt`.
