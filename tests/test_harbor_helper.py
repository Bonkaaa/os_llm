"""Tests for Harbor command building and concurrency calculations."""

import json
from pathlib import Path

import pytest

from os_llm_agent.utils.config_loader import load_model_registry, load_task_list
from os_llm_agent.utils.harbor_helper import build_harbor_command, compute_n_concurrent

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _extract_ak(cmd: list[str]) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for i, tok in enumerate(cmd):
        if tok == "--ak":
            k, v = cmd[i + 1].split("=", 1)
            pairs[k] = v
    return pairs


@pytest.mark.parametrize(
    ("avail_ram_gb", "expected"),
    [
        (16.0, 1),
        (40.0, 2),
        (64.0, 3),
        (128.0, 4),
        (256.0, 4),
    ],
)
def test_compute_n_concurrent_bounds(avail_ram_gb: float, expected: int) -> None:
    assert compute_n_concurrent(avail_ram_gb) == expected


def test_build_harbor_cmd_tb41_cpu_with_exclusions_and_terminus_kwargs() -> None:
    registry = load_model_registry(CONFIG_DIR)
    m1 = registry.models["M1_qwen4_35b_a3b"]
    excluded = load_task_list(CONFIG_DIR / "benchmarks" / "tb41_gpu_excluded.txt")

    cmd = build_harbor_command(
        suite="tb41_cpu",
        agent="terminus-2",
        model_spec=m1,
        thinking="on",
        k=3,
        n_concurrent=4,
        run_id="neptune_tb41_cpu_terminus-2_M1_think-on_k3",
        jobs_dir="jobs",
        config_dir=CONFIG_DIR,
    )

    assert cmd[:2] == ["harbor", "run"]
    assert cmd[cmd.index("-d") + 1] == "terminal-bench/terminal-bench@4.1.0"
    assert cmd[cmd.index("-e") + 1] == "docker"
    assert cmd[cmd.index("-a") + 1] == "terminus-2"
    assert cmd[cmd.index("-m") + 1] == f"openai/{m1.served_model_name}"
    assert cmd[cmd.index("--n-concurrent") + 1] == "4"
    assert cmd[cmd.index("-k") + 1] == "3"
    assert cmd[cmd.index("--jobs-dir") + 1] == "jobs"
    assert cmd[cmd.index("--job-name") + 1] == "neptune_tb41_cpu_terminus-2_M1_think-on_k3"

    x_values = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-x"]
    assert x_values == [f"*/{t}" for t in excluded]
    assert "*/jax-speedrun-gpu" in x_values
    assert "*/fp8-rmsnorm-gemm" in x_values
    assert "*/math-eval-grader" in x_values
    assert cmd[cmd.index("--agent-timeout-multiplier") + 1] == "0.375"

    aks = _extract_ak(cmd)
    assert "extra_body" not in aks
    assert aks["temperature"] == str(m1.recommended_temp_thinking)
    llm_kwargs = json.loads(aks["llm_call_kwargs"])
    assert llm_kwargs["top_p"] == m1.top_p
    assert llm_kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    model_info = json.loads(aks["model_info"])
    assert model_info["max_input_tokens"] == int(m1.max_model_len * 0.80)
    assert model_info["max_tokens"] == int(m1.max_model_len * 0.80)
    assert "max_output_tokens" not in model_info
    assert aks["proactive_summarization_threshold"] == "14000"
    assert aks["max_turns"] == "80"
    assert aks["suppress_max_turns_warning"] == "true"


def test_build_harbor_cmd_smoke_dev30_and_mini_swe_agent() -> None:
    registry = load_model_registry(CONFIG_DIR)
    m2 = registry.models["M2_qwen38_27b"]
    m6 = registry.models["M6_llama33_70b"]

    smoke_tasks = load_task_list(CONFIG_DIR / "benchmarks" / "tb41_smoke3.txt")
    assert len(smoke_tasks) == 3
    smoke_cmd = build_harbor_command(
        suite="smoke",
        agent="terminus-2",
        model_spec=m2,
        thinking="off",
        k=1,
        n_concurrent=2,
        run_id="smoke_run",
        config_dir=CONFIG_DIR,
    )
    i_smoke = [smoke_cmd[i + 1] for i, tok in enumerate(smoke_cmd) if tok == "-i"]
    assert i_smoke == [f"*/{t}" for t in smoke_tasks]
    assert "-t" not in smoke_cmd
    assert "--agent-timeout-multiplier" not in smoke_cmd
    aks_off = _extract_ak(smoke_cmd)
    assert aks_off["max_turns"] == "80"
    assert aks_off["temperature"] == str(m2.recommended_temp_non_thinking)
    assert json.loads(aks_off["llm_call_kwargs"])["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }

    dev30_tasks = load_task_list(CONFIG_DIR / "benchmarks" / "tb21_dev30.txt")
    assert len(dev30_tasks) == 30
    dev30_cmd = build_harbor_command(
        suite="tb21_dev30",
        agent="terminus-2",
        model_spec=m6,
        thinking="on",
        k=1,
        n_concurrent=2,
        run_id="dev30_run",
        config_dir=CONFIG_DIR,
    )
    assert dev30_cmd[dev30_cmd.index("-d") + 1] == "terminal-bench/terminal-bench-2-1"
    i_dev30 = [dev30_cmd[i + 1] for i, tok in enumerate(dev30_cmd) if tok == "-i"]
    assert len(i_dev30) == 30
    assert i_dev30[0].startswith("*/")
    aks_m6 = _extract_ak(dev30_cmd)
    assert "extra_body" not in json.loads(aks_m6["llm_call_kwargs"])

    mini_cmd = build_harbor_command(
        suite="tb21_full",
        agent="mini-swe-agent",
        model_spec=m2,
        thinking="on",
        k=3,
        n_concurrent=2,
        run_id="mini_run",
        config_dir=CONFIG_DIR,
    )
    assert mini_cmd[mini_cmd.index("-d") + 1] == "terminal-bench/terminal-bench-2-1"
    assert "-i" not in mini_cmd
    assert "-t" not in mini_cmd
    assert "-x" not in mini_cmd
    assert "--agent-timeout-multiplier" not in mini_cmd
    assert "--ak" not in mini_cmd
