"""Harbor CLI command builder and host concurrency calculation."""

from __future__ import annotations

import json
import math
from pathlib import Path

from os_llm_agent.utils.config_loader import (
    DEFAULT_CONFIG_DIR,
    ModelSpec,
    load_task_list,
)

SUITE_DATASETS: dict[str, str] = {
    "smoke": "terminal-bench/terminal-bench-2-1",
    "tb41_cpu": "terminal-bench/terminal-bench@4.1.0",
    "tb21_full": "terminal-bench/terminal-bench-2-1",
    "tb21_dev30": "terminal-bench/terminal-bench-2-1",
}


def compute_n_concurrent(
    avail_ram_gb: float, min_c: int = 1, max_c: int = 4
) -> int:
    """Compute safe Harbor container concurrency from available host RAM."""
    raw = math.floor(avail_ram_gb / 20.0)
    return max(min_c, min(max_c, raw))


def _qualify_task_pattern(task: str) -> str:
    """Normalize bare task names to match Harbor's `org/task` identifiers."""
    return task if "/" in task else f"*/{task}"


def build_harbor_command(
    suite: str,
    agent: str,
    model_spec: ModelSpec,
    thinking: str,
    k: int,
    n_concurrent: int,
    run_id: str,
    jobs_dir: str = "jobs",
    config_dir: Path = DEFAULT_CONFIG_DIR,
) -> list[str]:
    """Build `harbor run` CLI arguments for a benchmark suite and model."""
    if suite not in SUITE_DATASETS:
        raise ValueError(f"Unsupported benchmark suite: {suite!r}")

    cmd = [
        "harbor",
        "run",
        "-d",
        SUITE_DATASETS[suite],
        "-e",
        "docker",
        "-a",
        agent,
        "-m",
        f"openai/{model_spec.served_model_name}",
        "--n-concurrent",
        str(n_concurrent),
        "-k",
        str(k),
        "--jobs-dir",
        jobs_dir,
        "--job-name",
        run_id,
    ]

    benchmarks_dir = config_dir / "benchmarks"
    if suite == "tb41_cpu":
        for task in load_task_list(benchmarks_dir / "tb41_gpu_excluded.txt"):
            cmd.extend(["-x", _qualify_task_pattern(task)])
        # Cap TB 4.1's 8h (28800s) default agent timeout to a 3h safety backstop.
        cmd.extend(["--agent-timeout-multiplier", "0.375"])
    elif suite == "smoke":
        for task in load_task_list(benchmarks_dir / "tb41_smoke3.txt"):
            cmd.extend(["-i", _qualify_task_pattern(task)])
    elif suite == "tb21_dev30":
        for task in load_task_list(benchmarks_dir / "tb21_dev30.txt"):
            cmd.extend(["-i", _qualify_task_pattern(task)])

    if agent == "terminus-2":
        temp = (
            model_spec.recommended_temp_thinking
            if thinking == "on"
            else model_spec.recommended_temp_non_thinking
        )
        cmd.extend(["--ak", f"temperature={temp}"])

        llm_call_kwargs: dict = {"top_p": model_spec.top_p}
        if model_spec.supports_thinking_toggle and thinking in ("on", "off"):
            llm_call_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": thinking == "on"}
            }
        serialized = json.dumps(llm_call_kwargs, separators=(",", ":"))
        cmd.extend(["--ak", f"llm_call_kwargs={serialized}"])

        # LiteLLM estimates token counts with a generic OpenAI tokenizer that
        # undercounts Qwen/GLM tokens by ~10-15% (plus chat-template overhead).
        # Reserve a 20% headroom on the reported context limit and trigger
        # proactive summarization early enough that thinking + summary fit.
        safe_ctx_limit = int(model_spec.max_model_len * 0.80)
        proactive_threshold = 14000 if model_spec.max_model_len >= 65536 else 8000
        model_info = json.dumps(
            {
                "max_input_tokens": safe_ctx_limit,
                "max_tokens": safe_ctx_limit,
                "litellm_provider": "openai",
            },
            separators=(",", ":"),
        )
        cmd.extend(["--ak", f"model_info={model_info}"])
        cmd.extend(["--ak", f"proactive_summarization_threshold={proactive_threshold}"])
        # Cap turns at 80 (Harbor defaults to 1e6) so looped runs stop cleanly.
        cmd.extend(["--ak", "max_turns=80", "--ak", "suppress_max_turns_warning=true"])

    return cmd
