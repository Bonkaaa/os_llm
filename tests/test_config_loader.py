"""Tests for YAML config loading and Pydantic validation."""

from pathlib import Path

import pytest
import yaml

from os_llm_agent.utils.config_loader import (
    load_leaderboard,
    load_model_registry,
    load_server_config,
    load_task_list,
    validate_all_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def test_load_real_configs_valid() -> None:
    neptune = load_server_config("neptune", CONFIG_DIR)
    saturn = load_server_config("saturn", CONFIG_DIR)
    registry = load_model_registry(CONFIG_DIR)
    leaderboard = load_leaderboard(CONFIG_DIR)

    assert neptune.server_name == "neptune"
    assert neptune.gpu_count == 1
    assert neptune.tensor_parallel_size == 1
    assert saturn.server_name == "saturn"
    assert saturn.gpu_count == 2
    assert saturn.tensor_parallel_size == 2
    assert len(registry.models) == 6
    assert "tb41" in leaderboard.benchmarks
    assert "tb21" in leaderboard.benchmarks

    validate_all_configs(CONFIG_DIR)


def test_reject_tp_greater_than_gpu_count(tmp_path: Path) -> None:
    servers_dir = tmp_path / "servers"
    servers_dir.mkdir(parents=True)
    bad_cfg = {
        "server_name": "bad",
        "gpu_count": 1,
        "tensor_parallel_size": 2,
        "gpu_memory_utilization": 0.90,
        "vllm_port": 8000,
        "default_models_queue": ["M1_qwen4_35b_a3b"],
        "modes": {
            "smoke": [
                {
                    "job_id": "smoke",
                    "model_key": "M1_qwen4_35b_a3b",
                    "suite": "smoke",
                    "agent": "terminus-2",
                    "thinking": "on",
                    "k": 1,
                }
            ]
        },
    }
    (servers_dir / "bad.yaml").write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="tensor_parallel_size"):
        load_server_config("bad", tmp_path)


def test_reject_gpu_memory_utilization_out_of_range(tmp_path: Path) -> None:
    servers_dir = tmp_path / "servers"
    servers_dir.mkdir(parents=True)
    bad_cfg = {
        "server_name": "bad_mem",
        "gpu_count": 1,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.995,
        "vllm_port": 8000,
        "default_models_queue": ["M1_qwen4_35b_a3b"],
        "modes": {},
    }
    (servers_dir / "bad_mem.yaml").write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        load_server_config("bad_mem", tmp_path)


def test_reject_unknown_model_key_in_queue(tmp_path: Path) -> None:
    (tmp_path / "servers").mkdir()
    (tmp_path / "models").mkdir()

    server_cfg = {
        "server_name": "neptune",
        "gpu_count": 1,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.92,
        "vllm_port": 8000,
        "default_models_queue": ["NON_EXISTENT_MODEL"],
        "modes": {},
    }
    registry_cfg = {
        "models": {
            "M1_qwen4_35b_a3b": {
                "hf_repo_fp8_or_native": "Qwen/Qwen4-35B-A3B-FP8",
                "hf_repo_bf16_or_awq_fallback": "Qwen/Qwen4-35B-A3B",
                "served_model_name": "qwen4-35b-a3b",
                "max_model_len": 65536,
                "supports_thinking_toggle": True,
                "recommended_temp_thinking": 0.6,
                "recommended_temp_non_thinking": 0.2,
                "top_p": 0.95,
                "gated": False,
                "fp8_kv_cache_safe": True,
                "fallback_quantization": None,
                "extra_vllm_args": [],
            }
        }
    }
    (tmp_path / "servers" / "neptune.yaml").write_text(
        yaml.safe_dump(server_cfg), encoding="utf-8"
    )
    (tmp_path / "models" / "model_registry.yaml").write_text(
        yaml.safe_dump(registry_cfg), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="NON_EXISTENT_MODEL"):
        validate_all_configs(tmp_path)


def test_load_task_list_strips_comments_and_blanks(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.txt"
    task_file.write_text(
        "# Header comment\n"
        "\n"
        "  task-alpha  \n"
        "   # inline full-line comment\n"
        "task-beta\n"
        "\n",
        encoding="utf-8",
    )
    assert load_task_list(task_file) == ["task-alpha", "task-beta"]
