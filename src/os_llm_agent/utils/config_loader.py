"""Configuration loading and Pydantic validation for servers, models, and benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


class JobSpec(BaseModel):
    """Single Harbor evaluation job inside a server execution mode."""

    job_id: str
    model_key: str
    suite: Literal["smoke", "tb41_cpu", "tb21_full", "tb21_dev30"]
    agent: Literal["terminus-2", "mini-swe-agent", "custom"]
    thinking: Literal["on", "off", "default"] = "default"
    k: int = Field(ge=1, le=10)


class ServerConfig(BaseModel):
    """Hardware and execution queue definition for a GPU server."""

    server_name: str
    gpu_count: int = Field(ge=1)
    tensor_parallel_size: int = Field(ge=1)
    gpu_memory_utilization: float = Field(ge=0.5, le=0.98)
    vllm_port: int = Field(default=8000, ge=1, le=65535)
    default_models_queue: list[str] = Field(default_factory=list)
    modes: dict[str, list[JobSpec]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_tp_within_gpu_count(self) -> ServerConfig:
        if self.tensor_parallel_size > self.gpu_count:
            raise ValueError(
                f"tensor_parallel_size ({self.tensor_parallel_size}) "
                f"cannot exceed gpu_count ({self.gpu_count})"
            )
        return self


class ModelSpec(BaseModel):
    """Model registry entry supporting hardware-aware checkpoint selection."""

    hf_repo_fp8_or_native: str
    hf_repo_bf16_or_awq_fallback: str
    served_model_name: str
    max_model_len: int = Field(ge=4096)
    supports_thinking_toggle: bool = False
    recommended_temp_thinking: float = Field(default=0.6, ge=0.0, le=2.0)
    recommended_temp_non_thinking: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    gated: bool = False
    fp8_kv_cache_safe: bool = True
    calculate_kv_scales: bool = False
    fallback_quantization: str | None = None
    extra_vllm_args: list[str] = Field(default_factory=list)


class ModelRegistry(BaseModel):
    """Collection of all registered models keyed by short ID (M1..M6)."""

    models: dict[str, ModelSpec]


class LeaderboardEntry(BaseModel):
    """Single published benchmark entry from tbench.ai."""

    name: str
    agent: str
    pass_at_1: float
    category: str


class BenchmarkLeaderboard(BaseModel):
    """Benchmark metadata and published reference scores."""

    dataset: str
    total_tasks: int
    cpu_only_tasks: int | None = None
    baselines: list[LeaderboardEntry]


class LeaderboardConfig(BaseModel):
    """Top-level official leaderboard configuration."""

    benchmarks: dict[str, BenchmarkLeaderboard]


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_server_config(
    server_name: str, config_dir: Path = DEFAULT_CONFIG_DIR
) -> ServerConfig:
    """Load and validate a server YAML configuration."""
    return ServerConfig.model_validate(
        _read_yaml(config_dir / "servers" / f"{server_name}.yaml")
    )


def load_model_registry(config_dir: Path = DEFAULT_CONFIG_DIR) -> ModelRegistry:
    """Load and validate the model registry YAML."""
    return ModelRegistry.model_validate(
        _read_yaml(config_dir / "models" / "model_registry.yaml")
    )


def load_leaderboard(config_dir: Path = DEFAULT_CONFIG_DIR) -> LeaderboardConfig:
    """Load and validate published leaderboard baselines."""
    return LeaderboardConfig.model_validate(
        _read_yaml(config_dir / "baselines" / "official_leaderboard.yaml")
    )


def load_task_list(path: Path) -> list[str]:
    """Read newline-delimited task IDs, skipping blank lines and `#` comments."""
    if not path.exists():
        raise FileNotFoundError(f"Task list file not found: {path}")
    tasks: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tasks.append(line)
    return tasks


def validate_all_configs(config_dir: Path = DEFAULT_CONFIG_DIR) -> None:
    """Cross-validate all server configs against the model registry."""
    registry = load_model_registry(config_dir)
    known_models = set(registry.models.keys())

    servers_dir = config_dir / "servers"
    server_files = sorted(servers_dir.glob("*.yaml"))
    if not server_files:
        raise ValueError(f"No server configs found in {servers_dir}")

    for server_file in server_files:
        server = load_server_config(server_file.stem, config_dir)
        for model_key in server.default_models_queue:
            if model_key not in known_models:
                raise ValueError(
                    f"Server '{server.server_name}' references unknown model "
                    f"'{model_key}' in default_models_queue"
                )
        for mode_name, jobs in server.modes.items():
            for job in jobs:
                if job.model_key not in known_models:
                    raise ValueError(
                        f"Server '{server.server_name}' mode '{mode_name}' "
                        f"job '{job.job_id}' references unknown model '{job.model_key}'"
                    )

    leaderboard_path = config_dir / "baselines" / "official_leaderboard.yaml"
    if leaderboard_path.exists():
        load_leaderboard(config_dir)

    benchmarks_dir = config_dir / "benchmarks"
    if benchmarks_dir.exists():
        for fname in ("tb41_gpu_excluded.txt", "tb41_smoke3.txt", "tb21_dev30.txt"):
            fpath = benchmarks_dir / fname
            if not fpath.exists() or not load_task_list(fpath):
                raise ValueError(f"Missing or empty benchmark task list: {fpath}")
