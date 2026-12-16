"""Tests for GPU architecture detection, vLLM command building, and readiness checks."""

from pathlib import Path

import httpx
import pytest

from os_llm_agent.utils.config_loader import load_model_registry, load_server_config
from os_llm_agent.utils.vllm_helper import (
    ReadyReport,
    build_vllm_command,
    detect_gpu_arch,
    has_nvlink,
    select_free_gpus,
    wait_vllm_ready,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def test_detect_gpu_arch_from_override_and_nvidia_smi(mocker, monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert detect_gpu_arch(override="sm89") == "sm89"

    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "9.0\n"
    assert detect_gpu_arch() == "sm90"
    assert "-i" not in mock_run.call_args.args[0]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    mock_run.return_value.stdout = "8.9\n"
    assert detect_gpu_arch() == "sm89"
    assert mock_run.call_args.args[0][-2:] == ["-i", "1"]

    mock_run.return_value.stdout = "8.6\n8.6\n"
    assert detect_gpu_arch() == "sm86"

    mock_run.return_value.stdout = "10.0\n"
    assert detect_gpu_arch() == "sm100"


def test_has_nvlink_ignores_legend_and_detects_real_nvlink(mocker, monkeypatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.returncode = 0

    pcie_topo = (
        "\tGPU0\tGPU1\tCPU Affinity\n"
        "GPU0\t X \tSYS\t0-31\n"
        "GPU1\tSYS\t X \t0-31\n\n"
        "Legend:\n\n"
        "  X    = Self\n"
        "  NV#  = Connection traversing a bonded set of # NVLinks\n"
    )
    mock_run.return_value.stdout = pcie_topo
    assert has_nvlink() is False

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    nvlink_topo = (
        "\tGPU0\tGPU1\tCPU Affinity\n"
        "GPU0\t X \tNV12\t0-31\n"
        "GPU1\tNV12\t X \t0-31\n\n"
        "Legend:\n"
        "  NV#  = Connection traversing a bonded set of # NVLinks\n"
    )
    mock_run.return_value.stdout = nvlink_topo
    assert has_nvlink() is True
    assert mock_run.call_args.args[0][-2:] == ["-i", "0,1"]


def test_build_vllm_cmd_h100_sm90_tp1() -> None:
    neptune = load_server_config("neptune", CONFIG_DIR)
    registry = load_model_registry(CONFIG_DIR)
    m1 = registry.models["M1_qwen4_35b_a3b"]

    cmd = build_vllm_command(
        server_cfg=neptune,
        model_spec=m1,
        gpu_arch="sm90",
        has_nvlink=False,
    )

    assert cmd[:3] == ["vllm", "serve", m1.hf_repo_fp8_or_native]
    assert "--tensor-parallel-size" in cmd
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "1"
    assert "--kv-cache-dtype" in cmd
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert "--calculate-kv-scales" not in cmd
    assert "--disable-custom-all-reduce" not in cmd
    assert "--served-model-name" in cmd
    assert cmd[cmd.index("--served-model-name") + 1] == m1.served_model_name

    m1_calc = m1.model_copy(update={"calculate_kv_scales": True})
    cmd_calc = build_vllm_command(
        server_cfg=neptune,
        model_spec=m1_calc,
        gpu_arch="sm90",
        has_nvlink=False,
    )
    assert "--calculate-kv-scales" in cmd_calc


def test_build_vllm_cmd_m4_fp8_kv_cache_unsafe() -> None:
    neptune = load_server_config("neptune", CONFIG_DIR)
    registry = load_model_registry(CONFIG_DIR)
    m4 = registry.models["M4_gpt_oss_120b"]

    cmd = build_vllm_command(
        server_cfg=neptune,
        model_spec=m4,
        gpu_arch="sm90",
        has_nvlink=False,
    )
    assert cmd[:3] == ["vllm", "serve", m4.hf_repo_fp8_or_native]
    assert "--kv-cache-dtype" not in cmd
    assert "--calculate-kv-scales" not in cmd


def test_build_vllm_cmd_ada_sm89_tp2_no_nvlink() -> None:
    saturn = load_server_config("saturn", CONFIG_DIR)
    registry = load_model_registry(CONFIG_DIR)
    m2 = registry.models["M2_qwen38_27b"]

    cmd = build_vllm_command(
        server_cfg=saturn,
        model_spec=m2,
        gpu_arch="sm89",
        has_nvlink=False,
    )

    assert cmd[:3] == ["vllm", "serve", m2.hf_repo_fp8_or_native]
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    assert "--kv-cache-dtype" in cmd
    assert "--disable-custom-all-reduce" in cmd
    assert "--reasoning-parser" in cmd
    assert cmd[cmd.index("--reasoning-parser") + 1] == "qwen3"


def test_build_vllm_cmd_ada_sm89_tp2_with_nvlink() -> None:
    saturn = load_server_config("saturn", CONFIG_DIR)
    registry = load_model_registry(CONFIG_DIR)
    m2 = registry.models["M2_qwen38_27b"]

    cmd = build_vllm_command(
        server_cfg=saturn,
        model_spec=m2,
        gpu_arch="sm89",
        has_nvlink=True,
    )

    assert "--disable-custom-all-reduce" not in cmd


def test_build_vllm_cmd_ampere_sm86_tp2_fallback_and_quantization() -> None:
    saturn = load_server_config("saturn", CONFIG_DIR)
    registry = load_model_registry(CONFIG_DIR)
    m6 = registry.models["M6_llama33_70b"]

    cmd = build_vllm_command(
        server_cfg=saturn,
        model_spec=m6,
        gpu_arch="sm86",
        has_nvlink=False,
    )

    assert cmd[:3] == ["vllm", "serve", m6.hf_repo_bf16_or_awq_fallback]
    assert "--kv-cache-dtype" not in cmd
    assert "--calculate-kv-scales" not in cmd
    assert "--disable-custom-all-reduce" in cmd
    assert "--quantization" in cmd
    assert cmd[cmd.index("--quantization") + 1] == m6.fallback_quantization


def test_wait_vllm_ready_happy_path() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b"}]})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"completion_tokens": 8},
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    report = wait_vllm_ready(
        base_url="http://127.0.0.1:8000",
        timeout_s=5.0,
        poll_interval_s=0.01,
        client=client,
    )

    assert isinstance(report, ReadyReport)
    assert report.served_model_id == "qwen4-35b-a3b"
    assert report.tokens_per_sec > 0


def test_wait_vllm_ready_retries_health_and_probe_then_succeeds() -> None:
    health_calls = {"count": 0}
    probe_calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            health_calls["count"] += 1
            if health_calls["count"] < 2:
                return httpx.Response(503)
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen38-27b"}]})
        if request.url.path == "/v1/chat/completions":
            probe_calls["count"] += 1
            if probe_calls["count"] == 1:
                return httpx.Response(503)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ready"}}],
                    "usage": {"completion_tokens": 4},
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    report = wait_vllm_ready(
        base_url="http://127.0.0.1:8000",
        timeout_s=5.0,
        poll_interval_s=0.01,
        client=client,
    )
    assert health_calls["count"] == 3
    assert probe_calls["count"] == 2
    assert report.served_model_id == "qwen38-27b"


def test_wait_vllm_ready_aborts_on_dead_pid_and_4xx(mocker) -> None:
    mocker.patch("os_llm_agent.utils.vllm_helper._is_pid_alive", return_value=False)
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503)))
    with pytest.raises(RuntimeError, match="exited prematurely"):
        wait_vllm_ready(
            base_url="http://127.0.0.1:8000",
            timeout_s=5.0,
            poll_interval_s=0.01,
            client=client,
            pid=99999,
        )

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "bad"}]})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(400, json={"error": "bad model"})
        return httpx.Response(404)

    client_4xx = httpx.Client(transport=httpx.MockTransport(bad_request_handler))
    with pytest.raises(httpx.HTTPStatusError):
        wait_vllm_ready(
            base_url="http://127.0.0.1:8000",
            timeout_s=5.0,
            poll_interval_s=0.01,
            client=client_4xx,
        )


def test_wait_vllm_ready_timeout_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(TimeoutError):
        wait_vllm_ready(
            base_url="http://127.0.0.1:8000",
            timeout_s=0.05,
            poll_interval_s=0.01,
            client=client,
        )


def test_select_free_gpus_auto_picks_clean_gpus_and_respects_requested() -> None:
    smi_4gpus = "0, 24000\n1, 18000\n2, 12\n3, 8\n"
    assert select_free_gpus(smi_4gpus, expected_gpus=2) == [2, 3]
    assert select_free_gpus(smi_4gpus, expected_gpus=1) == [3]

    with pytest.raises(RuntimeError, match="Need 3 free GPU"):
        select_free_gpus(smi_4gpus, expected_gpus=3)

    assert select_free_gpus("2, 12\n3, 8\n", expected_gpus=2, requested_devices="2,3") == [2, 3]
    with pytest.raises(RuntimeError, match="Requested GPU"):
        select_free_gpus("0, 24000\n2, 12\n", expected_gpus=2, requested_devices="0,2")
