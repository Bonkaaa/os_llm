"""vLLM GPU architecture detection, command building, and readiness probing."""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass

import httpx

from os_llm_agent.utils.config_loader import ModelSpec, ServerConfig

FP8_NATIVE_ARCHES = {"sm89", "sm90", "sm100"}


@dataclass(frozen=True)
class ReadyReport:
    """Result from a successful vLLM health and smoke generation check."""

    served_model_id: str
    tokens_per_sec: float


def _normalize_compute_cap(cap_str: str) -> str:
    cleaned = cap_str.strip()
    if cleaned.startswith("sm"):
        return cleaned
    if "." in cleaned:
        major, minor = cleaned.split(".", 1)
        return f"sm{major}{minor}"
    raise ValueError(f"Unrecognized GPU compute capability format: {cap_str!r}")


def _nvidia_smi_visible_args() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    return ["-i", visible] if visible else []


def parse_gpu_memory_csv(smi_output: str) -> list[tuple[int, int]]:
    """Parse `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits` output."""
    gpus: list[tuple[int, int]] = []
    for line in smi_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 2:
            raise ValueError(f"Unexpected nvidia-smi GPU memory line: {line!r}")
        gpus.append((int(parts[0]), int(float(parts[1]))))
    return gpus


def select_free_gpus(
    smi_output: str,
    expected_gpus: int,
    max_used_mb: int = 2048,
    requested_devices: str | None = None,
) -> list[int]:
    """Validate requested GPUs or auto-select `expected_gpus` clean GPUs."""
    gpus = parse_gpu_memory_csv(smi_output)
    if len(gpus) < expected_gpus:
        raise RuntimeError(
            f"Expected at least {expected_gpus} GPU(s), detected {len(gpus)}."
        )

    if requested_devices and requested_devices.strip():
        busy = [(idx, used) for idx, used in gpus if used > max_used_mb]
        if busy:
            detail = ", ".join(f"GPU {idx}: {used} MiB" for idx, used in busy)
            raise RuntimeError(
                f"Requested GPU(s) ({requested_devices}) exceed {max_used_mb} MiB in use: {detail}"
            )
        return [idx for idx, _ in gpus[:expected_gpus]]

    free = [(idx, used) for idx, used in gpus if used <= max_used_mb]
    if len(free) < expected_gpus:
        detail = ", ".join(f"GPU {idx}: {used} MiB" for idx, used in gpus)
        raise RuntimeError(
            f"Need {expected_gpus} free GPU(s) (<= {max_used_mb} MiB), "
            f"found only {len(free)} free ({detail})."
        )

    # Pick the least-used GPUs first, then preserve ascending hardware index order.
    chosen = sorted(free, key=lambda item: (item[1], item[0]))[:expected_gpus]
    return sorted(idx for idx, _ in chosen)


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def detect_gpu_arch(override: str | None = None) -> str:
    """Detect GPU architecture (`sm86`, `sm89`, `sm90`, etc.) via `nvidia-smi`."""
    if override:
        return _normalize_compute_cap(override)

    cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    cmd.extend(_nvidia_smi_visible_args())
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"Failed to query GPU compute capability via nvidia-smi: {proc.stderr.strip()}"
        )

    first_line = proc.stdout.strip().splitlines()[0]
    return _normalize_compute_cap(first_line)


def has_nvlink() -> bool:
    """Return True if `nvidia-smi topo -m` matrix rows contain an NVLink (`NV#`) link."""
    cmd = ["nvidia-smi", "topo", "-m"]
    cmd.extend(_nvidia_smi_visible_args())
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return False

    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Legend"):
            break
        if re.match(r"^GPU\d+\b", stripped):
            cells = stripped.split()[1:]
            if any(re.fullmatch(r"NV\d+", cell.upper()) for cell in cells):
                return True
    return False


def build_vllm_command(
    server_cfg: ServerConfig,
    model_spec: ModelSpec,
    gpu_arch: str,
    has_nvlink: bool = False,
    host: str = "0.0.0.0",
    port: int | None = None,
) -> list[str]:
    """Build hardware-aware `vllm serve` argument list."""
    arch = _normalize_compute_cap(gpu_arch)
    supports_fp8 = arch in FP8_NATIVE_ARCHES

    if supports_fp8:
        repo = model_spec.hf_repo_fp8_or_native
    else:
        repo = model_spec.hf_repo_bf16_or_awq_fallback

    effective_port = port if port is not None else server_cfg.vllm_port
    cmd = [
        "vllm",
        "serve",
        repo,
        "--tensor-parallel-size",
        str(server_cfg.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(server_cfg.gpu_memory_utilization),
        "--max-model-len",
        str(model_spec.max_model_len),
        "--host",
        host,
        "--port",
        str(effective_port),
        "--served-model-name",
        model_spec.served_model_name,
    ]

    if supports_fp8 and model_spec.fp8_kv_cache_safe:
        cmd.extend(["--kv-cache-dtype", "fp8"])
        if model_spec.calculate_kv_scales:
            cmd.append("--calculate-kv-scales")
    elif not supports_fp8 and model_spec.fallback_quantization:
        cmd.extend(["--quantization", model_spec.fallback_quantization])

    if server_cfg.tensor_parallel_size > 1 and not has_nvlink:
        cmd.append("--disable-custom-all-reduce")

    if model_spec.extra_vllm_args:
        cmd.extend(model_spec.extra_vllm_args)

    return cmd


def wait_vllm_ready(
    base_url: str,
    timeout_s: float = 900.0,
    poll_interval_s: float = 2.0,
    client: httpx.Client | None = None,
    pid: int | None = None,
    probe_timeout_s: float = 60.0,
) -> ReadyReport:
    """Poll vLLM `/health`, `/v1/models`, and run a short completion probe."""
    base = base_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    own_client = client is None
    http = client or httpx.Client(timeout=probe_timeout_s)

    try:
        while True:
            if pid is not None and not _is_pid_alive(pid):
                raise RuntimeError(f"vLLM process (PID={pid}) exited prematurely")

            try:
                health = http.get(f"{base}/health")
                if health.status_code == 200:
                    models_resp = http.get(f"{base}/v1/models")
                    if models_resp.status_code == 200:
                        models_data = models_resp.json().get("data", [])
                        if models_data:
                            served_id = models_data[0]["id"]
                            t0 = time.perf_counter()
                            probe = http.post(
                                f"{base}/v1/chat/completions",
                                json={
                                    "model": served_id,
                                    "messages": [{"role": "user", "content": "Reply with OK."}],
                                    "max_tokens": 16,
                                    "temperature": 0.0,
                                },
                                timeout=probe_timeout_s,
                            )
                            if 400 <= probe.status_code < 500:
                                probe.raise_for_status()
                            if probe.status_code == 200:
                                elapsed = max(time.perf_counter() - t0, 1e-6)
                                completion_tokens = (
                                    probe.json()
                                    .get("usage", {})
                                    .get("completion_tokens", 1)
                                )
                                tokens_per_sec = round(
                                    max(int(completion_tokens), 1) / elapsed, 2
                                )
                                return ReadyReport(
                                    served_model_id=served_id,
                                    tokens_per_sec=tokens_per_sec,
                                )
            except httpx.HTTPStatusError:
                raise
            except httpx.HTTPError:
                pass

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"vLLM server at {base} did not become ready within {timeout_s}s"
                )
            time.sleep(poll_interval_s)
    finally:
        if own_client:
            http.close()
