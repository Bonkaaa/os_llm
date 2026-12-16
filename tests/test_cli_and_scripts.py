"""Tests for CLI subcommands, Sprint 1 summary exporter, and Bash script hygiene."""

import json
from pathlib import Path

import pytest

from os_llm_agent.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_validate_configs(capsys) -> None:
    rc = main(["validate-configs", "--config-dir", str(REPO_ROOT / "configs")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "valid" in out.lower()


def test_cli_unknown_model_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown model key"):
        main(
            [
                "model-info",
                "--config-dir",
                str(REPO_ROOT / "configs"),
                "--model",
                "DOES_NOT_EXIST",
            ]
        )


def test_cli_build_vllm_and_harbor_cmd_json(capsys) -> None:
    rc = main(
        [
            "build-vllm-cmd",
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--server",
            "neptune",
            "--model",
            "M1_qwen4_35b_a3b",
            "--gpu-arch",
            "sm90",
            "--no-nvlink",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    vllm_cmd = json.loads(capsys.readouterr().out)
    assert vllm_cmd[:2] == ["vllm", "serve"]

    rc2 = main(
        [
            "build-harbor-cmd",
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--server",
            "neptune",
            "--model",
            "M1_qwen4_35b_a3b",
            "--suite",
            "tb41_cpu",
            "--agent",
            "terminus-2",
            "--thinking",
            "on",
            "--k",
            "3",
            "--n-concurrent",
            "4",
            "--run-id",
            "test_run",
            "--format",
            "json",
        ]
    )
    assert rc2 == 0
    harbor_cmd = json.loads(capsys.readouterr().out)
    assert harbor_cmd[:2] == ["harbor", "run"]


def test_cli_list_queue_and_only_model_filter(capsys) -> None:
    rc = main(
        [
            "list-queue",
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--server",
            "neptune",
            "--mode",
            "phase1",
        ]
    )
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    assert len(lines) >= 4

    rc2 = main(
        [
            "list-queue",
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--server",
            "saturn",
            "--mode",
            "phase1",
            "--only-model",
            "M2_qwen38_27b",
        ]
    )
    assert rc2 == 0
    filtered = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    assert len(filtered) >= 2
    assert all("M2_qwen38_27b" in ln for ln in filtered)


def test_cli_compute_concurrency(capsys) -> None:
    rc = main(["compute-concurrency", "--avail-ram-gb", "96"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "4"


def test_cli_export_summary_harbor_schema_and_corrupt_json(tmp_path: Path, capsys) -> None:
    jobs_dir = tmp_path / "jobs"
    run_dir = jobs_dir / "neptune_smoke_terminus-2_M1_qwen4_35b_a3b_think-on_k1"
    run_dir.mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "server": "neptune",
                "model_key": "M1_qwen4_35b_a3b",
                "suite": "smoke",
                "agent": "terminus-2",
                "thinking": "on",
                "k": 1,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "stats": {
                    "evals": {
                        "terminus-2__qwen4-35b-a3b": {
                            "metrics": [{"mean": 0.3333}]
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    corrupt_dir = jobs_dir / "neptune_corrupt_run"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "run_manifest.json").write_text(
        json.dumps({"run_id": corrupt_dir.name, "server": "neptune"}),
        encoding="utf-8",
    )
    (corrupt_dir / "result.json").write_text("{truncated", encoding="utf-8")

    out_dir = tmp_path / "results" / "exported"
    rc = main(
        [
            "export-summary",
            "--server",
            "neptune",
            "--jobs-dir",
            str(jobs_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "33.33%" in stdout
    assert "CORRUPT" in stdout

    index_path = out_dir / "neptune" / "runs_index.json"
    assert index_path.exists()
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert data["server"] == "neptune"
    assert len(data["runs"]) == 2
    by_id = {r["run_id"]: r for r in data["runs"]}
    assert by_id[run_dir.name]["score"] == pytest.approx(0.3333)
    assert by_id[corrupt_dir.name]["corrupt_result"] is True


def test_bash_scripts_hygiene_and_lf_line_endings() -> None:
    expected_scripts = [
        REPO_ROOT / "scripts" / "lib" / "common.sh",
        REPO_ROOT / "scripts" / "steps" / "00_bootstrap.sh",
        REPO_ROOT / "scripts" / "steps" / "01_preflight.sh",
        REPO_ROOT / "scripts" / "steps" / "02_start_vllm.sh",
        REPO_ROOT / "scripts" / "steps" / "03_run_harbor.sh",
        REPO_ROOT / "scripts" / "steps" / "04_stop_vllm.sh",
        REPO_ROOT / "scripts" / "steps" / "05_export_sync.sh",
        REPO_ROOT / "scripts" / "run_neptune.sh",
        REPO_ROOT / "scripts" / "run_saturn.sh",
    ]
    for path in expected_scripts:
        assert path.exists(), f"Missing bash script: {path}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {path}"
        text = raw.decode("utf-8")
        if path.name != "common.sh":
            assert text.startswith("#!/usr/bin/env bash\n"), f"Bad shebang in {path}"
            assert "set -euo pipefail" in text, f"Missing strict mode in {path}"


def test_cli_export_atif_and_human_audit(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    run_dir = jobs_dir / "neptune_smoke_terminus-2_M1_qwen4_35b_a3b_think-on_k1"
    trial_dir = run_dir / "regex-log__001"
    (trial_dir / "agent").mkdir(parents=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "server": "neptune",
                "model_key": "M1_qwen4_35b_a3b",
                "suite": "smoke",
                "agent": "terminus-2",
                "thinking": "on",
                "k": 1,
            }
        ),
        encoding="utf-8",
    )
    (trial_dir / "result.json").write_text(
        json.dumps({"task_name": "regex-log", "verifier_result": {"rewards": {"reward": 0.0}}}),
        encoding="utf-8",
    )
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.8",
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "done",
                        "tool_calls": [{"function_name": "task_complete", "arguments": {}}],
                        "observation": {"results": [{"content": "ok"}]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "results" / "exported"
    rc = main(
        [
            "export-atif",
            "--server",
            "neptune",
            "--jobs-dir",
            str(jobs_dir),
            "--out-dir",
            str(out_dir),
            "--config-dir",
            str(REPO_ROOT / "configs"),
        ]
    )
    assert rc == 0
    assert (out_dir / "neptune" / run_dir.name / "trials.jsonl.gz").exists()
    assert (out_dir / "neptune" / run_dir.name / "steps_digest.jsonl.gz").exists()

    audit_md = tmp_path / "results" / "summary" / "human_audit_sheet.md"
    rc2 = main(
        [
            "export-human-audit",
            "--exported-dir",
            str(out_dir),
            "--out-file",
            str(audit_md),
        ]
    )
    assert rc2 == 0
    assert audit_md.exists()
    assert "regex-log" in audit_md.read_text(encoding="utf-8")


def test_export_sync_script_invokes_summary_and_atif() -> None:
    sync_script = (REPO_ROOT / "scripts" / "steps" / "05_export_sync.sh").read_text(
        encoding="utf-8"
    )
    assert "export-summary" in sync_script
    assert "export-atif" in sync_script


def test_scripts_are_repo_isolated_and_shared_server_safe() -> None:
    common_sh = (REPO_ROOT / "scripts" / "lib" / "common.sh").read_text(encoding="utf-8")
    bootstrap_sh = (REPO_ROOT / "scripts" / "steps" / "00_bootstrap.sh").read_text(
        encoding="utf-8"
    )
    stop_vllm_sh = (REPO_ROOT / "scripts" / "steps" / "04_stop_vllm.sh").read_text(
        encoding="utf-8"
    )

    assert "${REPO_ROOT}/.tools/bin" in common_sh
    assert "${REPO_ROOT}/hf_cache" in common_sh
    assert "${REPO_ROOT}/.tmp" in common_sh
    assert "FLASHINFER_WORKSPACE_BASE" in common_sh
    assert "$HOME/.cache/huggingface" not in common_sh
    assert "${HOME}/.local/bin" not in common_sh
    assert "${HOME}/.local/bin" not in bootstrap_sh
    assert "UV_INSTALL_DIR" in bootstrap_sh
    assert "docker container prune" not in stop_vllm_sh

    preflight_sh = (REPO_ROOT / "scripts" / "steps" / "01_preflight.sh").read_text(
        encoding="utf-8"
    )
    start_vllm_sh = (REPO_ROOT / "scripts" / "steps" / "02_start_vllm.sh").read_text(
        encoding="utf-8"
    )
    assert "select_free_gpus" in preflight_sh
    assert "export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" in preflight_sh
    assert "env_runtime.sh" in start_vllm_sh
    assert "VLLM_USE_FLASHINFER_SAMPLER" in start_vllm_sh
    assert "TRITON_ATTN" in start_vllm_sh
    assert "env_runtime.sh" in stop_vllm_sh
