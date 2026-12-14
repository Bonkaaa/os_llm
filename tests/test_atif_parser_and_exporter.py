"""Unit tests for fault-tolerant ATIF parser and compact .jsonl.gz exporter."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from os_llm_agent.analysis.atif_parser import parse_job_directory
from os_llm_agent.analysis.exporter import export_server_atif, load_exported_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_parse_job_directory_atif_and_fault_tolerant_missing_trajectory(tmp_path: Path) -> None:
    # Custom domain map YAML
    domain_yaml = tmp_path / "tb41_task_domains.yaml"
    domain_yaml.write_text(
        'domains:\n  - "Software"\n  - "Security"\ntasks:\n  regex-log: "Software"\n',
        encoding="utf-8",
    )

    run_dir = tmp_path / "jobs" / "neptune_tb41_cpu_terminus-2_M1_qwen4_35b_a3b_think-on_k1"
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_dir.name,
            "server": "neptune",
            "model_key": "M1_qwen4_35b_a3b",
            "suite": "tb41_cpu",
            "agent": "terminus-2",
            "thinking": "on",
            "k": 1,
        },
    )

    # Trial 1: Valid ATIF v1.8 with reasoning_content + <think> fallback + long obs (>1000 chars)
    t1 = run_dir / "regex-log__abc123"
    _write_json(
        t1 / "result.json",
        {
            "task_name": "regex-log",
            "started_at": "2026-12-10T10:00:00Z",
            "finished_at": "2026-12-10T10:01:30Z",
            "verifier_result": {"rewards": {"reward": 1.0}},
            "agent_result": {"n_input_tokens": 4200, "n_output_tokens": 500},
        },
    )
    long_obs = "HEAD_" + ("A" * 1500) + "_TAIL"
    _write_json(
        t1 / "agent" / "trajectory.json",
        {
            "schema_version": "ATIF-v1.8",
            "steps": [
                {"step_id": 1, "source": "user", "message": "Solve regex-log"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "reasoning_content": "Let me inspect the log file carefully.",
                    "message": "Inspecting logs",
                    "tool_calls": [
                        {
                            "tool_call_id": "call_1",
                            "function_name": "bash",
                            "arguments": {"command": "cat /var/log/app.log"},
                        }
                    ],
                    "observation": {
                        "results": [{"source_call_id": "call_1", "content": long_obs}]
                    },
                    "metrics": {"prompt_tokens": 2000, "completion_tokens": 200},
                },
                {
                    "step_id": 3,
                    "source": "agent",
                    "message": "<think>Verify with pytest before finishing.</think>Done.",
                    "tool_calls": [
                        {
                            "tool_call_id": "call_2",
                            "function_name": "task_complete",
                            "arguments": {"summary": "fixed"},
                        }
                    ],
                    "observation": {"results": [{"source_call_id": "call_2", "content": "ok"}]},
                    "metrics": {"prompt_tokens": 2200, "completion_tokens": 300},
                },
            ],
            "final_metrics": {"total_prompt_tokens": 4200, "total_completion_tokens": 500},
        },
    )

    # Trial 2: Crashed trial missing trajectory.json -> must not crash parser, sets harness_error
    t2 = run_dir / "sec-audit__def456"
    _write_json(
        t2 / "result.json",
        {
            "task_name": "sec-audit",
            "task_metadata": {"domain": "Security"},
            "verifier_result": {"rewards": {"reward": 0.0}},
            "exception_info": {
                "exception_type": "ContainerStartError",
                "exception_message": "Docker daemon timeout",
            },
        },
    )
    (t2 / "verifier").mkdir(parents=True)
    (t2 / "verifier" / "test-stdout.txt").write_text("FAILED test_sec.py", encoding="utf-8")

    # Trial 3: Unknown domain fallback (not in YAML and not in result.json)
    t3 = run_dir / "unmapped-task__ghi789"
    _write_json(
        t3 / "result.json",
        {"task_name": "unmapped-task", "verifier_result": {"rewards": {"reward": 0.0}}},
    )
    (t3 / "agent").mkdir(parents=True)
    (t3 / "agent" / "trajectory.json").write_text("{corrupt json", encoding="utf-8")

    trials, steps = parse_job_directory(
        run_dir=run_dir,
        domain_map_path=domain_yaml,
        config_dir=REPO_ROOT / "configs",
    )

    assert len(trials) == 3
    by_task = {t["task_id"]: t for t in trials}

    # Verify Trial 1
    assert by_task["regex-log"]["resolved"] is True
    assert by_task["regex-log"]["domain"] == "Software"
    assert by_task["regex-log"]["duration_sec"] == 90.0
    assert by_task["regex-log"]["n_turns"] == 2
    assert by_task["regex-log"]["max_turn_prompt_tokens"] == 2200
    assert by_task["regex-log"]["thinking_tokens"] > 0

    t1_steps = [s for s in steps if s["task_id"] == "regex-log"]
    assert len(t1_steps) == 2
    assert t1_steps[0]["obs_chars"] == len(long_obs)
    assert len(t1_steps[0]["obs_snippet"]) < len(long_obs)
    assert "truncated" in t1_steps[0]["obs_snippet"]
    assert t1_steps[1]["is_exit_action"] is True

    # Verify Trial 2 (fallback to result.json domain + harness_error)
    assert by_task["sec-audit"]["status"] == "harness_error"
    assert by_task["sec-audit"]["domain"] == "Security"
    assert "FAILED test_sec.py" in by_task["sec-audit"]["verifier_error_snippet"]

    # Verify Trial 3 (corrupt trajectory -> harness_error + Unknown domain)
    assert by_task["unmapped-task"]["status"] == "harness_error"
    assert by_task["unmapped-task"]["domain"] == "Unknown"


def test_export_server_atif_writes_compact_gzip_jsonl_and_reloads(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    run_dir = jobs_dir / "saturn_smoke_terminus-2_M2_qwen38_27b_think-on_k1"
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_dir.name,
            "server": "saturn",
            "model_key": "M2_qwen38_27b",
            "suite": "smoke",
            "agent": "terminus-2",
            "thinking": "on",
            "k": 1,
        },
    )
    t_dir = run_dir / "regex-log__001"
    _write_json(
        t_dir / "result.json",
        {
            "task_name": "regex-log",
            "verifier_result": {"rewards": {"reward": 0.0}},
            "agent_result": {"n_input_tokens": 5000, "n_output_tokens": 300},
        },
    )
    _write_json(
        t_dir / "agent" / "trajectory.json",
        {
            "schema_version": "ATIF-v1.8",
            "steps": [
                {
                    "step_id": 1,
                    "source": "agent",
                    "message": "Run check",
                    "tool_calls": [
                        {"function_name": "bash", "arguments": {"command": "pytest -q"}}
                    ],
                    "observation": {"results": [{"content": "1 passed"}]},
                    "metrics": {"prompt_tokens": 1200, "completion_tokens": 50},
                },
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "Finish",
                    "tool_calls": [{"function_name": "task_complete", "arguments": {}}],
                    "observation": {"results": [{"content": "done"}]},
                    "metrics": {"prompt_tokens": 1300, "completion_tokens": 20},
                },
            ],
        },
    )

    out_dir = tmp_path / "results" / "exported"
    exported = export_server_atif(
        server="saturn",
        jobs_dir=jobs_dir,
        out_dir=out_dir,
        config_dir=REPO_ROOT / "configs",
    )
    assert len(exported) == 1
    trials_gz = out_dir / "saturn" / run_dir.name / "trials.jsonl.gz"
    steps_gz = out_dir / "saturn" / run_dir.name / "steps_digest.jsonl.gz"
    assert trials_gz.exists()
    assert steps_gz.exists()

    with gzip.open(trials_gz, "rt", encoding="utf-8") as fh:
        raw_trials = [json.loads(line) for line in fh if line.strip()]
    assert len(raw_trials) == 1
    assert raw_trials[0]["failure_mode"] == "FM6_DOMAIN_EXECUTION_DEFICIT"
    assert raw_trials[0]["hf_repo"] == "Qwen/Qwen3.8-27B-FP8"

    merged_trials, merged_steps = load_exported_dataset(out_dir)
    assert len(merged_trials) == 1
    assert len(merged_steps) == 2


def test_parser_handles_malformed_result_fields_mini_swe_agent_and_last_exit_code(
    tmp_path: Path,
) -> None:
    # Regression for Review Important #4, #7, #9, #10 and Minor #12, #13
    run_dir = tmp_path / "jobs" / "neptune_tb41_cpu_mini-swe-agent_M1_qwen4_35b_a3b_think-on_k2"
    _write_json(
        run_dir / "run_manifest.json",
        {
            "run_id": run_dir.name,
            "server": "neptune",
            "model_key": "M1_qwen4_35b_a3b",
            "suite": "tb41_cpu",
            "agent": "mini-swe-agent",
            "thinking": "on",
            "k": 2,
        },
    )

    # Trial A: mini-swe-agent.trajectory.json + fenced JSON/bash + COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT + last exit code
    ta = run_dir / "task-alpha__001"
    _write_json(
        ta / "result.json",
        {
            "task_name": "task-alpha",
            "domain": "machine learning",  # lowercase -> should normalize to "Machine Learning"
            "started_at": "2026-12-10T10:00:00",  # naive
            "finished_at": "2026-12-10T10:01:00Z",  # aware (mixed tz must not crash)
            "verifier_result": {"rewards": {"reward": 0.0}},
            "agent_result": {"n_input_tokens": 1000, "n_output_tokens": 100},
        },
    )
    _write_json(
        ta / "agent" / "mini-swe-agent.trajectory.json",
        {
            "schema_version": "ATIF-v1.8",
            "steps": [
                {
                    "step_id": 1,
                    "source": "agent",
                    "reasoning_content": "a" * 400,  # 400 thought chars
                    "message": "```bash\necho ok && false\n```" + ("b" * 380),  # ~400 non-thought chars -> ~50% thought
                    "observation": {
                        "results": [
                            {
                                "content": "step1 exit code: 0\n<returncode>2</returncode>"
                            }
                        ]
                    },
                },
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
                    "observation": {"results": [{"content": "submitted"}]},
                },
            ],
        },
    )

    # Trial B: same task_id (trial_idx=1) with non-dict result fields & AgentTimeoutError without trajectory
    tb = run_dir / "task-alpha__002"
    _write_json(
        tb / "result.json",
        {
            "task_name": "task-alpha",
            "verifier_result": "unexpected-string",
            "agent_result": "not-a-dict",
            "task_metadata": ["not", "a", "dict"],
            "exception_info": {
                "exception_type": "AgentTimeoutError",
                "exception_message": "Agent timed out after 600s",
            },
        },
    )

    trials, steps = parse_job_directory(run_dir=run_dir, config_dir=REPO_ROOT / "configs")
    assert len(trials) == 2
    assert [t["trial_idx"] for t in trials] == [0, 1]

    t0, t1 = trials
    assert t0["domain"] == "Machine Learning"
    # Estimated thinking tokens scaled to BPE completion_tokens (~50 of 100, NOT clamped to 100!)
    assert 35 <= t0["thinking_tokens"] <= 65
    t0_steps = [s for s in steps if s["trial_idx"] == 0]
    assert len(t0_steps) == 2
    assert t0_steps[0]["exit_code_hint"] == 2
    assert t0_steps[1]["is_exit_action"] is True

    # AgentTimeoutError without trajectory keeps status="timeout"
    assert t1["status"] == "timeout"

    # Deduplication in load_exported_dataset
    out_dir = tmp_path / "exported"
    export_server_atif("neptune", tmp_path / "jobs", out_dir, REPO_ROOT / "configs")
    # Copy duplicate archive into a backup subdir under exported_dir
    dup_dir = out_dir / "neptune_backup" / run_dir.name
    dup_dir.mkdir(parents=True)
    src_dir = out_dir / "neptune" / run_dir.name
    (dup_dir / "trials.jsonl.gz").write_bytes((src_dir / "trials.jsonl.gz").read_bytes())
    (dup_dir / "steps_digest.jsonl.gz").write_bytes((src_dir / "steps_digest.jsonl.gz").read_bytes())

    dedup_trials, dedup_steps = load_exported_dataset(out_dir)
    assert len(dedup_trials) == 2
    assert len(dedup_steps) == 2
