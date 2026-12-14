"""Integration test for cross-server merge and paper artifact generation (3 TeX + 4 PDF)."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_trial(
    server: str,
    run_id: str,
    dataset: str,
    task_id: str,
    domain: str,
    model_key: str,
    agent: str,
    thinking_mode: str,
    trial_idx: int,
    resolved: bool,
    n_turns: int,
    completion_tokens: int,
    thinking_tokens: int,
    failure_mode: str,
) -> dict:
    return {
        "run_id": run_id,
        "server": server,
        "dataset": dataset,
        "task_id": task_id,
        "domain": domain,
        "model_key": model_key,
        "hf_repo": f"org/{model_key}",
        "agent": agent,
        "thinking_mode": thinking_mode,
        "trial_idx": trial_idx,
        "resolved": resolved,
        "reward": 1.0 if resolved else 0.0,
        "status": "completed",
        "duration_sec": 45.0,
        "n_turns": n_turns,
        "prompt_tokens": 5000,
        "completion_tokens": completion_tokens,
        "thinking_tokens": thinking_tokens,
        "max_turn_prompt_tokens": 4000,
        "failure_mode": "NONE" if resolved else failure_mode,
        "failure_tags": [] if resolved else [failure_mode],
        "verifier_error_snippet": "" if resolved else "AssertionError",
    }


def test_cross_server_merge_builds_all_tables_and_pdfs(tmp_path: Path) -> None:
    exported_dir = tmp_path / "results" / "exported"
    summary_dir = tmp_path / "results" / "summary"

    tasks = [
        ("t1", "Software"),
        ("t2", "Security"),
        ("t3", "Operations"),
        ("t4", "Science"),
    ]
    modes = [
        "FM1_CONTEXT_OVERFLOW",
        "FM2_ACTION_STAGNATION_LOOP",
        "FM3_PREMATURE_UNVERIFIED_EXIT",
        "FM6_DOMAIN_EXECUTION_DEFICIT",
    ]

    # Simulated neptune exports: M1 (MoE) on tb41_cpu (terminus-2 + mini-swe-agent) & tb21_full
    neptune_tb41 = []
    neptune_mswe = []
    neptune_tb21 = []
    for idx, (tid, dom) in enumerate(tasks):
        for k in range(3):
            neptune_tb41.append(
                _make_trial(
                    "neptune", "neptune_m1_tb41", "tb41_cpu", tid, dom,
                    "M1_qwen4_35b_a3b", "terminus-2", "on", k,
                    resolved=(k < 2 if idx < 2 else False),
                    n_turns=4 + idx * 5,
                    completion_tokens=1200,
                    thinking_tokens=600,
                    failure_mode=modes[idx],
                )
            )
            neptune_mswe.append(
                _make_trial(
                    "neptune", "neptune_m1_mswe", "tb41_cpu", tid, dom,
                    "M1_qwen4_35b_a3b", "mini-swe-agent", "on", k,
                    resolved=(idx == 0 and k == 0),
                    n_turns=8 + idx * 4,
                    completion_tokens=900,
                    thinking_tokens=300,
                    failure_mode=modes[(idx + 1) % len(modes)],
                )
            )
            neptune_tb21.append(
                _make_trial(
                    "neptune", "neptune_m1_tb21", "tb21_full", f"tb21_{tid}", "Unknown",
                    "M1_qwen4_35b_a3b", "terminus-2", "on", k,
                    resolved=(idx < 3),
                    n_turns=6 + idx * 3,
                    completion_tokens=1100,
                    thinking_tokens=500,
                    failure_mode="FM6_DOMAIN_EXECUTION_DEFICIT",
                )
            )

    _write_jsonl_gz(exported_dir / "neptune" / "neptune_m1_tb41" / "trials.jsonl.gz", neptune_tb41)
    _write_jsonl_gz(exported_dir / "neptune" / "neptune_m1_mswe" / "trials.jsonl.gz", neptune_mswe)
    _write_jsonl_gz(exported_dir / "neptune" / "neptune_m1_tb21" / "trials.jsonl.gz", neptune_tb21)

    # Simulated saturn exports: M2 (Dense) Thinking ON vs OFF on tb41_cpu
    saturn_on = []
    saturn_off = []
    for idx, (tid, dom) in enumerate(tasks):
        for k in range(3):
            saturn_on.append(
                _make_trial(
                    "saturn", "saturn_m2_on", "tb41_cpu", tid, dom,
                    "M2_qwen38_27b", "terminus-2", "on", k,
                    resolved=(idx < 2),
                    n_turns=10 + idx * 4,
                    completion_tokens=1800,
                    thinking_tokens=1100,
                    failure_mode="FM4_OVERTHINKING_STARVATION",
                )
            )
            saturn_off.append(
                _make_trial(
                    "saturn", "saturn_m2_off", "tb41_cpu", tid, dom,
                    "M2_qwen38_27b", "terminus-2", "off", k,
                    resolved=(idx == 0),
                    n_turns=7 + idx * 3,
                    completion_tokens=600,
                    thinking_tokens=0,
                    failure_mode="FM5_INTERACTIVE_HANG_OR_ENV_BREAK",
                )
            )

    _write_jsonl_gz(exported_dir / "saturn" / "saturn_m2_on" / "trials.jsonl.gz", saturn_on)
    _write_jsonl_gz(exported_dir / "saturn" / "saturn_m2_off" / "trials.jsonl.gz", saturn_off)

    script = REPO_ROOT / "scripts" / "04_build_paper_artifacts.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--exported-dir",
            str(exported_dir),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--out-dir",
            str(summary_dir),
            "--bootstrap-resamples",
            "200",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected_tables = [
        "table1_overall_and_domains.tex",
        "table1_overall_and_domains.md",
        "table2_architecture_and_thinking.tex",
        "table2_architecture_and_thinking.md",
        "table3_stability_latent_gap.tex",
        "table3_stability_latent_gap.md",
    ]
    for name in expected_tables:
        p = summary_dir / name
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty table: {name}"

    t1_tex = (summary_dir / "table1_overall_and_domains.tex").read_text(encoding="utf-8")
    assert "M1" in t1_tex and "M2" in t1_tex
    assert "Copilot Fusion" in t1_tex

    expected_pdfs = [
        "fig1_domain_gap.pdf",
        "fig2_horizon_decay.pdf",
        "fig3_failure_modes_stacked.pdf",
        "fig4_thinking_token_pareto.pdf",
    ]
    for name in expected_pdfs:
        p = summary_dir / name
        assert p.exists() and p.stat().st_size > 500, f"Missing or tiny PDF: {name}"
        assert p.read_bytes().startswith(b"%PDF"), f"Invalid PDF header in {name}"


def test_canonical_run_selection_excludes_smoke_and_pilot_and_keeps_dense_unbiased(
    tmp_path: Path,
) -> None:
    # Regression for Review Critical #1 and #2:
    # Coexisting smoke (TB 2.1), pilot (k=1), phase1 (k=3), and M2 thinking=off must not corrupt tables.
    from os_llm_agent.analysis.tables import build_all_tables

    trials = [
        # Smoke run (should be excluded from TB 4.1 & TB 2.1 tables)
        _make_trial(
            "neptune", "neptune_smoke_m1_k1", "smoke", "smoke-t1", "Software",
            "M1_qwen4_35b_a3b", "terminus-2", "on", 0,
            resolved=True, n_turns=2, completion_tokens=100, thinking_tokens=20, failure_mode="NONE",
        ),
        # Pilot k=1 for M1 on tb41_cpu (should be superseded by phase1 k=3, NOT pooled to n=4)
        _make_trial(
            "neptune", "neptune_pilot_m1_k1", "tb41_cpu", "t1", "Software",
            "M1_qwen4_35b_a3b", "terminus-2", "on", 0,
            resolved=True, n_turns=3, completion_tokens=200, thinking_tokens=50, failure_mode="NONE",
        ),
        # Phase 1 k=3 for M1 on tb41_cpu (0/3 resolved -> 0.0% Pass@1)
        *[
            _make_trial(
                "neptune", "neptune_phase1_m1_k3", "tb41_cpu", "t1", "Software",
                "M1_qwen4_35b_a3b", "terminus-2", "on", k,
                resolved=False, n_turns=5, completion_tokens=500, thinking_tokens=200,
                failure_mode="FM6_DOMAIN_EXECUTION_DEFICIT",
            )
            for k in range(3)
        ],
        # Phase 1 k=3 for M2 Dense ON on tb41_cpu (3/3 resolved -> 100.0% Pass@1)
        *[
            _make_trial(
                "saturn", "saturn_phase1_m2_on_k3", "tb41_cpu", "t1", "Software",
                "M2_qwen38_27b", "terminus-2", "on", k,
                resolved=True, n_turns=4, completion_tokens=600, thinking_tokens=300,
                failure_mode="NONE",
            )
            for k in range(3)
        ],
        # Phase 1 k=3 for M2 Dense OFF on tb41_cpu (0/3 resolved -> must NOT dilute Dense in Architecture row!)
        *[
            _make_trial(
                "saturn", "saturn_phase1_m2_off_k3", "tb41_cpu", "t1", "Software",
                "M2_qwen38_27b", "terminus-2", "off", k,
                resolved=False, n_turns=4, completion_tokens=300, thinking_tokens=0,
                failure_mode="FM6_DOMAIN_EXECUTION_DEFICIT",
            )
            for k in range(3)
        ],
    ]

    out_dir = tmp_path / "summary"
    build_all_tables(trials=trials, config_dir=REPO_ROOT / "configs", out_dir=out_dir, bootstrap_resamples=100)

    t1_md = (out_dir / "table1_overall_and_domains.md").read_text(encoding="utf-8")
    # M1 on TB 4.1 must be 0.0 (from phase1 k=3), NOT 25.0 (if pilot pooled) or 50.0 (if smoke leaked)
    m1_line = [ln for ln in t1_md.splitlines() if "M1_qwen4_35b_a3b" in ln][0]
    assert "| 0.0 |" in m1_line

    t2_md = (out_dir / "table2_architecture_and_thinking.md").read_text(encoding="utf-8")
    arch_line = [ln for ln in t2_md.splitlines() if "| Architecture |" in ln][0]
    # Dense must be 100.0 (M2 ON only), NOT 50.0 (diluted by M2 OFF)
    assert "| Dense | 100.0 | MoE | 0.0 |" in arch_line


def test_build_paper_artifacts_empty_exported_dir(tmp_path: Path) -> None:
    # Regression for Review Important #11: empty exported_dir still succeeds cleanly
    script = REPO_ROOT / "scripts" / "04_build_paper_artifacts.py"
    summary_dir = tmp_path / "empty_summary"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--exported-dir",
            str(tmp_path / "does_not_exist"),
            "--config-dir",
            str(REPO_ROOT / "configs"),
            "--out-dir",
            str(summary_dir),
            "--bootstrap-resamples",
            "50",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (summary_dir / "table1_overall_and_domains.tex").exists()
    assert (summary_dir / "fig1_domain_gap.pdf").exists()
