"""Compact gzip-JSONL exporter for per-server ATIF logs and cross-server merger."""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from os_llm_agent.analysis.atif_parser import parse_job_directory
from os_llm_agent.analysis.failure_taxonomy import classify_trial_failure
from os_llm_agent.utils.config_loader import DEFAULT_CONFIG_DIR

TRIAL_EXPORT_FIELDS: tuple[str, ...] = (
    "run_id",
    "server",
    "dataset",
    "task_id",
    "domain",
    "model_key",
    "hf_repo",
    "agent",
    "thinking_mode",
    "trial_idx",
    "resolved",
    "reward",
    "status",
    "duration_sec",
    "n_turns",
    "prompt_tokens",
    "completion_tokens",
    "thinking_tokens",
    "max_turn_prompt_tokens",
    "failure_mode",
    "failure_tags",
    "verifier_error_snippet",
)

STEP_EXPORT_FIELDS: tuple[str, ...] = (
    "run_id",
    "task_id",
    "trial_idx",
    "step_idx",
    "thought_chars",
    "thought_est_tokens",
    "command_text",
    "obs_chars",
    "obs_est_tokens",
    "obs_snippet",
    "exit_code_hint",
    "is_timeout",
    "is_exit_action",
)


def _write_jsonl_gz(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            compact = {k: row.get(k) for k in fields}
            fh.write(json.dumps(compact, ensure_ascii=False) + "\n")


def _read_jsonl_gz(path: Path) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _belongs_to_server(run_dir: Path, server: str) -> bool:
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and manifest.get("server"):
                return str(manifest["server"]) == server
        except (json.JSONDecodeError, OSError):
            pass
    return run_dir.name.startswith(f"{server}_")


def _sanitize_run_id(run_id: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("._")
    return cleaned or fallback


def export_server_atif(
    server: str,
    jobs_dir: Path,
    out_dir: Path,
    config_dir: Path = DEFAULT_CONFIG_DIR,
) -> list[Path]:
    """Export all Harbor jobs for `server` into `out_dir/<server>/<run_id>/{trials,steps_digest}.jsonl.gz`."""
    exported_runs: list[Path] = []
    if not jobs_dir.exists():
        return exported_runs

    seen_run_ids: set[str] = set()
    for run_dir in sorted(p for p in jobs_dir.iterdir() if p.is_dir()):
        if not _belongs_to_server(run_dir, server):
            continue
        trials, steps = parse_job_directory(run_dir=run_dir, config_dir=config_dir)
        if not trials:
            continue

        steps_by_key: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for s in steps:
            steps_by_key[(str(s["run_id"]), str(s["task_id"]), int(s["trial_idx"]))].append(s)

        for trial in trials:
            key = (str(trial["run_id"]), str(trial["task_id"]), int(trial["trial_idx"]))
            primary, tags = classify_trial_failure(
                trial, steps_by_key.get(key, []), max_model_len=trial.get("max_model_len")
            )
            trial["failure_mode"] = primary
            trial["failure_tags"] = tags

        run_id = _sanitize_run_id(str(trials[0]["run_id"]), fallback=run_dir.name)
        if run_id in seen_run_ids:
            run_id = _sanitize_run_id(run_dir.name, fallback=f"{run_id}_{len(seen_run_ids)}")
        seen_run_ids.add(run_id)
        dest_dir = out_dir / server / run_id
        _write_jsonl_gz(dest_dir / "trials.jsonl.gz", trials, TRIAL_EXPORT_FIELDS)
        _write_jsonl_gz(dest_dir / "steps_digest.jsonl.gz", steps, STEP_EXPORT_FIELDS)
        exported_runs.append(dest_dir)

    return exported_runs


def load_exported_dataset(exported_dir: Path) -> tuple[list[dict], list[dict]]:
    """Merge and deduplicate all `trials.jsonl.gz` and `steps_digest.jsonl.gz` under `exported_dir`."""
    if not exported_dir.exists():
        return [], []

    trials_dedup: dict[tuple[str, str, str, int], dict] = {}
    for trials_file in sorted(exported_dir.rglob("trials.jsonl.gz")):
        for row in _read_jsonl_gz(trials_file):
            key = (
                str(row.get("server", "")),
                str(row.get("run_id", "")),
                str(row.get("task_id", "")),
                int(row.get("trial_idx", 0)),
            )
            trials_dedup[key] = row

    steps_dedup: dict[tuple[str, str, int, int], dict] = {}
    for steps_file in sorted(exported_dir.rglob("steps_digest.jsonl.gz")):
        for row in _read_jsonl_gz(steps_file):
            key = (
                str(row.get("run_id", "")),
                str(row.get("task_id", "")),
                int(row.get("trial_idx", 0)),
                int(row.get("step_idx", 0)),
            )
            steps_dedup[key] = row

    return list(trials_dedup.values()), list(steps_dedup.values())


def select_canonical_runs(
    trials: Sequence[dict],
    exclude_datasets: Sequence[str] = ("smoke", "tb21_dev30"),
) -> list[dict]:
    """Select one canonical run per `(model_key, dataset, agent, thinking_mode)` (highest k, then latest run_id).

    Prevents pooling pilot (`k=1`) with phase1 (`k=3`) and excludes smoke/dev suites from primary paper artifacts.
    """
    excluded = {d.lower() for d in exclude_datasets}
    by_cond_run: dict[tuple[str, str, str, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for t in trials:
        ds = str(t.get("dataset", ""))
        if ds.lower() in excluded:
            continue
        cond = (
            str(t.get("model_key", "")),
            ds,
            str(t.get("agent", "")),
            str(t.get("thinking_mode", "default")),
        )
        by_cond_run[cond][str(t.get("run_id", ""))].append(t)

    selected: list[dict] = []
    for runs_map in by_cond_run.values():
        def _rank(item: tuple[str, list[dict]]) -> tuple[int, int, str]:
            rid, rows = item
            per_task: dict[str, int] = defaultdict(int)
            for r in rows:
                per_task[str(r.get("task_id", ""))] += 1
            max_k = max(per_task.values()) if per_task else 0
            return (max_k, len(rows), rid)

        _, best_rows = max(runs_map.items(), key=_rank)
        selected.extend(best_rows)
    return selected
