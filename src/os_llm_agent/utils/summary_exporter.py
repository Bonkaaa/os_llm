"""Sprint 1 lightweight summary exporter for Harbor job directories."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table


def _safe_load_json(path: Path) -> tuple[dict | None, bool]:
    if not path.exists():
        return None, False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (data if isinstance(data, dict) else None), False
    except (json.JSONDecodeError, OSError):
        return None, True


def _extract_score(result: dict | None) -> float | None:
    if not isinstance(result, dict):
        return None
    if isinstance(result.get("accuracy"), (int, float)):
        return float(result["accuracy"])
    evals = result.get("stats", {}).get("evals", {})
    if isinstance(evals, dict):
        for eval_entry in evals.values():
            if not isinstance(eval_entry, dict):
                continue
            metrics = eval_entry.get("metrics", [])
            if isinstance(metrics, list) and metrics and isinstance(metrics[0], dict):
                mean_val = metrics[0].get("mean")
                if isinstance(mean_val, (int, float)):
                    return float(mean_val)
    return None


def export_server_summary(
    server: str, jobs_dir: Path, out_dir: Path, console: Console | None = None
) -> Path:
    """Aggregate `run_manifest.json` and `result.json` under `jobs_dir` into `runs_index.json`."""
    runs: list[dict] = []
    if jobs_dir.exists():
        for run_path in sorted(p for p in jobs_dir.iterdir() if p.is_dir()):
            manifest_file = run_path / "run_manifest.json"
            result_file = run_path / "result.json"
            if not manifest_file.exists() and not result_file.exists():
                continue

            manifest_raw, _ = _safe_load_json(manifest_file)
            manifest = manifest_raw or {}
            if manifest.get("server") and manifest["server"] != server:
                continue

            result, corrupt_result = _safe_load_json(result_file)
            score = _extract_score(result)
            runs.append(
                {
                    "run_id": manifest.get("run_id", run_path.name),
                    "server": manifest.get("server", server),
                    "model_key": manifest.get("model_key", "unknown"),
                    "suite": manifest.get("suite", "unknown"),
                    "agent": manifest.get("agent", "unknown"),
                    "thinking": manifest.get("thinking", "default"),
                    "k": manifest.get("k"),
                    "has_result": result is not None,
                    "corrupt_result": corrupt_result,
                    "score": score,
                    "result": result,
                }
            )

    target_dir = out_dir / server
    target_dir.mkdir(parents=True, exist_ok=True)
    index_path = target_dir / "runs_index.json"
    payload = {
        "server": server,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_count": len(runs),
        "runs": runs,
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_console = console or Console()
    table = Table(title=f"OS-LLM-Agent Runs Summary ({server})")
    table.add_column("Run ID")
    table.add_column("Model")
    table.add_column("Suite")
    table.add_column("Agent")
    table.add_column("Think")
    table.add_column("k")
    table.add_column("Result")
    for r in runs:
        if r["corrupt_result"]:
            res_str = "CORRUPT"
        elif r["score"] is not None:
            res_str = f"{r['score']:.2%}"
        elif r["has_result"]:
            res_str = "READY"
        else:
            res_str = "PENDING"
        table.add_row(
            str(r["run_id"]),
            str(r["model_key"]),
            str(r["suite"]),
            str(r["agent"]),
            str(r["thinking"]),
            str(r["k"] or "-"),
            res_str,
        )
    out_console.print(table)
    return index_path
