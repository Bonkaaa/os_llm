"""Merge exported multi-server ATIF archives and build paper tables (.tex/.md) and plots (.pdf)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from os_llm_agent.analysis.exporter import load_exported_dataset
from os_llm_agent.analysis.failure_taxonomy import export_human_audit
from os_llm_agent.analysis.plots import build_all_plots
from os_llm_agent.analysis.tables import build_all_tables
from os_llm_agent.utils.config_loader import DEFAULT_CONFIG_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_paper_artifacts(
    exported_dir: Path,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    out_dir: Path = REPO_ROOT / "results" / "summary",
    bootstrap_resamples: int = 10_000,
    with_audit_sheet: bool = False,
) -> list[Path]:
    """Load merged exports across servers and generate Tables 1-3 + Figures 1-4."""
    trials, steps = load_exported_dataset(exported_dir)
    written: list[Path] = []
    written.extend(
        build_all_tables(
            trials=trials,
            config_dir=config_dir,
            out_dir=out_dir,
            bootstrap_resamples=bootstrap_resamples,
        )
    )
    written.extend(build_all_plots(trials=trials, out_dir=out_dir))

    if with_audit_sheet:
        steps_by_key: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for s in steps:
            steps_by_key[(str(s["run_id"]), str(s["task_id"]), int(s["trial_idx"]))].append(s)
        audit_path = out_dir / "human_audit_sheet.md"
        export_human_audit(trials=trials, steps_by_key=steps_by_key, out_path=audit_path)
        written.append(audit_path)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build paper tables and PDF plots from exported ATIF runs.")
    parser.add_argument("--exported-dir", type=Path, default=REPO_ROOT / "results" / "exported")
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "summary")
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--with-audit-sheet", action="store_true")
    args = parser.parse_args(argv)

    written = build_paper_artifacts(
        exported_dir=args.exported_dir,
        config_dir=args.config_dir,
        out_dir=args.out_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        with_audit_sheet=args.with_audit_sheet,
    )
    for p in written:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
