"""LaTeX (.tex) and Markdown (.md) table generators for RQ1-RQ4 paper artifacts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

from os_llm_agent.analysis.atif_parser import CANONICAL_DOMAINS
from os_llm_agent.analysis.exporter import select_canonical_runs
from os_llm_agent.analysis.metrics import (
    exact_paired_permutation_test,
    latent_capability_gap,
    pass_at_k,
    pass_hat_k,
    task_clustered_bootstrap_ci,
)
from os_llm_agent.utils.config_loader import DEFAULT_CONFIG_DIR, load_leaderboard

MOE_MODELS = frozenset({"M1_qwen4_35b_a3b", "M3_qwen36_35b_a3b", "M4_gpt_oss_120b", "M5_glm45_air"})
DENSE_MODELS = frozenset({"M2_qwen38_27b", "M6_llama33_70b"})


def _tex_escape(text: str) -> str:
    out = text.replace("\\", "\\textbackslash{}")
    for ch, rep in (
        ("{", "\\{"),
        ("}", "\\}"),
        ("_", "\\_"),
        ("%", "\\%"),
        ("&", "\\&"),
        ("#", "\\#"),
        ("$", "\\$"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ):
        out = out.replace(ch, rep)
    return out


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def _fmt_pct(val: float | None) -> str:
    return "--" if val is None else f"{val * 100.0:.1f}"


def _task_counts(trials: Sequence[dict]) -> list[tuple[int, int]]:
    by_task: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for t in trials:
        by_task[(str(t.get("dataset", "")), str(t["task_id"]))].append(bool(t.get("resolved")))
    return [(len(v), sum(1 for x in v if x)) for v in by_task.values()]


def _task_pass_rates(trials: Sequence[dict]) -> dict[str, float]:
    by_task: dict[str, list[bool]] = defaultdict(list)
    for t in trials:
        by_task[str(t["task_id"])].append(bool(t.get("resolved")))
    return {tid: sum(1 for x in v if x) / len(v) for tid, v in by_task.items()}


def _is_tb41(dataset: str) -> bool:
    return "tb41" in dataset.lower()


def _is_tb21(dataset: str) -> bool:
    ds = dataset.lower()
    return "tb21" in ds and "dev30" not in ds


def _write_table_pair(
    out_dir: Path,
    stem: str,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Markdown
    md_lines = [
        f"# {caption}",
        "",
        "| " + " | ".join(_md_escape(h) for h in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(_md_escape(c) for c in r) + " |")
    md_path = out_dir / f"{stem}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX (booktabs)
    col_spec = "l" + "r" * (len(headers) - 1)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(h) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(_tex_escape(c) for c in r) + " \\\\")
    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    tex_path = out_dir / f"{stem}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return [tex_path, md_path]


def _build_table1(trials: Sequence[dict], config_dir: Path, out_dir: Path) -> list[Path]:
    headers = ["Model / Baseline", "TB 4.1 (%)", "TB 2.1 (%)"] + [
        d[:4] if len(d) > 8 else d for d in CANONICAL_DOMAINS
    ]
    rows: list[list[str]] = []

    lb_path = config_dir / "baselines" / "official_leaderboard.yaml"
    if lb_path.exists():
        lb = load_leaderboard(config_dir)
        tb41_lb = {e.name: e.pass_at_1 for e in lb.benchmarks.get("tb41").baselines} if "tb41" in lb.benchmarks else {}
        tb21_lb = {e.name: e.pass_at_1 for e in lb.benchmarks.get("tb21").baselines} if "tb21" in lb.benchmarks else {}
        for name in list(tb41_lb.keys()) + [k for k in tb21_lb.keys() if k not in tb41_lb]:
            v41 = f"{tb41_lb[name]:.1f}" if name in tb41_lb else "--"
            v21 = f"{tb21_lb[name]:.1f}" if name in tb21_lb else "--"
            rows.append([f"[Ref] {name}", v41, v21] + ["--"] * len(CANONICAL_DOMAINS))

    # Group empirical results by model (default primary agent terminus-2, thinking on/default).
    by_model: dict[str, list[dict]] = defaultdict(list)
    for t in trials:
        if str(t.get("agent")) == "terminus-2" and str(t.get("thinking_mode")) in {"on", "default"}:
            by_model[str(t["model_key"])].append(t)

    # If no terminus-2 primary runs exist, include all available models.
    if not by_model:
        for t in trials:
            by_model[str(t["model_key"])].append(t)

    for model_key in sorted(by_model.keys()):
        m_trials = by_model[model_key]
        tb41_t = [t for t in m_trials if _is_tb41(str(t.get("dataset", "")))]
        tb21_t = [t for t in m_trials if _is_tb21(str(t.get("dataset", "")))]

        p41 = pass_at_k(_task_counts(tb41_t), 1) if tb41_t else None
        p21 = pass_at_k(_task_counts(tb21_t), 1) if tb21_t else None
        dom_vals: list[str] = []
        for dom in CANONICAL_DOMAINS:
            d_trials = [t for t in tb41_t if str(t.get("domain")) == dom]
            dom_vals.append(_fmt_pct(pass_at_k(_task_counts(d_trials), 1) if d_trials else None))
        rows.append([model_key, _fmt_pct(p41), _fmt_pct(p21)] + dom_vals)

    return _write_table_pair(
        out_dir=out_dir,
        stem="table1_overall_and_domains",
        caption="Overall Pass@1 (%) on Terminal-Bench 4.1 (with 7 Domains) and Terminal-Bench 2.1",
        label="tab:overall_domains",
        headers=headers,
        rows=rows,
    )


def _paired_p_str(trials_a: Sequence[dict], trials_b: Sequence[dict]) -> str:
    ra, rb = _task_pass_rates(trials_a), _task_pass_rates(trials_b)
    common = sorted(set(ra.keys()) & set(rb.keys()))
    if len(common) < 2:
        return "--"
    p = exact_paired_permutation_test([ra[k] for k in common], [rb[k] for k in common])
    return f"{p:.4f}"


def _build_table2(trials: Sequence[dict], out_dir: Path) -> list[Path]:
    headers = ["Comparison Axis", "Group A", "Pass@1 A (%)", "Group B", "Pass@1 B (%)", "Delta (pp)", "p-value"]
    rows: list[list[str]] = []

    def _add_row(axis: str, label_a: str, ta: list[dict], label_b: str, tb: list[dict], paired: bool) -> None:
        if not ta or not tb:
            return
        pa = pass_at_k(_task_counts(ta), 1)
        pb = pass_at_k(_task_counts(tb), 1)
        delta = (pb - pa) * 100.0
        pval = _paired_p_str(ta, tb) if paired else "--"
        rows.append([axis, label_a, _fmt_pct(pa), label_b, _fmt_pct(pb), f"{delta:+.1f}", pval])

    # 1. Architecture: Dense vs MoE on TB 4.1 (terminus-2, primary thinking on/default only)
    tb41_term_all = [t for t in trials if _is_tb41(str(t.get("dataset", ""))) and t.get("agent") == "terminus-2"]
    tb41_term_primary = [t for t in tb41_term_all if t.get("thinking_mode") in {"on", "default"}]
    dense_t = [t for t in tb41_term_primary if t.get("model_key") in DENSE_MODELS]
    moe_t = [t for t in tb41_term_primary if t.get("model_key") in MOE_MODELS]
    _add_row("Architecture", "Dense", dense_t, "MoE", moe_t, paired=True)

    # 2. Thinking ON vs OFF (per model that has both)
    models = sorted({str(t["model_key"]) for t in trials})
    for m in models:
        m_tb41 = [t for t in tb41_term_all if t.get("model_key") == m]
        t_off = [t for t in m_tb41 if t.get("thinking_mode") == "off"]
        t_on = [t for t in m_tb41 if t.get("thinking_mode") == "on"]
        _add_row(f"Thinking ({m})", "OFF", t_off, "ON", t_on, paired=True)

    # 3. Harness: terminus-2 vs mini-swe-agent (per model that has both)
    for m in models:
        m_tb41 = [t for t in trials if _is_tb41(str(t.get("dataset", ""))) and t.get("model_key") == m]
        t_term = [t for t in m_tb41 if t.get("agent") == "terminus-2" and t.get("thinking_mode") in {"on", "default"}]
        t_mswe = [t for t in m_tb41 if t.get("agent") == "mini-swe-agent"]
        _add_row(f"Harness ({m})", "terminus-2", t_term, "mini-swe-agent", t_mswe, paired=True)

    if not rows:
        rows.append(["(insufficient paired runs)", "--", "--", "--", "--", "--", "--"])

    return _write_table_pair(
        out_dir=out_dir,
        stem="table2_architecture_and_thinking",
        caption="Controlled Comparisons: Architecture (Dense vs. MoE), Thinking Mode, and Agent Harness",
        label="tab:arch_thinking",
        headers=headers,
        rows=rows,
    )


def _build_table3(trials: Sequence[dict], out_dir: Path, bootstrap_resamples: int) -> list[Path]:
    headers = ["Model", "Dataset", "Agent", "Think", "Pass@1 (95% CI)", "Pass@3 (%)", "Pass^3 (%)", "Latent Gap (pp)"]
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for t in trials:
        key = (
            str(t.get("model_key", "")),
            str(t.get("dataset", "")),
            str(t.get("agent", "")),
            str(t.get("thinking_mode", "")),
        )
        groups[key].append(t)

    rows: list[list[str]] = []
    for (model_key, dataset, agent, think), grp in sorted(groups.items()):
        counts = _task_counts(grp)
        if not counts:
            continue
        est, lo, hi = task_clustered_bootstrap_ci(
            counts, lambda c: pass_at_k(c, 1), n_resamples=bootstrap_resamples, seed=42
        )
        p1_ci = f"{est * 100.0:.1f} [{lo * 100.0:.1f}, {hi * 100.0:.1f}]"

        k3_counts = [(n, c) for n, c in counts if n >= 3]
        if k3_counts:
            p3 = pass_at_k(k3_counts, 3)
            ph3 = pass_hat_k(k3_counts, 3)
            gap = latent_capability_gap(k3_counts, 3) * 100.0
            rows.append([model_key, dataset, agent, think, p1_ci, _fmt_pct(p3), _fmt_pct(ph3), f"{gap:+.1f}"])
        else:
            rows.append([model_key, dataset, agent, think, p1_ci, "--", "--", "--"])

    if not rows:
        rows.append(["(no runs)", "--", "--", "--", "--", "--", "--", "--"])

    return _write_table_pair(
        out_dir=out_dir,
        stem="table3_stability_latent_gap",
        caption="Multi-Trial Reliability (Pass@1, Pass@3, Pass^3) and Latent Capability Gap",
        label="tab:stability_latent",
        headers=headers,
        rows=rows,
    )


def build_all_tables(
    trials: Sequence[dict],
    config_dir: Path = DEFAULT_CONFIG_DIR,
    out_dir: Path = Path("results/summary"),
    bootstrap_resamples: int = 10_000,
) -> list[Path]:
    """Generate Tables 1-3 in both LaTeX (.tex) and Markdown (.md) formats from canonical runs."""
    canonical = select_canonical_runs(trials)
    written: list[Path] = []
    written.extend(_build_table1(canonical, config_dir, out_dir))
    written.extend(_build_table2(canonical, out_dir))
    written.extend(_build_table3(canonical, out_dir, bootstrap_resamples=bootstrap_resamples))
    return written
