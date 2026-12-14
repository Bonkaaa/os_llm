"""Publication-ready PDF plot generators (fig1-fig4) using matplotlib Agg backend."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

from os_llm_agent.analysis.atif_parser import CANONICAL_DOMAINS
from os_llm_agent.analysis.exporter import select_canonical_runs
from os_llm_agent.analysis.failure_taxonomy import ALL_FAILURE_MODES
from os_llm_agent.analysis.metrics import pass_at_k

_FM_SHORT = {
    "FM1_CONTEXT_OVERFLOW": "FM1 Context",
    "FM2_ACTION_STAGNATION_LOOP": "FM2 Loop",
    "FM3_PREMATURE_UNVERIFIED_EXIT": "FM3 Premature Exit",
    "FM4_OVERTHINKING_STARVATION": "FM4 Overthinking",
    "FM5_INTERACTIVE_HANG_OR_ENV_BREAK": "FM5 Hang/Env",
    "FM6_DOMAIN_EXECUTION_DEFICIT": "FM6 Domain Deficit",
}

_HORIZON_BINS: tuple[tuple[str, int, int], ...] = (
    ("1-5", 1, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21-35", 21, 35),
    ("36+", 36, 10**9),
)


def _get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to generate plots. Install with: pip install -e '.[analysis]'"
        ) from exc
    return plt


def _task_counts(trials: Sequence[dict]) -> list[tuple[int, int]]:
    by_task: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for t in trials:
        by_task[(str(t.get("dataset", "")), str(t["task_id"]))].append(bool(t.get("resolved")))
    return [(len(v), sum(1 for x in v if x)) for v in by_task.values()]


def _filter_tb41(trials: Sequence[dict], primary_only: bool = True) -> list[dict]:
    tb41 = [t for t in trials if "tb41" in str(t.get("dataset", "")).lower()]
    term = [t for t in tb41 if t.get("agent") == "terminus-2"]
    if not term:
        return tb41
    if not primary_only:
        return term
    primary = [t for t in term if t.get("thinking_mode") in {"on", "default"}]
    return primary or term


def _short_model(key: str) -> str:
    return key.split("_", 2)[0] + ("_" + key.split("_", 2)[1] if "_" in key else "")


def _plot_fig1_domain_gap(trials: Sequence[dict], out_path: Path) -> Path:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    models = sorted({str(t["model_key"]) for t in trials})
    present_domains = [d for d in CANONICAL_DOMAINS if any(t.get("domain") == d for t in trials)]
    domains = present_domains or list(CANONICAL_DOMAINS)

    if not models:
        ax.text(0.5, 0.5, "No trial data available", ha="center", va="center")
    else:
        width = 0.8 / max(1, len(models))
        xs = list(range(len(domains)))
        for idx, m in enumerate(models):
            vals = []
            for d in domains:
                sub = [t for t in trials if t.get("model_key") == m and t.get("domain") == d]
                vals.append(pass_at_k(_task_counts(sub), 1) * 100.0 if sub else 0.0)
            offsets = [x - 0.4 + width * (idx + 0.5) for x in xs]
            ax.bar(offsets, vals, width=width, label=_short_model(m))
        ax.set_xticks(xs)
        ax.set_xticklabels(domains, rotation=20, ha="right")
        ax.set_ylabel("Pass@1 (%)")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=8)
    ax.set_title("Performance Across Technical Domains (Terminal-Bench 4.1)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_fig2_horizon_decay(trials: Sequence[dict], out_path: Path) -> Path:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    models = sorted({str(t["model_key"]) for t in trials})
    labels = [b[0] for b in _HORIZON_BINS]
    xs = list(range(len(_HORIZON_BINS)))

    if not models:
        ax.text(0.5, 0.5, "No trial data available", ha="center", va="center")
    else:
        for m in models:
            m_trials = [t for t in trials if t.get("model_key") == m]
            ys: list[float] = []
            valid_xs: list[int] = []
            for idx, (_, lo, hi) in enumerate(_HORIZON_BINS):
                sub = [t for t in m_trials if lo <= int(t.get("n_turns") or 0) <= hi]
                if sub:
                    valid_xs.append(idx)
                    ys.append(100.0 * sum(1 for t in sub if t.get("resolved")) / len(sub))
            if valid_xs:
                ax.plot(valid_xs, ys, marker="o", linewidth=2, label=_short_model(m))
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Interaction Horizon (Turns)")
        ax.set_ylabel("Resolution Rate (%)")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=8)
    ax.set_title("Success Rate Decay Across Interaction Horizon")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_fig3_failure_modes_stacked(trials: Sequence[dict], out_path: Path) -> Path:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    failed = [t for t in trials if not t.get("resolved")]
    models = sorted({str(t["model_key"]) for t in failed})

    if not models:
        ax.text(0.5, 0.5, "No failed trials available", ha="center", va="center")
    else:
        xs = list(range(len(models)))
        bottoms = [0.0] * len(models)
        for mode in ALL_FAILURE_MODES:
            heights = []
            for m in models:
                m_fail = [t for t in failed if t.get("model_key") == m]
                cnt = sum(1 for t in m_fail if t.get("failure_mode") == mode)
                heights.append(100.0 * cnt / len(m_fail) if m_fail else 0.0)
            ax.bar(xs, heights, bottom=bottoms, label=_FM_SHORT[mode])
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        ax.set_xticks(xs)
        ax.set_xticklabels([_short_model(m) for m in models], rotation=15, ha="right")
        ax.set_ylabel("Share of Failed Trials (%)")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Failure Mode Distribution (FM1-FM6) per Model")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_fig4_thinking_token_pareto(trials: Sequence[dict], out_path: Path) -> Path:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for t in trials:
        groups[(str(t.get("model_key", "")), str(t.get("thinking_mode", "default")))].append(t)

    if not groups:
        ax.text(0.5, 0.5, "No trial data available", ha="center", va="center")
    else:
        for (m, think), grp in sorted(groups.items()):
            mean_tokens = sum(int(t.get("completion_tokens") or 0) for t in grp) / len(grp)
            rate = pass_at_k(_task_counts(grp), 1) * 100.0
            ax.scatter([mean_tokens], [rate], s=70)
            ax.annotate(
                f"{_short_model(m)} ({think})",
                (mean_tokens, rate),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )
        ax.set_xlabel("Mean Completion Tokens per Trial")
        ax.set_ylabel("Pass@1 (%)")
        ax.set_ylim(-2, 105)
    ax.set_title("Token Cost vs. Resolution Rate Pareto Frontier")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_all_plots(trials: Sequence[dict], out_dir: Path = Path("results/summary")) -> list[Path]:
    """Generate Figures 1-4 as PDF files inside `out_dir` from canonical TB 4.1 runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    canonical = select_canonical_runs(trials)
    tb41_primary = _filter_tb41(canonical, primary_only=True)
    tb41_thinking = _filter_tb41(canonical, primary_only=False)
    return [
        _plot_fig1_domain_gap(tb41_primary, out_dir / "fig1_domain_gap.pdf"),
        _plot_fig2_horizon_decay(tb41_primary, out_dir / "fig2_horizon_decay.pdf"),
        _plot_fig3_failure_modes_stacked(tb41_primary, out_dir / "fig3_failure_modes_stacked.pdf"),
        _plot_fig4_thinking_token_pareto(tb41_thinking, out_dir / "fig4_thinking_token_pareto.pdf"),
    ]
