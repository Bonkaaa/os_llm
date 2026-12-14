"""Sprint 2 analysis engine: ATIF parsing, compact export, metrics, taxonomy, tables, and plots."""

from __future__ import annotations

from os_llm_agent.analysis.atif_parser import parse_job_directory
from os_llm_agent.analysis.exporter import (
    export_server_atif,
    load_exported_dataset,
    select_canonical_runs,
)
from os_llm_agent.analysis.failure_taxonomy import classify_trial_failure, export_human_audit
from os_llm_agent.analysis.metrics import (
    cohens_kappa,
    exact_paired_permutation_test,
    latent_capability_gap,
    mcnemar_test,
    pass_at_k,
    pass_at_k_task,
    pass_hat_k,
    pass_hat_k_task,
    task_clustered_bootstrap_ci,
)

__all__ = [
    "classify_trial_failure",
    "cohens_kappa",
    "exact_paired_permutation_test",
    "export_human_audit",
    "export_server_atif",
    "latent_capability_gap",
    "load_exported_dataset",
    "mcnemar_test",
    "parse_job_directory",
    "pass_at_k",
    "pass_at_k_task",
    "pass_hat_k",
    "pass_hat_k_task",
    "task_clustered_bootstrap_ci",
]
