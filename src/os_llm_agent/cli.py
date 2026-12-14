"""CLI entrypoint bridging Bash pipeline scripts and Python config/command helpers."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import defaultdict
from pathlib import Path

from os_llm_agent.analysis.exporter import export_server_atif, load_exported_dataset
from os_llm_agent.analysis.failure_taxonomy import export_human_audit
from os_llm_agent.utils.config_loader import (
    DEFAULT_CONFIG_DIR,
    ModelSpec,
    load_model_registry,
    load_server_config,
    validate_all_configs,
)
from os_llm_agent.utils.harbor_helper import build_harbor_command, compute_n_concurrent
from os_llm_agent.utils.summary_exporter import export_server_summary
from os_llm_agent.utils.vllm_helper import (
    build_vllm_command,
    detect_gpu_arch,
    has_nvlink,
    wait_vllm_ready,
)


def _format_cmd(cmd: list[str], fmt: str) -> str:
    if fmt == "json":
        return json.dumps(cmd)
    return shlex.join(cmd)


def _get_model_spec(config_dir: Path, model_key: str) -> ModelSpec:
    registry = load_model_registry(config_dir)
    if model_key not in registry.models:
        raise ValueError(
            f"Unknown model key: {model_key!r}. Available: {sorted(registry.models.keys())}"
        )
    return registry.models[model_key]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="os-llm-agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-configs")
    p_val.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)

    p_vllm = sub.add_parser("build-vllm-cmd")
    p_vllm.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p_vllm.add_argument("--server", required=True)
    p_vllm.add_argument("--model", required=True)
    p_vllm.add_argument("--gpu-arch", default=None)
    nvlink_grp = p_vllm.add_mutually_exclusive_group()
    nvlink_grp.add_argument("--nvlink", dest="nvlink", action="store_true", default=None)
    nvlink_grp.add_argument("--no-nvlink", dest="nvlink", action="store_false")
    p_vllm.add_argument("--host", default="0.0.0.0")
    p_vllm.add_argument("--port", type=int, default=None)
    p_vllm.add_argument("--format", choices=["shell", "json"], default="shell")

    p_wait = sub.add_parser("wait-vllm-ready")
    p_wait.add_argument("--host", default="127.0.0.1")
    p_wait.add_argument("--port", type=int, default=8000)
    p_wait.add_argument("--timeout", type=float, default=900.0)
    p_wait.add_argument("--poll-interval", type=float, default=2.0)
    p_wait.add_argument("--pid", type=int, default=None)

    p_harbor = sub.add_parser("build-harbor-cmd")
    p_harbor.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p_harbor.add_argument("--server", required=True)
    p_harbor.add_argument("--model", required=True)
    p_harbor.add_argument("--suite", required=True)
    p_harbor.add_argument("--agent", required=True)
    p_harbor.add_argument("--thinking", default="default")
    p_harbor.add_argument("--k", type=int, required=True)
    p_harbor.add_argument("--n-concurrent", type=int, required=True)
    p_harbor.add_argument("--run-id", required=True)
    p_harbor.add_argument("--jobs-dir", default="jobs")
    p_harbor.add_argument("--format", choices=["shell", "json"], default="shell")

    p_queue = sub.add_parser("list-queue")
    p_queue.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p_queue.add_argument("--server", required=True)
    p_queue.add_argument("--mode", required=True)
    p_queue.add_argument("--only-model", default=None)

    p_conc = sub.add_parser("compute-concurrency")
    p_conc.add_argument("--avail-ram-gb", type=float, required=True)

    p_exp = sub.add_parser("export-summary")
    p_exp.add_argument("--server", required=True)
    p_exp.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    p_exp.add_argument("--out-dir", type=Path, default=Path("results/exported"))

    p_atif = sub.add_parser("export-atif")
    p_atif.add_argument("--server", required=True)
    p_atif.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    p_atif.add_argument("--out-dir", type=Path, default=Path("results/exported"))
    p_atif.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)

    p_audit = sub.add_parser("export-human-audit")
    p_audit.add_argument("--exported-dir", type=Path, default=Path("results/exported"))
    p_audit.add_argument(
        "--out-file", type=Path, default=Path("results/summary/human_audit_sheet.md")
    )
    p_audit.add_argument("--per-mode", type=int, default=5)
    p_audit.add_argument("--seed", type=int, default=42)

    p_meta = sub.add_parser("model-info")
    p_meta.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p_meta.add_argument("--model", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the `os-llm-agent` CLI and return an exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-configs":
        validate_all_configs(args.config_dir)
        print("All configurations are valid.")
        return 0

    if args.command == "build-vllm-cmd":
        server_cfg = load_server_config(args.server, args.config_dir)
        model_spec = _get_model_spec(args.config_dir, args.model)
        arch = detect_gpu_arch(override=args.gpu_arch)
        nvlink = has_nvlink() if args.nvlink is None else args.nvlink
        cmd = build_vllm_command(
            server_cfg=server_cfg,
            model_spec=model_spec,
            gpu_arch=arch,
            has_nvlink=nvlink,
            host=args.host,
            port=args.port,
        )
        print(_format_cmd(cmd, args.format))
        return 0

    if args.command == "wait-vllm-ready":
        report = wait_vllm_ready(
            base_url=f"http://{args.host}:{args.port}",
            timeout_s=args.timeout,
            poll_interval_s=args.poll_interval,
            pid=args.pid,
        )
        print(
            f"READY model={report.served_model_id} "
            f"tokens_per_sec={report.tokens_per_sec}"
        )
        return 0

    if args.command == "build-harbor-cmd":
        load_server_config(args.server, args.config_dir)
        model_spec = _get_model_spec(args.config_dir, args.model)
        cmd = build_harbor_command(
            suite=args.suite,
            agent=args.agent,
            model_spec=model_spec,
            thinking=args.thinking,
            k=args.k,
            n_concurrent=args.n_concurrent,
            run_id=args.run_id,
            jobs_dir=args.jobs_dir,
            config_dir=args.config_dir,
        )
        print(_format_cmd(cmd, args.format))
        return 0

    if args.command == "list-queue":
        server_cfg = load_server_config(args.server, args.config_dir)
        if args.mode not in server_cfg.modes:
            raise ValueError(
                f"Unknown mode '{args.mode}' for server '{args.server}'"
            )
        jobs = server_cfg.modes[args.mode]
        if args.only_model:
            jobs = [j for j in jobs if j.model_key == args.only_model]
        for job in jobs:
            print(
                f"{job.job_id}\t{job.model_key}\t{job.suite}\t"
                f"{job.agent}\t{job.thinking}\t{job.k}"
            )
        return 0

    if args.command == "compute-concurrency":
        print(compute_n_concurrent(args.avail_ram_gb))
        return 0

    if args.command == "export-summary":
        export_server_summary(
            server=args.server,
            jobs_dir=args.jobs_dir,
            out_dir=args.out_dir,
        )
        return 0

    if args.command == "export-atif":
        exported = export_server_atif(
            server=args.server,
            jobs_dir=args.jobs_dir,
            out_dir=args.out_dir,
            config_dir=args.config_dir,
        )
        print(f"Exported {len(exported)} ATIF run(s) for server={args.server}")
        return 0

    if args.command == "export-human-audit":
        trials, steps = load_exported_dataset(args.exported_dir)
        steps_by_key: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for s in steps:
            steps_by_key[(str(s["run_id"]), str(s["task_id"]), int(s["trial_idx"]))].append(s)
        sampled = export_human_audit(
            trials=trials,
            steps_by_key=steps_by_key,
            out_path=args.out_file,
            per_mode=args.per_mode,
            seed=args.seed,
        )
        print(f"Wrote {len(sampled)} sampled trial(s) to {args.out_file}")
        return 0

    if args.command == "model-info":
        spec = _get_model_spec(args.config_dir, args.model)
        print(json.dumps(spec.model_dump()))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
