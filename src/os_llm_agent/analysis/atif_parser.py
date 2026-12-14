"""Fault-tolerant parser for Harbor job directories and ATIF trajectories."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import yaml

from os_llm_agent.utils.config_loader import DEFAULT_CONFIG_DIR, load_model_registry

CANONICAL_DOMAINS: tuple[str, ...] = (
    "Software",
    "Science",
    "Machine Learning",
    "Operations",
    "Security",
    "Hardware",
    "Media",
)

OBS_COMPACT_THRESHOLD = 1000
OBS_HEAD_TAIL_CHARS = 300
VERIFIER_SNIPPET_CHARS = 600

_CANONICAL_DOMAIN_BY_LOWER = {d.lower(): d for d in CANONICAL_DOMAINS}
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_BASH_BLOCK_RE = re.compile(r"```(?:bash|sh|shell)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_EXIT_CODE_RE = re.compile(
    r"(?:(?:exit\s*(?:code|status)|returncode)\s*[:=]\s*(-?\d+)|<returncode>\s*(-?\d+)\s*</returncode>)",
    re.IGNORECASE,
)
_EXIT_FUNC_NAMES = frozenset({"task_complete", "finish", "submit", "complete_task", "done"})
_MINI_SWE_EXIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_TIMEOUT_PATTERNS = (
    "command timed out",
    "timed out after",
    "timeout expired",
    "timeouterror",
    "execution timed out",
)


def _safe_json(path: Path) -> tuple[dict | None, bool]:
    if not path.exists():
        return None, False
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return (data if isinstance(data, dict) else None), not isinstance(data, dict)
    except (json.JSONDecodeError, OSError):
        return None, True


def load_domain_map(path: Path | None) -> dict[str, str]:
    """Load task_id -> domain mapping from tb41_task_domains.yaml (empty dict if missing)."""
    if path is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    tasks = data.get("tasks")
    if not isinstance(tasks, dict):
        return {}
    return {str(k): str(v) for k, v in tasks.items() if v}


def compact_observation(text: str) -> str:
    """Keep full text if <= 1000 chars, else keep head 300 + tail 300 with truncation marker."""
    if len(text) <= OBS_COMPACT_THRESHOLD:
        return text
    omitted = len(text) - 2 * OBS_HEAD_TAIL_CHARS
    return (
        f"{text[:OBS_HEAD_TAIL_CHARS]}"
        f"\n... [truncated {omitted} chars] ...\n"
        f"{text[-OBS_HEAD_TAIL_CHARS:]}"
    )


def _as_dict(val: object) -> dict:
    return val if isinstance(val, dict) else {}


def _safe_int(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        try:
            return int(float(val))
        except ValueError:
            return default
    return default


def _parse_iso_duration(result: dict | None) -> float:
    if not isinstance(result, dict):
        return 0.0
    if isinstance(result.get("duration_sec"), (int, float)):
        return float(result["duration_sec"])
    start_s = result.get("started_at")
    end_s = result.get("finished_at")
    if isinstance(start_s, str) and isinstance(end_s, str):
        try:
            t0 = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(end_s.replace("Z", "+00:00"))
            if (t0.tzinfo is None) != (t1.tzinfo is None):
                t0 = t0.replace(tzinfo=None)
                t1 = t1.replace(tzinfo=None)
            return max(0.0, (t1 - t0).total_seconds())
        except (ValueError, TypeError):
            return 0.0
    return 0.0


def _extract_reward_and_resolved(result: dict | None) -> tuple[float, bool]:
    if not isinstance(result, dict):
        return 0.0, False
    rewards = _as_dict(_as_dict(result.get("verifier_result")).get("rewards"))
    if rewards:
        val = rewards.get("reward")
        if not isinstance(val, (int, float)):
            nums = [v for v in rewards.values() if isinstance(v, (int, float))]
            val = nums[0] if nums else 0.0
        reward = float(val)
        return reward, reward >= 1.0
    if isinstance(result.get("reward"), (int, float)):
        reward = float(result["reward"])
        return reward, reward >= 1.0
    if isinstance(result.get("resolved"), bool):
        return (1.0 if result["resolved"] else 0.0), result["resolved"]
    return 0.0, False


def _resolve_domain(task_id: str, result: dict | None, domain_map: dict[str, str]) -> str:
    """Strict fallback: (1) YAML map -> (2) result.json metadata -> (3) 'Unknown'."""
    if task_id in domain_map:
        raw = domain_map[task_id].strip()
        return _CANONICAL_DOMAIN_BY_LOWER.get(raw.lower(), raw)
    if isinstance(result, dict):
        task_meta = _as_dict(result.get("task_metadata"))
        cfg_task = _as_dict(_as_dict(result.get("config")).get("task"))
        for candidate in (
            result.get("domain"),
            result.get("category"),
            task_meta.get("domain"),
            task_meta.get("category"),
            cfg_task.get("domain"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                raw = candidate.strip()
                return _CANONICAL_DOMAIN_BY_LOWER.get(raw.lower(), raw)
    return "Unknown"


def _extract_exception_text(result: dict | None) -> tuple[str, str]:
    if not isinstance(result, dict):
        return "", ""
    exc = result.get("exception_info")
    if isinstance(exc, dict):
        etype = str(exc.get("exception_type") or "")
        emsg = str(exc.get("exception_message") or exc.get("message") or "")
        return etype, emsg
    return "", ""


def _read_verifier_snippet(trial_dir: Path, exc_type: str, exc_msg: str) -> str:
    for rel in (
        Path("verifier") / "test-stdout.txt",
        Path("verifier") / "test-stderr.txt",
        Path("trial.log"),
    ):
        p = trial_dir / rel
        if p.exists():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text[-VERIFIER_SNIPPET_CHARS:]
    if exc_type or exc_msg:
        return f"{exc_type}: {exc_msg}".strip(": ")[:VERIFIER_SNIPPET_CHARS]
    return ""


def _extract_command_and_exit(step: dict, clean_message: str) -> tuple[str, bool]:
    commands: list[str] = []
    is_exit = False

    tool_calls = step.get("tool_calls") or []
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fname = str(tc.get("function_name") or tc.get("name") or "").strip().lower()
            args = tc.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {}

            if fname in _EXIT_FUNC_NAMES or args.get("is_task_complete") is True:
                is_exit = True
                if not any(k in args for k in ("command", "keystrokes", "cmd", "commands")):
                    commands.append(fname or "task_complete")
                    continue

            if isinstance(args.get("commands"), list):
                for item in args["commands"]:
                    if isinstance(item, dict) and item.get("keystrokes"):
                        commands.append(str(item["keystrokes"]).strip())
                    elif isinstance(item, str) and item.strip():
                        commands.append(item.strip())
                continue

            cmd_val = (
                args.get("command")
                or args.get("keystrokes")
                or args.get("cmd")
                or args.get("raw")
            )
            if isinstance(cmd_val, str) and cmd_val.strip():
                commands.append(cmd_val.strip())
            elif fname:
                commands.append(fname)

    # Fallback: Terminus JSON action (raw or fenced) or fenced bash blocks inside message.
    if not commands and clean_message:
        json_candidates = [clean_message] + [m.group(1) for m in _JSON_BLOCK_RE.finditer(clean_message)]
        for cand in json_candidates:
            try:
                parsed = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                if parsed.get("is_task_complete") is True:
                    is_exit = True
                cmds = parsed.get("commands")
                if isinstance(cmds, list):
                    for item in cmds:
                        if isinstance(item, dict) and item.get("keystrokes"):
                            commands.append(str(item["keystrokes"]).strip())
                        elif isinstance(item, str) and item.strip():
                            commands.append(item.strip())
                if commands or is_exit:
                    break

        if not commands:
            for m in _BASH_BLOCK_RE.finditer(clean_message):
                block = m.group(1).strip()
                if block:
                    commands.append(block)

    joined = "\n".join(commands).strip()
    if _MINI_SWE_EXIT_MARKER in joined or _MINI_SWE_EXIT_MARKER in clean_message:
        is_exit = True
    return joined, is_exit


def _extract_observation_text(step: dict) -> str:
    obs = step.get("observation")
    if isinstance(obs, str):
        return obs
    if isinstance(obs, dict):
        results = obs.get("results")
        if isinstance(results, list):
            parts = []
            for item in results:
                if isinstance(item, dict) and item.get("content") is not None:
                    parts.append(str(item["content"]))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        if obs.get("content") is not None:
            return str(obs["content"])
    return ""


def _infer_exit_code_hint(obs_text: str) -> int | None:
    if not obs_text:
        return None
    matches = list(_EXIT_CODE_RE.finditer(obs_text))
    if matches:
        last = matches[-1]
        code_str = last.group(1) if last.group(1) is not None else last.group(2)
        if code_str is not None:
            return int(code_str)
    lower = obs_text.lower()
    if any(
        tok in lower
        for tok in ("traceback (most recent call last)", "command not found", "fatal error:", "error:")
    ):
        return 1
    return None


def _is_step_timeout(obs_text: str, step: dict) -> bool:
    if step.get("is_timeout") is True:
        return True
    lower = obs_text.lower()
    return any(p in lower for p in _TIMEOUT_PATTERNS)


def _find_trajectory_path(trial_dir: Path) -> Path:
    for candidate in (trial_dir / "agent" / "trajectory.json", trial_dir / "trajectory.json"):
        if candidate.exists():
            return candidate
    agent_dir = trial_dir / "agent"
    if agent_dir.is_dir():
        matches = sorted(agent_dir.glob("*trajectory*.json"))
        if matches:
            return matches[0]
    return trial_dir / "agent" / "trajectory.json"


def _is_trial_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any((path / rel).exists() for rel in (Path("result.json"), Path("trajectory.json"), Path("trial.log"))):
        return True
    agent_dir = path / "agent"
    return agent_dir.is_dir() and any(agent_dir.glob("*trajectory*.json"))


def parse_job_directory(
    run_dir: Path,
    domain_map_path: Path | None = None,
    config_dir: Path = DEFAULT_CONFIG_DIR,
) -> tuple[list[dict], list[dict]]:
    """Parse a Harbor job directory into `(trials, steps_digest)` lists."""
    manifest, _ = _safe_json(run_dir / "run_manifest.json")
    manifest = manifest or {}

    run_id = str(manifest.get("run_id") or run_dir.name)
    server = str(manifest.get("server") or run_id.split("_", 1)[0])
    dataset = str(manifest.get("suite") or manifest.get("dataset") or "unknown")
    model_key = str(manifest.get("model_key") or "unknown")
    agent = str(manifest.get("agent") or "unknown")
    thinking_mode = str(manifest.get("thinking") or "default")

    hf_repo = str(manifest.get("hf_repo") or "")
    max_model_len = 32768
    registry_path = config_dir / "models" / "model_registry.yaml"
    if registry_path.exists():
        registry = load_model_registry(config_dir)
        spec = registry.models.get(model_key)
        if spec is not None:
            if not hf_repo:
                hf_repo = spec.hf_repo_fp8_or_native
            max_model_len = spec.max_model_len

    eff_domain_path = domain_map_path or (config_dir / "benchmarks" / "tb41_task_domains.yaml")
    domain_map = load_domain_map(eff_domain_path)

    trial_dirs = sorted(p for p in run_dir.iterdir() if _is_trial_dir(p))
    task_seen_counts: dict[str, int] = {}
    trials: list[dict] = []
    all_steps: list[dict] = []

    for tdir in trial_dirs:
        result, _ = _safe_json(tdir / "result.json")
        task_id = str(
            (result or {}).get("task_name")
            or (result or {}).get("task_id")
            or tdir.name.split("__", 1)[0]
        )
        trial_idx = task_seen_counts.get(task_id, 0)
        task_seen_counts[task_id] = trial_idx + 1

        reward, resolved = _extract_reward_and_resolved(result)
        duration_sec = _parse_iso_duration(result)
        domain = _resolve_domain(task_id, result, domain_map)
        exc_type, exc_msg = _extract_exception_text(result)
        verifier_snippet = _read_verifier_snippet(tdir, exc_type, exc_msg)

        traj_path = _find_trajectory_path(tdir)
        traj, traj_corrupt = _safe_json(traj_path)

        trial_steps: list[dict] = []
        max_turn_prompt_tokens = 0
        sum_prompt_tokens = 0
        sum_completion_tokens = 0
        sum_native_thinking_tokens = 0
        sum_thought_chars = 0
        sum_non_thought_chars = 0

        if traj is not None and isinstance(traj.get("steps"), list):
            step_counter = 0
            for raw_step in traj["steps"]:
                if not isinstance(raw_step, dict):
                    continue
                source = str(raw_step.get("source") or "").lower()
                if source and source != "agent":
                    continue

                step_counter += 1
                raw_msg = str(raw_step.get("message") or "")
                reasoning_parts: list[str] = []
                if isinstance(raw_step.get("reasoning_content"), str) and raw_step["reasoning_content"]:
                    reasoning_parts.append(raw_step["reasoning_content"])
                for m in _THINK_RE.finditer(raw_msg):
                    if m.group(1).strip():
                        reasoning_parts.append(m.group(1).strip())
                thought_text = "\n".join(reasoning_parts).strip()
                clean_msg = _THINK_RE.sub("", raw_msg).strip()

                command_text, is_exit = _extract_command_and_exit(raw_step, clean_msg)
                obs_full = _extract_observation_text(raw_step)
                obs_chars = len(obs_full)
                thought_chars = len(thought_text)

                step_metrics = _as_dict(raw_step.get("metrics"))
                pt = _safe_int(step_metrics.get("prompt_tokens"))
                ct = _safe_int(step_metrics.get("completion_tokens"))
                tt = _safe_int(step_metrics.get("reasoning_tokens"))

                thought_est = tt if tt > 0 else (thought_chars // 4)
                max_turn_prompt_tokens = max(max_turn_prompt_tokens, pt)
                sum_prompt_tokens += pt
                sum_completion_tokens += ct
                sum_native_thinking_tokens += tt
                sum_thought_chars += thought_chars
                sum_non_thought_chars += len(clean_msg) + (len(command_text) if command_text not in clean_msg else 0)

                trial_steps.append(
                    {
                        "run_id": run_id,
                        "task_id": task_id,
                        "trial_idx": trial_idx,
                        "step_idx": step_counter,
                        "thought_chars": thought_chars,
                        "thought_est_tokens": thought_est,
                        "command_text": command_text,
                        "obs_chars": obs_chars,
                        "obs_est_tokens": obs_chars // 4,
                        "obs_snippet": compact_observation(obs_full),
                        "exit_code_hint": _infer_exit_code_hint(obs_full),
                        "is_timeout": _is_step_timeout(obs_full, raw_step),
                        "is_exit_action": is_exit,
                    }
                )

        # Resolve token totals preferring result.agent_result -> traj.final_metrics -> step sums.
        agent_res = _as_dict(_as_dict(result).get("agent_result"))
        final_metrics = _as_dict(_as_dict(traj).get("final_metrics"))
        prompt_tokens = (
            _safe_int(agent_res.get("n_input_tokens"))
            or _safe_int(final_metrics.get("total_prompt_tokens"))
            or sum_prompt_tokens
        )
        completion_tokens = (
            _safe_int(agent_res.get("n_output_tokens"))
            or _safe_int(final_metrics.get("total_completion_tokens"))
            or sum_completion_tokens
        )
        native_thinking = (
            _safe_int(agent_res.get("n_reasoning_tokens"))
            or _safe_int(final_metrics.get("total_reasoning_tokens"))
            or sum_native_thinking_tokens
        )
        if native_thinking > 0:
            thinking_tokens = native_thinking
        elif sum_thought_chars > 0 and completion_tokens > 0:
            # Keep character-estimated thinking tokens on the same BPE scale as completion_tokens.
            total_out_chars = sum_thought_chars + sum_non_thought_chars
            thinking_tokens = round(completion_tokens * (sum_thought_chars / max(1, total_out_chars)))
        else:
            thinking_tokens = sum_thought_chars // 4

        # Determine trial execution status fault-tolerantly.
        exc_blob = f"{exc_type} {exc_msg}".lower()
        if "container" in exc_blob or "docker" in exc_blob or "agentsetuptimeout" in exc_blob:
            status = "harness_error"
        elif "timeout" in exc_blob:
            status = "timeout"
        elif "max_iter" in exc_blob or "max_turn" in exc_blob or "max_step" in exc_blob:
            status = "max_iterations"
        elif traj is None or traj_corrupt:
            status = "harness_error"
        elif exc_type:
            status = "error"
        else:
            status = "completed"

        trial_record = {
            "run_id": run_id,
            "server": server,
            "dataset": dataset,
            "task_id": task_id,
            "domain": domain,
            "model_key": model_key,
            "hf_repo": hf_repo or "unknown",
            "agent": agent,
            "thinking_mode": thinking_mode,
            "trial_idx": trial_idx,
            "resolved": resolved,
            "reward": reward,
            "status": status,
            "duration_sec": duration_sec,
            "n_turns": len(trial_steps),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "thinking_tokens": thinking_tokens,
            "max_turn_prompt_tokens": max_turn_prompt_tokens,
            "max_model_len": max_model_len,
            "failure_mode": "NONE",
            "failure_tags": [],
            "verifier_error_snippet": verifier_snippet,
            "exception_message": f"{exc_type}: {exc_msg}".strip(": "),
        }
        trials.append(trial_record)
        all_steps.extend(trial_steps)

    return trials, all_steps
