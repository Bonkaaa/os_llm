"""Deterministic FM1-FM6 failure mode taxonomy and stratified human-audit exporter."""

from __future__ import annotations

import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Mapping, Sequence

FM1 = "FM1_CONTEXT_OVERFLOW"
FM2 = "FM2_ACTION_STAGNATION_LOOP"
FM3 = "FM3_PREMATURE_UNVERIFIED_EXIT"
FM4 = "FM4_OVERTHINKING_STARVATION"
FM5 = "FM5_INTERACTIVE_HANG_OR_ENV_BREAK"
FM6 = "FM6_DOMAIN_EXECUTION_DEFICIT"

# Waterfall priority order per Sprint 2 specification.
WATERFALL_ORDER: tuple[str, ...] = (FM1, FM4, FM5, FM2, FM3, FM6)
ALL_FAILURE_MODES: tuple[str, ...] = (FM1, FM2, FM3, FM4, FM5, FM6)

# Quantitative deterministic thresholds (Sprint 2 §2.3).
FM1_CONTEXT_RATIO = 0.92
FM1_LOG_FLOOD_CHARS = 30_000
FM4_THINKING_RATIO = 0.75
FM4_MAX_COMMANDS = 6
FM5_CONSECUTIVE_TIMEOUTS = 2
FM2_WINDOW = 4
FM2_MIN_SIMILAR = 3
FM2_SIMILARITY_THRESHOLD = 0.85
FM3_CHECK_TAIL_STEPS = 3

_CONTEXT_ERR_RE = re.compile(
    r"maximum context length|max_model_len|context_length_exceeded|context window|too many tokens",
    re.IGNORECASE,
)
_RESPONSE_BREAK_RE = re.compile(
    r"parseerror|jsondecodeerror|invalid json|malformed response|failed to parse|truncated response",
    re.IGNORECASE,
)
_INTERACTIVE_CMD_RE = re.compile(
    r"\b(?:vim|vi|nvim|nano|less|more|top|htop|gdb|man|ssh|passwd|tmux\s+attach)\b",
    re.IGNORECASE,
)
_INTERACTIVE_PROMPT_RE = re.compile(r"\[y/n\]|\(y/n\)|continue\?\s*\[", re.IGNORECASE)
_ENV_BREAK_RE = re.compile(
    r"(?:no such file or directory.*(?:/tests|test_outputs|verifier)|"
    r"verifier.*(?:failed|missing|broken|not found)|"
    r"harness_error|containerstarterror|agentsetuptimeout|container.*(?:crash|died|not running))",
    re.IGNORECASE,
)
_ERROR_OBS_RE = re.compile(
    r"traceback|error:|command not found|failed|exception|fatal:|permission denied|syntaxerror",
    re.IGNORECASE,
)
# Anchored to command positions (start of line or after shell separators) so filenames like `test.sh` or `file.tmp` do not match.
_CMD_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])+")
_VERIFY_START_RE = re.compile(
    r"^\s*(?:sudo\s+)?(?:(?:pytest|unittest|test|head|tail|ls|grep|rg|diff|curl|wget|wc|stat|file|"
    r"md5sum|sha256sum|jq|check|verify|assert)(?:\s|$)|"
    r"python3?\s+-m\s+(?:pytest|unittest)\b|"
    r"python3?\s+-c\b|"
    r"echo\s+\$\?|"
    r"cat\s+(?!<<)(?![^;\n]*>))",
    re.IGNORECASE,
)


def _norm_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _cmd_similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    toks_a, toks_b = set(na.split()), set(nb.split())
    jaccard = len(toks_a & toks_b) / len(toks_a | toks_b)
    seq = SequenceMatcher(None, na, nb).ratio()
    return max(jaccard, seq)


def _is_error_step(step: dict) -> bool:
    code = step.get("exit_code_hint")
    if isinstance(code, int) and code != 0:
        return True
    obs = str(step.get("obs_snippet") or "")
    return bool(_ERROR_OBS_RE.search(obs))


def _is_verify_command(command_text: str) -> bool:
    for seg in _CMD_SPLIT_RE.split(command_text):
        seg = seg.strip()
        if seg and _VERIFY_START_RE.match(seg):
            return True
    return False


def _check_fm1(trial: dict, steps: Sequence[dict], max_model_len: int) -> bool:
    err_blob = f"{trial.get('exception_message', '')} {trial.get('verifier_error_snippet', '')}"
    if _CONTEXT_ERR_RE.search(err_blob):
        return True
    if max_model_len > 0 and trial.get("max_turn_prompt_tokens", 0) >= FM1_CONTEXT_RATIO * max_model_len:
        return True
    for i, step in enumerate(steps):
        if int(step.get("obs_chars") or 0) > FM1_LOG_FLOOD_CHARS:
            # Only match response/format breakage in subsequent turns, not ordinary failing shell commands.
            for nxt in steps[i + 1 :]:
                cmd = str(nxt.get("command_text") or "").strip()
                obs = str(nxt.get("obs_snippet") or "")
                if not cmd or _RESPONSE_BREAK_RE.search(obs) or _CONTEXT_ERR_RE.search(obs):
                    return True
    return False


def _check_fm4(trial: dict, steps: Sequence[dict]) -> bool:
    status = str(trial.get("status") or "").lower()
    if status not in {"timeout", "max_iterations"}:
        return False
    completion_tokens = int(trial.get("completion_tokens") or 0)
    thinking_tokens = int(trial.get("thinking_tokens") or 0)
    if thinking_tokens <= 0 and steps:
        thinking_tokens = sum(int(s.get("thought_est_tokens") or 0) for s in steps)
    total_out = max(completion_tokens, thinking_tokens)
    if total_out <= 0:
        return False
    exec_cmds = sum(
        1 for s in steps if str(s.get("command_text") or "").strip() and not s.get("is_exit_action")
    )
    return (thinking_tokens / total_out) >= FM4_THINKING_RATIO and exec_cmds <= FM4_MAX_COMMANDS


def _check_fm5(trial: dict, steps: Sequence[dict]) -> bool:
    if str(trial.get("status") or "").lower() == "harness_error":
        return True
    verifier_blob = f"{trial.get('verifier_error_snippet', '')} {trial.get('exception_message', '')}"
    if _ENV_BREAK_RE.search(verifier_blob):
        return True

    consec = 0
    in_interactive_hang = False
    for step in steps:
        cmd = str(step.get("command_text") or "")
        obs = str(step.get("obs_snippet") or "")
        is_interactive = bool(
            _INTERACTIVE_CMD_RE.search(cmd) or _INTERACTIVE_PROMPT_RE.search(obs)
        )
        if step.get("is_timeout"):
            if is_interactive or in_interactive_hang:
                in_interactive_hang = True
                consec += 1
                if consec >= FM5_CONSECUTIVE_TIMEOUTS:
                    return True
            else:
                consec = 0
        else:
            in_interactive_hang = False
            consec = 0
    return False


def _check_fm2(steps: Sequence[dict]) -> bool:
    if len(steps) < FM2_MIN_SIMILAR:
        return False
    win_size = min(FM2_WINDOW, len(steps))
    for start in range(len(steps) - win_size + 1):
        window = steps[start : start + win_size]
        err_steps = [
            s for s in window if str(s.get("command_text") or "").strip() and _is_error_step(s)
        ]
        if len(err_steps) < FM2_MIN_SIMILAR:
            continue
        # Check if any anchor command in the window matches >= 3 error steps with same error obs.
        for anchor in err_steps:
            anchor_cmd = str(anchor.get("command_text") or "")
            anchor_obs = _norm_text(str(anchor.get("obs_snippet") or ""))
            matches = 0
            for cand in err_steps:
                cand_cmd = str(cand.get("command_text") or "")
                cand_obs = _norm_text(str(cand.get("obs_snippet") or ""))
                cmd_sim = _cmd_similarity(anchor_cmd, cand_cmd)
                if not anchor_obs and not cand_obs:
                    obs_sim = 1.0
                elif not anchor_obs or not cand_obs:
                    obs_sim = 0.0
                else:
                    obs_sim = _cmd_similarity(anchor_obs, cand_obs)
                if cmd_sim >= FM2_SIMILARITY_THRESHOLD and obs_sim >= 0.70:
                    matches += 1
            if matches >= FM2_MIN_SIMILAR:
                return True
    return False


def _check_fm3(steps: Sequence[dict]) -> bool:
    exit_indices = [i for i, s in enumerate(steps) if s.get("is_exit_action")]
    if not exit_indices:
        return False
    last_exit = exit_indices[-1]
    prior = [s for s in steps[:last_exit] if str(s.get("command_text") or "").strip()]
    if not prior:
        return True
    if _is_error_step(prior[-1]):
        return True
    tail = prior[-FM3_CHECK_TAIL_STEPS:]
    has_verify = any(_is_verify_command(str(s.get("command_text") or "")) for s in tail)
    return not has_verify


def classify_trial_failure(
    trial: dict,
    steps: Sequence[dict],
    max_model_len: int | None = None,
) -> tuple[str, list[str]]:
    """Classify a trial into `(primary_failure_mode, failure_tags)` using FM1-FM6 waterfall rules."""
    if trial.get("resolved"):
        return "NONE", []

    eff_max_len = int(max_model_len if max_model_len is not None else trial.get("max_model_len") or 32768)
    checks = {
        FM1: _check_fm1(trial, steps, eff_max_len),
        FM4: _check_fm4(trial, steps),
        FM5: _check_fm5(trial, steps),
        FM2: _check_fm2(steps),
        FM3: _check_fm3(steps),
    }
    tags = [mode for mode in WATERFALL_ORDER[:-1] if checks.get(mode)]
    if not tags:
        return FM6, [FM6]
    return tags[0], tags


def export_human_audit(
    trials: Sequence[dict],
    steps_by_key: Mapping[tuple[str, str, int], Sequence[dict]],
    out_path: Path,
    per_mode: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Stratified sample up to `per_mode` failed trials per FM1-FM6 into a Markdown audit sheet."""
    rng = random.Random(seed)
    by_mode: dict[str, list[dict]] = {mode: [] for mode in ALL_FAILURE_MODES}
    for t in trials:
        if t.get("resolved"):
            continue
        mode = str(t.get("failure_mode") or FM6)
        if mode in by_mode:
            by_mode[mode].append(t)

    sampled: list[dict] = []
    for mode in ALL_FAILURE_MODES:
        pool = list(by_mode[mode])
        pool.sort(key=lambda x: (str(x.get("run_id")), str(x.get("task_id")), int(x.get("trial_idx", 0))))
        if len(pool) > per_mode:
            sampled.extend(rng.sample(pool, per_mode))
        else:
            sampled.extend(pool)

    lines: list[str] = [
        "# Human Audit Sheet — Failure Taxonomy Verification (`FM1`–`FM6`)",
        "",
        f"Total sampled failed trials: **{len(sampled)}** (up to {per_mode} per category, seed={seed}).",
        "",
        "Fill the **Human Label** column with one of `FM1`..`FM6` (full code or short code) to compute Cohen's $\\kappa$.",
        "",
        "| # | Run ID | Task ID | Trial | Model | Auto Label | Human Label | Notes |",
        "|---:|---|---|---:|---|---|---|---|",
    ]
    for idx, t in enumerate(sampled, start=1):
        lines.append(
            f"| {idx} | `{t.get('run_id', '')}` | `{t.get('task_id', '')}` | "
            f"{t.get('trial_idx', 0)} | `{t.get('model_key', '')}` | "
            f"`{t.get('failure_mode', '')}` |  |  |"
        )

    lines.append("")
    lines.append("## Trial Evidence Snippets")
    lines.append("")
    for idx, t in enumerate(sampled, start=1):
        key = (str(t.get("run_id", "")), str(t.get("task_id", "")), int(t.get("trial_idx", 0)))
        t_steps = sorted(steps_by_key.get(key, []), key=lambda s: int(s.get("step_idx", 0)))
        tail_cmds = [str(s.get("command_text", ""))[:120] for s in t_steps[-3:]]
        lines.extend(
            [
                f"### {idx}. `{t.get('task_id', '')}` (trial {t.get('trial_idx', 0)}) — Auto: `{t.get('failure_mode', '')}`",
                f"- **Run:** `{t.get('run_id', '')}` | **Model:** `{t.get('model_key', '')}` | "
                f"**Status:** `{t.get('status', '')}` | **Turns:** {t.get('n_turns', 0)} | "
                f"**Max Prompt Tokens:** {t.get('max_turn_prompt_tokens', 0)}",
                f"- **All Auto Tags:** `{', '.join(t.get('failure_tags') or [])}`",
                f"- **Last Commands:** `{ ' ; '.join(c for c in tail_cmds if c) or '(none)' }`",
                f"- **Verifier Snippet:** `{str(t.get('verifier_error_snippet') or '')[:240].replace(chr(10), ' ')}`",
                "",
            ]
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return sampled
