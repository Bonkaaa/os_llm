"""Unit tests for deterministic FM1-FM6 failure taxonomy and human audit export."""

from __future__ import annotations

from pathlib import Path

from os_llm_agent.analysis.failure_taxonomy import (
    FM1,
    FM2,
    FM3,
    FM4,
    FM5,
    FM6,
    classify_trial_failure,
    export_human_audit,
)


def _base_trial(**overrides) -> dict:
    trial = {
        "run_id": "neptune_tb41_cpu_terminus-2_M1_think-on_k3",
        "server": "neptune",
        "dataset": "tb41_cpu",
        "task_id": "sample-task",
        "domain": "Software",
        "model_key": "M1_qwen4_35b_a3b",
        "hf_repo": "Qwen/Qwen4-35B-A3B-FP8",
        "agent": "terminus-2",
        "thinking_mode": "on",
        "trial_idx": 0,
        "resolved": False,
        "reward": 0.0,
        "status": "completed",
        "duration_sec": 120.0,
        "n_turns": 8,
        "prompt_tokens": 20000,
        "completion_tokens": 1500,
        "thinking_tokens": 400,
        "max_turn_prompt_tokens": 12000,
        "verifier_error_snippet": "AssertionError: expected 42 got 0",
        "exception_message": "",
    }
    trial.update(overrides)
    return trial


def _step(
    idx: int,
    command: str = "ls -la",
    obs: str = "ok",
    obs_chars: int | None = None,
    thought_tokens: int = 20,
    exit_code: int | None = 0,
    is_timeout: bool = False,
    is_exit: bool = False,
) -> dict:
    return {
        "run_id": "r1",
        "task_id": "sample-task",
        "trial_idx": 0,
        "step_idx": idx,
        "thought_chars": thought_tokens * 4,
        "thought_est_tokens": thought_tokens,
        "command_text": command,
        "obs_chars": len(obs) if obs_chars is None else obs_chars,
        "obs_est_tokens": (len(obs) if obs_chars is None else obs_chars) // 4,
        "obs_snippet": obs,
        "exit_code_hint": exit_code,
        "is_timeout": is_timeout,
        "is_exit_action": is_exit,
    }


def test_resolved_trial_gets_none() -> None:
    trial = _base_trial(resolved=True, reward=1.0)
    primary, tags = classify_trial_failure(trial, [_step(1)], max_model_len=32768)
    assert primary == "NONE"
    assert tags == []


def test_fm1_context_overflow_by_prompt_ratio_and_log_flood() -> None:
    # Ratio >= 0.92 * max_model_len
    trial = _base_trial(max_turn_prompt_tokens=31000)
    primary, tags = classify_trial_failure(trial, [_step(1)], max_model_len=32768)
    assert primary == FM1
    assert FM1 in tags

    # Log flood (>30,000 chars) followed by malformed/empty subsequent turn
    trial2 = _base_trial(max_turn_prompt_tokens=10000)
    steps2 = [
        _step(1, command="cat huge.log", obs="x" * 200, obs_chars=45_000),
        _step(2, command="", obs="ParseError: invalid JSON response", exit_code=1),
    ]
    primary2, _ = classify_trial_failure(trial2, steps2, max_model_len=65536)
    assert primary2 == FM1


def test_fm4_overthinking_starvation() -> None:
    trial = _base_trial(
        status="timeout",
        completion_tokens=4000,
        thinking_tokens=3400,  # 85% >= 75%
    )
    steps = [
        _step(1, command="ls", thought_tokens=1200),
        _step(2, command="cat README.md", thought_tokens=1100),
        _step(3, command="python app.py", thought_tokens=1100),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=65536)
    assert primary == FM4
    assert FM4 in tags


def test_fm5_interactive_hang_and_env_break() -> None:
    trial = _base_trial(status="timeout")
    steps = [
        _step(1, command="ls", is_timeout=False),
        _step(2, command="vim config.yaml", obs="Command timed out", is_timeout=True),
        _step(3, command="nano config.yaml", obs="Command timed out", is_timeout=True),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=65536)
    assert primary == FM5
    assert FM5 in tags

    # Verifier infrastructure / deleted test directory
    trial_env = _base_trial(
        verifier_error_snippet="FileNotFoundError: [Errno 2] No such file or directory: '/tests/test_outputs.py'"
    )
    primary_env, _ = classify_trial_failure(trial_env, [_step(1)], max_model_len=65536)
    assert primary_env == FM5


def test_fm2_action_stagnation_loop() -> None:
    trial = _base_trial(status="max_iterations")
    err = "Error: gcc: fatal error: no input files"
    steps = [
        _step(1, command="ls -la", obs="main.c"),
        _step(2, command="gcc -O2 main.c -o app", obs=err, exit_code=1),
        _step(3, command="gcc -O2 main.c -o app", obs=err, exit_code=1),
        _step(4, command="gcc -O2 main.c -o app ", obs=err, exit_code=1),
        _step(5, command="ls", obs="main.c"),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=65536)
    assert primary == FM2
    assert FM2 in tags


def test_fm3_premature_unverified_exit() -> None:
    # Case (a): exit immediately after error step
    trial = _base_trial(status="completed")
    steps_a = [
        _step(1, command="python fix.py", obs="Traceback (most recent call last): NameError", exit_code=1),
        _step(2, command="task_complete", obs="done", is_exit=True),
    ]
    primary_a, tags_a = classify_trial_failure(trial, steps_a, max_model_len=65536)
    assert primary_a == FM3
    assert FM3 in tags_a

    # Case (b): exit with no verification/inspection command in last 3 executed steps
    steps_b = [
        _step(1, command="sed -i 's/foo/bar/g' app.py", obs="", exit_code=0),
        _step(2, command="chmod +x app.py", obs="", exit_code=0),
        _step(3, command="mv app.py /usr/local/bin/app.py", obs="", exit_code=0),
        _step(4, command="task_complete", obs="done", is_exit=True),
    ]
    primary_b, _ = classify_trial_failure(trial, steps_b, max_model_len=65536)
    assert primary_b == FM3


def test_fm6_domain_execution_deficit() -> None:
    trial = _base_trial(status="completed")
    steps = [
        _step(1, command="cat main.py", obs="def solve(): return 1", exit_code=0),
        _step(2, command="sed -i 's/1/2/' main.py", obs="", exit_code=0),
        _step(3, command="pytest -q", obs="1 passed", exit_code=0),
        _step(4, command="task_complete", obs="finished", is_exit=True),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=65536)
    assert primary == FM6
    assert tags == [FM6]


def test_waterfall_priority_fm1_beats_fm2_and_fm3() -> None:
    trial = _base_trial(max_turn_prompt_tokens=31500)
    err = "Error: build failed"
    steps = [
        _step(1, command="make all", obs=err, exit_code=1),
        _step(2, command="make all", obs=err, exit_code=1),
        _step(3, command="make all", obs=err, exit_code=1),
        _step(4, command="task_complete", obs="done", is_exit=True),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=32768)
    assert primary == FM1
    assert FM2 in tags
    assert FM3 in tags


def test_export_human_audit_stratified_sheet(tmp_path: Path) -> None:
    modes = [FM1, FM2, FM3, FM4, FM5, FM6]
    trials = []
    for m_idx, mode in enumerate(modes):
        for i in range(7):  # 7 per mode -> should cap at 5 per mode = 30 total
            trials.append(
                _base_trial(
                    task_id=f"task-{m_idx}-{i}",
                    trial_idx=i,
                    failure_mode=mode,
                    failure_tags=[mode],
                )
            )
    # Resolved trials must be excluded
    trials.append(_base_trial(task_id="resolved-task", resolved=True, failure_mode="NONE"))

    out_md = tmp_path / "human_audit_sheet.md"
    sampled = export_human_audit(trials, steps_by_key={}, out_path=out_md, per_mode=5, seed=42)
    assert len(sampled) == 30
    assert out_md.exists()
    content = out_md.read_text(encoding="utf-8")
    for mode in modes:
        assert mode in content
    assert "resolved-task" not in content
    assert "Human Label" in content


def test_fm1_does_not_misclassify_normal_test_failure_after_large_log() -> None:
    # Regression for Review Critical #3: >30KB output followed by a normal failing pytest is NOT FM1.
    trial = _base_trial(max_turn_prompt_tokens=10000)
    steps = [
        _step(1, command="pip install -r reqs.txt", obs="Installed...", obs_chars=45_000, exit_code=0),
        _step(2, command="pytest -q", obs="FAILED test_app.py - AssertionError", exit_code=1),
        _step(3, command="sed -i 's/a/b/' app.py", obs="", exit_code=0),
        _step(4, command="pytest -q", obs="1 passed", exit_code=0),
        _step(5, command="task_complete", obs="done", is_exit=True),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=65536)
    assert primary == FM6
    assert FM1 not in tags


def test_fm5_captures_harness_error_and_vim_followup_timeout() -> None:
    # Regression for Review Important #4: harness_error must classify as FM5, not FM6.
    trial_h = _base_trial(status="harness_error", verifier_error_snippet="FAILED test_sec.py")
    primary_h, _ = classify_trial_failure(trial_h, [], max_model_len=65536)
    assert primary_h == FM5

    # Regression for Review Important #8: vim timeout followed by ':wq' timeout stays in interactive hang.
    trial_vim = _base_trial(status="timeout")
    steps_vim = [
        _step(1, command="vim config.yaml", obs="Command timed out", is_timeout=True),
        _step(2, command=":wq", obs="Command timed out", is_timeout=True),
    ]
    primary_vim, _ = classify_trial_failure(trial_vim, steps_vim, max_model_len=65536)
    assert primary_vim == FM5


def test_fm3_cat_heredoc_and_test_filename_are_not_verification() -> None:
    # Regression for Review Important #5: writing a file via `cat <<EOF > solve.py` or `chmod +x test.sh` is not verification.
    trial = _base_trial(status="completed")
    steps = [
        _step(1, command="cat << 'EOF' > solve.py\nprint(1)\nEOF", obs="", exit_code=0),
        _step(2, command="chmod +x test.sh", obs="", exit_code=0),
        _step(3, command="mv file.tmp output.bin", obs="", exit_code=0),
        _step(4, command="task_complete", obs="done", is_exit=True),
    ]
    primary, _ = classify_trial_failure(trial, steps, max_model_len=65536)
    assert primary == FM3


def test_fm2_asymmetric_empty_observation_does_not_match() -> None:
    # Regression for Review Important #6: one empty obs + two error obs should not count as 3 matching errors.
    trial = _base_trial(status="completed")
    steps = [
        _step(1, command="make build", obs="", exit_code=1),
        _step(2, command="make build", obs="Error: linker failed", exit_code=1),
        _step(3, command="make build", obs="Error: linker failed", exit_code=1),
        _step(4, command="pytest -q", obs="1 passed", exit_code=0),
        _step(5, command="task_complete", obs="done", is_exit=True),
    ]
    primary, tags = classify_trial_failure(trial, steps, max_model_len=65536)
    assert FM2 not in tags
    assert primary == FM6
