"""RLVR reward interface — turns verdicts into training signal.

The interface mirrors what RL post-training frameworks (verl, OpenRLHF, slime)
expect: a scalar reward plus auxiliary info for logging. Reward shaping here is
deliberately simple and documented, because shaped rewards are the primary
reward-hacking surface: an agent that learns to maximize the shape instead of
solving the task is the canonical failure mode this infrastructure exists to
detect, not cause.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import Severity, Verdict


@dataclass
class RewardConfig:
    solved_bonus: float = 1.0          # binary success dominates — shaping must never outweigh correctness
    partial_credit_scale: float = 0.4  # weighted constraint satisfaction, capped below success
    execution_failure: float = 0.0     # unrunnable code gets nothing — no reward for degenerate output
    interference_penalty_scale: float = 0.0  # off by default: volumetric penalties are gameable
    warn_credit: float = 1.0           # WARN counts as satisfied but is visible in logs


def compute_reward(verdict: Verdict, config: RewardConfig | None = None) -> tuple[float, dict]:
    """Return (reward, info). Designed so that the ONLY way to reach maximum
    reward is a fully passing assembly — partial credit informs early training
    but asymptotically the policy cannot hack its way to the top."""
    cfg = config or RewardConfig()
    if verdict.execution_error is not None:
        return cfg.execution_failure, {"reason": "execution_error", "error": verdict.execution_error[:200]}
    if not verdict.results:
        return cfg.execution_failure, {"reason": "no_results"}

    reward = cfg.partial_credit_scale * verdict.score
    if verdict.solved:
        reward += cfg.solved_bonus

    n_pass = sum(1 for r in verdict.results if r.severity == Severity.PASS)
    n_warn = sum(1 for r in verdict.results if r.severity == Severity.WARN)
    n_fail = sum(1 for r in verdict.results if r.severity == Severity.FAIL)
    info = {
        "solved": verdict.solved,
        "score": verdict.score,
        "n_pass": n_pass, "n_warn": n_warn, "n_fail": n_fail,
        # expose per-constraint outcomes for training-time analysis: reward
        # hacking shows up here first (a constraint that flips pass/fail across
        # epochs while others stagnate = the model is gaming the checker)
        "per_constraint": {r.constraint_id: r.passed for r in verdict.results},
    }
    return reward, info


def verl_reward_fn(data_source: str, solution_str: str, ground_truth: dict, extra_info: dict | None = None) -> dict:
    """verl-compatible reward entry point.

    verl's reward manager calls functions with this signature shape. `ground_truth`
    carries the task spec: {"task_id": ..., "constraints": [...serialized...]}.
    Kept thin on purpose — all logic lives in the verifier, this is only plumbing.
    """
    from .harness import evaluate_source  # deferred to avoid circular import at module load

    verdict = evaluate_source(ground_truth["task"], solution_str)
    reward, info = compute_reward(verdict)
    return {"score": reward, "acc": float(verdict.solved), "extra": info}
