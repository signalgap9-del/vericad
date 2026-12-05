"""vericad — a verification oracle for CAD-generating agents.

Coding agents are production-viable because compilers and tests provide
machine-checkable feedback. Physical engineering lacks such an oracle.
vericad closes that gap: geometric verification of agent-generated CAD
assemblies, emitting structured verdicts consumable by agent harnesses,
RLVR reward pipelines, and CI gates.
"""

from .types import (
    Constraint,
    ConstraintKind,
    ConstraintResult,
    Severity,
    Tolerance,
    Verdict,
)
from .harness import evaluate_source, format_feedback, run_agent_loop
from .reward import compute_reward, RewardConfig

__version__ = "0.1.0"

__all__ = [
    "Constraint", "ConstraintKind", "ConstraintResult", "Severity", "Tolerance", "Verdict",
    "evaluate_source", "format_feedback", "run_agent_loop",
    "compute_reward", "RewardConfig",
]
