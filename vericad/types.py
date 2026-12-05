"""Core type system for vericad — machine-checkable verdicts for CAD agent output.

The oracle problem: coding agents became production-viable because compilers and
test suites provide machine-checkable feedback. Physical engineering has no such
oracle by default. vericad is that oracle: given a candidate CAD artifact and a
task specification, produce a structured, machine-parseable verdict that an agent
harness or RLVR trainer can consume directly.

Everything in this module is kernel-agnostic. The geometry backend (OCP/build123d)
lives in kernel.py; these types are the stable contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class ConstraintKind(str, Enum):
    """Engineering constraint families vericad can check.

    These mirror how assembly constraints are expressed in production CAD
    systems (mates in SolidWorks/Onshape, joints in Fusion), reduced to what
    is machine-verifiable from geometry alone.
    """

    INTERFERENCE_FREE = "interference_free"  # no volumetric overlap between parts
    CLEARANCE = "clearance"                  # minimum distance between two entities
    COAXIAL = "coaxial"                      # two cylindrical features share an axis
    FACE_MATE = "face_mate"                  # planar faces coincident/opposed within tol
    DIMENSION = "dimension"                  # a measured dimension within tolerance
    INSERTION = "insertion"                  # collision-free assembly path along axis


class Severity(str, Enum):
    FAIL = "fail"          # constraint violated — artifact is wrong
    WARN = "warn"          # satisfied within tolerance margin but close to limit
    PASS = "pass"


@dataclass
class Tolerance:
    """Bilateral tolerance around a nominal value."""

    nominal: float
    plus: float
    minus: float

    def contains(self, value: float) -> bool:
        return (self.nominal - self.minus) <= value <= (self.nominal + self.plus)

    def margin(self, value: float) -> float:
        """Signed distance to nearest violated bound. Positive = inside spec."""
        upper = (self.nominal + self.plus) - value
        lower = value - (self.nominal - self.minus)
        return min(upper, lower)


@dataclass
class Constraint:
    """A single verifiable requirement in a task spec.

    `entities` names the geometric features involved — feature naming is part
    of the task contract: a valid solution must expose features under these
    names (e.g. via labeled objects in the build script or STEP entity names).
    """

    id: str
    kind: ConstraintKind
    entities: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    tolerance: Tolerance | None = None
    weight: float = 1.0
    description: str = ""


@dataclass
class ConstraintResult:
    """Outcome of checking one constraint. Machine-readable first, human-readable second."""

    constraint_id: str
    kind: ConstraintKind
    severity: Severity
    measured: dict[str, float]          # measured quantities, e.g. {"overlap_volume_mm3": 3.2}
    expected: str                       # human summary of requirement
    diagnosis: str                      # agent-consumable failure explanation
    weight: float = 1.0

    @property
    def passed(self) -> bool:
        return self.severity in (Severity.PASS, Severity.WARN)


@dataclass
class Verdict:
    """The oracle's answer. This is the object everything downstream consumes:
    agent harness feedback loops, RLVR reward shaping, benchmark scoring."""

    task_id: str
    solved: bool
    score: float                          # weighted fraction of satisfied constraints, [0, 1]
    results: list[ConstraintResult]
    execution_error: str | None = None    # candidate code failed to execute/produce geometry
    metrics: dict[str, float] = field(default_factory=dict)  # e.g. solve_time, n_parts

    def failed_constraints(self) -> list[ConstraintResult]:
        return [r for r in self.results if not r.passed]

    def to_json(self) -> str:
        def _ser(obj: Any) -> Any:
            if isinstance(obj, Enum):
                return obj.value
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            raise TypeError(f"not serializable: {type(obj)}")
        return json.dumps(asdict(self), default=_ser, indent=2)

    @classmethod
    def error(cls, task_id: str, message: str) -> "Verdict":
        return cls(task_id=task_id, solved=False, score=0.0, results=[], execution_error=message)
