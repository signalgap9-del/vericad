"""Geometry kernel layer — wraps build123d/OCP (OpenCASCADE) for vericad.

Design decision worth reading: vericad does not attempt deep feature recognition
on raw B-rep geometry. Feature recognition from shapes (which face is 'the pin
axis') is a research-grade problem that production CAD systems themselves leave
to humans. Instead, candidate solutions must export *named datums* alongside
their parts — the same way production assemblies carry semantic mates. This is
deliberate: verification of semantic constraints requires semantic input, and
requiring agents to declare datums is itself part of engineering rigor.

Candidate contract — a solution script must define at module scope:
    parts:  dict[str, Shape]   — solid geometry, already placed in assembly space
    datums: dict[str, datum]   — optional; see datum helpers below

Datum encodings (plain tuples, kernel-agnostic):
    axis:  ("axis", (px, py, pz), (dx, dy, dz))    point + direction, mm units
    plane: ("plane", (px, py, pz), (nx, ny, nz))   point + normal
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

Vec3 = tuple[float, float, float]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def normalize(v: Vec3) -> Vec3:
    n = _norm(v)
    if n == 0:
        raise ValueError("zero-length direction vector")
    return _scale(v, 1.0 / n)


def axis_angle_deg(d1: Vec3, d2: Vec3) -> float:
    """Angle between two axis directions. Axes are unsigned: a shaft pointing
    +Z and a hole drilled -Z are coaxial, so we take the acute angle."""
    u, v = normalize(d1), normalize(d2)
    cosang = abs(_dot(u, v))
    cosang = min(1.0, max(-1.0, cosang))
    return math.degrees(math.acos(cosang))


def axis_offset_mm(p1: Vec3, d1: Vec3, p2: Vec3, d2: Vec3) -> float:
    """Shortest perpendicular distance between two infinite lines in 3D.
    This is THE coaxiality measurement: how far apart the two axes sit."""
    u, v = normalize(d1), normalize(d2)
    w0 = _sub(p1, p2)
    n = _cross(u, v)
    nn = _norm(n)
    if nn < 1e-12:
        # parallel axes: distance from p2 to the line (p1, u)
        diff = _sub(p2, p1)
        along = _scale(u, _dot(diff, u))
        return _norm(_sub(diff, along))
    return abs(_dot(w0, n)) / nn


@dataclass
class AssemblyGeometry:
    """A candidate solution loaded into the kernel: named solids in assembly
    space plus declared datums. Everything verification needs, nothing more."""

    parts: dict[str, Any]          # name -> build123d Shape (Solid/Compound)
    datums: dict[str, Any]         # name -> datum tuple per module contract
    raw_namespace: dict[str, Any]  # full exec namespace, for extensibility

    def require_part(self, name: str) -> Any:
        if name not in self.parts:
            raise KeyError(f"required part '{name}' missing — exported parts: {sorted(self.parts)}")
        return self.parts[name]

    def require_datum(self, name: str) -> Any:
        if name not in self.datums:
            raise KeyError(f"required datum '{name}' missing — exported datums: {sorted(self.datums)}")
        return self.datums[name]


def execute_candidate(source: str, allowed_imports: tuple[str, ...] = ("build123d", "cadquery", "math", "numpy")) -> AssemblyGeometry:
    """Execute candidate CAD-construction code and harvest the assembly.

    SECURITY NOTE: this uses exec() and is NOT a security boundary. Production
    deployment must run this inside a disposable container/VM with no network
    and a CPU/memory budget — the same isolation model as code-execution RL
    environments. That isolation is deliberately out of scope for the verifier
    core: oracle correctness and sandboxing are separate problems.
    """
    try:
        import build123d  # noqa: F401  (presence check; candidate imports it itself)
    except ImportError as e:
        raise RuntimeError("build123d kernel not available") from e

    namespace: dict[str, Any] = {"__name__": "__vericad_candidate__"}
    try:
        exec(compile(source, "<candidate>", "exec"), namespace)  # noqa: S102 — documented above
    except Exception as e:
        raise CandidateExecutionError(f"{type(e).__name__}: {e}") from e

    parts = namespace.get("parts")
    if not isinstance(parts, dict) or not parts:
        raise CandidateExecutionError(
            "script must define `parts: dict[str, Shape]` at module scope — "
            f"got {type(parts).__name__}"
        )
    datums = namespace.get("datums", {})
    if not isinstance(datums, dict):
        raise CandidateExecutionError("`datums` must be a dict if defined")
    return AssemblyGeometry(parts=parts, datums=datums, raw_namespace=namespace)


class CandidateExecutionError(Exception):
    """Candidate code failed to run or violated the export contract."""


# --- measurement primitives -------------------------------------------------
# These isolate the OCP calls so the verification logic in verify.py never
# touches kernel APIs directly.

def intersection_volume_mm3(shape_a: Any, shape_b: Any) -> float:
    """Volume of the boolean intersection of two solids — the interference
    measurement. Zero means no overlap; positive means the parts occupy the
    same space, which is physically impossible for rigid bodies."""
    try:
        common = shape_a & shape_b
    except Exception:
        # degenerate geometry — treat as unverifiable, not as pass
        return float("nan")
    vol = getattr(common, "volume", 0.0)
    try:
        return float(vol)
    except (TypeError, ValueError):
        return 0.0


def min_distance_mm(shape_a: Any, shape_b: Any) -> float:
    """Minimum distance between two shapes (BRepExtrema_DistShapeShape)."""
    try:
        return float(shape_a.distance(shape_b))
    except AttributeError:
        # fall back to raw OCP if build123d Shape lacks .distance in this version
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # type: ignore
        op = BRepExtrema_DistShapeShape(shape_a.wrapped, shape_b.wrapped)
        if not op.IsDone():
            return float("nan")
        return float(op.Value())


def sweep_insertion_collision(
    moving: Any,
    obstacles: list[Any],
    direction: Vec3,
    travel_mm: float,
    steps: int = 24,
    interference_tol_mm3: float = 1e-3,
) -> tuple[bool, float | None, float]:
    """Discretized insertion-path check: translate `moving` backwards along the
    insertion axis and step it into place, testing interference at each step.

    Returns (collision_free, first_collision_at_fraction, max_overlap_mm3).
    Honest limitation: this is a sampled linear path, not a physics simulation.
    Rotational insertion (threading) and deformable parts are out of scope.
    """
    d = normalize(direction)
    max_overlap = 0.0
    first_collision: float | None = None
    for i in range(steps + 1):
        frac = i / steps  # 1.0 = final position, 0.0 = fully retracted
        back = (1.0 - frac) * travel_mm
        offset = _scale(d, -back)
        try:
            from build123d import Pos  # deferred: only needed on this path
            placed = moving.moved(Pos(*offset))
        except Exception as e:
            raise RuntimeError(f"kernel transform failed during sweep: {e}") from e
        step_overlap = 0.0
        for obs in obstacles:
            v = intersection_volume_mm3(placed, obs)
            if v == v:  # not nan
                step_overlap += v
        max_overlap = max(max_overlap, step_overlap)
        if step_overlap > interference_tol_mm3 and first_collision is None:
            first_collision = frac
    return (first_collision is None, first_collision, max_overlap)
