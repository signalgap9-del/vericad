"""The verification engine — vericad's oracle core.

Each checker consumes geometry + datums and produces a ConstraintResult whose
diagnosis is written for a machine consumer first: precise measured values,
the violated bound, and the direction of repair. An LLM agent reading this
feedback should be able to act on it without human translation.
"""

from __future__ import annotations

import math
from typing import Callable

from .kernel import (
    AssemblyGeometry,
    axis_angle_deg,
    axis_offset_mm,
    intersection_volume_mm3,
    min_distance_mm,
    normalize,
    sweep_insertion_collision,
    _dot,
    _norm,
    _sub,
)
from .types import (
    Constraint,
    ConstraintKind,
    ConstraintResult,
    Severity,
    Verdict,
)

DEFAULT_INTERFERENCE_TOL_MM3 = 1e-3


class VerificationSetupError(Exception):
    """The candidate is malformed in a way that prevents verification —
    missing parts/datums. Reported as failure, not silent pass."""


def check_interference_free(asm: AssemblyGeometry, c: Constraint) -> ConstraintResult:
    names = c.entities
    if len(names) == 1:
        # verify this part interferes with nothing else in the assembly
        names = [n for n in asm.parts if n != names[0]] + [names[0]]
    if len(names) < 2:
        raise VerificationSetupError("interference_free needs >=2 parts (or 1 part to check against all)")
    target = asm.require_part(names[-1])
    worst_overlap = 0.0
    worst_with = ""
    for other_name in names[:-1]:
        other = asm.require_part(other_name)
        vol = intersection_volume_mm3(target, other)
        if vol == vol and vol > worst_overlap:  # nan-safe
            worst_overlap, worst_with = vol, other_name
    tol = c.params.get("tol_mm3", DEFAULT_INTERFERENCE_TOL_MM3)
    if math.isnan(worst_overlap):
        sev, diag = Severity.FAIL, "boolean intersection failed — degenerate geometry, cannot verify"
    elif worst_overlap <= tol:
        sev = Severity.PASS
        diag = f"no interference detected (overlap {worst_overlap:.6f} mm³ ≤ {tol} mm³)"
    else:
        sev = Severity.FAIL
        diag = (
            f"INTERFERENCE: '{names[-1]}' overlaps '{worst_with}' by {worst_overlap:.3f} mm³ "
            f"(limit {tol} mm³). Rigid parts cannot occupy the same volume — shrink the "
            f"inserted feature, enlarge the receiving feature, or correct placement."
        )
    return ConstraintResult(c.id, c.kind, sev, {"overlap_volume_mm3": round(worst_overlap, 6)},
                            f"overlap ≤ {tol} mm³", diag, c.weight)


def check_clearance(asm: AssemblyGeometry, c: Constraint) -> ConstraintResult:
    a = asm.require_part(c.entities[0])
    b = asm.require_part(c.entities[1])
    dist = min_distance_mm(a, b)
    min_required = float(c.params.get("min_mm", 0.0))
    max_allowed = c.params.get("max_mm")
    if math.isnan(dist):
        return ConstraintResult(c.id, c.kind, Severity.FAIL, {}, f"clearance ≥ {min_required} mm",
                                "distance measurement failed — degenerate geometry", c.weight)
    measured = {"min_distance_mm": round(dist, 4)}
    if dist < min_required:
        gap = min_required - dist
        diag = (
            f"INSUFFICIENT CLEARANCE: '{c.entities[0]}' ↔ '{c.entities[1]}' are {dist:.3f} mm apart, "
            f"need ≥ {min_required} mm (short by {gap:.3f} mm). Move the parts apart or reduce "
            f"feature size at the closest approach."
        )
        return ConstraintResult(c.id, c.kind, Severity.FAIL, measured, f"clearance ≥ {min_required} mm", diag, c.weight)
    if max_allowed is not None and dist > float(max_allowed):
        diag = (
            f"GAP TOO LARGE: '{c.entities[0]}' ↔ '{c.entities[1]}' are {dist:.3f} mm apart, "
            f"max allowed {max_allowed} mm. The parts are not in the intended contact/proximity."
        )
        return ConstraintResult(c.id, c.kind, Severity.FAIL, measured, f"clearance ≤ {max_allowed} mm", diag, c.weight)
    margin = dist - min_required
    sev = Severity.WARN if margin < 0.1 * max(min_required, 0.5) else Severity.PASS
    diag = f"clearance {dist:.3f} mm satisfies ≥ {min_required} mm (margin {margin:.3f} mm)"
    return ConstraintResult(c.id, c.kind, sev, measured, f"clearance ≥ {min_required} mm", diag, c.weight)


def check_coaxial(asm: AssemblyGeometry, c: Constraint) -> ConstraintResult:
    d1 = asm.require_datum(c.entities[0])
    d2 = asm.require_datum(c.entities[1])
    for d in (d1, d2):
        if not (isinstance(d, tuple) and len(d) == 3 and d[0] == "axis"):
            raise VerificationSetupError(f"coaxial requires axis datums, got {d!r}")
    angle = axis_angle_deg(d1[2], d2[2])
    offset = axis_offset_mm(d1[1], d1[2], d2[1], d2[2])
    max_angle = float(c.params.get("max_angle_deg", 0.5))
    max_offset = float(c.params.get("max_offset_mm", 0.05))
    measured = {"axis_angle_deg": round(angle, 4), "axis_offset_mm": round(offset, 4)}
    problems = []
    if angle > max_angle:
        problems.append(f"axes tilted {angle:.3f}° apart (limit {max_angle}°)")
    if offset > max_offset:
        problems.append(f"axes offset by {offset:.3f} mm (limit {max_offset} mm)")
    if problems:
        diag = (
            "NOT COAXIAL: " + "; ".join(problems) +
            ". Check the placement/rotation of the mating features — the hole and the pin "
            "must share one line in space."
        )
        return ConstraintResult(c.id, c.kind, Severity.FAIL, measured,
                                f"angle ≤ {max_angle}°, offset ≤ {max_offset} mm", diag, c.weight)
    diag = f"coaxial within spec: angle {angle:.3f}°, offset {offset:.3f} mm"
    return ConstraintResult(c.id, c.kind, Severity.PASS, measured,
                            f"angle ≤ {max_angle}°, offset ≤ {max_offset} mm", diag, c.weight)


def check_face_mate(asm: AssemblyGeometry, c: Constraint) -> ConstraintResult:
    d1 = asm.require_datum(c.entities[0])
    d2 = asm.require_datum(c.entities[1])
    for d in (d1, d2):
        if not (isinstance(d, tuple) and len(d) == 3 and d[0] == "plane"):
            raise VerificationSetupError(f"face_mate requires plane datums, got {d!r}")
    n1, n2 = normalize(d1[2]), normalize(d2[2])
    # opposing faces: normals should be antiparallel → dot ≈ -1
    opposing = _dot(n1, n2)
    angle_from_ideal = math.degrees(math.acos(min(1.0, max(-1.0, abs(opposing)))))
    separation = abs(_dot(_sub(d2[1], d1[1]), n1))
    max_angle = float(c.params.get("max_angle_deg", 1.0))
    max_sep = float(c.params.get("max_separation_mm", 0.1))
    measured = {"normal_angle_deg": round(angle_from_ideal, 4), "separation_mm": round(separation, 4)}
    problems = []
    if angle_from_ideal > max_angle:
        problems.append(f"face normals {angle_from_ideal:.2f}° from parallel (limit {max_angle}°)")
    if separation > max_sep:
        problems.append(f"faces separated by {separation:.3f} mm (limit {max_sep} mm)")
    if problems:
        diag = (
            "MATE NOT SEATED: " + "; ".join(problems) +
            ". Mating faces must be parallel and in contact — check rotation and placement."
        )
        return ConstraintResult(c.id, c.kind, Severity.FAIL, measured,
                                f"angle ≤ {max_angle}°, separation ≤ {max_sep} mm", diag, c.weight)
    diag = f"faces mated: parallel within {angle_from_ideal:.2f}°, separation {separation:.3f} mm"
    return ConstraintResult(c.id, c.kind, Severity.PASS, measured,
                            f"angle ≤ {max_angle}°, separation ≤ {max_sep} mm", diag, c.weight)


def check_dimension(asm: AssemblyGeometry, c: Constraint) -> ConstraintResult:
    """Dimension check along an axis datum: projects the part's bounding box
    onto the measurement direction. Honest scope note: this is extent
    measurement, not GD&T — positional/feature dimensions need datums."""
    part = asm.require_part(c.entities[0])
    if len(c.entities) > 1:
        datum = asm.require_datum(c.entities[1])
        if not (isinstance(datum, tuple) and datum[0] == "axis"):
            raise VerificationSetupError("dimension measurement direction must be an axis datum")
        direction = normalize(datum[2])
    else:
        axis_name = c.params.get("axis", "z").lower()
        direction = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[axis_name]
    if c.tolerance is None:
        raise VerificationSetupError("dimension constraint requires a tolerance")
    bbox = part.bounding_box()
    corners = [
        (x, y, z)
        for x in (bbox.min.X, bbox.max.X)
        for y in (bbox.min.Y, bbox.max.Y)
        for z in (bbox.min.Z, bbox.max.Z)
    ]
    projections = [_dot(corner, direction) for corner in corners]
    extent = max(projections) - min(projections)
    measured = {"extent_mm": round(extent, 4)}
    if c.tolerance.contains(extent):
        margin = c.tolerance.margin(extent)
        sev = Severity.WARN if margin < 0.02 * abs(c.tolerance.nominal) else Severity.PASS
        diag = f"extent {extent:.3f} mm within {c.tolerance.nominal} (+{c.tolerance.plus}/-{c.tolerance.minus}) mm"
        return ConstraintResult(c.id, c.kind, sev, measured, f"{c.tolerance.nominal} mm ± tol", diag, c.weight)
    diff = extent - c.tolerance.nominal
    direction_word = "oversized" if diff > 0 else "undersized"
    diag = (
        f"DIMENSION OUT OF TOLERANCE: extent {extent:.3f} mm vs nominal {c.tolerance.nominal} mm "
        f"({direction_word} by {abs(diff):.3f} mm; tolerance +{c.tolerance.plus}/-{c.tolerance.minus}). "
        f"Adjust the driving parameter along the measured direction."
    )
    return ConstraintResult(c.id, c.kind, Severity.FAIL, measured, f"{c.tolerance.nominal} mm ± tol", diag, c.weight)


def check_insertion(asm: AssemblyGeometry, c: Constraint) -> ConstraintResult:
    datum = asm.require_datum(c.entities[1]) if len(c.entities) > 1 else None
    moving = asm.require_part(c.entities[0])
    obstacle_names = c.params.get("obstacles") or [n for n in asm.parts if n != c.entities[0]]
    obstacles = [asm.require_part(n) for n in obstacle_names]
    if datum is not None and isinstance(datum, tuple) and datum[0] == "axis":
        direction = datum[2]
    else:
        direction = c.params.get("direction", (0.0, 0.0, -1.0))
    travel = float(c.params.get("travel_mm", 30.0))
    steps = int(c.params.get("steps", 24))
    tol = float(c.params.get("tol_mm3", DEFAULT_INTERFERENCE_TOL_MM3))
    free, first_collision, max_overlap = sweep_insertion_collision(
        moving, obstacles, direction, travel, steps, tol
    )
    measured = {"max_path_overlap_mm3": round(max_overlap, 4)}
    if free:
        diag = f"insertion path collision-free over {travel} mm in {steps} steps"
        return ConstraintResult(c.id, c.kind, Severity.PASS, measured, "collision-free insertion path", diag, c.weight)
    diag = (
        f"INSERTION BLOCKED: collision first appears at {first_collision:.0%} of the insertion "
        f"travel (max overlap {max_overlap:.3f} mm³). The part cannot physically reach its final "
        f"position along the assembly axis — check approach clearance, chamfers, and part order."
    )
    return ConstraintResult(c.id, c.kind, Severity.FAIL, measured, "collision-free insertion path", diag, c.weight)


CHECKERS: dict[ConstraintKind, Callable[[AssemblyGeometry, Constraint], ConstraintResult]] = {
    ConstraintKind.INTERFERENCE_FREE: check_interference_free,
    ConstraintKind.CLEARANCE: check_clearance,
    ConstraintKind.COAXIAL: check_coaxial,
    ConstraintKind.FACE_MATE: check_face_mate,
    ConstraintKind.DIMENSION: check_dimension,
    ConstraintKind.INSERTION: check_insertion,
}


def verify(task_id: str, constraints: list[Constraint], asm: AssemblyGeometry) -> Verdict:
    """Run the full constraint set against a candidate assembly and emit the verdict."""
    results: list[ConstraintResult] = []
    for c in constraints:
        checker = CHECKERS.get(c.kind)
        if checker is None:
            results.append(ConstraintResult(c.id, c.kind, Severity.FAIL, {}, c.kind.value,
                                            f"no checker implemented for {c.kind.value}", c.weight))
            continue
        try:
            results.append(checker(asm, c))
        except VerificationSetupError as e:
            results.append(ConstraintResult(
                c.id, c.kind, Severity.FAIL, {}, c.kind.value,
                f"VERIFICATION BLOCKED: {e}. The verifier cannot check what the candidate "
                f"does not expose — export the required parts/datums.", c.weight))
        except KeyError as e:
            results.append(ConstraintResult(
                c.id, c.kind, Severity.FAIL, {}, c.kind.value,
                f"VERIFICATION BLOCKED: {e}", c.weight))
    total_weight = sum(r.weight for r in results) or 1.0
    score = sum(r.weight for r in results if r.passed) / total_weight
    solved = bool(results) and all(r.severity == Severity.PASS or r.severity == Severity.WARN for r in results)
    return Verdict(task_id=task_id, solved=solved, score=score, results=results)
