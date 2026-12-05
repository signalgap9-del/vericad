"""Verifier-verifying tests: known-pass and known-fail reference solutions.

An oracle you cannot trust is worse than no oracle — agents will either learn
to exploit its false passes or be trained on its false failures. These tests
pin down verifier behavior against assemblies whose correct verdict is known
with certainty by construction.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vericad import evaluate_source, format_feedback
from vericad.reward import compute_reward

PASSING_SOLUTION = '''
from build123d import *

block = Box(40, 40, 20)
hole_cutter = Cylinder(radius=5.0, height=60)  # long enough to cut fully through
plate = block - hole_cutter

pin = Pos(0, 0, 2.5) * Cylinder(radius=4.9, height=25)

parts = {"plate": plate, "pin": pin}
datums = {
    "pin_axis": ("axis", (0, 0, 2.5), (0, 0, 1)),
    "hole_axis": ("axis", (0, 0, 0), (0, 0, 1)),
}
'''

OVERSIZED_PIN = PASSING_SOLUTION.replace("radius=4.9", "radius=5.3")

TILTED_PIN = PASSING_SOLUTION.replace(
    '"pin_axis": ("axis", (0, 0, 2.5), (0, 0, 1)),',
    '"pin_axis": ("axis", (0.5, 0, 2.5), (0, 0, 1)),',  # parallel but displaced 0.5mm: exercises the true offset branch
)

WRONG_LENGTH_PIN = PASSING_SOLUTION.replace("height=25", "height=22")

MISSING_DATUMS = '''
from build123d import *
plate = Box(40, 40, 20) - Cylinder(radius=5.0, height=60)
pin = Pos(0, 0, 2.5) * Cylinder(radius=4.9, height=25)
parts = {"plate": plate, "pin": pin}
'''

BROKEN_CODE = "this is not python at all {{{"

TASK = {
    "id": "peg_in_hole_v1",
    "constraints": [
        {"id": "no_interference", "kind": "interference_free", "entities": ["plate", "pin"]},
        {"id": "pin_hole_coaxial", "kind": "coaxial", "entities": ["pin_axis", "hole_axis"],
         "params": {"max_angle_deg": 0.5, "max_offset_mm": 0.05}},
        {"id": "pin_diameter", "kind": "dimension", "entities": ["pin"],
         "params": {"axis": "z"}, "tolerance": {"nominal": 25.0, "plus": 0.5, "minus": 0.5}},
    ],
}

TASK_WITH_INSERTION = dict(TASK)
TASK_WITH_INSERTION["constraints"] = TASK["constraints"] + [
    {"id": "insertable", "kind": "insertion", "entities": ["pin", "pin_axis"],
     "params": {"travel_mm": 30.0, "steps": 12, "obstacles": ["plate"]}},
]


def test_passing_solution_is_accepted():
    v = evaluate_source(TASK, PASSING_SOLUTION)
    assert v.execution_error is None, f"execution error: {v.execution_error}"
    failed = v.failed_constraints()
    assert not failed, f"known-good solution failed: {[r.diagnosis for r in failed]}"
    assert v.solved
    assert v.score == 1.0


def test_oversized_pin_interference_detected():
    v = evaluate_source(TASK, OVERSIZED_PIN)
    interference = next(r for r in v.results if r.constraint_id == "no_interference")
    assert not interference.passed, "5.3mm pin in 5.0mm hole must fail interference"
    assert interference.measured["overlap_volume_mm3"] > 1.0
    assert "INTERFERENCE" in interference.diagnosis
    assert not v.solved


def test_tilted_pin_coaxial_failure():
    v = evaluate_source(TASK, TILTED_PIN)
    coax = next(r for r in v.results if r.constraint_id == "pin_hole_coaxial")
    assert not coax.passed, "tilted/offset pin axis must fail coaxiality"
    assert coax.measured["axis_offset_mm"] > 0.05, f"expected ~0.5mm offset, got {coax.measured}"
    assert abs(coax.measured["axis_offset_mm"] - 0.5) < 0.01  # exact known displacement
    assert not v.solved


def test_wrong_length_detected():
    v = evaluate_source(TASK, WRONG_LENGTH_PIN)
    dim = next(r for r in v.results if r.constraint_id == "pin_diameter")
    assert not dim.passed, "22mm pin must fail 25±0.5mm dimension"
    assert "undersized" in dim.diagnosis


def test_missing_datums_fail_loudly():
    v = evaluate_source(TASK, MISSING_DATUMS)
    coax = next(r for r in v.results if r.constraint_id == "pin_hole_coaxial")
    assert not coax.passed
    assert "VERIFICATION BLOCKED" in coax.diagnosis
    assert not v.solved


def test_broken_code_becomes_verdict_not_exception():
    v = evaluate_source(TASK, BROKEN_CODE)
    assert v.execution_error is not None
    assert not v.solved
    assert v.score == 0.0


def test_insertion_path_check_runs():
    v = evaluate_source(TASK_WITH_INSERTION, PASSING_SOLUTION)
    ins = next(r for r in v.results if r.constraint_id == "insertable")
    assert ins.passed, f"correct pin should insert freely: {ins.diagnosis}"


def test_reward_never_exceeds_solved_maximum():
    v_pass = evaluate_source(TASK, PASSING_SOLUTION)
    v_fail = evaluate_source(TASK, TILTED_PIN)
    r_pass, _ = compute_reward(v_pass)
    r_fail, _ = compute_reward(v_fail)
    assert r_pass > r_fail
    assert r_fail < 0.5  # partial credit can never approach the solved reward


def test_feedback_is_machine_consumable():
    v = evaluate_source(TASK, OVERSIZED_PIN)
    fb = format_feedback(v)
    assert "no_interference" in fb
    assert "mm³" in fb
    assert len(fb) <= 4000


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
