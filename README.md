# vericad

**A verification oracle for CAD-generating agents.**

Coding agents became production-viable because compilers and test suites provide machine-checkable feedback: the model proposes, the oracle disposes, and the loop converges. Physical engineering has no such oracle. LLMs can write build123d/CadQuery/OpenSCAD code that produces plausible-looking geometry, but nothing in the loop can say whether the resulting assembly is physically valid — whether parts interfere, whether holes align, whether the thing can even be assembled.

vericad closes that gap. Given a task specification and a candidate CAD artifact, it runs geometric verification on a real CAD kernel (OpenCASCADE) and emits a structured, machine-parseable verdict designed to be consumed by agent harnesses, RLVR reward pipelines, and CI gates.

```
candidate CAD code ──▶ build123d/OCP kernel ──▶ constraint checkers ──▶ Verdict
                                                     (geometry truth)      │
                                           ┌───────────────────────────────┤
                                           ▼                               ▼
                              agent self-repair feedback          RLVR reward signal
```

## What it verifies

| Constraint | What is measured | Kernel primitive |
|---|---|---|
| `interference_free` | Boolean intersection volume (mm³) between parts — rigid bodies cannot overlap | `BRepAlgoAPI` fuse/common |
| `coaxial` | Axis angle (°) + shortest perpendicular distance between feature axes (mm) | datum geometry |
| `clearance` | Minimum distance between two solids (mm) | `BRepExtrema_DistShapeShape` |
| `face_mate` | Normal parallelism + separation of mating planes | datum geometry |
| `dimension` | Bounding extent along a measurement direction vs. bilateral tolerance | B-rep bounds |
| `insertion` | Collision-free assembly path: swept interference along the insertion axis | sampled boolean sweep |

Violations come back with measured values, the violated bound, and the direction of repair — written for a machine consumer first:

```
INTERFERENCE: 'pin' overlaps 'plate' by 8.412 mm³ (limit 0.001 mm³). Rigid parts
cannot occupy the same volume — shrink the inserted feature, enlarge the receiving
feature, or correct placement.
```

## Why datums are explicit

vericad deliberately does not do feature recognition on raw B-rep geometry. Deciding which face is "the pin axis" from shape alone is a research-grade problem that production CAD systems themselves leave to humans. Instead, candidate solutions must export named datums alongside their parts — the same way production assemblies carry semantic mates:

```python
parts = {"plate": plate, "pin": pin}
datums = {
    "pin_axis":  ("axis", (0, 0, 2.5), (0, 0, 1)),   # point + direction
    "hole_axis": ("axis", (0, 0, 0),  (0, 0, 1)),
}
```

Requiring agents to declare what they built is itself part of engineering rigor — and it makes the verification contract exact instead of heuristic.

## Usage

```python
from vericad import evaluate_source, format_feedback
from vericad.reward import compute_reward

verdict = evaluate_source(task_spec, candidate_source_code)
if not verdict.solved:
    feedback = format_feedback(verdict)   # → back into the agent's context
reward, info = compute_reward(verdict)    # → RLVR training signal
```

`evaluate_source` never raises. Execution failures, missing datums, degenerate geometry — everything becomes a structured failure verdict, because an oracle that throws is an oracle agents learn to crash instead of satisfy.

## RLVR integration

`vericad.reward.verl_reward_fn` matches the reward-function signature used by RL post-training frameworks (verl-style). The reward design is documented in `reward.py`, with one principle stated up front: **shaped partial credit must never approach the solved bonus**, or the policy learns the shape instead of the task. Per-constraint pass/fail is exported in every reward info dict, because reward hacking shows up there first — a constraint that flips across epochs while others stagnate is a checker being gamed, not a capability emerging.

## Verification of the verifier

`tests/test_verify.py` pins oracle behavior against reference assemblies whose correct verdict is known with certainty by construction: a 5.3 mm pin in a 5.0 mm hole must fail interference with the correct overlap magnitude; a 0.5 mm displaced axis must report exactly 0.5 mm of coaxial offset; an undersized pin must be flagged undersized, not just wrong. An oracle you cannot trust is worse than no oracle.

## Honest limitations

- **Insertion checking is a sampled linear sweep, not physics.** No rotational insertion, no deformable parts, no assembly-order planning.
- **Dimension checking is bounding-extent, not GD&T.** Positional and feature dimensions require datums; true geometric tolerancing is future work.
- **`exec()` is not a security boundary.** Production deployment must run candidate code in disposable containers with no network and CPU/memory budgets — the same isolation model as code-execution RL environments. Oracle correctness and sandboxing are separate problems; this repo solves the first.
- **Booleans on degenerate geometry can fail.** These are reported as verification failures, never silent passes.

## Roadmap

- [ ] Task suite beyond peg-in-hole: multi-part assemblies with ordering constraints
- [ ] verl/OpenRLHF end-to-end training example with measured pass-rate curves
- [ ] GD&T-lite: positional tolerances on datum-referenced features
- [ ] STEP file ingestion for verifying output of non-scripted CAD agents
- [ ] Containerized execution harness reference implementation

## Status

Early core. The oracle works on the canonical task suite (9/9 verifier-verifying tests) and the architecture is stable: types → kernel → checkers → verdict → reward. What it needs now is adversarial task breadth and measured agent experiments.
