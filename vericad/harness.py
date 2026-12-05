"""Harness glue — the loop that makes verification useful for agents.

evaluate_source: candidate code in → verdict out. This is the single function
every downstream consumer calls: benchmark runners, RLVR reward functions,
agent self-repair loops, CI gates.

run_agent_loop: reference implementation of solver-in-the-loop self-repair.
The agent is any callable (prompt_with_feedback -> code), so the loop is
model-agnostic: point it at an API model, a local vLLM/SGLang endpoint, or a
mock for testing.
"""

from __future__ import annotations

from typing import Any, Callable

from .kernel import CandidateExecutionError, execute_candidate
from .types import Constraint, Verdict
from .verify import verify


def evaluate_source(task: dict, source: str) -> Verdict:
    """Execute candidate CAD code and verify it against the task spec.

    task schema: {
        "id": str,
        "constraints": [ {id, kind, entities, params, tolerance?, weight?, description?} ]
    }
    Never raises: any failure becomes a Verdict — an oracle that throws is an
    oracle agents learn to crash instead of satisfy.
    """
    task_id = task.get("id", "unnamed")
    constraints = []
    for c in task.get("constraints", []):
        from .types import ConstraintKind, Tolerance
        tol = None
        if c.get("tolerance"):
            t = c["tolerance"]
            tol = Tolerance(nominal=t["nominal"], plus=t["plus"], minus=t["minus"])
        constraints.append(Constraint(
            id=c["id"],
            kind=ConstraintKind(c["kind"]),
            entities=list(c["entities"]),
            params=dict(c.get("params", {})),
            tolerance=tol,
            weight=float(c.get("weight", 1.0)),
            description=c.get("description", ""),
        ))
    try:
        asm = execute_candidate(source)
    except CandidateExecutionError as e:
        return Verdict.error(task_id, str(e))
    except Exception as e:  # kernel-level failures must also become verdicts
        return Verdict.error(task_id, f"kernel: {type(e).__name__}: {e}")
    return verify(task_id, constraints, asm)


def format_feedback(verdict: Verdict, max_chars: int = 4000) -> str:
    """Render a verdict as agent-facing feedback. Structured failures first,
    terse — the goal is maximum repair information per token, since this text
    lands inside the agent's context window on every iteration."""
    if verdict.execution_error:
        return f"EXECUTION ERROR — your code did not produce geometry:\n{verdict.execution_error}"
    lines = []
    failed = verdict.failed_constraints()
    if not failed:
        lines.append("ALL CONSTRAINTS SATISFIED. The assembly is physically valid.")
    else:
        lines.append(f"VERIFICATION FAILED — {len(failed)}/{len(verdict.results)} constraints violated:")
        for r in failed:
            lines.append(f"\n[{r.constraint_id}] {r.diagnosis}")
    passed = [r for r in verdict.results if r.passed]
    if passed:
        lines.append(f"\nPassing ({len(passed)}): " + ", ".join(r.constraint_id for r in passed) +
                     " — do not break these while repairing.")
    out = "\n".join(lines)
    return out[:max_chars]


def run_agent_loop(
    task: dict,
    agent: Callable[[str], str],
    max_turns: int = 8,
    initial_prompt_builder: Callable[[dict], str] | None = None,
) -> dict[str, Any]:
    """Solver-in-the-loop self-repair. Returns the full trace — trajectories
    like this are exactly what verifier-filtered SFT datasets and RLVR
    rollouts are built from.

    agent: callable receiving the current prompt (task + latest feedback) and
           returning candidate source code.
    """
    build_prompt = initial_prompt_builder or default_prompt
    prompt = build_prompt(task)
    trace: list[dict] = []
    for turn in range(max_turns):
        source = agent(prompt)
        verdict = evaluate_source(task, source)
        trace.append({
            "turn": turn,
            "solved": verdict.solved,
            "score": verdict.score,
            "execution_error": verdict.execution_error,
            "n_failed": len(verdict.failed_constraints()),
        })
        if verdict.solved:
            return {"solved": True, "turns": turn + 1, "final_source": source,
                    "verdict": verdict, "trace": trace}
        feedback = format_feedback(verdict)
        prompt = (f"{build_prompt(task)}\n\n"
                  f"--- Previous attempt failed verification ---\n{feedback}\n\n"
                  f"Repair the design. Return only corrected Python code.")
    return {"solved": False, "turns": max_turns, "final_source": source,
            "verdict": verdict, "trace": trace}


def default_prompt(task: dict) -> str:
    lines = [
        f"CAD engineering task: {task.get('id')}",
        task.get("description", ""),
        "",
        "Requirements:",
    ]
    for c in task.get("constraints", []):
        lines.append(f"- [{c['id']}] {c.get('description') or c['kind']}: entities={c['entities']}, params={c.get('params', {})}")
    lines += [
        "",
        "Write Python using build123d. Your script MUST define at module scope:",
        "  parts:  dict[str, Shape]  — solids placed in final assembly positions",
        "  datums: dict[str, tuple]  — ('axis', (x,y,z), (dx,dy,dz)) or ('plane', (x,y,z), (nx,ny,nz))",
        "for every feature named in the requirements. Units are millimeters.",
    ]
    return "\n".join(lines)
