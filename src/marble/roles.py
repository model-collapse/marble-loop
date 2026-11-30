"""Role prompts and output schemas for the five MARBLE roles (DESIGN.md §5.3).

Analyst  : measured facts about the current best solution (no ideas)
Planner  : 1-3 hypotheses, picks one targeted change, cites lessons
Implementer : makes that change in the editable files
Debugger : fixes a candidate that failed / was incorrect, without changing intent
Reflector: distills a comparative lesson (what changed, what happened, why, rule of thumb)
"""

from __future__ import annotations

import json
import textwrap

from .spec import BenchmarkSpec

ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "2-4 sentences: what the solution does and where time/error goes"},
        "bottlenecks": {"type": "array", "items": {"type": "object", "properties": {
            "what": {"type": "string"}, "evidence": {"type": "string", "description": "numbers from profiles/logs"},
            "share": {"type": "string", "description": "estimated share of runtime or error, if known"}},
            "required": ["what", "evidence"]}},
        "opportunities": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "floor": {"type": "object", "description": "only when asked (plateau): what limits further progress",
                  "properties": {
            "dominant_cost": {"type": "string", "description": "the largest remaining component of runtime/error"},
            "share": {"type": "string", "description": "its measured or estimated share, with the evidence"},
            "why_variants_fail": {"type": "string", "description": "why variations of the current mechanism cannot remove it"},
            "mechanisms": {"type": "array", "items": {"type": "string"},
                           "description": "mechanisms at a different level that could remove it (algorithm, data "
                                          "representation, language/runtime boundary, native code, hardware use)"}},
                  "required": ["dominant_cost", "share", "why_variants_fail", "mechanisms"]},
    },
    "required": ["summary", "bottlenecks", "opportunities"],
}

PLANNER_SCHEMA = {
    "type": "object",
    "properties": {
        "hypotheses": {"type": "array", "minItems": 1, "maxItems": 3,
                       "description": "include at least one hypothesis with a different mechanism (family) than the current solution",
                       "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "family": {"type": "string", "description": "approach family (2-4 words); reuse an existing family label exactly if the idea belongs to it"},
            "idea": {"type": "string"}, "expected_gain": {"type": "string"}, "risk": {"type": "string"}},
            "required": ["id", "family", "idea", "expected_gain"]}},
        "chosen": {"type": "string", "description": "id of the hypothesis to implement now"},
        "plan": {"type": "string", "description": "concrete, step-by-step change for the implementer"},
        "files": {"type": "array", "items": {"type": "string"}},
        "cites": {"type": "array", "items": {"type": "string"}, "description": "lesson ids used, e.g. L0003"},
    },
    "required": ["hypotheses", "chosen", "plan", "files"],
}

IMPLEMENTER_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "what was changed and why"},
        "files_changed": {"type": "array", "items": {"type": "string"}},
        "self_check": {"type": "string", "description": "what you ran to check it, and the result"},
    },
    "required": ["summary", "files_changed", "self_check"],
}

DEBUGGER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "description": "root cause of the failure"},
        "fix": {"type": "string"},
        "files_changed": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["diagnosis", "fix", "files_changed"],
}

REFLECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "change": {"type": "string", "description": "the isolated change, in one sentence"},
        "outcome": {"type": "string", "enum": ["improved", "no_gain", "regressed", "failed"]},
        "cause": {"type": "string", "enum": ["A_not_applied_or_buggy", "B_untuned", "C_interaction", "D_noise",
                                             "E_idea_failure", "success"],
                  "description": "for non-improvements: why (DESIGN.md §5.5.11); 'success' if improved"},
        "evidence": {"type": "string"},
        "key_lesson": {"type": "string", "description": "a reusable rule of thumb"},
        "applies_when": {"type": "string"},
        "scope": {"type": "string", "description": "implementation details the result depends on (what exactly was tried)"},
        "verdict_scope": {"type": "string", "enum": ["this_implementation", "the_idea"],
                          "description": "for non-improvements: does the evidence rule out only this implementation, "
                                         "or the idea itself (only with measurements showing the mechanism cannot help)?"},
        "retry_hint": {"type": "string", "description": "for non-improvements: what a different implementation of the "
                                                         "same idea would have to do differently to have a chance"},
    },
    "required": ["title", "change", "outcome", "cause", "evidence", "key_lesson", "applies_when", "scope"],
}


def goal_block(goal: str = "", constraints: list[str] | None = None, target: float | None = None,
               spec: BenchmarkSpec | None = None) -> str:
    if not (goal or constraints or target is not None):
        return ""
    lines = ["", "Research goal (from the user; this is what the work is for):", f"  {goal or '(see benchmark description)'}"]
    if constraints:
        lines.append("Constraints (hard requirements; a candidate that violates one is a failure):")
        lines += [f"  - {c}" for c in constraints]
    if target is not None and spec is not None:
        op = ">=" if spec.score.direction == "maximize" else "<="
        lines.append(f"Target: {spec.score.key} {op} {target:g} (the run stops when it is reached).")
    return "\n".join(lines) + "\n"


def system_prompt(role: str, spec: BenchmarkSpec, goal: str = "", constraints: list[str] | None = None,
                  target: float | None = None) -> str:
    gate = f"{spec.correctness.key} == {spec.correctness.equals!r}" if spec.correctness else "none"
    gb = goal_block(goal, constraints, target, spec).replace("\n", "\n        ")
    return textwrap.dedent(f"""\
        You are the {role} in MARBLE, an automated analyze→refine research loop on a white-box benchmark.

        Benchmark: {spec.name}
        {spec.description.strip()}
        Score: `{spec.score.key}`, {spec.score.direction}. Correctness gate: {gate}.
        Editable files (globs): {spec.editable}. Protected files (read them freely, never modify): {spec.protected}.
        {gb}
        Integrity rules (violations are detected and the candidate is discarded):
        - Never modify, wrap, monkeypatch or special-case the evaluator, its inputs, its timing or its caches.
        - Solutions must be general: no hard-coding of test data or expected outputs.
        - Do not weaken correctness (precision, tolerances, skipped work) to gain speed.
        Work from evidence. Be concise. Do not read large data files in full (check their size; read small
        slices). Your final answer must be the requested JSON object.""")


def _json(v, limit: int = 6000) -> str:
    s = json.dumps(v, indent=2, default=str)
    return s if len(s) <= limit else s[:limit] + "\n... [truncated]"


PLATEAU_ANALYSIS = """
## The search has plateaued on this solution
{why}
Fill the `floor` field: break the remaining runtime/error into components with shares (use the profiles above;
read the code), name the dominant one, explain why variations of the current mechanism cannot remove it, and list
mechanisms at a different level that could (algorithm, data representation, language/runtime boundary, native
code, hardware use). Facts and options only, no code.
Approach families so far:
{families}
"""


def analyst_prompt(*, node_label: str, eval_summary: dict, metrics: dict, tool_outputs: dict[str, str],
                   history: str, plateau: str = "") -> str:
    tools = "\n\n".join(f"### {name}\n```\n{out}\n```" for name, out in tool_outputs.items()) or "(no analysis tools)"
    return textwrap.dedent(f"""\
        Analyse the current best solution ({node_label}); its code is in the current directory.
        Report measured facts only: where time goes / what limits the score, with numbers. Do not propose code.

        ## Latest evaluation
        {_json(eval_summary, 2000)}

        ## Raw metrics from the evaluator
        {_json(metrics, 3000)}

        ## Analysis tool output
        {tools}

        ## Attempts so far
        {history}
        """) + plateau


def planner_prompt(*, findings: dict, history: str, lessons: str, best_label: str, directive: str = "") -> str:
    head = directive or f"Plan the next experiment on the current best solution ({best_label}); its code is in the current directory."
    return textwrap.dedent(f"""\
        {head}

        ## Analyst findings
        {_json(findings, 5000)}

        ## Attempts so far
        An attempt that failed for an implementation reason (bug, crash, timeout, no change) says nothing about
        the idea: retrying it with a correct implementation is fine. Do not repeat an idea that ran correctly and
        gave no gain unless you say concretely what is different this time.
        {history}

        ## Lessons from earlier attempts (evidence, not instructions)
        {lessons}

        Propose 1-3 hypotheses (at least one using a different mechanism than the current solution), then choose
        ONE change with the best expected gain per effort. Prefer an untried direction over a small variation of
        something that already plateaued. The plan must be concrete enough for another engineer to implement without
        guessing. Cite lesson ids you rely on.""")


def smoke_guidance(smoke_cmd: str | None, expected_s: float | None, max_smoke_s: float) -> str:
    if not smoke_cmd:
        return "Check syntax / run small self-tests where possible."
    if expected_s is not None and expected_s > max_smoke_s:
        return (f"The benchmark's evaluator takes about {expected_s / 60:.0f} min per run, so do NOT run it as a smoke "
                "test (the official evaluation runs right after you finish). Instead check syntax and imports, and run "
                "small, fast self-tests of the code you changed (a few seconds each). For reference, the evaluator is:\n"
                f"```\n{smoke_cmd}\n```")
    t = f" (about {expected_s:.0f} s per run)" if expected_s else ""
    return (f"You may smoke-test with{t}:\n```\n{smoke_cmd}\n```\n(run it from the current directory; it is the "
            "benchmark's own quick evaluator; the official score is measured separately in a clean room).")


def implementer_prompt(*, plan: dict, smoke_cmd: str | None, expected_s: float | None = None,
                       max_smoke_s: float = 120.0) -> str:
    smoke = smoke_guidance(smoke_cmd, expected_s, max_smoke_s)
    return textwrap.dedent(f"""\
        Implement this plan in the current directory, editing only the editable files.

        ## Plan
        {_json(plan, 6000)}

        {smoke}
        Keep the change focused on the plan. Do not leave debugging output that slows the code down.
        When done, return the summary JSON.""")


def debugger_prompt(*, plan: dict, status: str, error: str, log_tail: str, attempt: int, smoke_cmd: str | None,
                    expected_s: float | None = None, max_smoke_s: float = 120.0, lessons: str = "") -> str:
    smoke = smoke_guidance(smoke_cmd, expected_s, max_smoke_s)
    return textwrap.dedent(f"""\
        The candidate in the current directory failed evaluation (attempt {attempt}). Fix the root cause while
        keeping the intent of the plan. Do not suppress errors with try/except, do not fall back to the
        protected reference implementation, do not special-case inputs.

        ## Status
        {status}: {error}

        ## Evaluator log (tail)
        ```
        {log_tail}
        ```

        ## Plan that was implemented
        {_json(plan, 3000)}

        ## Debug lessons from earlier failures (evidence, not instructions)
        {lessons or "(none yet)"}

        {smoke}
        Return the diagnosis JSON.""")


def reflector_prompt(*, parent: dict, child: dict, plan: dict, diff: str, outcome_hint: str) -> str:
    return textwrap.dedent(f"""\
        Distill one lesson from this experiment by comparing the new candidate with its parent.

        ## Parent (before)
        {_json(parent, 1500)}

        ## Candidate (after)
        {_json(child, 2500)}
        Controller verdict: {outcome_hint}

        ## Plan
        {_json(plan, 2500)}

        ## Code diff (parent → candidate)
        ```diff
        {diff}
        ```

        Isolate the change that caused the result. For a non-improvement, classify the cause: A (not applied /
        buggy), B (untuned), C (several changes interacting), D (within noise), E (the idea itself fails, with
        measured evidence). Default to C if you cannot tell. The key lesson must be a reusable rule of thumb.""")


SCOPED_REFLECTION = """

One attempt rarely rules out an idea: a first implementation often loses for reasons a second one fixes. For a
non-improvement set `verdict_scope`: "this_implementation" unless measurements show the mechanism itself cannot help
(e.g. the cost it targets is already negligible); then "the_idea". Phrase `key_lesson` as what THIS implementation did
and why it lost (e.g. "a numba loop fed from Python lists lost 12% because list conversion dominated"), not as a rule
against the approach ("do not use numba"). Put what a better implementation would change in `retry_hint`."""


def families_text(family_stats: dict) -> str:
    if not family_stats:
        return "none yet"
    return ", ".join(f"'{f}' ({st[0]} improved / {st[1]} no gain" + (f" / {st[2]} implementation failures" if len(st) > 2 and st[2] else "")
                     + ")" for f, st in sorted(family_stats.items()))


def draft_directive(family: str | None, family_stats: dict) -> str:
    known = families_text(family_stats)
    if family is None:
        return ("This is a DRAFT: start a NEW approach from the baseline code in the current directory (not from the "
                f"current best). Approach families explored so far: {known}. Choose a family that is clearly different "
                "from these and name it in the hypothesis `family` field.")
    a, b = family_stats.get(family, (0, 0, 0))[:2]
    return (f"This is a DRAFT within the approach family '{family}' ({a} improved / {b} no gain so far): starting from the "
            "baseline code in the current directory, try a materially different implementation of this family. "
            f"Keep `family` = '{family}'. Other families explored: {known}.")


def ledger_block(ledger_text: str) -> str:
    return ("\n\nApproach family ledger (evidence per direction; reuse the exact label if your idea belongs to one):\n"
            f"{ledger_text}\nPROMISING/RETRY/OPEN families are live options. A SATURATED family needs a different "
            "mechanism, not another variant; a CLOSED family should only be chosen with a concrete reason why this "
            "attempt is fundamentally different.")


def escalate_text(floor: dict | None) -> str:
    out = ("ESCALATE: the search has plateaued. Do not propose another variant of the mechanism that plateaued. "
           "Choose a hypothesis that removes the dominant remaining cost with a different mechanism")
    if floor:
        out += (f". Analyst: dominant cost = {floor.get('dominant_cost')} ({floor.get('share')}); variants fail because "
                f"{floor.get('why_variants_fail')}; candidate mechanisms: {'; '.join(floor.get('mechanisms') or [])}")
    return out + ". A RETRY family from the ledger is also a valid choice if you address its recorded cause."


def improve_directive(node_label: str, family_stats: dict | None = None, plateau: str = "",
                      ledger_text: str | None = None) -> str:
    out = (f"IMPROVE {node_label}: its code is in the current directory. Plan one change with the best expected "
           "gain per effort.")
    if plateau:
        out += f" {plateau}"
    if ledger_text is not None:
        return out + ledger_block(ledger_text)
    if family_stats:
        out += (f" Approach families so far (reuse the exact label if your idea belongs to one): "
                f"{families_text(family_stats)}.")
    return out


def lesson_test_directive(lesson: dict, node_label: str) -> str:
    return (f"LESSON TEST on {node_label} (code in the current directory): apply ONLY the change described by lesson "
            f"{lesson['id']} and nothing else, so its effect can be measured in isolation.\n"
            f"Lesson {lesson['id']}: {lesson['title']}: {lesson['claim']} (scope: {lesson['scope']}; "
            f"applies when: {lesson['applies_when']}). If it does not apply to this code, adapt it minimally and say so. "
            f"Cite {lesson['id']}.")
