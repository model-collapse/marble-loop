"""Family ledger, scoped lessons and plateau escalation (paradigm-switch fixes, 2026-11-30)."""
import json
import sqlite3
import time
from collections import deque
from pathlib import Path

import pytest

from marble import ledger, search
from marble.agents import AgentResult
from marble.lessons import LessonStore
from marble.runstate import Node, RunConfig
from marble.search import Controller

from .conftest import make_bench
from .test_explore import EVAL

T = time.time()


def N(id, parent, score=1.0, status="evaluated", eval_status="ok", improved=0, kind="improve"):
    return Node(id=id, parent=parent, sha=f"s{id}", kind=kind, status=status, eval_status=eval_status,
                score=score, improved=improved, finished=T + id)


ROOT = N(1, None, kind="root")


# ------------------------------------------------------------------ ledger statuses


def test_single_failure_with_impl_cause_is_retry_not_dead():
    nodes = [ROOT, N(2, 1, 0.88)]
    led = ledger.build(nodes, {2: "numba fused"}, {2: "C_interaction"})
    assert led["numba fused"].status == "retry"


def test_one_measured_failure_is_open_two_close():
    nodes = [ROOT, N(2, 1, 0.9), N(3, 1, 0.8)]
    assert ledger.build(nodes[:2], {2: "f"}, {2: "E_idea_failure"})["f"].status == "open"
    assert ledger.build(nodes, {2: "f", 3: "f"}, {2: "E_idea_failure", 3: "E_idea_failure"})["f"].status == "closed"


def test_fruitless_family_closes_after_max_attempts():
    nodes = [ROOT] + [N(i, 1, 0.9) for i in range(2, 2 + ledger.MAX_FRUITLESS)]
    fam = {n.id: "f" for n in nodes[1:]}
    causes = {n.id: "C_interaction" for n in nodes[1:]}
    assert ledger.build(nodes, fam, causes)["f"].status == "closed"


def test_saturation_counts_no_change_attempts():
    # improved once, then 3 attempts without gain, two of which the implementer measured and did not apply
    nodes = [ROOT, N(2, 1, 30.0, improved=1), N(3, 2, 29.0), N(4, 2, None, status="no_change", eval_status=None),
             N(5, 2, None, status="no_change", eval_status=None)]
    led = ledger.build(nodes, {i: "input conversion" for i in (2, 3, 4, 5)}, {})
    assert led["input conversion"].status == "saturated"
    assert ledger.blocking(led, "input conversion") is not None
    assert ledger.blocking(led, "something else") is None


def test_promising_and_text_rendering():
    nodes = [ROOT, N(2, 1, 2.0, improved=1), N(3, 1, 0.9)]
    led = ledger.build(nodes, {2: "fusion", 3: "numba"}, {3: "B_untuned"})
    assert led["fusion"].status == "promising"
    t = ledger.text(led)
    assert "'fusion' [PROMISING]" in t and "'numba' [RETRY]" in t and "+100%" in t and "#3 no_gain -10% B" in t


def test_minimize_direction():
    nodes = [N(1, None, 10.0, kind="root"), N(2, 1, 8.0, improved=1)]
    led = ledger.build(nodes, {2: "f"}, {}, direction="minimize")
    assert led["f"].attempts[0].rel_gain == pytest.approx(0.2)


# ------------------------------------------------------------------ scoped lessons (G6)


def _store(scoped=True):
    return LessonStore(sqlite3.connect(":memory:"), scoped=scoped)


NEG = {"title": "Numba fused power iteration regressed by 12%", "change": "numba loop", "outcome": "regressed",
       "cause": "E_idea_failure", "evidence": "-12%", "key_lesson": "Do not assume a fused numba loop beats scipy",
       "applies_when": "sparse matvec", "scope": "numba loop fed from python lists",
       "verdict_scope": "this_implementation", "retry_hint": "read the lists in native code, not via conversion"}


def test_single_attempt_idea_failure_becomes_scoped_note():
    s = _store()
    g = s.add_reflection(NEG, node=5, parent=4, family="numba fused", gain=-0.12, threshold=0.05,
                         node_failed=False, iteration=5)
    l = s.get(g.lesson_id)
    assert l["type"] == "impl_note"
    text = s.format(s.for_prompt("numba", 5))
    assert "note on ONE attempt of 'numba fused'" in text
    assert "generalised from a single attempt" in text            # verdict phrasing flagged
    assert "read the lists in native code" in text                # retry hint shown


def test_idea_scope_and_unscoped_mode_keep_old_behaviour():
    s = _store()
    g = s.add_reflection({**NEG, "verdict_scope": "the_idea"}, node=5, parent=4, family="f", gain=-0.12,
                         threshold=0.05, node_failed=False, iteration=5)
    assert s.get(g.lesson_id)["type"] == "solution_neg"
    s2 = _store(scoped=False)
    g2 = s2.add_reflection(NEG, node=5, parent=4, family="f", gain=-0.12, threshold=0.05, node_failed=False, iteration=5)
    assert s2.get(g2.lesson_id)["type"] == "solution_neg"


# ------------------------------------------------------------------ controller integration

IDEAS = ["alpha bravo charlie", "delta echo foxtrot", "golf hotel india", "juliet kilo lima", "mike november oscar",
         "papa quebec romeo", "sierra tango uniform", "victor whiskey xray"]


class Agent:
    def __init__(self, values, families):
        self.values, self.families, self.ideas = deque(values), deque(families), deque(IDEAS)
        self.prompts = []

    def __call__(self, call, log_dir):
        self.prompts.append((call.role, call.prompt))
        if call.role == "planner":
            fam = self.families[0]
            self.families.rotate(-1)
            idea = self.ideas[0]
            self.ideas.rotate(-1)
            out = {"hypotheses": [{"id": "h1", "family": fam, "idea": idea, "expected_gain": "some"}],
                   "chosen": "h1", "plan": idea, "files": ["solution.py"], "cites": []}
        elif call.role == "implementer":
            v = self.values.popleft() if self.values else 1.0
            (Path(call.cwd) / "solution.py").write_text(f"VALUE = {v!r}  # {len(self.prompts)}\n")
            out = {"summary": "s", "files_changed": ["solution.py"], "self_check": "-"}
        elif call.role == "analyst":
            out = {"summary": "s", "bottlenecks": [], "opportunities": []}
            if "plateaued" in call.prompt:
                out["floor"] = {"dominant_cost": "python list conversion", "share": "80%",
                                "why_variants_fail": "all variants still iterate python objects",
                                "mechanisms": ["native code reading the lists directly"]}
        else:
            out = {"title": "t", "change": "c", "outcome": "no_gain", "cause": "C_interaction", "evidence": "e",
                   "key_lesson": "k", "applies_when": "a", "scope": "s"}
        return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.01)


def _ctl(tmp_path, launcher, **cfg):
    bench = make_bench(tmp_path, EVAL)
    c = RunConfig(benchmark=str(bench), budget_usd=5.0, analyze=False, confirm_mode=None, repeats=1,
                  lesson_test_every=0, search="greedy", max_no_improve=99, **cfg)
    return Controller(tmp_path / "run", launcher, c, log=lambda s: None)


def test_plateau_escalates_and_saturated_family_is_reconsidered(tmp_path, launcher, monkeypatch):
    # fusion improves once (2.0), then three candidates give no gain -> plateau + 'fusion' saturated.
    agent = Agent(values=[2.0, 2.0, 2.0, 2.0, 2.0, 2.0], families=["fusion"])
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, max_iterations=5)
    ctl.run()
    analyst = [p for r, p in agent.prompts if r == "analyst"]
    planner = [p for r, p in agent.prompts if r == "planner"]
    assert any("The search has plateaued" in p for p in analyst)
    assert any("ESCALATE" in p and "python list conversion" in p for p in planner)
    assert any("[SATURATED]" in p for p in planner)
    kinds = [i["kind"] for i in ctl.incidents.all()]
    assert "blocked_family" in kinds
    assert any(e["type"] == "plateau_analysis" for e in ctl.state.events())


def test_fixes_can_be_switched_off(tmp_path, launcher, monkeypatch):
    agent = Agent(values=[2.0, 2.0, 2.0, 2.0, 2.0, 2.0], families=["fusion"])
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, max_iterations=5, family_ledger=False, escalate_on_plateau=False,
               scoped_lessons=False)
    ctl.run()
    prompts = " ".join(p for _, p in agent.prompts)
    assert "plateaued" not in " ".join(p for r, p in agent.prompts if r == "analyst")
    assert "ESCALATE" not in prompts and "SATURATED" not in prompts and "verdict_scope" not in prompts
    assert "blocked_family" not in [i["kind"] for i in ctl.incidents.all()]
