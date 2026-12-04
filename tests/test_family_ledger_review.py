"""Family ledger and paradigm switch (learning-loop review 2026-12-04, batch C): closing rules that do not kill a
good idea, drafts that do not fake progress, ESCALATE that survives a missing analyst floor, ledger-aware
Thompson drafting, and revival probes (DESIGN.md §5.5.11 (7))."""
import re
from pathlib import Path

import pytest

from marble import ledger, search
from marble.agents import AgentResult
from marble.runstate import Node, RunConfig
from marble.search import Controller

from .conftest import make_bench
from .test_explore import EVAL


def _n(i, kind="improve", parent=1, score=1.0, improved=0, status="evaluated", eval_status="ok"):
    return Node(id=i, parent=parent, sha=f"s{i}", kind=kind, status=status, eval_status=eval_status, score=score,
                improved=improved, finished=float(i))


def _led(nodes, causes=None, fam="f"):
    root = Node(id=1, parent=None, sha="s1", kind="root", status="evaluated", eval_status="ok", score=1.0,
                finished=1.0)
    return ledger.build([root] + nodes, {n.id: fam for n in nodes}, causes or {})[fam]


def test_a_family_that_improves_after_two_idea_failures_is_not_closed():
    r = _led([_n(2), _n(3), _n(4, score=2.0, improved=1), _n(5, parent=4, score=3.0, improved=1)],
             {2: "E_idea_failure", 3: "E_idea_failure"})
    assert r.status == "promising", r.reason()
    r = _led([_n(2, score=2.0, improved=1), _n(3, parent=2, score=2.0), _n(4, parent=2, score=2.0)],
             {3: "E_idea_failure", 4: "E_idea_failure"})
    assert r.status == "closed" and "since its last improvement" in r.reason()


def test_implementation_failures_alone_never_close_a_family():
    r = _led([_n(i, status="buggy", eval_status="error", score=None) for i in range(2, 7)])
    assert r.status == "retry", r.reason()
    r = _led([_n(i, score=0.9) for i in range(2, 6)])
    assert r.status == "closed" and "4 measured attempts" in r.reason()


def test_a_draft_below_the_best_is_started_not_a_failure_and_does_not_unsaturate():
    r = _led([_n(2, score=2.0, improved=1), _n(3, parent=2, score=2.0), _n(4, parent=2, score=2.0),
              _n(5, kind="draft", parent=1, score=1.5)])
    assert r.attempts[-1].outcome == "started" and r.status == "saturated", (r.attempts, r.status)


VAL = {"fusion": 2.0, "native code": 3.0}


class Stubborn:
    """Planner always picks `stuck` unless told to switch (ESCALATE or a blocked re-plan); drafts follow the
    directive's family. Reflections carry `cause` (and `verdict_scope`)."""

    def __init__(self, stuck="fusion", cause="C_interaction", scope=None, floor=True):
        self.stuck, self.cause, self.scope, self.floor = stuck, cause, scope, floor
        self.prompts, self.n = [], 0

    def __call__(self, call, log_dir):
        if call.role == "planner":
            self.n += 1
            p = call.prompt
            self.prompts.append(p)
            fam = self.stuck
            if "IMPORTANT: your chosen hypothesis belongs" in p or "ESCALATE" in p:
                fam = "native code"
            if "This is a DRAFT" in p:
                m = re.search(r"DRAFT within the approach family '([^']+)'", p)
                fam = m.group(1) if m else "native code"
            out = {"hypotheses": [{"id": "h1", "family": fam, "idea": f"idea {self.n} {fam}", "expected_gain": "s"}],
                   "chosen": "h1", "plan": f"FAM={fam} n={self.n}", "files": ["solution.py"], "cites": []}
        elif call.role == "implementer":
            m = re.search(r"FAM=([a-z ]+) n=(\d+)", call.prompt)
            (Path(call.cwd) / "solution.py").write_text(f"VALUE = {VAL.get(m.group(1), 2.0)!r}  # {m.group(2)}\n")
            out = {"summary": "s", "files_changed": ["solution.py"], "self_check": "-"}
        elif call.role == "analyst":
            out = {"summary": "s", "bottlenecks": [], "opportunities": []}
            if "plateaued" in call.prompt and self.floor:
                out["floor"] = {"dominant_cost": "X", "share": "80%", "why_variants_fail": "w", "mechanisms": ["m"]}
        else:
            out = {"title": "t", "change": "c", "outcome": "no_gain", "cause": self.cause, "evidence": "e",
                   "key_lesson": "k", "applies_when": "a", "scope": "s"}
            if self.scope:
                out["verdict_scope"] = self.scope
        return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.01)


def _ctl(tmp_path, launcher, **cfg):
    base = dict(benchmark=str(make_bench(tmp_path, EVAL)), budget_usd=50.0, analyze=False, confirm_mode=None,
                repeats=1, lesson_test_every=0, search="greedy")
    base.update(cfg)
    return Controller(tmp_path / "run", launcher, RunConfig(**base), log=lambda s: None)


def test_failures_scoped_to_one_implementation_do_not_close_the_family(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(search, "run_agent", Stubborn(cause="E_idea_failure", scope="this_implementation"))
    c = _ctl(tmp_path, launcher, max_iterations=4, escalate_on_plateau=False)
    c.run()
    assert not [l for l in c.lessons.all() if l["type"] == "solution_neg"]
    rec = c.ledger()["fusion"]
    assert rec.status != "closed" or "measured idea failures" not in rec.reason(), (rec.status, rec.reason())


def test_escalate_survives_an_analyst_without_a_floor(tmp_path, launcher, monkeypatch):
    agent = Stubborn(floor=False)
    monkeypatch.setattr(search, "run_agent", agent)
    c = _ctl(tmp_path, launcher, max_iterations=6)
    c.run()
    assert any("ESCALATE" in p for p in agent.prompts)
    assert any(n.family == "native code" for n in c.state.nodes())


def test_drafts_that_do_not_beat_the_best_are_not_progress(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(search, "run_agent", Stubborn())
    c = _ctl(tmp_path, launcher, search="mcts", max_iterations=10)
    c.run()
    nodes = {n.id: n for n in c.state.nodes()}
    for n in nodes.values():
        if n.kind == "draft" and n.improved:
            prior = max(m.score for m in nodes.values() if m.id < n.id and m.score is not None)
            assert n.score > prior, f"draft #{n.id} counted as progress without beating the best"


def test_thompson_skips_blocked_families_and_revival_probes_reopen_them(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(search, "run_agent", Stubborn())
    c = _ctl(tmp_path, launcher, max_iterations=5, escalate_on_plateau=False)
    c.run()
    led = c.ledger()
    assert led["fusion"].status in ledger.BLOCKING, ledger.text(led)
    root = c.state.nodes()[0]
    monkeypatch.setattr(Controller, "REVIVAL_P", 0.0)
    for i in range(20):
        d = c._directive(root, "draft", c.state.new_node(root.id, "draft"))
        assert "within the approach family 'fusion'" not in d and "REVIVAL PROBE" not in d
    monkeypatch.setattr(Controller, "REVIVAL_P", 1.0)
    d = c._directive(root, "draft", c.state.new_node(root.id, "draft"))
    assert "REVIVAL PROBE" in d and "'fusion'" in d
    assert [e for e in c.state.events() if e["type"] == "draft_family"][-1]["revival"] is True
