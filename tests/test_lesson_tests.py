"""Lesson tests (learning-loop review 2026-12-04, batch B): own lessons in a greedy tree are tested by reverting
their change on the best; adopted foreign lessons too; a lesson test is not re-planned into another idea, is not
counted twice, gives up after MAX_TEST_ATTEMPTS, and merges from another tree keep the lesson's provenance."""
import re
import sqlite3
import sys
import time
from collections import deque
from pathlib import Path

import yaml

from marble import search
from marble.agents import AgentResult
from marble.lessons import MAX_TEST_ATTEMPTS, LessonStore
from marble.runstate import RunConfig
from marble.search import Controller

EVAL = '''import json, os, sys
sys.path.insert(0, os.getcwd())
import x, y
json.dump({"score": 1.0 + x.V + y.V}, open(sys.argv[1] + "/score.json", "w"))
'''
TITLES = ["wider residual blocks help", "cosine schedule warmup", "fused kernel layout", "bigger vocabulary shards"]


def bench(tmp_path: Path) -> Path:
    b = tmp_path / "bench"
    (b / "repo").mkdir(parents=True)
    (b / "repo" / "eval.py").write_text(EVAL)
    (b / "repo" / "x.py").write_text("V = 0.0\n")
    (b / "repo" / "y.py").write_text("V = 0.0\n")
    y = {"schema_version": 1, "name": "lt", "repo": "repo", "editable": ["x.py", "y.py"], "protected": ["eval.py"],
         "evaluate": {"quick": {"cmd": f"{sys.executable} eval.py {{out}}", "timeout": 30}},
         "score": {"file": "{out}/score.json", "key": "score", "direction": "maximize"},
         "noise": {"repeats": 1, "min_rel_improvement": 0.01}}
    (b / "benchmark.yaml").write_text(yaml.safe_dump(y))
    return b


class Script:
    """changes: per implementer call {file: content}; cites: per planner call list of lesson ids."""

    def __init__(self, changes, cites=()):
        self.changes, self.cites, self.n = deque(changes), deque(cites), 0
        self.calls = []

    def __call__(self, call, log_dir):
        self.calls.append(call.role)
        if call.role == "planner":
            self.n += 1
            out = {"hypotheses": [{"id": "h1", "family": f"fam{self.n}", "idea": f"idea number {self.n}",
                                   "expected_gain": "some"}], "chosen": "h1", "plan": "p", "files": [],
                   "cites": self.cites.popleft() if self.cites else re.findall(r"Cite (\S+)\.", call.prompt)}
        elif call.role == "implementer":
            for f, content in (self.changes.popleft() if self.changes else {}).items():
                (Path(call.cwd) / f).write_text(content)
            out = {"summary": "s", "files_changed": [], "self_check": "-"}
        elif call.role == "analyst":
            out = {"summary": "s", "bottlenecks": [], "opportunities": []}
        else:
            t = TITLES[self.n % len(TITLES)]
            out = {"title": t, "change": t, "outcome": "improved", "cause": "success", "evidence": "measured",
                   "key_lesson": f"{t} raised the score", "applies_when": "always", "scope": "this repo"}
        return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.01)


def _ctl(tmp_path, launcher, **cfg):
    kw = dict(budget_usd=5.0, analyze=False, confirm_mode=None, repeats=1, search="greedy", max_no_improve=99,
              lesson_test_every=2)
    c = RunConfig(benchmark=str(bench(tmp_path)), **{**kw, **cfg})
    return Controller(tmp_path / "run", launcher, c, log=lambda s: None)


def _tested(ctl):
    return [e for e in ctl.state.events() if e["type"] == "lesson_tested"]


def test_a_greedy_tree_tests_its_own_lessons_by_reverting_them(tmp_path, launcher, monkeypatch):
    """Tested once the best moved past the lesson's node (reverting the best's own change would only repeat the
    measurement that created the lesson): at iteration 3 the best is #3, and #2's change is taken out of it."""
    monkeypatch.setattr(search, "run_agent", Script([{"x.py": "V = 0.3\n"}, {"y.py": "V = 0.2\n"},
                                                     {"y.py": "V = 0.4\n"}]))
    ctl = _ctl(tmp_path, launcher, max_iterations=3, lesson_test_every=3)
    ctl.run()
    t = _tested(ctl)
    assert t and t[0]["method"] == "revert" and t[0]["helped"] and t[0]["status"] == "confirmed", t
    lesson = ctl.lessons.get(t[0]["id"])
    assert lesson["node"] == 2 and lesson["tests"] == 1
    assert all(n.kind != "lesson_test" for n in ctl.state.nodes()), "a revert test costs no agent and no node"
    rep = (ctl.dir / "report.md").read_text()
    assert "Learning loop: admitted" in rep and "tests 1 (revert 1; helped 1)" in rep and "confirmed 1" in rep


def test_an_entangled_revert_gives_up_after_the_attempt_cap(tmp_path, launcher, monkeypatch):
    """Node 3 rewrites the line node 2 changed: node 2's change no longer reverts on the best."""
    changes = [{"x.py": "V = 0.3\n"}, {"x.py": "V = 0.6\n"}] + [{"y.py": f"V = {0.1 * i}\n"} for i in range(1, 6)]
    monkeypatch.setattr(search, "run_agent", Script(changes))
    ctl = _ctl(tmp_path, launcher, max_iterations=7, lesson_test_every=3)   # due after nodes 2 and 3
    ctl.run()
    skipped = [e for e in ctl.state.events() if e["type"] == "lesson_test_skipped" and e["node"] == 2]
    assert len(skipped) == MAX_TEST_ATTEMPTS and "entangled" in skipped[0]["reason"], skipped
    l2 = next(l for l in ctl.lessons.all() if l["node"] == 2)
    assert l2["tests"] == 0 and l2["id"] in ctl._spent_lessons()
    assert l2["status"] == "unverified", "attempts are this tree's: another tree (a canary) may still test it"


def _foreign(ctl, gain=0.3):
    ctl.lessons._save({"id": "t9.L0001", "type": "solution_pos", "status": "unverified", "title": "foreign trick",
                       "claim": "set x to 0.3", "applies_when": "always", "scope": "x", "node": 5, "parent": 1,
                       "origin_tree": "t9", "family": "fx", "gain": gain, "threshold": 0.01, "trust_a": 1.0,
                       "trust_b": 1.0, "tests": 0, "citations": 0, "occurrences": 1, "created_iter": 1,
                       "created": time.time(), "raw": "{}", "exposed_to": ctl.cfg.tree_id})


def test_an_adopted_foreign_lesson_is_revert_tested(tmp_path, launcher, monkeypatch):
    """The canary tree applied the lesson on its own (cited it, improved): an apply test would change nothing."""
    monkeypatch.setattr(search, "run_agent", Script([{"x.py": "V = 0.3\n"}, {"y.py": "V = 0.2\n"},
                                                     {"y.py": "V = 0.4\n"}], cites=[["t9.L0001"]]))
    ctl = _ctl(tmp_path, launcher, max_iterations=3, lesson_test_every=3)
    _foreign(ctl)
    ctl.run()
    t = [e for e in _tested(ctl) if e["id"] == "t9.L0001"]
    assert t and t[0]["method"] == "revert" and t[0]["status"] == "confirmed", _tested(ctl)
    assert not any(n.kind == "lesson_test" for n in ctl.state.nodes())


def test_a_lesson_test_is_not_replanned_or_double_counted(tmp_path, launcher, monkeypatch):
    agent = Script([{"x.py": "V = 0.3\n"}, {"x.py": "V = 0.6\n"}])     # cites the lesson in its test directive
    monkeypatch.setattr(search, "run_agent", agent)
    monkeypatch.setattr(Controller, "_similar_plan", lambda self, plan, exclude=None: (self.state.nodes()[0], 0.99))
    ctl = _ctl(tmp_path, launcher, max_iterations=2)
    _foreign(ctl)
    ctl.run()
    lt = [n for n in ctl.state.nodes() if any(e["type"] == "lesson_test" and e["node"] == n.id
                                              for e in ctl.state.events())]
    assert lt, "iteration 2 is an apply test of the foreign lesson"
    assert not any(i["kind"] == "repeated_idea" and i["node"] == lt[0].id for i in ctl.incidents.all())
    l = ctl.lessons.get("t9.L0001")
    assert l["tests"] == 1 and l["citations"] == 0 and l["trust_a"] + l["trust_b"] == 3.0, l


def test_a_merge_from_another_tree_keeps_the_lessons_provenance():
    db = sqlite3.connect(":memory:")
    out = {"title": "wider residual blocks help", "change": "c", "outcome": "improved", "cause": "success",
           "evidence": "e", "key_lesson": "wider residual blocks raised the score", "applies_when": "a", "scope": "s"}
    t0, t1 = LessonStore(db, tree="t0"), LessonStore(db, tree="t1")
    lid = t0.add_reflection(out, node=3, parent=1, family="f", gain=0.2, threshold=0.01, node_failed=False,
                            iteration=3).lesson_id
    g = t1.add_reflection(out, node=4, parent=2, family="f", gain=0.5, threshold=0.01, node_failed=False, iteration=4)
    assert g.gate == "G4" and g.lesson_id == lid
    l = t0.get(lid)
    assert (l["node"], l["gain"], l["origin_tree"], l["occurrences"]) == (3, 0.2, "t0", 2)


def test_no_revert_test_while_the_best_is_the_lessons_own_node(tmp_path, launcher, monkeypatch):
    """Right after discovery the revert would re-measure parent vs child: the lesson's own evidence."""
    monkeypatch.setattr(search, "run_agent", Script([{"x.py": "V = 0.3\n"}, {"x.py": "V = 0.3\n# same\n"}]))
    ctl = _ctl(tmp_path, launcher, max_iterations=2)
    ctl.run()
    assert ctl.state.best().id == 2 and not _tested(ctl)
