"""Exploration and anti-give-up behaviour (audit fixes F1-F8)."""

import json
import time
from collections import deque
from pathlib import Path

import pytest

from marble import inspector as insp
from marble import policy, search
from marble.agents import AgentResult
from marble.runstate import Node, RunConfig
from marble.search import Controller

from .conftest import make_bench
from .fakes import LESSON

T = time.time()


def N(id, parent, kind="improve", score=1.0, status="evaluated", eval_status="ok", improved=0):
    return Node(id=id, parent=parent, sha=f"s{id}", kind=kind, status=status, eval_status=eval_status,
                score=score, improved=improved, finished=T + id)


# ------------------------------------------------------------------ policy


def test_family_stats_ignore_implementation_failures():
    nodes = [N(1, None, "root"), N(2, 1, "draft", improved=1), N(3, 1, "draft", status="buggy", eval_status="failed"),
             N(4, 1, "draft", status="aborted", eval_status=None), N(5, 1, "draft")]
    st = policy.family_stats(nodes, {2: "fusion", 3: "fusion", 4: "fusion", 5: "fusion"})
    assert st["fusion"] == (1, 1, 2)          # 1 success, 1 measured no-gain, 2 implementation failures


def test_canonical_family_merges_label_variants():
    ex = ["kernel fusion"]
    assert policy.canonical_family("Kernel-Fusion", ex) == "kernel fusion"
    assert policy.canonical_family("kernel fusion (cuda)", ex) == "kernel fusion"
    assert policy.canonical_family("L2 locality / grid swizzle", ex) == "l2 locality grid swizzle"
    assert policy.canonical_family("", ex) == "unlabelled"


def test_buggy_children_do_not_use_up_slots():
    cfg = policy.PolicyConfig(max_children=2, max_attempts=4, stagnation_n=99)
    base = [N(1, None, "root"), N(2, 1, "draft", score=2.0)]
    buggy = [N(3, 2, status="buggy", eval_status="failed"), N(4, 2, status="buggy", eval_status="failed")]
    sel = lambda ns: policy.select(ns, direction="maximize", durations={}, timeout_s=10, cfg=cfg, new_best_ids={2})
    assert sel(base + buggy) == (2, "improve")                      # two crashes: node 2 still gets a real try
    full = base + [N(3, 2, score=1.5), N(4, 2, score=1.6)]
    assert sel(full)[0] != 2                                         # two evaluated children: full
    capped = base + buggy + [N(5, 2, status="buggy", eval_status="failed"), N(6, 2, status="no_change", eval_status=None)]
    assert sel(capped)[0] != 2                                       # attempt cap still bounds it


# ------------------------------------------------------------------ loop behaviour


EVAL = "import solution\nwrite(score=float(solution.VALUE), correct=True)\n"


class Agent:
    """Scripted agent: planner families cycle through `families`; implementer writes VALUE codes."""

    def __init__(self, values, families, fail_first=()):
        self.values, self.families = deque(values), deque(families)
        self.fail_first = set(fail_first)
        self.calls, self.prompts = [], []

    def __call__(self, call, log_dir):
        self.calls.append(call.role)
        self.prompts.append((call.role, call.prompt))
        if call.role in self.fail_first:
            self.fail_first.discard(call.role)
            return AgentResult(role=call.role, ok=False, error="agent timed out after 600s")
        if call.role == "planner":
            fam = self.families[0]
            self.families.rotate(-1)
            out = {"hypotheses": [{"id": "h1", "family": fam, "idea": f"try {fam}", "expected_gain": "some"}],
                   "chosen": "h1", "plan": f"apply {fam}", "files": ["solution.py"], "cites": []}
        elif call.role in ("implementer", "debugger"):
            v = self.values.popleft() if self.values else 1.0
            (Path(call.cwd) / "solution.py").write_text(f"VALUE = {v!r}  # {len(self.calls)}\n")
            out = {"summary": "s", "files_changed": ["solution.py"], "self_check": "-", "diagnosis": "d", "fix": "f"}
        elif call.role == "analyst":
            out = {"summary": "s", "bottlenecks": [], "opportunities": []}
        else:
            out = LESSON
        return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.01)


def _ctl(tmp_path, launcher, **cfg):
    bench = make_bench(tmp_path, EVAL)
    c = RunConfig(benchmark=str(bench), budget_usd=5.0, analyze=False, confirm_mode=None, repeats=1,
                  lesson_test_every=0, **cfg)
    return Controller(tmp_path / "run", launcher, c, log=lambda s: None)


@pytest.mark.parametrize("search_policy", ["greedy", "exploit", "mcts"])
def test_plateau_explores_new_families_before_stopping(tmp_path, launcher, monkeypatch, search_policy):
    # Every candidate scores the same as the baseline: a plateau. The run must draft 3 different
    # approach families before it stops for stagnation, and say so.
    agent = Agent(values=[1.0] * 20, families=["vectorize", "caching", "algorithmic rewrite", "memory layout"])
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, max_iterations=20, max_no_improve=2, min_families_before_stop=3,
               search=search_policy)
    ctl.run()
    stop = [e for e in ctl.state.events() if e["type"] == "run_stopped"][-1]["reason"]
    assert stop.startswith("no progress") and "3 approach families" in stop
    assert len(ctl._drafted_families()) >= 3
    assert any(i["kind"] == "stagnation" and i["action"] == "explore" for i in ctl.incidents.all())


def test_retry_of_crashed_idea_is_not_blocked_and_history_says_why(tmp_path, launcher, monkeypatch):
    agent = Agent(values=["boom", 2.0, 2.0, 2.0], families=["fusion"])   # first attempt crashes (non-numeric VALUE)
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, max_iterations=2, max_no_improve=10, debug_attempts=0, search="greedy")
    ctl.run()
    assert ctl.state.get(2).status == "buggy"
    assert not [i for i in ctl.incidents.all() if i["kind"] == "repeated_idea"]   # same plan again: allowed
    assert ctl.state.get(3).eval_status == "ok"
    planner_prompts = [p for r, p in agent.prompts if r == "planner"]
    assert "implementation (bug/crash; idea untested)" in planner_prompts[1]


def test_planner_and_implementer_get_one_retry(tmp_path, launcher, monkeypatch):
    agent = Agent(values=[3.0], families=["fusion"], fail_first={"planner", "implementer"})
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, max_iterations=1)
    best = ctl.run()
    assert agent.calls.count("planner") == 2 and agent.calls.count("implementer") == 2
    assert best.id == 2 and best.score == 3.0


@pytest.mark.parametrize("ledger_on", [False, True])
def test_plateau_note_and_families_in_improve_directive(tmp_path, launcher, monkeypatch, ledger_on):
    agent = Agent(values=[2.0, 2.0, 2.0], families=["fusion", "fusion tweak", "tiling"])
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, max_iterations=3, max_no_improve=10, search="greedy", family_ledger=ledger_on)
    ctl.run()
    planner_prompts = [p for r, p in agent.prompts if r == "planner"]
    assert "structurally different mechanism" in planner_prompts[2]
    head = "Approach family ledger" if ledger_on else "Approach families so far"
    assert head in planner_prompts[1] and "'fusion'" in planner_prompts[1]


# ------------------------------------------------------------------ inspector


class StubHandle:
    def __init__(self, elapsed):
        self._elapsed, self.timeout, self.cancelled = elapsed, 600.0, None
        self.samples = deque()
        self.log_path = Path("/nonexistent")

    def elapsed(self):
        return self._elapsed

    def _tree(self):
        return []

    def cancel(self, reason):
        self.cancelled = reason


@pytest.mark.parametrize("elapsed,expected_abandon", [(20.0, False), (40.0, True)])
def test_abandon_only_far_beyond_expectation(tmp_path, elapsed, expected_abandon):
    w = insp.JobWatch(node=2, label="eval", expected_s=10.0, incidents=insp.IncidentLog(tmp_path),
                      investigator=lambda ev, ctx: insp.Verdict("kill_and_abandon", "far too slow by design"))
    h = StubHandle(elapsed)
    w._investigate(h, "slow")
    assert h.cancelled and w.abandon is expected_abandon
    assert insp.IncidentLog(tmp_path).all()[-1]["action"] == ("kill_and_abandon" if expected_abandon else "kill_and_debug")
