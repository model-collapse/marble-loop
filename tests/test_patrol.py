"""Patrol: classify MARBLE tasks from outside and unblock stalls (stall-incident-report.md)."""
import json
import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from marble import patrol as P
from marble.inspector import IncidentLog
from marble.runstate import RunConfig, RunState


def make_run(d: Path, events: list[dict], age_s: float = 0.0, budget=5.0):
    d.mkdir(parents=True, exist_ok=True)
    RunState(d).save_config(RunConfig(benchmark=str(d / "nobench"), budget_usd=budget, max_iterations=10))
    (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if age_s:
        t = time.time() - age_s
        os.utime(d / "events.jsonl", (t, t))
    return d.resolve()


EV = [{"t": 0, "type": "node_created", "node": 2}, {"t": 600, "type": "verdict", "node": 2}]


@pytest.fixture
def fake_procs(monkeypatch):
    procs = []
    monkeypatch.setattr(P, "marble_processes", lambda: procs)
    return procs


@pytest.fixture
def spawned(monkeypatch):
    calls = []

    class Fake:
        def __init__(self, cmd, **kw):
            calls.append(cmd)
    monkeypatch.setattr(P.subprocess, "Popen", Fake)
    return calls


def test_classify_cmdline():
    c = P.classify_cmdline
    assert c(["python", "-m", "marble.cli", "run", "resume", "/r/a"], "/") == ("controller", "/r/a")
    assert c(["/v/bin/marble", "run", "supervise", "runs/a"], "/home/x") == ("supervisor", "/home/x/runs/a")
    assert c(["marble", "run", "start", "b", "--out", "runs/a", "--supervise"], "/w") == ("supervisor", "/w/runs/a")
    assert c(["marble", "experiment", "run", "e.yaml", "--out", "runs/e"], "/w") == ("driver", "/w/runs/e")
    assert c(["marble", "experiment", "run", "e.yaml", "--out", "x", "--dry-run"], "/w") is None
    assert c(["python", "train.py"], "/w") is None


def test_states(tmp_path, fake_procs):
    done = make_run(tmp_path / "done", EV + [{"t": 700, "type": "run_stopped", "reason": "iteration limit"}])
    prog = make_run(tmp_path / "prog", EV)
    stall = make_run(tmp_path / "stall", EV, age_s=5 * 3600)
    paused = make_run(tmp_path / "paused", EV + [{"t": 800, "type": "paused"}], age_s=5 * 3600)
    orphan = make_run(tmp_path / "orphan", EV)
    old = make_run(tmp_path / "old", EV, age_s=3 * 24 * 3600)
    gave = make_run(tmp_path / "gave", EV + [{"t": 900, "type": "supervisor_gave_up"}])
    for d in (prog, stall, paused):
        fake_procs.append({"pid": 999999, "role": "controller", "target": str(d)})
    st = lambda d: P.run_state(d, fake_procs)["state"]
    assert [st(d) for d in (done, prog, stall, paused, orphan, old, gave)] == \
        ["done", "progressing", "stalled", "paused", "orphaned", "abandoned", "gave_up"]


def test_stall_threshold_respects_long_steps(tmp_path):
    d = make_run(tmp_path / "r", EV)
    thr = P.stall_threshold(json.loads("[" + ",".join(json.dumps(e) for e in EV) + "]"), d)
    assert thr >= 1.5 * 1500          # longer than the implementer's timeout (25 min), not just 20 min


def test_fix_stalled_orphaned_and_limits(tmp_path, fake_procs, spawned, monkeypatch):
    killed = []
    monkeypatch.setattr(P, "_kill_tree", lambda pid, *a: killed.append(pid))
    stall = make_run(tmp_path / "runs" / "stall", EV, age_s=5 * 3600)
    orphan = make_run(tmp_path / "runs" / "orphan", EV)
    (tmp_path / "runs" / "orphan.resources.yaml").write_text("schema_version: 1\nslots: []\n")
    fake_procs.append({"pid": 4242, "role": "controller", "target": str(stall)})
    res = P.patrol(tmp_path / "runs", fix=True)
    acts = {Path(a["path"]).name: a["action"] for a in res["actions"]}
    assert acts == {"stall": "kill stalled controller", "orphan": "restart under supervisor"}
    assert killed == [4242]
    assert spawned[0][-3:] == ["supervise", str(orphan), "--resources"] or "--resources" in spawned[0]
    assert any(i["kind"] == "patrol" for i in IncidentLog(orphan).all())
    # the patrol restarts an orphan at most PATROL_RESTARTS times, then asks for a human
    for _ in range(P.PATROL_RESTARTS):
        P.patrol(tmp_path / "runs", fix=True)
    res = P.patrol(tmp_path / "runs", fix=True)
    assert {Path(h["path"]).name for h in res["needs_human"]} >= {"orphan", "stall"}


def test_no_fix_without_flag_and_exhausted_runs_are_only_finalised(tmp_path, fake_procs, spawned):
    make_run(tmp_path / "runs" / "broke", EV, budget=0.0)
    make_run(tmp_path / "runs" / "orphan", EV)
    res = P.patrol(tmp_path / "runs", fix=False)
    assert not spawned and not res["actions"] and not res["needs_human"]
    res = P.patrol(tmp_path / "runs", fix=True)
    assert len(spawned) == 2
    assert "only finalises" in next(a["detail"] for a in res["actions"] if Path(a["path"]).name == "broke")


def test_leftover_process_in_finished_run_is_killed(tmp_path, fake_procs):
    d = make_run(tmp_path / "runs" / "done", EV + [{"t": 700, "type": "run_stopped", "reason": "x"}])
    wt = d / "nodes" / "0002" / "wt"
    wt.mkdir(parents=True)
    p = subprocess.Popen(["sleep", "120"], cwd=wt, start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        time.sleep(0.3)
        res = P.patrol(tmp_path / "runs", fix=True)
        assert any(t["kind"] == "leftover" and t["action"] == "kill leftover process" for t in res["tasks"])
        assert p.wait(timeout=10) != 0
    finally:
        if p.poll() is None:
            p.kill()


def test_dead_experiment_driver_is_restarted(tmp_path, fake_procs, spawned):
    x = tmp_path / "runs" / "exp"
    (x / "runs").mkdir(parents=True)
    (x / "experiment.yaml").write_text(yaml.safe_dump({"benchmarks": ["b/at-a"], "variants": {"v": {}}, "seeds": [0, 1]}))
    make_run(x / "runs" / "at-a--v--s0", EV + [{"t": 700, "type": "run_stopped", "reason": "x"}])
    res = P.patrol(tmp_path / "runs", fix=False)
    e = next(t for t in res["tasks"] if t["kind"] == "experiment")
    assert e["state"] == "driver_dead" and e["needs_human"]            # no driver.json: cannot resume itself
    (x / "driver.json").write_text(json.dumps({"pid": 1, "spec": "/specs/e.yaml"}))
    res = P.patrol(tmp_path / "runs", fix=True)
    e = next(t for t in res["tasks"] if t["kind"] == "experiment")
    assert e["action"] == "restart driver" and spawned[-1][-4:] == ["run", "/specs/e.yaml", "--out", str(x.resolve())]


def test_watch_exits_when_idle_or_human_needed(tmp_path, fake_procs):
    make_run(tmp_path / "a" / "done", EV + [{"t": 700, "type": "run_stopped", "reason": "x"}])
    lines = []
    assert P.watch(tmp_path / "a", interval_s=0, fix=False, out=lines.append) == 0
    assert "no active MARBLE tasks" in lines[-1]
    make_run(tmp_path / "b" / "gave", EV + [{"t": 900, "type": "supervisor_gave_up"}])
    assert P.watch(tmp_path / "b", interval_s=0, fix=False, out=lines.append) == P.HUMAN
