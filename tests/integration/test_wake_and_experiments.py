"""Wake delivery and experiment drivers with real processes (review 2026-12-01)."""
import json
import os
import signal
import stat
import time
from pathlib import Path

import pytest
import yaml

from marble import wake

from .conftest import N_ITERS

pytestmark = pytest.mark.integration


def test_failed_wake_is_retried_then_reported_and_key_is_stable(h, monkeypatch):
    """watchdog #3/#4, chaos G3: a failed wake was recorded as sent forever; a stalled run's changing detail
    ('no event for N min') made every pass a new wake."""
    for k, v in h.env().items():
        monkeypatch.setenv(k, v)
    run = h.runs / "r"
    run.mkdir()
    (run / "events.jsonl").write_text(json.dumps({"t": 1, "type": "node_created", "node": 2}) + "\n")
    wake.record(run)
    monkeypatch.setattr(wake, "BACKOFF_S", (0, 0, 0))
    h.claude_rc.write_text("1")
    e1 = wake.notify(run, "needs human: stalled", "no event for 50 min")
    assert e1 and not e1["delivered"]
    e2 = wake.notify(run, "needs human: stalled", "no event for 55 min")           # same state, new minutes
    assert e2 and e2["attempt"] == 2                                              # a retry, not a new event
    h.claude_rc.write_text("0")
    e3 = wake.notify(run, "needs human: stalled", "no event for 61 min")
    assert e3["delivered"] and e3["attempt"] == 3
    assert wake.notify(run, "needs human: stalled", "no event for 70 min") is None  # delivered once
    with (run / "events.jsonl").open("a") as f:                                    # progress, then stuck again
        f.write(json.dumps({"t": 2, "type": "verdict", "node": 2}) + "\n")
    assert wake.notify(run, "needs human: stalled", "no event for 40 min")["delivered"]
    assert len(h.claude_calls()) == 4


def test_wake_gives_up_loudly_after_max_attempts(h, monkeypatch, capsys):
    for k, v in h.env().items():
        monkeypatch.setenv(k, v)
    run = h.runs / "r"
    run.mkdir()
    wake.record(run)
    monkeypatch.setattr(wake, "BACKOFF_S", (0, 0, 0))
    h.claude_rc.write_text("1")
    for _ in range(wake.MAX_ATTEMPTS + 2):
        wake.notify(run, "run finished", "x")
    assert len(h.claude_calls()) == wake.MAX_ATTEMPTS
    assert (run / "wake_undelivered.json").exists()
    assert "could not wake session" in capsys.readouterr().err


def test_supervisor_crash_wakes_the_session(h):
    """chaos G6: an unwritable events.jsonl crashed the supervisor without any wake."""
    h.sleep_file.write_text("3")
    run = h.runs / "crash"
    p = h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    h.wait(lambda: h.holder(run, "controller"), what="controller")
    os.chmod(run / "events.jsonl", stat.S_IRUSR)                # read-only from now on
    try:
        p.wait(timeout=120)
    finally:
        os.chmod(run / "events.jsonl", stat.S_IRUSR | stat.S_IWUSR)
    msgs = [c[-1] for c in h.claude_calls()]
    assert any("supervisor crashed" in m or "needs attention" in m for m in msgs), msgs


def test_second_gave_up_after_a_restart_wakes_again(h, monkeypatch):
    """watchdog #4: a restarted run that gave up the same way again was deduplicated into silence."""
    for k, v in h.env().items():
        monkeypatch.setenv(k, v)
    run = h.runs / "g"
    run.mkdir()
    (run / "events.jsonl").write_text(json.dumps({"t": 1, "type": "supervisor_start"}) + "\n")
    wake.record(run)
    assert wake.notify(run, "run needs attention", "the supervisor gave up: code 1")["delivered"]
    with (run / "events.jsonl").open("a") as f:
        f.write(json.dumps({"t": 2, "type": "supervisor_start"}) + "\n")
    assert wake.notify(run, "run needs attention", "the supervisor gave up: code 1")["delivered"]


def _exp(h, cells_bad=False):
    bad = h.tmp / "fitbad"
    import shutil
    shutil.copytree(h.bench, bad)
    (bad / "repo" / "eval" / "eval.py").write_text("import sys\nsys.exit(3)\n")
    spec = {"name": "x", "benchmarks": [str(h.bench), str(bad)] if cells_bad else [str(h.bench)],
            "seeds": [0, 1] if not cells_bad else [0], "variants": {"v": {}},
            "per_run": {"budget_usd": 2, "max_iterations": 2, "wall_hours": 0.2},
            "slots": [{"name": "c0", "launcher": "local", "gpus": [], "cpus": 1},
                      {"name": "c1", "launcher": "local", "gpus": [], "cpus": 1}]}
    p = h.tmp / "exp.yaml"
    p.write_text(yaml.safe_dump(spec))
    return p


def test_experiment_driver_killed_is_resumed_and_a_failing_cell_does_not_crash_it(h):
    """chaos 4a/4b/4c, G4: driver death; a cell without a best crashed results(); cells ran unsupervised."""
    spec = _exp(h, cells_bad=True)
    out = h.runs / "exp"
    h.sleep_file.write_text("2")
    drv = h.start("experiment", "run", str(spec), "--out", str(out))
    h.wait(lambda: h.holder(out, "driver") and any((out / "runs").glob("*/controller.lock")), what="driver+cell")
    good = out / "runs" / f"{h.bench.name}--v--s0"
    h.wait(lambda: h.holder(good, "supervisor"), what="cells run under a supervisor")
    os.kill(drv.pid, signal.SIGKILL)
    h.sleep_file.write_text("0")
    acts = []
    for _ in range(10):
        res = h.patrol(fix=True)
        acts += [a["action"] for a in res["actions"]]
        if "restart driver" in acts:
            break
        time.sleep(1)
    assert "restart driver" in acts
    h.wait(lambda: (out / "results.json").exists() and not h.holder(out, "driver"), timeout=240, what="results")
    rows = json.loads((out / "results.json").read_text())["rows"]
    assert {r["benchmark"] for r in rows} == {h.bench.name, "fitbad"}
    bad = next(r for r in rows if r["benchmark"] == "fitbad")
    assert bad["best"] is None and bad["stop"].startswith("config error: baseline evaluation failed")
    msgs = [c[-1] for c in h.claude_calls()]
    assert any("experiment finished" in m and "NOT search results" in m for m in msgs), msgs
    res = h.patrol()
    st = {Path(t["path"]).name: t["state"] for t in res["tasks"]}
    assert st["exp"] == "complete" and st["fitbad--v--s0"] == "failed_setup"


def test_research_run_returns_at_once_and_status_is_reconciled(h, monkeypatch):
    """stall #7: `marble research run` blocked inside a Bash call; its status stayed 'running' forever."""
    spec = _exp(h)
    rd = h.tmp / "q"
    assert h.run("research", "new", str(rd), "--question", "q?").returncode == 0
    plan = h.tmp / "plan.yaml"
    plan.write_text(yaml.safe_dump({"id": "e1", "experiment": str(spec), "sources": [{"dir": str(h.runs / "e1")}],
                                    "claims": [{"id": "C1", "text": "t", "compare": {"a": "v", "b": "v"},
                                                "rule": {"type": "threshold", "fail_below": -1}}]}))
    assert h.run("research", "register", str(rd), str(plan)).returncode == 0
    t0 = time.time()
    r = h.run("research", "run", str(rd), "e1")
    assert r.returncode == 0 and time.time() - t0 < 20 and "started experiment driver" in r.stdout
    h.wait(lambda: (h.runs / "e1" / "results.json").exists() and not h.holder(h.runs / "e1", "driver"),
           timeout=240, what="experiment end")
    st = h.run("research", "status", str(rd)).stdout
    assert "e1: pre-registered, ran" in st
