"""Liveness of runs with real processes (review 2026-12-01, P0): no second controller, recovery from a killed or
failing baseline, leftovers of a dead controller, interrupted candidates."""
import os
import signal
import time
from pathlib import Path

import psutil
import pytest

from .conftest import N_ITERS

pytestmark = pytest.mark.integration


def _eval_pids(run: Path) -> list[int]:
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.environ().get("MARBLE_RUN_DIR") == str(run.resolve()) and "eval/eval.py" in " ".join(p.info["cmdline"] or []):
                out.append(p.pid)
        except psutil.Error:
            continue
    return out


def test_patrol_and_resume_refuse_a_second_controller(h):
    """chaos x1: `run start --out=<dir>` (no supervisor) was invisible to the patrol, which started a second one."""
    h.sleep_file.write_text("2")
    run = h.runs / "r1"
    h.start("run", "start", str(h.bench), f"--out={run}", "--max-iters", str(N_ITERS), "--budget-usd", "2")
    h.wait(lambda: h.holder(run, "controller"), what="controller lock")
    res = h.patrol(fix=True)
    t = next(t for t in res["tasks"] if t["kind"] == "run")
    assert t["state"] == "progressing" and not t["action"], t
    r = h.run("run", "resume", str(run))
    assert r.returncode == 75 and "refusing to start a second one" in r.stderr
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "controller"), timeout=180, what="run end")
    assert h.types(run).count("run_stopped") == 1
    assert sum(1 for e in h.events(run) if e.get("type") == "node_created") <= N_ITERS + 1


def test_no_second_supervisor_in_the_restart_gap(h):
    """chaos x2: killing the controller of a supervised `--out=` run and patrolling in the restart gap started a
    second supervisor."""
    h.sleep_file.write_text("2")
    run = h.runs / "r2"
    h.start("run", "start", str(h.bench), f"--out={run}", "--max-iters", str(N_ITERS), "--budget-usd", "2",
            "--supervise")
    ctl = h.wait(lambda: h.holder(run, "controller"), what="controller lock")
    os.kill(ctl["pid"], signal.SIGKILL)
    res = h.patrol(fix=True)
    t = next(t for t in res["tasks"] if t["kind"] == "run")
    assert t["state"] in ("restarting", "progressing") and not t["action"], t
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "supervisor"), timeout=180, what="run end")
    assert h.types(run).count("run_stopped") == 1
    starts = [e for e in h.events(run) if e.get("type") == "supervisor_start"]
    assert len(starts) == 2                       # the first controller + one restart, by ONE supervisor


def test_kill_during_baseline_is_recovered(h):
    """chaos G1: a controller killed during the baseline evaluation could never resume (best() was None)."""
    h.sleep_file.write_text("3")
    run = h.runs / "r3"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    ctl = h.wait(lambda: h.holder(run, "controller"), what="controller lock")
    h.wait(lambda: _eval_pids(run), what="baseline eval running")
    os.kill(ctl["pid"], signal.SIGKILL)
    h.sleep_file.write_text("0")
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "supervisor"), timeout=180, what="run end")
    stop = [e for e in h.events(run) if e.get("type") == "run_stopped"][-1]["reason"]
    assert stop.startswith("iteration limit"), stop
    assert "supervisor_gave_up" not in h.types(run)
    assert h.state(run) == "done"


def test_failing_baseline_is_a_config_error_and_wakes_once(h):
    """chaos G1/G4: a baseline that fails made every restart crash; now it stops as a config error."""
    h.fail_file.write_text("1")
    run = h.runs / "r4"
    p = h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    assert p.wait(timeout=120) == 0
    stop = [e for e in h.events(run) if e.get("type") == "run_stopped"][-1]["reason"]
    assert stop.startswith("config error: baseline evaluation failed"), stop
    res = h.patrol(fix=True)
    t = next(t for t in res["tasks"] if t["kind"] == "run")
    assert t["state"] == "failed_setup" and t["needs_human"]
    h.patrol(fix=True)                                        # a second pass must not wake again
    calls = h.claude_calls()
    assert calls and calls[0][:3] == ["--bg", "--resume", "itest-session"]
    msgs = [c[-1] for c in calls]
    assert sum("run finished" in m for m in msgs) == 1 and sum("needs human" in m for m in msgs) == 1


def test_leftover_eval_of_a_dead_controller_is_killed_on_recovery(h):
    """chaos G9: evals of a killed controller kept running beside the restarted run."""
    h.sleep_file.write_text("30")
    run = h.runs / "r5"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    ctl = h.wait(lambda: h.holder(run, "controller"), what="controller lock")
    old = h.wait(lambda: _eval_pids(run), what="eval running")
    os.kill(ctl["pid"], signal.SIGKILL)
    h.sleep_file.write_text("0")
    h.wait(lambda: not any(psutil.pid_exists(p) and psutil.Process(p).status() != "zombie" for p in old),
           timeout=60, what="old eval killed")
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "supervisor"), timeout=180, what="run end")


def test_interrupted_candidate_is_measured_after_restart(h):
    """chaos G7: the candidate regenerated after a restart was rejected as a duplicate of the aborted node."""
    run = h.runs / "r6"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", str(N_ITERS), "--budget-usd", "2",
            "--supervise")
    h.wait(lambda: any(e.get("type") == "node_created" and e.get("node", 0) >= 2 for e in h.events(run)),
           what="first candidate")
    h.sleep_file.write_text("20")
    h.wait(lambda: len(_eval_pids(run)) > 0, what="candidate eval running")
    os.kill(h.holder(run, "controller")["pid"], signal.SIGKILL)
    h.sleep_file.write_text("0")
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "supervisor"), timeout=180, what="run end")
    from marble.runstate import RunState
    nodes = RunState(run).nodes()
    aborted = [n for n in nodes if n.status == "aborted"]
    dups = [n for n in nodes if n.status == "duplicate"]
    assert aborted, "the kill should have interrupted a candidate"
    assert not dups, [(n.id, n.error) for n in dups]
