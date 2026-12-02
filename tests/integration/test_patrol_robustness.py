"""The watcher itself (review 2026-12-01): frozen supervisors, malformed files, exit codes, age gating, acks."""
import json
import os
import signal
import time
from pathlib import Path

import pytest
import yaml

from .conftest import N_ITERS

pytestmark = pytest.mark.integration


def _age(path: Path, seconds: float):
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_frozen_supervisor_and_controller_are_unblocked(h):
    """chaos G2: with controller AND supervisor frozen, the run showed 'restarting' forever."""
    h.sleep_file.write_text("30")
    run = h.runs / "frozen"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    ctl = h.wait(lambda: h.holder(run, "controller"), what="controller lock")
    sup = h.holder(run, "supervisor")
    os.kill(sup["pid"], signal.SIGSTOP)
    os.kill(ctl["pid"], signal.SIGSTOP)
    _age(run / "events.jsonl", 2 * 3600)
    h.sleep_file.write_text("0")
    actions = []
    for _ in range(6):                                  # stalled -> stalled_supervisor -> orphaned -> restarted
        res = h.patrol(fix=True)
        actions += [a["action"] for a in res["actions"]]
        if "restart under supervisor" in actions:
            break
        time.sleep(1.5)
    assert actions[:3] == ["kill stalled controller", "kill stalled supervisor", "restart under supervisor"], actions
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "supervisor"), timeout=180, what="run end")
    assert h.state(run) == "done"


def test_malformed_files_do_not_blind_the_patrol(h):
    """watchdog #2 / chaos G5: one bad file crashed the whole pass and the watcher."""
    good = h.runs / "good"
    p = h.start("run", "start", str(h.bench), "--out", str(good), "--max-iters", "1", "--budget-usd", "2")
    assert p.wait(timeout=120) == 0
    bad_ev = h.runs / "badevents"
    import shutil
    shutil.copytree(good, bad_ev)
    with (bad_ev / "events.jsonl").open("a") as f:
        f.write('{"t": 1}\n[1, 2]\nnot json\n')            # no "type", a list, garbage
    badexp = h.runs / "badexp"
    (badexp / "runs").mkdir(parents=True)
    (badexp / "experiment.yaml").write_text("name: [unclosed\n")
    (good / "patrol_ack.json").write_text("{broken")
    r = h.run("patrol", "--root", str(h.runs), "--all", "--json")
    res = json.loads(r.stdout)
    st = {Path(t["path"]).name: t["state"] for t in res["tasks"]}
    assert st["good"] == "done" and st["badevents"] == "done" and st["badexp"] == "unreadable"
    assert any(Path(t["path"]).name == "badexp" and t["needs_human"] for t in res["tasks"])
    assert res["errors"] and "badexp" in res["errors"][0]


def test_watch_exit_codes(h):
    """watchdog #8: 0 = all finished, 2 = nothing under the root, 3 = human needed, 4 = max hours (not 0)."""
    empty = h.tmp / "empty"
    empty.mkdir()
    assert h.run("patrol", "--root", str(empty), "--watch", "--interval", "0.2").returncode == 2
    run = h.runs / "w"
    p = h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "1", "--budget-usd", "2")
    assert p.wait(timeout=120) == 0
    assert h.run("patrol", "--root", str(h.runs), "--watch", "--interval", "0.2", "--wake-on", "none").returncode == 0
    h.sleep_file.write_text("20")
    live = h.runs / "live"
    h.start("run", "start", str(h.bench), "--out", str(live), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    h.wait(lambda: h.holder(live, "controller"), what="controller")
    r = h.run("patrol", "--root", str(h.runs), "--watch", "--interval", "0.5", "--max-hours", "0.0003",
              "--wake-on", "none")
    assert r.returncode == 4 and "NOT finished" in r.stdout
    h.fail_file.write_text("1")                             # does not affect the live run's already-running eval


def test_old_failures_do_not_page_and_abandoned_runs_do(h):
    """watchdog #5/#8: >24 h orphans became silent; months-old gave_up made every watcher exit 3."""
    run = h.runs / "base"
    p = h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "1", "--budget-usd", "2")
    assert p.wait(timeout=120) == 0
    import shutil
    for name, age in (("abandoned2d", 2 * 86400), ("ancient", 90 * 86400)):
        d = h.runs / name
        shutil.copytree(run, d)
        lines = (d / "events.jsonl").read_text().splitlines()
        (d / "events.jsonl").write_text("\n".join(l for l in lines if '"run_stopped"' not in l) + "\n")
        _age(d / "events.jsonl", age)
    res = h.patrol()
    t = {Path(x["path"]).name: x for x in res["tasks"] if x["kind"] == "run"}
    assert t["abandoned2d"]["state"] == "abandoned" and t["abandoned2d"]["needs_human"]
    assert t["ancient"]["state"] == "abandoned" and not t["ancient"]["needs_human"]
    assert h.run("patrol", "--ack", str(h.runs / "abandoned2d"), "--note", "seen").returncode == 0
    res = h.patrol()
    assert not res["needs_human"]


def test_ack_of_an_experiment_expires_on_new_activity(h):
    """watchdog #6: acks on experiment dirs were permanent (they have no events.jsonl)."""
    x = h.runs / "exp"
    (x / "runs" / "at-a--v--s0").mkdir(parents=True)
    (x / "experiment.yaml").write_text(yaml.safe_dump({"benchmarks": ["b/at-a"], "variants": {"v": {}}, "seeds": [0, 1]}))
    from marble.runstate import RunConfig, RunState
    cell = x / "runs" / "at-a--v--s0"
    RunState(cell).save_config(RunConfig(benchmark="x"))
    (cell / "events.jsonl").write_text(json.dumps({"t": 1, "type": "run_stopped", "reason": "x"}) + "\n")
    res = h.patrol()
    assert any(t["kind"] == "experiment" and t["needs_human"] for t in res["tasks"])   # driver dead, no driver.json
    from marble import patrol as P
    P.ack(x)
    assert not h.patrol()["needs_human"]
    time.sleep(1.2)
    with (cell / "events.jsonl").open("a") as f:
        f.write(json.dumps({"t": 2, "type": "node_created", "node": 9}) + "\n")
    assert any(t["kind"] == "experiment" and t["needs_human"] for t in h.patrol()["tasks"])
