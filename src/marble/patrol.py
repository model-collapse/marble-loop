"""Patrol: watch every MARBLE task from the outside and unblock stalls (stall-incident-report.md, review 2026-12-01).

The Inspector and the supervisor watch the inside of one run. The patrol watches all of them, plus what nobody
else watches: experiment drivers, runs whose supervisor gave up or died, and processes left behind.

Liveness comes from facts the tasks write, not from guessing command lines: `controller.lock`, `supervisor.lock`
and (experiments) `driver.lock` are fcntl locks held for the life of the process (marble.runlock). Command-line
matching is only a fallback for runs created by older versions.

One pass classifies each task (every task is isolated: a malformed file makes that task `unreadable`, never the
whole pass fail):
  run         done | progressing | paused | restarting (supervisor alive between attempts) | stalled (controller
              alive, no event for longer than any legitimate step) | stalled_supervisor (supervisor alive but frozen
              or silent too long) | orphaned (nobody drives it, not finished) | gave_up | failed_setup (finished, but
              not a search result) | abandoned (unfinished, untouched > RECENT_S) | empty | unreadable
  experiment  complete | running | driver_dead | results_missing | unreadable
  leftover    a process tagged with a run (MARBLE_RUN_DIR) or working inside nodes/ of a run that is not live
With --fix (one fixing patrol per root at a time):
  stalled             kill the controller and its processes (the supervisor restarts it)
  stalled_supervisor  kill the supervisor (the next pass restarts the run)
  orphaned            restart under `marble run supervise` (max PATROL_RESTARTS), unless an experiment driver owns it
  driver_dead         restart the driver from driver.json (max PATROL_RESTARTS); write results when all cells are done
  leftover            kill it
Things that need judgement become needs_human (and wake the launching session, once per state): gave_up,
failed_setup, unreadable, restart limits reached, repeated stalls, long pauses, recently abandoned runs.
needs_human is age-gated (RECENT_HUMAN_S) so a months-old run does not page anyone; `--ack` silences a task until
it shows new activity. It never raises a budget or edits a run's files beyond its incident log.

`marble patrol --watch` exits 0 when nothing is active any more, 3 when a human is needed, 4 when --max-hours ran
out with tasks still active, 2 when the roots contain no MARBLE task at all, 1 after repeated internal errors.
Never run it detached: it must itself be watched (a Claude Code background task of the main session, or cron).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import psutil

from . import runlock
from .inspector import Incident, IncidentLog

MIN_STALL_S = 20 * 60
STALL_FACTOR = 3.0
RECENT_S = 24 * 3600              # unfinished runs untouched longer than this are 'abandoned' (never revived)
RECENT_HUMAN_S = 7 * 24 * 3600    # needs_human only for tasks active within this window
PAUSE_ESCALATE_S = 24 * 3600      # a pause this long needs a human
EMPTY_GRACE_S = 3600              # a run dir without events is 'starting' for this long
PATROL_RESTARTS = 2
PATROL_STALL_KILLS = 2
DONE, HUMAN, NOTHING, MAX_HOURS, ERROR, PROGRESS = 0, 3, 2, 4, 1, 5
ACTIVE = ("progressing", "restarting", "stalled", "stalled_supervisor", "orphaned", "running", "paused", "empty",
          "drifting")


@dataclass
class Task:
    kind: str                       # run | experiment | leftover
    path: str
    state: str
    detail: str = ""
    action: str | None = None
    needs_human: bool = False
    pids: list[int] = field(default_factory=list)


def marble_home() -> Path:
    return Path(os.environ.get("MARBLE_HOME") or Path.home() / ".marble")


# --------------------------------------------------------------------------- processes (fallback for old runs)


def classify_cmdline(cmd: list[str], cwd: str) -> tuple[str, str | None] | None:
    """(role, absolute target dir) of a MARBLE CLI command line, or None. Fallback only: runs written by this
    version are identified by their locks."""
    if "marble.cli" in cmd:
        args = cmd[cmd.index("marble.cli") + 1:]
    else:
        k = next((k for k, c in enumerate(cmd[:3]) if Path(c).name == "marble"), None)
        if k is None:
            return None
        args = cmd[k + 1:]
    absp = lambda x: str((Path(cwd) / x).resolve())

    def opt(name: str) -> str | None:
        for i, a in enumerate(args):
            if a == name and i + 1 < len(args):
                return absp(args[i + 1])
            if a.startswith(name + "="):
                return absp(a.split("=", 1)[1])
        return None
    if args[:2] == ["run", "supervise"] and len(args) > 2:
        return "supervisor", absp(args[2])
    if args[:2] == ["run", "resume"] and len(args) > 2:
        return "controller", absp(args[2])
    if args[:2] == ["run", "start"]:
        return ("supervisor" if "--supervise" in args else "controller"), opt("--out")
    if args[:2] == ["experiment", "run"] and "--dry-run" not in args:
        return "driver", opt("--out")
    if args[:1] == ["patrol"]:
        return "patrol", None
    return None


def marble_processes() -> list[dict]:
    """Live MARBLE CLI processes with their role and the directory they work on (absolute)."""
    out = []
    for p in psutil.process_iter(["pid", "cmdline", "cwd"]):
        try:
            cmd, cwd = p.info["cmdline"] or [], p.info["cwd"] or "/"
        except psutil.Error:
            continue
        r = classify_cmdline(cmd, cwd)
        if r:
            out.append({"pid": p.pid, "role": r[0], "target": r[1], "cmdline": " ".join(cmd)[:200]})
    return out


def _kill_tree(pid: int, run_dir: Path | None = None) -> None:
    """Kill one process and its descendants (never a whole process group: the group may be a user's shell),
    plus everything tagged with the run."""
    try:
        p = psutil.Process(pid)
        kids = p.children(recursive=True)
        for q in [p, *kids]:
            with contextlib.suppress(psutil.Error):
                q.send_signal(signal.SIGCONT)           # a frozen process cannot handle SIGTERM
                q.kill()
    except psutil.Error:
        pass
    if run_dir is not None:
        from .search import kill_run_processes
        kill_run_processes(run_dir)


# --------------------------------------------------------------------------- run state


def _events(run_dir: Path) -> list[dict]:
    p = run_dir / "events.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict):
            out.append(e)
    return out


def _age(p: Path) -> float | None:
    try:
        return time.time() - p.stat().st_mtime
    except OSError:
        return None


def stall_threshold(ev: list[dict], run_dir: Path | None = None) -> float:
    """How long a live controller may go without an event: longer than any single legitimate step (the
    longest agent timeout, an evaluation with its repeats) and than a few typical iterations."""
    created = {e.get("node"): e.get("t") for e in ev if e.get("type") == "node_created"}
    secs = [e["t"] - created[e.get("node")] for e in ev
            if e.get("type") == "verdict" and created.get(e.get("node")) is not None and "t" in e]
    med = statistics.median(secs) if secs else 0.0
    floor = MIN_STALL_S
    if run_dir is not None:
        try:
            from .runstate import RunState
            from .spec import load_spec
            cfg = RunState(run_dir).load_config()
            floor = max(floor, 1.5 * max(cfg.role_timeout_s.values() or [0]))
            m = load_spec(cfg.benchmark).mode(None)
            floor = max(floor, 2.0 * (m.timeout or 0) * max(1, cfg.repeats or 1))
        except Exception:
            pass
    return max(floor, STALL_FACTOR * med)


def _live(run_dir: Path, role: str, procs: list[dict]) -> list[int]:
    """pids of live processes in `role` for run_dir: the lock holder, else (old runs) command-line matches."""
    h = runlock.holder(run_dir, role)
    if h:
        return [int(h["pid"])] if h.get("pid") else [-1]
    return [p["pid"] for p in procs if p["role"] == role and p["target"] == str(run_dir)]


def run_state(run_dir: Path, procs: list[dict]) -> dict:
    ev = _events(run_dir)
    ctrl = _live(run_dir, "controller", procs)
    sup = _live(run_dir, "supervisor", procs)
    types = [e.get("type") for e in ev]
    last_stop = max((i for i, t in enumerate(types) if t == "run_stopped"), default=-1)
    later = [t for t in types[last_stop + 1:] if t in ("node_created", "supervisor_start")]
    gave_up = "supervisor_gave_up" in types[last_stop + 1:]
    pause = [t for t in types if t in ("paused", "unpaused")]
    ev_age = _age(run_dir / "events.jsonl")
    thr = stall_threshold(ev, run_dir)
    info = {"controller": [p for p in ctrl if p > 0], "supervisor": [p for p in sup if p > 0], "events_age_s": ev_age,
            "stall_threshold_s": thr, "events": len(ev),
            "stop_reason": ev[last_stop].get("reason") if last_stop >= 0 else None}
    prev_stop = max((i for i, t in enumerate(types[:last_stop]) if t == "run_stopped"), default=-1) if last_stop >= 0 else -1
    drift = [e for e in ev[prev_stop + 1:] if e.get("type") == "drift"]     # since the current (or last) stretch began
    if drift and not acked(run_dir):
        info["drift"] = drift[-1].get("reason")
    if last_stop >= 0 and not later and not ctrl:
        try:
            from .report import not_a_result
            from .runstate import RunState
            why = not_a_result(info["stop_reason"], RunState(run_dir).nodes())
        except Exception:
            why = None
        if why:
            return {**info, "state": "failed_setup", "why": why}
        if info.get("drift") and ev_age is not None and ev_age < RECENT_S:
            return {**info, "state": "drifted"}
        return {**info, "state": "done"}
    if ctrl:
        if pause and pause[-1] == "paused":
            return {**info, "state": "paused"}
        if info.get("drift"):
            return {**info, "state": "drifting"}
        frozen = any(runlock.holder_status({"pid": p}) == psutil.STATUS_STOPPED for p in info["controller"])
        if (ev_age is not None and ev_age > thr) or (frozen and ev_age is not None and ev_age > MIN_STALL_S / 4):
            return {**info, "state": "stalled", "frozen": frozen}
        return {**info, "state": "progressing"}
    if sup:
        frozen = any(runlock.holder_status({"pid": p}) == psutil.STATUS_STOPPED for p in info["supervisor"])
        if frozen or (ev_age is not None and ev_age > thr):
            return {**info, "state": "stalled_supervisor", "frozen": frozen}
        return {**info, "state": "restarting"}
    if gave_up:
        return {**info, "state": "gave_up"}
    if not ev:
        d_age = _age(run_dir)
        return {**info, "state": "empty" if (d_age is None or d_age < EMPTY_GRACE_S) else "unreadable",
                "why": "run directory without events"}
    if ev_age is not None and ev_age > RECENT_S:
        return {**info, "state": "abandoned"}         # unfinished but untouched for long: report, never revive
    return {**info, "state": "orphaned"}


def find_runs(root: Path) -> list[Path]:
    out = []
    for cfg in Path(root).rglob("config.json"):
        d = cfg.parent
        if "nodes" in d.relative_to(root).parts or not (d / "tree.sqlite").exists():
            continue
        out.append(d.resolve())
    return sorted(out)


def find_experiments(root: Path) -> list[Path]:
    return sorted(p.parent.resolve() for p in Path(root).rglob("experiment.yaml")
                  if (p.parent / "runs").is_dir() and "nodes" not in p.relative_to(root).parts)


def _resources_for(run_dir: Path) -> Path | None:
    for c in (run_dir / "resources.yaml", run_dir.parent / f"{run_dir.name}.resources.yaml"):
        if c.exists():
            return c
    return None


def _patrol_count(run_dir: Path, action: str) -> int:
    try:
        return sum(1 for i in IncidentLog(run_dir).all() if i.get("kind") == "patrol" and i.get("action") == action)
    except Exception:
        return 0


def _budget_left(run_dir: Path) -> bool:
    try:
        from .runstate import RunState
        st = RunState(run_dir)
        cfg = st.load_config()
        return cfg.budget_usd - st.total_cost() > 0.1 and len(st.nodes()) - 1 < cfg.max_iterations
    except Exception:
        return False


def _experiment_of(run_dir: Path) -> Path | None:
    if run_dir.parent.name == "runs" and (run_dir.parent.parent / "experiment.yaml").exists():
        return run_dir.parent.parent
    return None


def _driver_live(x: Path, procs: list[dict]) -> list[int]:
    h = runlock.holder(x, "driver")
    if h:
        return [int(h["pid"])] if h.get("pid") else [-1]
    return [p["pid"] for p in procs if p["role"] == "driver" and p["target"] == str(x)]


# --------------------------------------------------------------------------- one pass


@contextlib.contextmanager
def _fix_lock(root: Path):
    """Only one fixing patrol per root at a time (a session watcher and cron must not race on restarts)."""
    p = root / ".marble-patrol.lock"
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        yield False
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        yield False
        return
    try:
        yield True
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _recent(path: Path) -> bool:
    a = _activity_age(path)
    return a is None or a < RECENT_HUMAN_S


def patrol(root: Path | Iterable[Path] = Path("runs"), *, fix: bool = False,
           log: Callable[[str], None] = lambda s: None) -> dict:
    roots = [Path(r).resolve() for r in ([root] if isinstance(root, (str, Path)) else root)]
    procs = marble_processes()
    tasks: list[Task] = []
    live_runs: set[str] = set()
    errors: list[str] = []
    for r in roots:
        if not r.exists():
            continue
        with _fix_lock(r) if fix else contextlib.nullcontext(False) as may_fix:
            if fix and not may_fix:
                log(f"patrol: another fixing patrol holds {r}; this pass only reports")
            for d in find_runs(r):
                tasks.append(_guard(lambda: _run_task(d, procs, bool(may_fix), live_runs, log), "run", d, errors))
            for x in find_experiments(r):
                tasks.append(_guard(lambda: _experiment(x, procs, bool(may_fix), log), "experiment", x, errors))
            from .job import find_jobs
            for j in find_jobs(r):
                tasks.append(_guard(lambda: _job_task(j), "job", j, errors))
            try:
                tasks += _leftovers(r, live_runs, bool(may_fix), log)
            except Exception as e:
                errors.append(f"leftovers in {r}: {e}")
    for t in tasks:
        p = Path(t.path)
        if t.needs_human and not _recent(p):
            t.needs_human, t.detail = False, t.detail + " (old: not escalated)"
        if t.needs_human and acked(p):
            t.needs_human, t.detail = False, t.detail + " (acknowledged)"
        elif t.needs_human and fix:      # unattended patrol (watch / cron): wake the session that launched it
            try:
                from . import wake
                wake.notify(p, f"needs human: {t.state}", f"{t.kind} {p.name} is {t.state}: {t.detail}",
                            key=f"{t.state}|{p}|{_epoch(p)}")
            except Exception as e:
                log(f"patrol: wake failed: {e}")
    if fix:
        try:
            from . import wake
            for e in wake.retry_pending(roots):
                log(f"patrol: re-sent wake '{e.get('event')}' (attempt {e.get('attempt')}): "
                    f"{'delivered' if e.get('delivered') else 'failed'}")
        except Exception as e:
            errors.append(f"wake retry: {e}")
    active = [t for t in tasks if t.state in ACTIVE or (t.action and t.kind != "leftover")]
    return {"roots": [str(r) for r in roots], "time": time.time(), "tasks": [asdict(t) for t in tasks],
            "active": len(active), "needs_human": [asdict(t) for t in tasks if t.needs_human],
            "actions": [asdict(t) for t in tasks if t.action], "errors": errors,
            "found": sum(1 for t in tasks if t.kind != "leftover")}


def _guard(fn, kind: str, path: Path, errors: list[str]) -> Task:
    try:
        return fn()
    except Exception as e:
        errors.append(f"{kind} {path}: {type(e).__name__}: {e}")
        return Task(kind, str(path), "unreadable", f"{type(e).__name__}: {e} (patrol could not read this task)",
                    needs_human=True)


def _epoch(path: Path) -> int:
    """Changes when the task makes progress (new events), stable while it is stuck: part of the wake key."""
    p = path / "events.jsonl"
    try:
        return sum(1 for _ in p.open()) if p.exists() else int(_activity_mtime(path))
    except OSError:
        return 0


def _run_task(d: Path, procs: list[dict], fix: bool, live_runs: set[str], log) -> Task:
    s = run_state(d, procs)
    t = Task("run", str(d), s["state"], pids=s["controller"] + s["supervisor"])
    if s["state"] in ("progressing", "restarting", "stalled", "stalled_supervisor", "paused", "drifting"):
        live_runs.add(str(d))
    owner_x = _experiment_of(d)
    driver_owns = bool(owner_x and _driver_live(owner_x, procs))
    if s["state"] == "stalled":
        t.detail = (f"no event for {s['events_age_s'] / 60:.0f} min (threshold {s['stall_threshold_s'] / 60:.0f} min)"
                    + ("; controller is frozen (stopped)" if s.get("frozen") else "") + f"; controller {s['controller']}")
        if _patrol_count(d, "kill stalled controller") >= PATROL_STALL_KILLS:
            t.needs_human, t.detail = True, t.detail + "; stalled again after earlier patrol restarts"
        elif fix:
            for pid in s["controller"]:
                _kill_tree(pid, d)
            t.action = "kill stalled controller"
    elif s["state"] == "stalled_supervisor":
        t.detail = ("supervisor is frozen (stopped)" if s.get("frozen") else
                    f"supervisor alive but no event for {s['events_age_s'] / 60:.0f} min") + f"; supervisor {s['supervisor']}"
        if _patrol_count(d, "kill stalled supervisor") >= PATROL_STALL_KILLS:
            t.needs_human, t.detail = True, t.detail + "; stalled again after earlier patrol restarts"
        elif fix:
            for pid in s["supervisor"]:
                _kill_tree(pid, d)
            t.action = "kill stalled supervisor"
    elif s["state"] == "drifted":
        t.needs_human, t.detail = True, (f"finished, but drifted from its hypothesis: {s['drift']} — read the report's "
                                         "Hypothesis section (goal board vs open board) before using the result")
    elif s["state"] == "drifting":
        t.needs_human, t.detail = True, (f"drifting from its hypothesis: {s['drift']} (still searching; steer with a "
                                         "note, narrow the scope, or ack to continue)")
    elif s["state"] == "paused":
        t.detail = "paused by the operator"
        pa = s["events_age_s"] or 0
        if pa > PAUSE_ESCALATE_S:
            t.needs_human, t.detail = True, f"paused for {pa / 3600:.0f} h"
    elif s["state"] == "orphaned":
        t.detail = "not finished, no controller and no supervisor"
        if driver_owns:
            t.detail += "; its experiment driver is alive and will resume it"
        elif _patrol_count(d, "restart under supervisor") >= PATROL_RESTARTS:
            t.needs_human, t.detail = True, t.detail + f"; patrol already restarted it {PATROL_RESTARTS}x"
        elif fix:
            if not _budget_left(d):   # resuming is free: the controller stops before any agent call
                t.detail += "; no budget/iterations left, the restart only finalises it"
            res = _resources_for(d)
            cmd = [sys.executable, "-m", "marble.cli", "run", "supervise", str(d)] + (
                ["--resources", str(res)] if res else [])
            with open(d / "supervisor.log", "ab") as f:
                subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
            t.action = "restart under supervisor"
            live_runs.add(str(d))
    elif s["state"] == "gave_up":
        t.needs_human, t.detail = True, "the supervisor gave up after repeated controller failures"
    elif s["state"] == "failed_setup":
        t.needs_human, t.detail = True, f"finished, but not a search result: {s['why']}"
    elif s["state"] == "abandoned":
        t.needs_human, t.detail = True, (f"unfinished and untouched for {s['events_age_s'] / 3600:.0f} h "
                                         "(not revived automatically: resume or ack it)")
    elif s["state"] == "unreadable":
        t.needs_human, t.detail = True, s.get("why", "")
    elif s["state"] == "done":
        t.detail = s["stop_reason"] or ""
    from .wake import owner
    und = owner(d) / "wake_undelivered.json"
    if und.exists() and not t.needs_human:
        t.needs_human, t.detail = True, t.detail + f"; the session could not be woken: {und}"
    if t.action:
        IncidentLog(d).add(Incident("patrol", None, f"{t.state}: {t.detail}", action=t.action))
        log(f"patrol: {d.name}: {t.state} -> {t.action}")
    return t


def _experiment(x: Path, procs: list[dict], fix: bool, log) -> Task:
    import yaml
    exp = yaml.safe_load((x / "experiment.yaml").read_text()) or {}
    cells = {f"{Path(b).name}--{v}--s{s}" for b in exp.get("benchmarks", []) for v in exp.get("variants", {})
             for s in exp.get("seeds", [0])}
    driver = _driver_live(x, procs)
    started = {d.name for d in (x / "runs").iterdir() if (d / "tree.sqlite").exists()}
    states = {c: run_state(x / "runs" / c, procs)["state"] for c in started}
    done = {c for c, st in states.items() if st in ("done", "failed_setup")}
    t = Task("experiment", str(x), "running", pids=[p for p in driver if p > 0],
             detail=f"{len(done)}/{len(cells)} cells finished, {len(started)} started")
    if driver:
        return t
    if done >= cells:
        if (x / "results.json").exists():
            t.state = "complete"
            return t
        t.state = "results_missing"
        if fix:
            from .experiment import report
            (x / "report.md").write_text(report(x))
            t.action, t.state = "write results", "complete"
            log(f"patrol: {x.name}: wrote results.json")
        return t
    if any(st in ("progressing", "restarting", "stalled", "stalled_supervisor", "paused") for st in states.values()):
        t.state = "running"                       # cells still running although the driver is gone
        t.detail += "; driver gone (remaining cells will not start until it is resumed)"
    else:
        t.state = "driver_dead"
    drv = x / "driver.json"
    if not drv.exists():
        t.needs_human = t.state == "driver_dead"
        t.detail += "; no driver.json: resume with `marble experiment run <spec> --out <dir>`"
        return t
    spec = json.loads(drv.read_text()).get("spec")
    if t.state == "driver_dead" and _patrol_count_exp(x) >= PATROL_RESTARTS:
        t.needs_human, t.detail = True, t.detail + "; driver already restarted by the patrol"
    elif t.state in ("driver_dead", "running") and fix and spec:
        with open(x / "driver.log", "ab") as f:
            subprocess.Popen([sys.executable, "-m", "marble.cli", "experiment", "run", spec, "--out", str(x)],
                             stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        with (x / "patrol.log").open("a") as f:
            f.write(json.dumps({"t": time.time(), "action": "restart driver"}) + "\n")
        t.action = "restart driver"
        log(f"patrol: {x.name}: driver restarted")
    elif not spec:
        t.needs_human, t.detail = True, t.detail + "; driver.json has no spec"
    return t


def _job_task(j: Path) -> Task:
    from .job import state, tail_log
    s = state(j)
    st = {"running": "running", "starting": "running", "finished": "done", "failed": "failed",
          "vanished": "vanished"}[s["state"]]
    t = Task("job", str(j), st)
    if st == "failed":
        t.needs_human, t.detail = True, f"exited with code {s.get('rc')}: {tail_log(j, 3)[-300:]}"
    elif st == "vanished":
        t.needs_human, t.detail = True, "the job runner died without recording an exit (killed, OOM, reboot)"
    elif st == "done":
        t.detail = "exit code 0"
    return t


def _activity_mtime(path: Path) -> float:
    """Newest activity of a task: events of a run, or of any of an experiment's cells and logs."""
    path = Path(path)
    cands = [path / "events.jsonl", path / "driver.log", path / "patrol.log", path / "results.json",
             path / "cells.jsonl", path / "exit.json", path / "job.log"]
    if (path / "runs").is_dir():
        cands += list((path / "runs").glob("*/events.jsonl"))
    ts = [c.stat().st_mtime for c in cands if c.exists()]
    return max(ts) if ts else 0.0


def _activity_age(path: Path) -> float | None:
    m = _activity_mtime(path)
    return None if not m else time.time() - m


def ack(path: Path, note: str = "") -> Path:
    """A human has seen this task's needs_human state; the patrol stops reporting it until new activity."""
    p = Path(path).resolve() / "patrol_ack.json"
    p.write_text(json.dumps({"t": time.time(), "note": note}))
    return p


def acked(path: Path) -> bool:
    p = Path(path) / "patrol_ack.json"
    if not p.exists():
        return False
    try:
        t = float(json.loads(p.read_text()).get("t", 0))
    except (OSError, ValueError, json.JSONDecodeError, AttributeError):
        return False
    return t >= _activity_mtime(path) - 1


def _patrol_count_exp(x: Path) -> int:
    p = x / "patrol.log"
    return sum(1 for l in p.read_text().splitlines() if '"restart driver"' in l) if p.exists() else 0


def _leftovers(root: Path, live_runs: set[str], fix: bool, log) -> list[Task]:
    """Processes that belong to a run that is not live: tagged MARBLE_RUN_DIR (follows setsid/double-fork/chdir),
    or working inside the run's nodes/ (older runs). Interactive processes (with a terminal) are never touched."""
    out = []
    me = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    rs = str(root)
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.pid in me:
            continue
        run = None
        try:
            tag = p.environ().get("MARBLE_RUN_DIR")
            if tag and (tag + os.sep).startswith(rs + os.sep):
                run = tag
            else:
                cwd = p.cwd()
                if cwd.startswith(rs + os.sep) and f"{os.sep}nodes{os.sep}" in cwd + os.sep:
                    run = next(_run_prefixes(cwd), None)
            if run is None or run in live_runs or not Path(run).exists():
                continue
            if p.terminal():
                continue
            if runlock.holder(Path(run), "controller") or runlock.holder(Path(run), "supervisor"):
                continue                       # live by its locks (e.g. just restarted)
        except psutil.Error:
            continue
        cmd = " ".join(p.info.get("cmdline") or [])[:160]
        t = Task("leftover", run, "leftover", f"pid {p.pid}: {cmd}", pids=[p.pid])
        if fix:
            try:
                p.kill()
                t.action = "kill leftover process"
                IncidentLog(Path(run)).add(Incident("patrol", None, t.detail, action=t.action))
                log(f"patrol: killed leftover {t.detail}")
            except psutil.Error:
                pass
        out.append(t)
    return out


def _run_prefixes(cwd: str):
    """The run directory containing cwd (a parent with tree.sqlite), innermost first."""
    p = Path(cwd)
    for q in [p, *p.parents]:
        if (q / "tree.sqlite").exists() and (q / "config.json").exists():
            yield str(q)
            return


# --------------------------------------------------------------------------- watch


def summary_line(res: dict) -> str:
    c: dict[str, int] = {}
    for t in res["tasks"]:
        c[t["state"]] = c.get(t["state"], 0) + 1
    return (time.strftime("%H:%M:%S ") + (", ".join(f"{k} {v}" for k, v in sorted(c.items())) or "no tasks")
            + (f" | actions: {'; '.join(a['action'] + ' ' + Path(a['path']).name for a in res['actions'])}"
               if res["actions"] else "")
            + (f" | NEEDS HUMAN: {'; '.join(Path(h['path']).name + ': ' + h['detail'] for h in res['needs_human'])}"
               if res["needs_human"] else "")
            + (f" | errors: {len(res['errors'])}" if res.get("errors") else ""))


def register_watcher(roots: list[Path], fix: bool) -> Path:
    """Announce this watcher (for the Stop hook): which roots it covers, so a watcher elsewhere does not count."""
    d = marble_home() / "watchers"
    d.mkdir(parents=True, exist_ok=True)
    me = psutil.Process()
    p = d / f"{me.pid}.json"
    p.write_text(json.dumps({"pid": me.pid, "create_time": me.create_time(), "uid": os.getuid(),
                             "roots": [str(Path(r).resolve()) for r in roots], "fix": fix,
                             "session_id": os.environ.get("CLAUDE_CODE_SESSION_ID"), "t": time.time()}))
    return p


def live_watchers() -> list[dict]:
    d = marble_home() / "watchers"
    out = []
    for f in d.glob("*.json") if d.exists() else []:
        try:
            w = json.loads(f.read_text())
            st = runlock.holder_status({"pid": w["pid"], "create_time": w["create_time"]})
            if st is None:
                f.unlink(missing_ok=True)          # the watcher is gone
            elif st not in ("zombie", "stopped"):
                out.append(w)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return out


def watch(root: Path | Iterable[Path], *, interval_s: float = 300, fix: bool = True, max_hours: float | None = None,
          out=print, wake_on: set[str] | None = None, heartbeat_s: float | None = None,
          min_interval_s: float = 900) -> int:
    """Repeat patrol passes. Exit 0: nothing active; 3: a human is needed; 5: progress (digest printed; re-arm the
    watcher); 4: max hours with tasks still active; 2: no MARBLE task under the roots at all; 1: repeated errors."""
    from . import progress as PG
    kinds = set(PG.DEFAULT_WAKE_ON) if wake_on is None else set(wake_on)
    roots = [Path(r) for r in ([root] if isinstance(root, (str, Path)) else root)]
    reg = register_watcher(roots, fix)
    t0, last, fails, seen_any = time.time(), None, 0, False
    try:
        while True:
            try:
                res = patrol(roots, fix=fix, log=lambda s: print(s, file=sys.stderr, flush=True))
                fails = 0
            except Exception:
                fails += 1
                out(f"patrol: pass failed ({fails}/3):\n{traceback.format_exc(limit=3)}")
                if fails >= 3:
                    return ERROR
                time.sleep(min(interval_s, 30))
                continue
            seen_any = seen_any or res["found"] > 0
            line = summary_line(res)
            key = line.split(" ", 1)[1]
            if key != last or res["actions"]:
                out(line)
                last = key
            if res["needs_human"]:
                out(json.dumps({"needs_human": res["needs_human"]}, indent=1, default=str))
                return HUMAN
            if seen_any and res["active"] == 0:
                out("patrol: no active MARBLE tasks left")
                return DONE
            if kinds:
                runs = [(Path(t["path"]), PG.name_for(Path(t["path"]), roots[0])) for t in res["tasks"]
                        if t["kind"] == "run"]
                active_runs = [t for t in res["tasks"] if t["kind"] == "run" and t["state"] in ACTIVE]
                rep, digest = PG.collect(runs, kinds=kinds, min_interval_s=min_interval_s, heartbeat_s=heartbeat_s,
                                         root=Path(roots[0]).resolve(), any_active_other=bool(active_runs))
                if rep:
                    out(digest)
                    PG.commit(rep, Path(roots[0]).resolve())
                    return PROGRESS
            if not seen_any and time.time() - t0 >= min(interval_s * 2, 600):
                out(f"patrol: no MARBLE task under {', '.join(str(r) for r in roots)} (wrong --root?)")
                return NOTHING
            if max_hours is not None and time.time() - t0 > max_hours * 3600:
                out("patrol: max hours reached with tasks still active (they are NOT finished)")
                return MAX_HOURS
            time.sleep(interval_s)
    finally:
        reg.unlink(missing_ok=True)
