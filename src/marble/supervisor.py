"""Supervisor: keep a run alive across controller crashes or hangs (DESIGN.md §6.2, last row).

Runs the controller as a child process (`marble run resume <run>`) and restarts it when
  * it exits with a non-zero code (crash, OOM-kill, ...), or
  * its heartbeat file is older than `heartbeat_stale_s` (process frozen), or
  * events.jsonl has not changed for `progress_stale_s` (alive but making no progress).
Exit code 0 from the child means the run stopped normally (budget, iterations, ...): done.
Every restart is recorded as an incident; the controller's own recovery closes interrupted nodes.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .inspector import Incident, IncidentLog
from .runstate import RunState


def _age(path: Path) -> float | None:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return None


def _kill(p: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=15)
            return
        except subprocess.TimeoutExpired:
            continue


def _last_error(run_dir: Path) -> str:
    """The last error line of controller.log, so 'gave up' says why (chaos review G1)."""
    try:
        lines = (run_dir / "controller.log").read_text(errors="replace").splitlines()[-60:]
    except OSError:
        return "(no controller.log)"
    for l in reversed(lines):
        if any(w in l for w in ("Error", "Exception", "error:", "Traceback")) and not l.startswith(" "):
            return l.strip()[:300]
    return (lines[-1].strip()[:300] if lines else "")


def _campaign(run_dir: Path) -> Path | None:
    try:
        c = json.loads((Path(run_dir) / "config.json").read_text()).get("campaign_dir")
        return Path(c) if c else None
    except (OSError, json.JSONDecodeError):
        return None


def _wake_on_end(run_dir: Path, gave_up: bool, why: str = "") -> None:
    """Wake the launching session: for a campaign only when its last tree has ended."""
    from . import wake
    from .report import not_a_result
    st = RunState(run_dir)
    stop = next((e.get("reason") for e in reversed(st.events()) if e["type"] == "run_stopped"), None)
    bad = not_a_result(stop, st.nodes())
    camp = _campaign(run_dir)
    try:
        if camp:
            from .campaign import tree_dirs
            from .patrol import marble_processes, run_state
            procs = [p for p in marble_processes() if p["pid"] != os.getpid()]
            states = {d.name: run_state(d.resolve(), procs)["state"] for d in tree_dirs(camp)}
            running = [n for n, s in states.items() if s in ("progressing", "restarting", "stalled", "paused")]
            if running:
                if bad:      # do not leave a tree's slot idle until the slowest sibling ends (re-review V2)
                    stops_t = sum(1 for e in st.events() if e["type"] == "run_stopped")
                    wake.notify(camp, "campaign tree needs attention",
                                f"tree {run_dir.name} stopped and is NOT a search result: {bad}. Still running: "
                                f"{', '.join(running)}.", key=f"tree|{run_dir.resolve()}|{stops_t}")
                return
            whys = {}
            from .report import not_a_result as _nar
            for d in tree_dirs(camp):
                stt = RunState(d.resolve())
                r = _nar(next((e.get("reason") for e in reversed(stt.events()) if e["type"] == "run_stopped"), None),
                         stt.nodes())
                if r:
                    whys[d.name] = r
            stops = sum(1 for d in tree_dirs(camp) for e in RunState(d.resolve()).events() if e["type"] == "run_stopped")
            wake.notify(camp, "campaign finished", f"tree states: {states}" + "".join(
                            f"; tree {n} is NOT a search result: {w}" for n, w in whys.items()),
                        key=f"campaign finished|{Path(camp).resolve()}|{stops}")   # same key from every tree
        elif gave_up:
            wake.notify(run_dir, "run needs attention", f"the supervisor gave up: {why}")
        elif wake.owner(run_dir) != run_dir.resolve():   # an experiment cell: the driver reports the experiment end
            if bad:
                wake.notify(run_dir, "experiment cell is not a search result", f"{run_dir.name}: {bad}")
        else:
            wake.notify(run_dir, "run finished", f"stop reason: {stop}" + (f"; NOT A SEARCH RESULT: {bad}" if bad else ""))
    except Exception as e:   # waking is best effort; never break the supervisor's exit
        print(f"supervisor: wake failed: {e}")


LOCKED = 75      # exit code: another controller/supervisor already drives this run


def supervise(run_dir: Path, child_args: list[str] | None = None, **kw) -> int:
    """Hold the run's supervisor lock (refuse to be a second supervisor), and never die silently: an unexpected
    error in the supervisor itself is reported and wakes the launching session."""
    from . import runlock
    run_dir = Path(run_dir).resolve()
    log = kw.get("log", print)
    try:
        runlock.acquire(run_dir, "supervisor")
    except runlock.RunLocked as e:
        log(f"supervisor: {e}")
        return LOCKED
    try:
        return _supervise(run_dir, child_args, **kw)
    except Exception as e:                         # e.g. events.jsonl unwritable, disk full
        log(f"supervisor: crashed: {type(e).__name__}: {e}")
        try:
            from . import wake
            wake.notify(run_dir, "supervisor crashed", f"{type(e).__name__}: {e}")
        except Exception as e2:
            log(f"supervisor: wake failed: {e2}")
        return 1
    finally:
        runlock.release(run_dir, "supervisor")


def _supervise(run_dir: Path, child_args: list[str] | None = None, *, max_restarts: int = 3,
               heartbeat_stale_s: float = 120.0, progress_stale_s: float = 3 * 3600.0, poll_s: float = 5.0,
               env: dict[str, str] | None = None, log: Callable[[str], None] = print) -> int:
    state = RunState(run_dir)
    incidents = IncidentLog(run_dir, state.event)
    hb, events = run_dir / "heartbeat", run_dir / "events.jsonl"
    from . import wake
    wake.record(run_dir if not _campaign(run_dir) else _campaign(run_dir))
    restarts = 0
    while True:
        cmd = [sys.executable, "-m", "marble.cli", "run", "resume", str(run_dir), *(child_args or [])]
        child_env = dict(os.environ)
        child_env["PYTHONUNBUFFERED"] = "1"     # controller.log fills while the run is in progress
        child_env.update(env or {})
        with open(run_dir / "controller.log", "ab") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=child_env)
        state.event("supervisor_start", pid=p.pid, restart=restarts)
        log(f"supervisor: controller pid {p.pid} (restart {restarts}/{max_restarts})")
        t0, why = time.time(), None
        last_progress = time.time()
        while True:
            rc = p.poll()
            if rc == LOCKED:                       # another controller already drives the run: not ours to restart
                log("supervisor: another controller holds the run; exiting without restarting")
                state.event("supervisor_done", restarts=restarts, reason="run locked by another controller")
                return LOCKED
            if rc is not None:
                why = None if rc == 0 else f"controller exited with code {rc}: {_last_error(run_dir)}"
                break
            up = time.time() - t0
            if time.time() - last_progress > float(os.environ.get("MARBLE_PROGRESS_POLL_S", 60)):   # issue #1
                last_progress = time.time()
                try:
                    from .progress import maybe_wake_out_of_session
                    maybe_wake_out_of_session(run_dir)
                except Exception as e:
                    log(f"supervisor: progress wake failed: {e}")
            hb_age, ev_age = _age(hb), _age(events)
            if up > heartbeat_stale_s and (hb_age is None or hb_age > heartbeat_stale_s):
                why = f"heartbeat stale ({hb_age if hb_age is None else round(hb_age)} s)"
            elif up > progress_stale_s and ev_age is not None and ev_age > progress_stale_s:
                why = f"no progress: events.jsonl unchanged for {ev_age:.0f} s"
            if why:
                _kill(p)
                break
            time.sleep(poll_s)
        if why is None:
            state.event("supervisor_done", restarts=restarts)
            log("supervisor: run finished")
            _wake_on_end(run_dir, gave_up=False)
            return 0
        restarts += 1
        incidents.add(Incident("controller_restart", None, why,
                               action="restart" if restarts <= max_restarts else "give up"))
        log(f"supervisor: {why}")
        if restarts > max_restarts:
            state.event("supervisor_gave_up", restarts=restarts - 1, reason=why)
            log("supervisor: too many restarts; giving up")
            _wake_on_end(run_dir, gave_up=True, why=why)
            return 1
        time.sleep(min(30.0, 2.0 * restarts))
