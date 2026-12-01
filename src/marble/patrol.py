"""Patrol: watch every MARBLE task from the outside and unblock stalls (stall-incident-report.md).

The Inspector and the supervisor watch the inside of one run. The patrol watches all of them, plus the things
nobody else watches: experiment drivers, runs whose supervisor gave up or was never started (experiment cells),
and processes left behind after a run ended. One pass (`marble patrol`) classifies each task:

  run states    done | progressing | restarting (supervisor alive, controller between attempts) | stalled
                (controller alive, no event for max(3x the run's median iteration time, 20 min)) | orphaned
                (no controller, no supervisor, not finished) | gave_up (supervisor gave up)
  experiments   complete | running | driver_dead (cells missing, no live driver) | results_missing
  leftovers     processes inside a run directory whose run is no longer live
and with --fix applies a fixed remedy, recorded as a `patrol` incident in the run:
  stalled       kill the controller's process group (its supervisor restarts it; without one, the next pass
                sees it orphaned)
  orphaned      restart it under `marble run supervise` (at most PATROL_RESTARTS times per run)
  driver_dead   restart the driver if driver.json says how; finish results.json if all cells are done
  leftovers     kill them
  anything else that needs judgement (gave_up, repeated stalls, restart limit, no budget) -> needs_human.
It never raises a budget or edits a run's files beyond its incident log.

`marble patrol --watch` repeats the pass and EXITS when every task is finished (0) or a human is needed (3), so a
harness-tracked foreground job wakes the session exactly then. Never run it detached: the patroller must itself
be watched (a Claude Code background task, or cron for unattended machines).
"""

from __future__ import annotations

import json
import os
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil

from .inspector import Incident, IncidentLog

MIN_STALL_S = 20 * 60
RECENT_S = 24 * 3600     # only runs with activity in this window are acted on (older ones: 'abandoned')
STALL_FACTOR = 3.0
PATROL_RESTARTS = 2
PATROL_STALL_KILLS = 2
HUMAN = 3          # --watch exit code: a human is needed


@dataclass
class Task:
    kind: str                       # run | experiment | leftover
    path: str
    state: str
    detail: str = ""
    action: str | None = None
    needs_human: bool = False
    pids: list[int] = field(default_factory=list)


# --------------------------------------------------------------------------- processes


def classify_cmdline(cmd: list[str], cwd: str) -> tuple[str, str | None] | None:
    """(role, absolute target dir) of a MARBLE CLI command line, or None."""
    if "marble.cli" in cmd:
        args = cmd[cmd.index("marble.cli") + 1:]
    else:
        k = next((k for k, c in enumerate(cmd[:2]) if Path(c).name == "marble"), None)
        if k is None:
            return None
        args = cmd[k + 1:]
    absp = lambda x: str((Path(cwd) / x).resolve())
    opt = lambda name: absp(args[args.index(name) + 1]) if name in args and args.index(name) + 1 < len(args) else None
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


def _kill_tree(pid: int) -> None:
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    time.sleep(2)
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


# --------------------------------------------------------------------------- run state


def _events(run_dir: Path) -> list[dict]:
    p = run_dir / "events.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _age(p: Path) -> float | None:
    try:
        return time.time() - p.stat().st_mtime
    except OSError:
        return None


def stall_threshold(ev: list[dict], run_dir: Path | None = None) -> float:
    """How long a live controller may go without an event: longer than any single legitimate step (the
    longest agent timeout, an evaluation with its repeats) and than a few typical iterations."""
    created = {e["node"]: e["t"] for e in ev if e["type"] == "node_created"}
    secs = [e["t"] - created[e["node"]] for e in ev if e["type"] == "verdict" and e.get("node") in created]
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


def run_state(run_dir: Path, procs: list[dict]) -> dict:
    ev = _events(run_dir)
    mine = [p for p in procs if p["target"] == str(run_dir)]
    ctrl = [p["pid"] for p in mine if p["role"] == "controller"]
    sup = [p["pid"] for p in mine if p["role"] == "supervisor"]
    last_stop = max((i for i, e in enumerate(ev) if e["type"] == "run_stopped"), default=-1)
    later = [e for e in ev[last_stop + 1:] if e["type"] in ("node_created", "supervisor_start")]
    gave_up = any(e["type"] == "supervisor_gave_up" for e in ev[last_stop + 1:])
    pause = [e["type"] for e in ev if e["type"] in ("paused", "unpaused")]
    ev_age = _age(run_dir / "events.jsonl")
    thr = stall_threshold(ev, run_dir)
    info = {"controller": ctrl, "supervisor": sup, "events_age_s": ev_age, "stall_threshold_s": thr,
            "stop_reason": ev[last_stop].get("reason") if last_stop >= 0 else None}
    if last_stop >= 0 and not later and not ctrl:
        if ev_age is not None and ev_age < RECENT_S:
            try:
                from .report import not_a_result
                from .runstate import RunState
                why = not_a_result(info["stop_reason"], RunState(run_dir).nodes())
            except Exception:
                why = None
            if why:
                return {**info, "state": "failed_setup", "why": why}
        return {**info, "state": "done"}
    if ctrl:
        if pause and pause[-1] == "paused":
            return {**info, "state": "paused"}
        if ev_age is not None and ev_age > thr:
            return {**info, "state": "stalled"}
        return {**info, "state": "progressing"}
    if sup:
        return {**info, "state": "restarting"}
    if gave_up:
        return {**info, "state": "gave_up"}
    if not ev:
        return {**info, "state": "empty"}
    if ev_age is not None and ev_age > RECENT_S:
        return {**info, "state": "abandoned"}         # unfinished but untouched for long: report, never revive
    return {**info, "state": "orphaned"}


def find_runs(root: Path) -> list[Path]:
    out = []
    for cfg in Path(root).rglob("config.json"):
        d = cfg.parent
        if "nodes" in d.parts or not (d / "tree.sqlite").exists():
            continue
        out.append(d.resolve())
    return sorted(out)


def find_experiments(root: Path) -> list[Path]:
    return sorted(p.parent.resolve() for p in Path(root).rglob("experiment.yaml")
                  if (p.parent / "runs").is_dir() and "nodes" not in p.parts)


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


# --------------------------------------------------------------------------- one pass


def patrol(root: Path = Path("runs"), *, fix: bool = False, log: Callable[[str], None] = lambda s: None) -> dict:
    root = Path(root).resolve()
    procs = marble_processes()
    tasks: list[Task] = []
    live_runs: set[str] = set()
    for d in find_runs(root):
        s = run_state(d, procs)
        t = Task("run", str(d), s["state"], pids=s["controller"] + s["supervisor"])
        if s["state"] in ("progressing", "restarting", "stalled"):
            live_runs.add(str(d))
        if s["state"] == "stalled":
            t.detail = (f"no event for {s['events_age_s'] / 60:.0f} min (threshold "
                        f"{s['stall_threshold_s'] / 60:.0f} min); controller {s['controller']}")
            if _patrol_count(d, "kill stalled controller") >= PATROL_STALL_KILLS:
                t.needs_human, t.detail = True, t.detail + "; stalled again after earlier patrol restarts"
            elif fix:
                for pid in s["controller"]:
                    _kill_tree(pid)
                t.action = "kill stalled controller"
        elif s["state"] == "orphaned":
            t.detail = "not finished, no controller and no supervisor"
            if _patrol_count(d, "restart under supervisor") >= PATROL_RESTARTS:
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
        elif s["state"] == "done":
            t.detail = s["stop_reason"] or ""
        if t.action:
            IncidentLog(d).add(Incident("patrol", None, f"{t.state}: {t.detail}", action=t.action))
            log(f"patrol: {d.name}: {t.state} -> {t.action}")
        tasks.append(t)

    for x in find_experiments(root):
        tasks.append(_experiment(x, procs, fix, log))

    tasks += _leftovers(root, live_runs, fix, log)
    for t in tasks:                       # acknowledged by a human and nothing happened since: stop asking
        if t.needs_human and acked(Path(t.path)):
            t.needs_human, t.detail = False, t.detail + " (acknowledged)"
        elif t.needs_human and fix:      # unattended patrol (watch / cron): wake the session that launched it
            try:
                from . import wake
                wake.notify(Path(t.path), "needs human", f"{t.kind} {Path(t.path).name} is {t.state}: {t.detail}")
            except Exception as e:
                log(f"patrol: wake failed: {e}")
    active = [t for t in tasks if t.state in ("progressing", "restarting", "stalled", "orphaned", "running", "paused")
              or (t.action and t.kind != "leftover")]
    return {"root": str(root), "time": time.time(), "tasks": [asdict(t) for t in tasks],
            "active": len(active), "needs_human": [asdict(t) for t in tasks if t.needs_human],
            "actions": [asdict(t) for t in tasks if t.action]}


def _experiment(x: Path, procs: list[dict], fix: bool, log) -> Task:
    import yaml
    exp = yaml.safe_load((x / "experiment.yaml").read_text())
    cells = {f"{Path(b).name}--{v}--s{s}" for b in exp.get("benchmarks", []) for v in exp.get("variants", {})
             for s in exp.get("seeds", [0])}
    driver = [p["pid"] for p in procs if p["role"] == "driver" and p["target"] == str(x)]
    started = {d.name for d in (x / "runs").iterdir() if (d / "tree.sqlite").exists()}
    done = {c for c in started if run_state(x / "runs" / c, procs)["state"] == "done"}
    t = Task("experiment", str(x), "running", pids=driver,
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
    if started - done and any(run_state(x / "runs" / c, procs)["state"] in ("progressing", "restarting", "stalled")
                              for c in started - done):
        t.state = "running"                       # cells still running although the driver is gone
        t.detail += "; driver gone (remaining cells will not start until it is resumed)"
    else:
        t.state = "driver_dead"
    drv = x / "driver.json"
    if not drv.exists():
        t.needs_human = t.state == "driver_dead"
        t.detail += "; no driver.json: resume with `marble experiment run <spec> --out <dir>`"
        return t
    if t.state == "driver_dead" and fix:
        spec = json.loads(drv.read_text())["spec"]
        if _patrol_count_exp(x) >= PATROL_RESTARTS:
            t.needs_human, t.detail = True, t.detail + "; driver already restarted by the patrol"
            return t
        with open(x / "driver.log", "ab") as f:
            subprocess.Popen([sys.executable, "-m", "marble.cli", "experiment", "run", spec, "--out", str(x)],
                             stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        (x / "patrol.log").open("a").write(json.dumps({"t": time.time(), "action": "restart driver"}) + "\n")
        t.action = "restart driver"
        log(f"patrol: {x.name}: driver restarted")
    return t


def ack(path: Path, note: str = "") -> Path:
    """A human has seen this task's needs_human state; the patrol stops reporting it until new activity."""
    p = Path(path).resolve() / "patrol_ack.json"
    p.write_text(json.dumps({"t": time.time(), "note": note}))
    return p


def acked(path: Path) -> bool:
    p = Path(path) / "patrol_ack.json"
    if not p.exists():
        return False
    t = json.loads(p.read_text()).get("t", 0)
    ev = Path(path) / "events.jsonl"
    last = ev.stat().st_mtime if ev.exists() else 0
    return t >= last - 1


def _patrol_count_exp(x: Path) -> int:
    p = x / "patrol.log"
    return sum(1 for l in p.read_text().splitlines() if '"restart driver"' in l) if p.exists() else 0


def _leftovers(root: Path, live_runs: set[str], fix: bool, log) -> list[Task]:
    """Processes working inside a run directory whose run is not live (e.g. an orphaned eval or agent job)."""
    out = []
    me = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    rs = str(root)
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.pid in me:
            continue
        try:
            cwd = p.cwd()
        except psutil.Error:
            continue
        if not cwd.startswith(rs + os.sep):
            continue
        run = next((r for r in _run_prefixes(cwd)), None)
        if run is None or run in live_runs or f"{os.sep}nodes{os.sep}" not in cwd + os.sep:
            continue
        try:
            if p.terminal():                       # an interactive shell someone opened there: never kill
                continue
        except psutil.Error:
            continue
        cmd = " ".join(p.info.get("cmdline") or [])[:160]
        t = Task("leftover", run, "leftover", f"pid {p.pid} in {cwd}: {cmd}", pids=[p.pid])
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
    return (time.strftime("%H:%M:%S ") + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
            + (f" | actions: {'; '.join(a['action'] + ' ' + Path(a['path']).name for a in res['actions'])}"
               if res["actions"] else "")
            + (f" | NEEDS HUMAN: {'; '.join(Path(h['path']).name + ': ' + h['detail'] for h in res['needs_human'])}"
               if res["needs_human"] else ""))


def watch(root: Path, *, interval_s: float = 300, fix: bool = True, max_hours: float | None = None,
          out=print) -> int:
    """Repeat patrol passes; exit 0 when nothing is active, HUMAN (3) when a human is needed."""
    t0, last = time.time(), None
    while True:
        res = patrol(root, fix=fix)
        line = summary_line(res)
        key = (line.split(" ", 1)[1], )
        if key != last or res["actions"]:
            out(line)
            last = key
        if res["needs_human"]:
            out(json.dumps({"needs_human": res["needs_human"]}, indent=1, default=str))
            return HUMAN
        if res["active"] == 0:
            out("patrol: no active MARBLE tasks left")
            return 0
        if max_hours is not None and time.time() - t0 > max_hours * 3600:
            out("patrol: max hours reached (tasks still active)")
            return 0
        time.sleep(interval_s)
