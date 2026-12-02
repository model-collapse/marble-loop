"""Tracked jobs: any long command (training, evaluation, labeling, a smoke test) run so that its end is never lost
(stall-incident-report.md: agents launched jobs with `nohup … &` or as background tasks of a subagent, went idle,
and nobody saw the job finish or crash).

    marble job start --name smoke -- python eval.py --n 300

starts the command in its own session under a small runner that
  * holds `<job>/job.lock` while the command runs (so `marble patrol` and the Stop hooks know it is alive),
  * writes the command's output to `<job>/job.log` and its exit code to `<job>/exit.json`,
  * wakes the Claude Code session that started it when the command ends — with the exit code and the end of the
    log, success or failure (marble.wake: `claude --bg --resume <session>`, once, retried on failure),
and returns at once with the job directory. `marble patrol` reports jobs: running, finished, failed (needs a
human) and vanished (the runner died without recording an exit: killed, OOM, reboot — needs a human).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import runlock


def start(cmd: list[str], *, name: str | None = None, root: Path = Path("runs"), cwd: Path | None = None) -> Path:
    if not cmd:
        raise ValueError("no command given (use: marble job start -- <command> ...)")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name or Path(cmd[0]).name).strip("-")[:40] or "job"
    d = (Path(root) / "jobs" / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}").resolve()
    d.mkdir(parents=True, exist_ok=False)
    (d / "job.json").write_text(json.dumps({"cmd": cmd, "cwd": str(Path(cwd or os.getcwd()).resolve()),
                                            "name": slug, "created": time.time()}, indent=2))
    from . import wake
    wake.record(d)
    with open(d / "runner.log", "ab") as f:
        subprocess.Popen([sys.executable, "-m", "marble.cli", "job", "_exec", str(d)], stdout=f,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return d


def _event(d: Path, **e) -> None:
    with (d / "events.jsonl").open("a") as f:
        f.write(json.dumps({"t": time.time(), **e}) + "\n")


def execute(d: Path) -> int:
    """The runner (`marble job _exec <dir>`): run the command, record the exit, wake the session."""
    d = Path(d).resolve()
    spec = json.loads((d / "job.json").read_text())
    runlock.acquire(d, "job")
    _event(d, type="job_started", pid=os.getpid())
    t0 = time.time()
    try:
        with open(d / "job.log", "ab") as log:
            p = subprocess.Popen(spec["cmd"], cwd=spec["cwd"], stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=dict(os.environ, MARBLE_JOB_DIR=str(d)))
            rc = p.wait()
    except OSError as e:
        (d / "job.log").open("a").write(f"marble: cannot start the command: {e}\n")
        rc = 127
    tail = tail_log(d)
    (d / "exit.json").write_text(json.dumps({"rc": rc, "seconds": round(time.time() - t0, 1), "t": time.time()}))
    _event(d, type="job_finished", rc=rc)
    try:
        from . import wake
        wake.notify(d, "job finished" if rc == 0 else "job FAILED",
                    f"`{' '.join(spec['cmd'])[:200]}` exited with code {rc} after {time.time() - t0:.0f} s. "
                    f"Last log lines:\n{tail}")
    except Exception as e:
        print(f"marble job: wake failed: {e}", file=sys.stderr)
    finally:
        runlock.release(d, "job")
    return 0


def tail_log(d: Path, n: int = 15) -> str:
    try:
        lines = (Path(d) / "job.log").read_text(errors="replace").splitlines()
    except OSError:
        return "(no output)"
    return "\n".join(lines[-n:]) or "(no output)"


def state(d: Path) -> dict:
    """running | finished | failed | vanished | starting"""
    d = Path(d)
    ex = d / "exit.json"
    if runlock.holder(d, "job"):
        return {"state": "running"}
    if ex.exists():
        e = json.loads(ex.read_text())
        return {"state": "finished" if e.get("rc") == 0 else "failed", "rc": e.get("rc")}
    started = (d / "events.jsonl").exists()
    age = time.time() - (d / "job.json").stat().st_mtime
    if not started and age < 60:
        return {"state": "starting"}
    return {"state": "vanished"}


def find_jobs(root: Path) -> list[Path]:
    return sorted(p.parent.resolve() for p in Path(root).rglob("job.json") if "nodes" not in p.parts)
