"""Cross-process locks that say who is driving a run (review 2026-12-01: `marble patrol --fix` could start a second
controller on a live run because liveness was guessed from command lines).

Every controller holds `<run>/controller.lock` and every supervisor `<run>/supervisor.lock` for its whole life
(the supervisor's covers the pause between restarts). The lock is an fcntl.flock on an open file: it disappears with
the process (crash, SIGKILL, reboot), so it can never go stale. The file also records the holder's pid and the
process start time, so a recycled pid is not mistaken for the holder.

    with hold(run_dir, "controller"):   # raises RunLocked if another live process holds it
        ...
    holder(run_dir, "controller")       # -> {"pid", "create_time", "role", "since", ...} or None

Note: a frozen (SIGSTOPped) process keeps its lock; a lock proves the process exists, not that it makes progress.
Liveness checks still look at events.jsonl and the process status. On network filesystems (NFS, Lustre) flock may
not be reliable; run directories should be on local disk.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from pathlib import Path

import psutil

ROLES = ("controller", "supervisor", "driver", "job")   # driver: a `marble experiment run` on its output dir
_HELD: dict[str, int] = {}          # path -> fd held by this process


class RunLocked(RuntimeError):
    def __init__(self, path: Path, info: dict | None):
        self.path, self.info = path, info or {}
        who = f"pid {self.info.get('pid')} ({self.info.get('role')}, since {time.ctime(self.info.get('since', 0))})"
        super().__init__(f"{path.parent.name} is already driven by {who}; refusing to start a second one")


def _path(run_dir: Path, role: str) -> Path:
    if role not in ROLES:
        raise ValueError(role)
    return Path(run_dir).resolve() / f"{role}.lock"


def acquire(run_dir: Path, role: str, **extra) -> Path:
    """Take the lock for this process (idempotent within a process); raise RunLocked if someone else holds it."""
    p = _path(run_dir, role)
    if str(p) in _HELD:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RunLocked(p, holder(run_dir, role))
    me = psutil.Process()
    info = {"pid": me.pid, "create_time": me.create_time(), "role": role, "since": time.time(), **extra}
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps(info).encode())
    os.fsync(fd)
    _HELD[str(p)] = fd
    return p


def release(run_dir: Path, role: str) -> None:
    p = str(_path(run_dir, role))
    fd = _HELD.pop(p, None)
    if fd is not None:
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@contextlib.contextmanager
def hold(run_dir: Path, role: str, **extra):
    acquire(run_dir, role, **extra)
    try:
        yield
    finally:
        release(run_dir, role)


def holder(run_dir: Path, role: str) -> dict | None:
    """Who holds the lock right now (None if nobody). Works across processes without disturbing the holder."""
    p = _path(run_dir, role)
    if not p.exists():
        return None
    if str(p) in _HELD:
        return json.loads(p.read_text() or "{}")
    try:
        fd = os.open(p, os.O_RDONLY)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                info = json.loads(Path(p).read_text() or "{}")
            except (OSError, json.JSONDecodeError):
                info = {}
            return info or {"pid": None, "role": role}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


def holder_status(info: dict | None) -> str | None:
    """psutil status of the lock holder ('running', 'sleeping', 'stopped', 'zombie', ...) or None if unknown."""
    if not info or not info.get("pid"):
        return None
    try:
        p = psutil.Process(int(info["pid"]))
        if info.get("create_time") and abs(p.create_time() - float(info["create_time"])) > 1.0:
            return None                      # pid reused by another process
        return p.status()
    except (psutil.Error, ValueError):
        return None
