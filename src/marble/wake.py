"""Wake the Claude Code session that started a MARBLE task when the task ends or needs a human
(cases/2026-12-01-gitignored-protected-files: a campaign ended, nobody was woken, four GPUs idled for 5.75 h).

`record(dir)` stores the starting session (CLAUDE_CODE_SESSION_ID, inherited by every process launched from a
Claude Code Bash call) in <dir>/session.json. `notify(dir, event, detail)` runs, once per distinct event:
  resume (default)  claude --bg --resume <session-id> "<message>"   the result lands in the original conversation
  fresh             claude --bg "<message>"                         new background session in the project directory
  off               nothing
Mode: MARBLE_WAKE at record time (default resume). The message asks to inspect and report, and forbids spending.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODES = ("resume", "fresh", "off")
MAX_ATTEMPTS = 3
BACKOFF_S = (0, 120, 600)          # wait before attempt 1, 2, 3 when retried by a later call (patrol)
INLINE_BACKOFF_S = (5, 30)         # a caller that is about to exit (supervisor, driver, job) retries inline


def _home() -> Path:
    return Path(os.environ.get("MARBLE_HOME") or Path.home() / ".marble")


def register_task(d: Path, kind: str, session_id: str | None) -> Path:
    """Per-user registry of launched tasks (for the Stop hook: tasks outside <project>/runs are covered too)."""
    d = Path(d).resolve()
    reg = _home() / "tasks"
    reg.mkdir(parents=True, exist_ok=True)
    p = reg / f"{hashlib.sha256(str(d).encode()).hexdigest()[:16]}.json"
    p.write_text(json.dumps({"dir": str(d), "kind": kind, "session_id": session_id, "cwd": os.getcwd(),
                             "t": time.time()}))
    return p


def registered_tasks() -> list[dict]:
    reg = _home() / "tasks"
    out = []
    for f in reg.glob("*.json") if reg.exists() else []:
        try:
            t = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if Path(t.get("dir", "")).exists():
            out.append(t)
        else:
            f.unlink(missing_ok=True)
    return out


def record(d: Path) -> dict | None:
    """Remember the Claude Code session that launched this task (never overwritten by a launch without one,
    e.g. a restart by `marble patrol` from cron)."""
    d = Path(d)
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    p = d / "session.json"
    kind = "job" if (d / "job.json").exists() else "experiment" if (d / "experiment.yaml").exists() or (
        d / "runs").is_dir() else ("campaign" if (d / "campaign.json").exists() else "run")
    if not sid:
        if p.exists():
            return json.loads(p.read_text())
        if os.environ.get("MARBLE_WAKE") != "off" and not os.environ.get("MARBLE_FAKE_AGENT"):
            print(f"marble: no Claude Code session recorded for {d.name}: nobody will be woken when it ends "
                  "(launch it from Claude Code, or run `marble patrol` from cron)", file=sys.stderr)
        register_task(d, kind, None)
        return None
    mode = os.environ.get("MARBLE_WAKE", "resume")
    prog = os.environ.get("MARBLE_WAKE_PROGRESS", "off")
    rec = {"session_id": sid, "cwd": os.getcwd(), "mode": mode if mode in MODES else "resume",
           "progress": prog if prog in ("fresh", "resume", "off") else "off", "recorded": time.time()}
    d.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=2))
    register_task(d, kind, sid)
    _check_cli()
    return rec


def _check_cli() -> None:
    """Warn once per machine if the `claude` CLI that would be used cannot do `--bg --resume`."""
    flag = _home() / "claude_cli_ok.json"
    exe = os.environ.get("MARBLE_CLAUDE") or "claude"
    if flag.exists() or os.environ.get("MARBLE_CLAUDE"):
        return
    try:
        h = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as e:
        print(f"marble: cannot run `{exe} --help` ({e}): wake-ups will fail", file=sys.stderr)
        return
    if "--bg" not in h or "--resume" not in h:
        print(f"marble: `{exe}` has no --bg/--resume: sessions cannot be woken; update Claude Code", file=sys.stderr)
        return
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text(json.dumps({"exe": exe, "t": time.time()}))


def owner(d: Path) -> Path:
    """The directory whose session should be woken: a campaign for its trees, an experiment for its cells."""
    d = Path(d).resolve()
    try:
        cfg = json.loads((d / "config.json").read_text())
        if cfg.get("campaign_dir"):
            return Path(cfg["campaign_dir"]).resolve()
    except (OSError, json.JSONDecodeError):
        pass
    if d.parent.name == "runs" and (d.parent.parent / "experiment.yaml").exists():
        return d.parent.parent
    return d


def message(where: Path, event: str, detail: str) -> str:
    return (f"[MARBLE] {event}: {where} ({time.strftime('%Y-%m-%d %H:%M %Z')}). {detail}\n"
            f"Check it with `marble patrol --all --root {where.parent}` and `/marble status` / `/marble report`, find "
            "out whether candidates were actually measured (configuration or integrity failures are not search "
            "results), and report the outcome to the user. Do not start new runs, raise budgets or spend money "
            "without the user's OK. (If the original conversation is still open, this is a background copy of it: "
            "keep the report short; the user may already know.)")


def epoch(d: Path) -> int:
    """Progress counter of a task (number of events): changes when it moves, stable while it is stuck."""
    p = Path(d) / "events.jsonl"
    try:
        return sum(1 for _ in p.open()) if p.exists() else 0
    except OSError:
        return 0


def notify(d: Path, event: str, detail: str = "", *, key: str | None = None, claude: str | None = None,
           inline_retries: bool = True, mode: str | None = None) -> dict | None:
    """Wake the recorded session for this event. Delivered once (claude exit 0); failures are retried up to
    MAX_ATTEMPTS times with backoff, then recorded as undelivered (and said loudly). The dedup key is the event plus
    the task's progress epoch (not the free-text detail), so a repeat of the same failure after new activity wakes
    again, while a stuck task does not page on every pass. Returns what was done, or None."""
    where = owner(d)
    p = where / "session.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    if rec.get("mode") == "off" or os.environ.get("MARBLE_WAKE") == "off":
        return None
    if mode:                                          # e.g. progress digests: a fresh session, not a resumed one
        rec = {**rec, "mode": mode}
    if os.environ.get("MARBLE_FAKE_AGENT") and not os.environ.get("MARBLE_CLAUDE") and not claude:
        return None                    # scripted/replayed runs never wake a real session
    k = hashlib.sha256((key or f"{event}|{Path(d).resolve()}|{epoch(d)}").encode()).hexdigest()[:16]
    import fcntl
    with open(where / "wake.lock", "a") as lk:     # one writer at a time (e.g. two campaign trees ending together)
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            e = _notify_locked(where, rec, k, event, detail, claude)
            waits = list(INLINE_BACKOFF_S) if inline_retries else []
            while e is not None and not e.get("delivered") and e.get("attempt", MAX_ATTEMPTS) < MAX_ATTEMPTS and waits:
                time.sleep(waits.pop(0))
                e = _notify_locked(where, rec, k, event, detail, claude, ignore_backoff=True) or e
            return e
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def retry_pending(roots: list[Path]) -> list[dict]:
    """Re-send wake-ups that were never delivered (e.g. `claude` was unreachable when a supervisor exited).
    Called by every fixing patrol pass."""
    done = []
    for r in roots:
        for f in Path(r).rglob("wake.json"):
            where = f.parent
            try:
                sent = json.loads(f.read_text())
                rec = json.loads((where / "session.json").read_text())
            except (OSError, json.JSONDecodeError):
                continue
            by: dict[str, list] = {}
            for s in sent:
                by.setdefault(s.get("key"), []).append(s)
            for k, es in by.items():
                if any(s.get("delivered") for s in es) or len(es) >= MAX_ATTEMPTS:
                    continue
                import fcntl
                with open(where / "wake.lock", "a") as lk:
                    fcntl.flock(lk, fcntl.LOCK_EX)
                    try:
                        e = _notify_locked(where, rec, k, es[-1]["event"], es[-1].get("detail", ""), None)
                    finally:
                        fcntl.flock(lk, fcntl.LOCK_UN)
                if e:
                    done.append(e)
    return done


def _notify_locked(where: Path, rec: dict, k: str, event: str, detail: str, claude: str | None,
                   ignore_backoff: bool = False) -> dict | None:
    sent_p = where / "wake.json"
    sent = json.loads(sent_p.read_text()) if sent_p.exists() else []
    prev = [s for s in sent if s.get("key") == k]
    if any(s.get("delivered") for s in prev):
        return None
    if len(prev) >= MAX_ATTEMPTS:
        return None
    if prev and not ignore_backoff and time.time() - prev[-1]["t"] < BACKOFF_S[min(len(prev), MAX_ATTEMPTS - 1)]:
        return None
    exe = claude or os.environ.get("MARBLE_CLAUDE") or "claude"
    msg = message(where, event, detail)
    cmd = [exe, "--bg"] + (["--resume", rec["session_id"]] if rec.get("mode", "resume") == "resume" else []) + [msg]
    entry = {"key": k, "event": event, "detail": detail[:500], "t": time.time(), "mode": rec.get("mode", "resume"),
             "attempt": len(prev) + 1}
    try:
        r = subprocess.run(cmd, cwd=rec.get("cwd") or str(where), capture_output=True, text=True, timeout=120,
                           stdin=subprocess.DEVNULL)
        entry.update(rc=r.returncode, out=(r.stdout or r.stderr)[-500:], delivered=r.returncode == 0)
    except (OSError, subprocess.SubprocessError) as e:
        entry.update(rc=None, out=f"{type(e).__name__}: {e}", delivered=False)
    sent.append(entry)
    sent_p.write_text(json.dumps(sent, indent=2))
    if not entry["delivered"]:
        print(f"marble: could not wake session {rec.get('session_id')} ({event}; attempt {entry['attempt']}/"
              f"{MAX_ATTEMPTS}): {entry['out'][:200]}", file=sys.stderr)
        if entry["attempt"] >= MAX_ATTEMPTS:
            (where / "wake_undelivered.json").write_text(json.dumps(entry, indent=2))
    return entry
