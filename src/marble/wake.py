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
import time
from pathlib import Path

MODES = ("resume", "fresh", "off")


def record(d: Path) -> dict | None:
    """Remember the Claude Code session that launched this task (never overwritten by a launch without one,
    e.g. a restart by `marble patrol` from cron)."""
    d = Path(d)
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    p = d / "session.json"
    if not sid:
        return json.loads(p.read_text()) if p.exists() else None
    mode = os.environ.get("MARBLE_WAKE", "resume")
    rec = {"session_id": sid, "cwd": os.getcwd(), "mode": mode if mode in MODES else "resume",
           "recorded": time.time()}
    d.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=2))
    return rec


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
            "without the user's OK.")


def notify(d: Path, event: str, detail: str = "", *, claude: str | None = None) -> dict | None:
    """Wake the recorded session once for this (event, detail). Returns what was done, or None."""
    where = owner(d)
    p = where / "session.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text())
    if rec.get("mode") == "off" or os.environ.get("MARBLE_WAKE") == "off" or os.environ.get("MARBLE_FAKE_AGENT"):
        return None
    key = hashlib.sha256(f"{event}|{detail}".encode()).hexdigest()[:16]
    sent_p = where / "wake.json"
    sent = json.loads(sent_p.read_text()) if sent_p.exists() else []
    if any(s.get("key") == key for s in sent):
        return None
    exe = claude or os.environ.get("MARBLE_CLAUDE") or "claude"
    msg = message(where, event, detail)
    cmd = [exe, "--bg"] + (["--resume", rec["session_id"]] if rec.get("mode", "resume") == "resume" else []) + [msg]
    entry = {"key": key, "event": event, "detail": detail[:500], "t": time.time(), "mode": rec.get("mode", "resume")}
    try:
        r = subprocess.run(cmd, cwd=rec.get("cwd") or str(where), capture_output=True, text=True, timeout=120,
                           stdin=subprocess.DEVNULL)
        entry.update(rc=r.returncode, out=(r.stdout or r.stderr)[-500:])
    except (OSError, subprocess.SubprocessError) as e:
        entry.update(rc=None, out=f"{type(e).__name__}: {e}")
    sent.append(entry)
    sent_p.write_text(json.dumps(sent, indent=2))
    return entry
