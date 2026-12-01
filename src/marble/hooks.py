"""Claude Code hooks used by MARBLE worker agents.

`python -m marble.hooks guard` is installed as a PreToolUse hook for Edit/Write/MultiEdit/NotebookEdit.
It reads the hook payload on stdin and blocks (exit code 2, reason on stderr) any edit whose target
is outside the node worktree or does not match the benchmark's editable globs.
Configuration comes from the environment set by marble.agents:
  MARBLE_WORKTREE  absolute path of the node worktree
  MARBLE_EDITABLE  JSON list of editable globs (relative to the worktree)
Bash commands that detach a process (`nohup`, `setsid`, `disown`, a trailing `&`, `tmux/screen` in the
background, `daemonize`) are blocked for worker agents: a detached job outlives the agent's turn, nobody
consumes its result, and its load distorts later timings (stall-incident-report.md). Run jobs in the
foreground with a timeout instead.
Edits made through Bash are not intercepted here; the controller reverts any non-editable change
before committing (workspace.enforce_editable) and the clean room rejects them at evaluation.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from .cleanroom import match_any

EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
MAX_READ_BYTES = 256 * 1024   # whole-file reads above this are blocked (datasets blow up agent context and cost)


def check_read(payload: dict, max_bytes: int = MAX_READ_BYTES) -> str | None:
    """Block reading a large file in full; slices (offset/limit) are allowed."""
    if payload.get("tool_name") != "Read":
        return None
    ti = payload.get("tool_input") or {}
    target = ti.get("file_path")
    if not target or ti.get("limit"):
        return None
    p = Path(target)
    if not p.is_absolute():
        p = Path(payload.get("cwd") or os.getcwd()) / p
    try:
        size = p.stat().st_size
    except OSError:
        return None
    if size > max_bytes:
        return (f"{target} is {size / 1024:.0f} KB; reading it in full would flood your context. Read a slice "
                f"(e.g. offset=1, limit=50), or rely on its size/structure described elsewhere.")
    return None


_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
_DETACH_WORDS = re.compile(r"(^|[\s;|&(`$])(nohup|setsid|disown|daemonize|start-stop-daemon)\b"
                           r"|\b(tmux\s+new(-session)?\b[^;&|]*\s-d\b|screen\s+-[a-zA-Z]*d[a-zA-Z]*m)")
_BG_AMP = re.compile(r"(?<![&>|<0-9])&(?![&>])")   # a backgrounding '&' (not &&, 2>&1, &>, |&, <&)


def check_bash(payload: dict) -> str | None:
    """Block commands that start a detached / background process (worker agents only)."""
    if payload.get("tool_name") != "Bash":
        return None
    ti = payload.get("tool_input") or {}
    if ti.get("run_in_background"):
        return ("background jobs are not allowed for MARBLE workers: nothing would consume the result after "
                "your turn ends. Run the command in the foreground with a timeout.")
    cmd = _QUOTED.sub("''", ti.get("command") or "")
    m = _DETACH_WORDS.search(cmd) or _BG_AMP.search(cmd)
    if m:
        return (f"detached/background processes are not allowed ({m.group(0).strip()!r}): the job would outlive "
                "your turn, nobody would consume its result, and its load would distort later timings. Run it in "
                "the foreground with a timeout (e.g. `timeout 600 <cmd>`), and wait for it.")
    return None


def check_edit(payload: dict, worktree: str, editable: list[str]) -> str | None:
    """Return a denial reason, or None if the edit is allowed."""
    if payload.get("tool_name") not in EDIT_TOOLS:
        return None
    ti = payload.get("tool_input") or {}
    target = ti.get("file_path") or ti.get("notebook_path")
    if not target:
        return "edit without a file path"
    root = Path(worktree).resolve()
    p = Path(target)
    if not p.is_absolute():
        p = Path(payload.get("cwd") or root) / p
    p = p.resolve()
    try:
        rel = p.relative_to(root).as_posix()
    except ValueError:
        return f"{target} is outside the node workspace {root}; only files in the workspace may be edited"
    if not match_any(rel, editable):
        return (f"{rel} is not editable. Editable files (globs): {editable}. Evaluator and protected files "
                f"must not be changed; put new code in an editable location.")
    return None


def guard() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        print("MARBLE guard: invalid hook payload", file=sys.stderr)
        return 2
    reason = check_read(payload, int(os.environ.get("MARBLE_MAX_READ_BYTES", MAX_READ_BYTES)))
    if reason:
        print(f"MARBLE: read blocked: {reason}", file=sys.stderr)
        return 2
    if os.environ.get("MARBLE_WORKER") == "1":
        reason = check_bash(payload)
        if reason:
            print(f"MARBLE: command blocked: {reason}", file=sys.stderr)
            return 2
    worktree = os.environ.get("MARBLE_WORKTREE")
    try:
        editable = json.loads(os.environ.get("MARBLE_EDITABLE", "[]"))
    except json.JSONDecodeError:
        editable = []
    if not worktree:
        return 0  # not running under MARBLE: allow
    reason = check_edit(payload, worktree, editable)
    if reason:
        print(f"MARBLE: edit blocked: {reason}", file=sys.stderr)
        return 2
    return 0


# --------------------------------------------------------------------------- plugin hooks (interactive sessions)


def _runs_root() -> Path:
    if os.environ.get("MARBLE_RUNS_ROOT"):
        return Path(os.environ["MARBLE_RUNS_ROOT"])
    base = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    return Path(base) / "runs"


def _alive_runs(root: Path) -> list[tuple[Path, dict]]:
    from . import report
    out = []
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        if (d / "tree.sqlite").exists():
            try:
                s = report.run_summary(d)
            except Exception:
                continue
            out.append((d, s))
    return out


def session_start() -> int:
    """SessionStart: tell the session which MARBLE runs exist (alive first)."""
    try:
        json.load(sys.stdin)
    except json.JSONDecodeError:
        pass
    runs = _alive_runs(_runs_root())
    if not runs:
        print(json.dumps({}))
        return 0
    def recent(d: Path) -> float:
        ev = d / "events.jsonl"
        return ev.stat().st_mtime if ev.exists() else 0.0

    ordered = sorted(runs, key=lambda r: (not r[1]["alive"], -recent(r[0])))
    lines = []
    for d, s in ordered[:8]:
        best = s["best"] or {}
        g = lambda x: "-" if x is None else f"{x:.4g}"
        lines.append(f"- {d.name}: {s['benchmark']}, {'RUNNING' if s['alive'] else 'stopped'}, best "
                     f"{g(best.get('score'))} (baseline {g(s['baseline'])}), ${s['cost_usd']:.2f}/{s['budget_usd']:.0f}"
                     + (f", last stop: {s['last_stop']}" if not s["alive"] and s["last_stop"] else ""))
    more = f"\n(and {len(ordered) - 8} older run(s))" if len(ordered) > 8 else ""
    ctx = ("MARBLE runs in " + str(_runs_root()) + " at session start (may be stale; use the marble MCP tools "
           "for current state):\n" + "\n".join(lines) + more)
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": ctx}}))
    return 0


def guard_runs() -> int:
    """PreToolUse (interactive): protect run state and benchmarks that have a live run."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("tool_name") not in EDIT_TOOLS:
        return 0
    ti = payload.get("tool_input") or {}
    target = ti.get("file_path") or ti.get("notebook_path")
    if not target:
        return 0
    p = Path(target)
    if not p.is_absolute():
        p = Path(payload.get("cwd") or os.getcwd()) / p
    p = p.resolve()
    for d, s in _alive_runs(_runs_root()):
        d = d.resolve()
        if p.is_relative_to(d) and p.name != "control.json":
            print(f"MARBLE: {p} belongs to run {d.name}; run state is managed by MARBLE. Use `marble run control` "
                  "or the marble_control MCP tool to steer a run.", file=sys.stderr)
            return 2
        if not s["alive"]:
            continue
        try:
            import yaml
            cfg = json.loads((d / "config.json").read_text())
            bench = Path(cfg["benchmark"])
            bench = bench if bench.is_dir() else bench.parent
            raw = yaml.safe_load((bench / "benchmark.yaml").read_text())
            repo = (bench / raw["repo"]).resolve()
        except Exception:
            continue
        if p.is_relative_to(repo) or p == (bench / "benchmark.yaml").resolve():
            print(f"MARBLE: run {d.name} is live on benchmark {bench.name}; editing its baseline or evaluator now "
                  "would invalidate the run. Stop the run first (`marble run control --stop`).", file=sys.stderr)
            return 2
    return 0


def stop_check() -> int:
    """Stop hook (interactive): do not let the session end its turn while MARBLE tasks it can see are running
    and nothing watches them (cases/2026-12-01-gitignored-protected-files: a campaign ended unnoticed for 5.75 h).
    Blocks once (Claude Code sets stop_hook_active on the retry), with instructions to start the watcher."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        payload = {}
    if payload.get("stop_hook_active"):
        print("{}")
        return 0
    base = payload.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    root = Path(os.environ.get("MARBLE_RUNS_ROOT") or Path(base) / "runs").resolve()
    try:
        from .patrol import marble_processes
        procs = marble_processes()
    except Exception:
        print("{}")
        return 0
    live = [p for p in procs if p["role"] in ("controller", "supervisor", "driver") and p["target"]
            and (p["target"] + os.sep).startswith(str(root) + os.sep)]
    watching = [p for p in procs if p["role"] == "patrol" and "--watch" in p["cmdline"]]
    if not live or watching:
        print("{}")
        return 0
    names = sorted({Path(p["target"]).name for p in live})
    print(json.dumps({"decision": "block", "reason": (
        f"MARBLE tasks are running under {root} ({', '.join(names[:6])}) but nothing will wake you when they "
        "finish, stall or need a human. Before ending the turn, start the watcher as a tracked background task "
        "of this session (Bash with run_in_background; never nohup/&/setsid): "
        f"`marble patrol --root {root} --watch --fix --interval 300`. When it exits (0 = all finished, "
        "3 = a human is needed), inspect the tasks and report to the user.")}))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmds = {"guard": guard, "session-start": session_start, "guard-runs": guard_runs, "stop-check": stop_check}
    if argv[:1] and argv[0] in cmds:
        return cmds[argv[0]]()
    print(f"usage: python -m marble.hooks {{{'|'.join(cmds)}}}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
