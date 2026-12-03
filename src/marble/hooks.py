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
import shlex
import subprocess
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
_DETACH_ANYWHERE = re.compile(r"(^|[\s;|&(`$])(nohup|setsid|disown|daemonize|start-stop-daemon)\b"
                              r"|\b(tmux\s+new(-session)?\b[^;&|\n]*\s-d\b|screen\s+-[a-zA-Z]*d[a-zA-Z]*m)"
                              r"|\b(docker|podman)\s+(run|start|compose\s+up|container\s+run)\b[^;&|\n]*\s(-d|--detach)\b")
# commands that detach only when they ARE the command (not as an argument: `cat crontab.txt`, `--mode batch`)
_DETACH_COMMANDS = {"at", "batch", "crontab", "systemd-run"}
_BG_AMP = re.compile(r"(?<![&>|<0-9])&(?![&>])")   # a backgrounding '&' (not &&, 2>&1, &>, |&, <&)
# Python that detaches (checked on the raw text: it usually sits inside a quoted -c or heredoc)
_PY_DETACH = re.compile(r"start_new_session\s*=\s*True|preexec_fn\s*=\s*os\.setsid|\bos\.(fork|forkpty|setsid|"
                        r"daemon)\s*\(|\bos\.spawn\w*\s*\(\s*os\.P_NOWAIT|multiprocessing\.[\w.]*daemon")
_SHELL_C = re.compile(r"\b(?:bash|sh|zsh|dash|ksh)\s+(?:-[a-zA-Z]+\s+)*-c\s+('([^']*)'|\"((?:\\.|[^\"\\])*)\")"
                      r"|\beval\s+('([^']*)'|\"((?:\\.|[^\"\\])*)\")")
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][\w]*)\1")
_PY_HEREDOC = re.compile(r"\bpython[\d.]*\s+(?:-\w+\s+)*-\s*<<")


def _split_heredocs(cmd: str) -> tuple[str, list[tuple[bool, str]]]:
    """Remove heredoc bodies from the command text; return (command without bodies, [(is_python, body)]).
    A heredoc body is data (an issue text, a file), not commands - except when it is fed to python/a shell."""
    lines, out, bodies, i = cmd.split("\n"), [], [], 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = _HEREDOC.search(line)
        i += 1
        if m:
            delim, body = m.group(2), []
            while i < len(lines) and lines[i].strip() != delim:
                body.append(lines[i])
                i += 1
            i += 1                                    # skip the delimiter line
            bodies.append((bool(_PY_HEREDOC.search(line)), "\n".join(body)))
    return "\n".join(out), bodies


def _command_words(cmd: str) -> list[str]:
    """First word of every simple command (after env assignments and sudo/exec/command)."""
    out = []
    for part in re.split(r"[;&|\n()`]|\$\(", cmd):
        toks = part.strip().split()
        while toks and (re.match(r"^\w+=", toks[0]) or toks[0] in ("sudo", "exec", "command", "nice", "env")):
            toks = toks[1:]
        if toks:
            out.append(toks[0])
    return out


def _detaches(cmd: str, depth: int = 0) -> str | None:
    cmd, bodies = _split_heredocs(cmd)
    for is_py, body in bodies:                        # only code fed to an interpreter is inspected
        m = _PY_DETACH.search(body) if is_py else None
        if m:
            return m.group(0)
    m = _PY_DETACH.search(cmd)
    if m:
        return m.group(0)
    for sm in _SHELL_C.finditer(cmd):                       # look inside bash -c '...' / eval "..."
        inner = next((g for g in sm.groups()[1:] if g is not None and not g.startswith(("'", '"'))), None)
        if inner and depth < 3:
            r = _detaches(inner, depth + 1)
            if r:
                return r
    bare = _QUOTED.sub("''", cmd)
    m = _DETACH_ANYWHERE.search(bare) or _BG_AMP.search(bare)
    if m:
        return m.group(0).strip()
    hit = next((w for w in _command_words(bare) if w in _DETACH_COMMANDS), None)
    return hit


def check_bash(payload: dict) -> str | None:
    """Block commands that start a detached / background process (worker agents only)."""
    if payload.get("tool_name") != "Bash":
        return None
    ti = payload.get("tool_input") or {}
    if ti.get("run_in_background"):
        return ("background jobs are not allowed for MARBLE workers: nothing would consume the result after "
                "your turn ends. Run the command in the foreground with a timeout.")
    found = _detaches(ti.get("command") or "")
    if found:
        return (f"detached/background processes are not allowed ({found!r}): the job would outlive "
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
    note = _plugin_version_note()
    if not runs:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": note}}
                         if note else {}))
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
           "for current state):\n" + "\n".join(lines) + more + (f"\n{note}" if note else ""))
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


def _lock_held(d: Path) -> bool:
    from . import runlock
    return any(runlock.holder(d, r) for r in ("controller", "supervisor", "driver", "job") if (d / f"{r}.lock").exists())


def live_tasks(payload: dict) -> tuple[list[str], Path]:
    """Live MARBLE tasks this session should be watching: tasks it launched (registry, any directory), tasks with
    held locks under <project>/runs, and (old runs) MARBLE processes working there."""
    base = payload.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    root = Path(os.environ.get("MARBLE_RUNS_ROOT") or Path(base) / "runs").resolve()
    sid = payload.get("session_id") or os.environ.get("CLAUDE_CODE_SESSION_ID")
    live: set[str] = set()
    try:
        from .wake import registered_tasks
        for t in registered_tasks():
            d = Path(t["dir"])
            mine = (t.get("session_id") and t.get("session_id") == sid) or str(d).startswith(str(root) + os.sep)
            if not mine:
                continue
            dirs = [d] + ([x for x in (d / "trees").iterdir()] if (d / "trees").is_dir() else [])
            if any(_lock_held(x) for x in dirs):
                live.add(str(d))
    except Exception:
        pass
    if root.exists():
        for lock in list(root.glob("*/*.lock")) + list(root.glob("*/*/*.lock")) + list(root.glob("*/*/*/*.lock")):
            if lock.stem in ("controller", "supervisor", "driver", "job") and _lock_held(lock.parent):
                live.add(str(lock.parent))
    try:
        from .patrol import marble_processes
        for p in marble_processes():
            if p["role"] in ("controller", "supervisor", "driver") and p["target"] and \
                    (p["target"] + os.sep).startswith(str(root) + os.sep):
                live.add(p["target"])
    except Exception:
        pass
    return sorted(live), root


def _uncovered(tasks: list[str]) -> list[str]:
    from .patrol import live_watchers
    roots = [r for w in live_watchers() if w.get("uid") == os.getuid() for r in w.get("roots", [])]
    return [t for t in tasks if not any((t + os.sep).startswith(r.rstrip(os.sep) + os.sep) for r in roots)]


def _watch_roots(tasks: list[str], root: Path) -> list[str]:
    roots = []
    for t in tasks:
        r = str(root) if (t + os.sep).startswith(str(root) + os.sep) else str(Path(t).parent)
        if r not in roots:
            roots.append(r)
    return roots


def _dirty_note(payload: dict) -> str:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=payload.get("cwd") or os.getcwd(),
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    n = len([l for l in out.splitlines() if l.strip()])
    return (f" Also: the project has {n} uncommitted change(s); commit work you depend on before yielding."
            if n else "")


def stop_check() -> int:
    """Stop hook (main session): do not end the turn while MARBLE tasks this session should watch are running and
    no watcher of this user covers them (cases/2026-12-01-gitignored-protected-files; review 2026-12-01: a watcher
    on another root, or tasks outside <project>/runs, used to satisfy the check). Blocks once (stop_hook_active)."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        payload = {}
    if payload.get("stop_hook_active"):
        print("{}")
        return 0
    tasks, root = live_tasks(payload)
    missing = _uncovered(tasks)
    if not missing:
        print("{}")
        return 0
    roots = _watch_roots(missing, root)
    cmd = "marble patrol " + " ".join(f"--root {shlex.quote(r)}" for r in roots) + " --watch --fix --interval 300"
    names = ", ".join(Path(t).name for t in missing[:6])
    print(json.dumps({"decision": "block", "reason": (
        f"MARBLE tasks are running ({names}) but no watcher covers them, so nothing will wake you when they finish, "
        f"stall or need a human. Before ending the turn, start the watcher as a tracked background task of THIS "
        f"session (Bash with run_in_background; never nohup/&/setsid): `{cmd}`. When it exits (0 all finished, "
        "3 a human is needed, 4 max hours, 2 nothing found, 1 error), inspect the tasks and report to the user."
        + _dirty_note(payload))}))
    return 0


def subagent_stop_check() -> int:
    """SubagentStop hook: a subagent must not wait on MARBLE work (its background notifications reach nobody once
    it has returned). It should end by handing the run directories to the main session, which starts the watcher."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        payload = {}
    if payload.get("stop_hook_active"):
        print("{}")
        return 0
    tasks, root = live_tasks(payload)
    missing = _uncovered(tasks)
    if not missing:
        print("{}")
        return 0
    print(json.dumps({"decision": "block", "reason": (
        f"MARBLE tasks are running ({', '.join(Path(t).name for t in missing[:6])}). Do not wait for them in this "
        "subagent and do not start a watcher here (its completion would reach nobody). Finish now: return the run "
        "directories and their status to the main session, and tell it to start `marble patrol --watch --fix` "
        "for them." + _dirty_note(payload))}))
    return 0


_MARBLE_LAUNCH = re.compile(r"\bmarble(\.cli)?\s+(run\s+(start|supervise|resume)|experiment\s+run|campaign\s+start|"
                           r"job\s+start|research\s+run|patrol)\b")


def guard_detach() -> int:
    """PreToolUse on Bash in interactive sessions and subagents (plugin hook): refuse detached launches whose end
    nobody would see (stall-incident-report.md). MARBLE's own launches are allowed (they are supervised and wake
    the session). Escape hatch: `# marble: detached-ok` in the command, or MARBLE_GUARD_DETACH=off."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("tool_name") != "Bash" or os.environ.get("MARBLE_GUARD_DETACH") == "off":
        return 0
    ti = payload.get("tool_input") or {}
    cmd = ti.get("command") or ""
    if "marble: detached-ok" in cmd or _MARBLE_LAUNCH.search(cmd):
        return 0
    how = ("use `marble job start --name <name> -- <command>` (records the exit code and log, wakes the main "
           "session when it ends, watched by `marble patrol`)")
    if ti.get("run_in_background") and payload.get("agent_id"):
        print("MARBLE: a subagent's background task notifies only this subagent, which will be idle by then, so "
              f"nobody would see the job end. Run it in the foreground with a timeout if it is short; otherwise {how}, "
              "and return its directory to the main session.", file=sys.stderr)
        return 2
    found = _detaches(cmd)
    if found:
        print(f"MARBLE: detached launch ({found!r}) blocked: the job would outlive this turn and nobody would be told "
              "when it finishes or crashes. For a job this session waits on, use the Bash tool's run_in_background "
              f"(tracked: you are notified). For a long job, {how}. If a detached process is really intended, add "
              "`# marble: detached-ok` to the command.", file=sys.stderr)
        return 2
    return 0


def _plugin_version_note() -> str:
    root = os.environ.get("CLAUDE_PLUGIN_ROOT")
    if not root:
        return ""
    try:
        installed = json.loads((Path(root) / ".claude-plugin" / "plugin.json").read_text()).get("version", "0")
    except (OSError, json.JSONDecodeError):
        return ""
    from . import PLUGIN_VERSION
    v = lambda s: tuple(int(x) for x in re.findall(r"\d+", s)[:3])
    if v(installed) < v(PLUGIN_VERSION):
        return (f"⚠ The installed MARBLE plugin is {installed}, older than the marble package's {PLUGIN_VERSION}: "
                "safety hooks may be missing. Tell the user to run `claude plugin update marble@marble-loop` "
                "and restart the session.")
    return ""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmds = {"guard": guard, "session-start": session_start, "guard-runs": guard_runs, "stop-check": stop_check,
            "subagent-stop-check": subagent_stop_check, "guard-detach": guard_detach}
    if argv[:1] and argv[0] in cmds:
        return cmds[argv[0]]()
    print(f"usage: python -m marble.hooks {{{'|'.join(cmds)}}}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
