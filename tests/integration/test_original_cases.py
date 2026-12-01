"""The two original incidents, end to end with real processes (stall-incident-report.md and
cases/2026-12-01-gitignored-protected-files)."""
import json
from pathlib import Path

import pytest

from .conftest import N_ITERS

pytestmark = pytest.mark.integration


def test_case_gitignored_protected_files_end_to_end(h):
    """The benchmark's own .gitignore matches its protected evaluator directory (like the unanchored `data/`
    that matched src/argemb/data/). Before the fix every candidate lacked the files and failed integrity."""
    (h.bench / "repo" / ".gitignore").write_text("eval/\n")
    r = h.run("bench", "validate", str(h.bench))
    assert r.returncode == 0 and "match the project's ignore rules" in r.stdout
    run = h.runs / "case2"
    p = h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", str(N_ITERS), "--budget-usd", "2",
                "--supervise")
    assert p.wait(timeout=240) == 0
    from marble.runstate import RunState
    nodes = RunState(run).nodes()
    assert not [n for n in nodes if n.eval_status == "integrity_error"], [(n.id, n.error) for n in nodes]
    assert sum(1 for n in nodes[1:] if n.eval_status == "ok") >= 2
    res = h.patrol()
    assert next(t for t in res["tasks"] if t["kind"] == "run")["state"] == "done"


def test_stall_report_pattern_run_ends_and_the_session_is_woken_without_a_watcher(h):
    """The incident: work finished while nothing watched it and nobody was told. Here no patrol runs at all; the
    supervisor itself must wake the launching session (once) when the run ends."""
    run = h.runs / "unwatched"
    p = h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2",
                "--supervise")
    assert p.wait(timeout=240) == 0
    calls = h.claude_calls()
    assert len(calls) == 1 and calls[0][:3] == ["--bg", "--resume", "itest-session"]
    assert "run finished" in calls[0][-1] and "Do not start new runs" in calls[0][-1]
    sess = json.loads((run / "session.json").read_text())
    assert sess["session_id"] == "itest-session"
    reg = list((h.home / "tasks").glob("*.json"))
    assert any(json.loads(f.read_text())["dir"] == str(run.resolve()) for f in reg)
