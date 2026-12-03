"""Jobs outside MARBLE runs, and the interactive guards (re-review of stall-incident-report.md, 2026-12-02):
the incident's instances were mostly plain jobs (`nohup … &`, a subagent's background task) whose end nobody saw."""
import io
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from marble import hooks

pytestmark = pytest.mark.integration


def _job_dir(h, name):
    return h.wait(lambda: next(iter((h.runs / "jobs").glob(f"{name}-*")), None) if (h.runs / "jobs").exists() else None,
                  what="job dir")


def test_tracked_job_wakes_the_session_with_exit_code_and_log(h):
    """Instance mvp-eval: the eval crashed, then a re-run finished, and nobody consumed either result."""
    r = h.run("job", "start", "--name", "evalok", "--root", str(h.runs), "--", sys.executable, "-c",
              "print('fragments written'); import sys; sys.exit(0)")
    assert r.returncode == 0 and "job started" in r.stdout
    d = _job_dir(h, "evalok")
    h.wait(lambda: (d / "exit.json").exists() and not h.holder(d, "job"), what="job end")
    msgs = [c[-1] for c in h.claude_calls()]
    assert len(msgs) == 1 and "job finished" in msgs[0] and "code 0" in msgs[0] and "fragments written" in msgs[0]
    r = h.run("job", "start", "--name", "evalbad", "--root", str(h.runs), "--", sys.executable, "-c",
              "raise TypeError(\"Evaluator() got an unexpected keyword argument 'similarity_metric'\")")
    d2 = _job_dir(h, "evalbad")
    h.wait(lambda: (d2 / "exit.json").exists() and not h.holder(d2, "job"), what="failing job end")
    msgs = [c[-1] for c in h.claude_calls()]
    assert "job FAILED" in msgs[-1] and "similarity_metric" in msgs[-1]
    res = h.patrol()
    st = {Path(t["path"]).name.split("-")[0]: t for t in res["tasks"] if t["kind"] == "job"}
    assert st["evalok"]["state"] == "done" and st["evalbad"]["state"] == "failed" and st["evalbad"]["needs_human"]


def test_a_killed_job_runner_is_reported_as_vanished(h):
    """Instance fix-exp1: the smoke job was gone (no process, no output) and nothing said so."""
    h.run("job", "start", "--name", "smoke", "--root", str(h.runs), "--", "sleep", "300")
    d = _job_dir(h, "smoke")
    holder = h.wait(lambda: h.holder(d, "job"), what="runner holds the job lock")
    assert any(t["kind"] == "job" and t["state"] == "running" for t in h.patrol()["tasks"])
    os.kill(holder["pid"], signal.SIGKILL)
    h.wait(lambda: not h.holder(d, "job"), what="lock released")
    t = next(t for t in h.patrol()["tasks"] if t["kind"] == "job")
    assert t["state"] == "vanished" and t["needs_human"]


def _guard(payload, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    rc = hooks.guard_detach()
    return rc, capsys.readouterr().err


@pytest.mark.parametrize("cmd,blocked", [
    ("nohup python label.py > log 2>&1 &", True), ("python train.py &", True), ("setsid python x.py", True),
    ("bash -c 'python smoke.py &'", True), ("python eval.py --n 300", False), ("make && ./run", False),
    ("setsid nohup marble run start b --out runs/x --supervise > runs/x.out 2>&1 < /dev/null &", False),
    ("marble job start --name e -- python eval.py", False), ("python long.py & # marble: detached-ok", False)])
def test_interactive_detach_guard(cmd, blocked, monkeypatch, capsys):
    rc, err = _guard({"tool_name": "Bash", "tool_input": {"command": cmd}}, monkeypatch, capsys)
    assert (rc == 2) == blocked, (cmd, err)
    if blocked:
        assert "marble job start" in err and "run_in_background" in err


def test_subagent_background_task_is_redirected(monkeypatch, capsys):
    """The incident's root cause: a subagent's background task notifies only the (idle) subagent."""
    p = {"tool_name": "Bash", "agent_id": "a-123", "tool_input": {"command": "python train.py", "run_in_background": True}}
    rc, err = _guard(p, monkeypatch, capsys)
    assert rc == 2 and "subagent" in err and "marble job start" in err
    p.pop("agent_id")                                              # the main session may use background tasks
    assert _guard(p, monkeypatch, capsys)[0] == 0


def test_session_start_warns_about_an_outdated_plugin(tmp_path, monkeypatch, capsys):
    """Re-review B1: the installed plugin (0.5.0) had no Stop/SubagentStop hooks; nothing said so."""
    root = tmp_path / "plugin"
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "marble", "version": "0.5.0"}))
    monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(root))
    monkeypatch.setenv("MARBLE_RUNS_ROOT", str(tmp_path / "noruns"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    hooks.session_start()
    out = json.loads(capsys.readouterr().out)
    assert "claude plugin update marble@marble-loop" in out["hookSpecificOutput"]["additionalContext"]


def test_run_whose_supervisor_died_still_wakes_the_session(h):
    """Re-review #6: a SIGKILLed supervisor left the controller running with nobody to wake the session."""
    h.sleep_file.write_text("2")
    run = h.runs / "orph"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    h.wait(lambda: h.holder(run, "controller"), what="controller")
    os.kill(h.holder(run, "supervisor")["pid"], signal.SIGKILL)
    h.sleep_file.write_text("0")
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "controller"), timeout=180, what="run end")
    msgs = [c[-1] for c in h.claude_calls()]
    assert any("its supervisor had died" in m for m in msgs), msgs


def test_unsupervised_run_start_is_registered_and_seen_by_the_stop_hook(h, monkeypatch, capsys):
    """Re-review #4: an unsupervised `run start` outside <project>/runs had no session record and no registry entry."""
    monkeypatch.setenv("MARBLE_HOME", str(h.home))
    h.sleep_file.write_text("15")
    run = h.tmp / "elsewhere" / "r"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "1", "--budget-usd", "2")
    h.wait(lambda: h.holder(run, "controller"), what="controller")
    assert json.loads((run / "session.json").read_text())["session_id"] == "itest-session"
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": str(h.tmp), "session_id": "itest-session"})))
    hooks.stop_check()
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "block" and "elsewhere" in out["reason"]


@pytest.mark.parametrize("cmd", [
    "gh issue create --title t --body-file - <<EOF\nWe tried a larger batch size and clustered batching.\nat 5pm batch 32 won\nEOF",
    "cat > notes.md <<EOF\nat 5pm we ran batch jobs & left\nEOF", "cat crontab.txt", "python train.py --mode batch"])
def test_detach_guard_ignores_heredoc_text_and_arguments(cmd, monkeypatch, capsys):
    """Issue #2 side finding: `gh issue create` with a heredoc mentioning 'batch size' was blocked."""
    rc, err = _guard({"tool_name": "Bash", "tool_input": {"command": cmd}}, monkeypatch, capsys)
    assert rc == 0, err


def test_same_mode_confirmation_and_the_no_confirmation_warning(tmp_path, launcher, monkeypatch):
    """Issue #2 side finding: confirm_mode equal to the eval mode was silently a no-op."""
    from .. import test_explore as TE
    monkeypatch.setattr(TE.search, "run_agent", TE.Agent(values=[2.0, 3.0], families=["a", "b"]))
    ctl = TE._ctl(tmp_path / "a", launcher, max_iterations=2, search="greedy")
    ctl.cfg.confirm_mode, ctl.cfg.confirm_repeats = "quick", 2
    ctl.state.save_config(ctl.cfg)
    ctl.run()
    bests = [n for n in ctl.state.nodes()[1:] if n.full_status]
    assert bests and all(n.full_score is not None for n in bests)
    monkeypatch.setattr(TE.search, "run_agent", TE.Agent(values=[2.0], families=["a"]))
    ctl2 = TE._ctl(tmp_path / "b", launcher, max_iterations=1, search="greedy")
    ctl2.cfg.confirm_mode = "auto"
    ctl2.state.save_config(ctl2.cfg)
    ctl2.run()
    assert any(i["kind"] == "no_confirmation" for i in ctl2.incidents.all())
