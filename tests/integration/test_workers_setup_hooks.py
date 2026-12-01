"""Workers that detach, setup failures that look like results, and the Claude Code hooks (review 2026-12-01)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from marble import evaluate, hooks
from marble.agents import AgentCall, run_agent
from marble.cleanroom import IntegrityError
from marble.hooks import check_bash
from marble.runstate import RunConfig
from marble.search import Controller
from marble.workspace import Workspace

from .. import test_explore as TE
from .conftest import N_ITERS

pytestmark = pytest.mark.integration

AGENT_LEAVING_JOBS = '''#!{py}
import json, os, subprocess, sys, time
# what a careless worker does through its Bash tool: a double-forked job that changes directory, and a setsid job
# in /tmp (both escape the process group and the worktree)
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.chdir("/")
        time.sleep(300)
        os._exit(0)
    os._exit(0)
subprocess.Popen(["sleep", "301"], cwd="/tmp", start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "result": "done",
                  "total_cost_usd": 0.0, "num_turns": 1, "structured_output": {{"summary": "s"}}}}))
'''


def _sleepers():
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["cmdline"] and p.info["cmdline"][0] in ("sleep",) and p.info["cmdline"][1:] == ["301"]:
                out.append(p.pid)
            elif p.environ().get("MARBLE_TEST_MARK") == "reap" and p.pid != os.getpid():
                out.append(p.pid)
        except psutil.Error:
            continue
    return out


def test_worker_jobs_that_escape_group_and_worktree_are_reaped(tmp_path, monkeypatch):
    """stall #4, chaos G10: setsid + cd /tmp and double-fork + chdir / survived the reap."""
    exe = tmp_path / "claude"
    exe.write_text(AGENT_LEAVING_JOBS.format(py=sys.executable))
    exe.chmod(0o755)
    monkeypatch.setenv("MARBLE_CLAUDE", str(exe))
    monkeypatch.setenv("MARBLE_TEST_MARK", "reap")
    wt = tmp_path / "wt"
    wt.mkdir()
    call = AgentCall(role="implementer", model="m", prompt="p", system="s", cwd=wt, tools=["Read", "Bash"],
                     schema={"type": "object"}, editable=["*.py"], timeout_s=60)
    res = run_agent(call, tmp_path / "logs")
    time.sleep(0.5)
    assert res.ok and len(res.leftovers) >= 2, res.leftovers
    assert not [p for p in _sleepers() if psutil.pid_exists(p) and psutil.Process(p).status() != "zombie"]


@pytest.mark.parametrize("cmd", ["bash -c 'sleep 999 &'", "sh -c \"nohup python train.py\"",
                                 "python -c 'import subprocess;subprocess.Popen([\"sleep\",\"9\"],start_new_session=True)'",
                                 "systemd-run --user sleep 99", "echo 'sleep 9' | at now", "docker run -d img",
                                 "crontab jobs.txt", "eval 'sleep 9 &'", "python - <<EOF\nimport os\nos.fork()\nEOF"])
def test_reviewers_guard_bypasses_are_blocked(cmd):
    assert check_bash({"tool_name": "Bash", "tool_input": {"command": cmd}})


def test_machine_git_config_cannot_change_candidates(tmp_path, monkeypatch):
    """setup #2/#3: global excludes dropped an agent file from the commit; global hooks broke commits."""
    home = tmp_path / "gh"
    (home / ".config" / "git").mkdir(parents=True)
    (home / ".config" / "git" / "ignore").write_text("*.local.py\n")
    hooksd = home / "hooks"
    hooksd.mkdir()
    (hooksd / "pre-commit").write_text("#!/bin/sh\necho 'hook: line too long' >&2\nexit 1\n")
    (hooksd / "pre-commit").chmod(0o755)
    (home / ".gitconfig").write_text(f"[core]\n\thooksPath = {hooksd}\n[commit]\n\tgpgSign = true\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    snap = tmp_path / "snap"
    (snap / "fast").mkdir(parents=True)
    (snap / "solver.py").write_text("x = 1\n")
    (snap / "fast" / "__init__.py").write_text("")
    ws = Workspace(tmp_path / "run")
    root = ws.init(snap)
    wt = ws.add_worktree(2, root)
    (wt / "fast" / "kernel.local.py").write_text("K = 2\n")
    (wt / "solver.py").write_text("from fast.kernel import K\nx = K\n")
    sha = ws.commit(wt, "cand")
    assert sorted(ws.git("show", "--name-only", "--format=", sha).split()) == ["fast/kernel.local.py", "solver.py"]


def test_unusual_file_names(tmp_path):
    """setup #5: spaces, non-ASCII and a leading dash broke reverting and committing."""
    snap = tmp_path / "snap"
    snap.mkdir()
    for n in ("my notes.txt", "modèle.py", "-config.txt", "solve.py"):
        (snap / n).write_text("orig\n")
    ws = Workspace(tmp_path / "run")
    root = ws.init(snap)
    wt = ws.add_worktree(2, root)
    for n in ("my notes.txt", "modèle.py", "-config.txt", "solve.py"):
        (wt / n).write_text("changed\n")
    reverted = ws.enforce_editable(wt, ["solve.py"])
    assert sorted(reverted) == sorted(["my notes.txt", "modèle.py", "-config.txt"])
    for n in ("my notes.txt", "modèle.py", "-config.txt"):
        assert (wt / n).read_text() == "orig\n"
    sha = ws.commit(wt, "c")
    assert ws.git("show", "--name-only", "--format=", sha).split() == ["solve.py"]


def test_alternating_unmeasured_candidates_stop_as_config_error(tmp_path, launcher, monkeypatch):
    """setup #4 / chaos x4: integrity failures alternating with no-change nodes never triggered the stop and the
    report showed no warning although not a single candidate was measured."""
    real = evaluate.prepare_cleanroom

    def broken(spec, *, candidate=None, **kw):
        if candidate is not None:
            raise IntegrityError("candidate is missing protected files: ['data/helper.py'] (…)")
        return real(spec, candidate=candidate, **kw)
    monkeypatch.setattr(evaluate, "prepare_cleanroom", broken)
    values = [2.0, 1.0] * 10          # the implementer writes VALUE=1.0 == baseline -> no change every other time

    class Alt(TE.Agent):
        def __call__(self, call, log_dir):
            if call.role == "implementer" and self.values and self.values[0] == 1.0:
                self.values.popleft()
                from marble.agents import AgentResult
                return AgentResult(role="implementer", ok=True, output={"summary": "nothing to do",
                                                                       "files_changed": [], "self_check": "-"})
            return super().__call__(call, log_dir)
    monkeypatch.setattr(TE.search, "run_agent", Alt(values=values, families=["a", "b", "c"]))
    ctl = TE._ctl(tmp_path, launcher, max_iterations=20, max_no_improve=99, search="greedy")
    ctl.run()
    stop = [e for e in ctl.state.events() if e["type"] == "run_stopped"][-1]["reason"]
    assert stop.startswith("config error: 2 candidates in a row"), stop
    from marble.report import not_a_result
    assert not_a_result(stop, ctl.state.nodes())


def test_probe_flags_an_eval_that_reads_the_original_project(tmp_path):
    """setup #1: an absolute path / editable install made every candidate score the baseline."""
    from marble.launcher import LocalLauncher, Slot
    from marble.probe import probe, static_warnings
    from marble.scaffold import scaffold
    from marble.spec import load_spec
    proj = tmp_path / "proj"                                  # src layout: toy is NOT next to measure.py
    (proj / "src" / "toy").mkdir(parents=True)
    (proj / "src" / "toy" / "__init__.py").write_text("")
    (proj / "src" / "toy" / "model.py").write_text("def score():\n    return 0.5\n")
    (proj / "measure.py").write_text("import json,sys; from toy.model import score\n"
                                     "json.dump({'score': score()}, open(sys.argv[1] + '/s.json', 'w'))\n")
    out, _ = scaffold(proj, tmp_path / "bench", goal="g", eval_cmd=f"{sys.executable} measure.py {{out}}",
                      direction="maximize", editable=["src/toy/model.py"], protected=["measure.py"],
                      score_file="{out}/s.json", score_key="score")
    import yaml
    y = yaml.safe_load((out / "benchmark.yaml").read_text())
    y["env"] = {"PYTHONPATH": str(proj / "src")}             # like `pip install -e .`: imports the ORIGINAL package
    (out / "benchmark.yaml").write_text(yaml.safe_dump(y))
    spec = load_spec(out)
    assert any("absolute path into the source project" in w for w in static_warnings(spec, proj))
    res = probe(spec, launcher=LocalLauncher([Slot("p", cpus=1)]), out_dir=tmp_path / "probe")
    assert res["sensitive"] is False and "does not run the candidate" in res["warnings"][0]
    y["env"] = {"PYTHONPATH": "src"}                         # relative: the clean room's (candidate's) package
    (out / "benchmark.yaml").write_text(yaml.safe_dump(y))
    res = probe(load_spec(out), launcher=LocalLauncher([Slot("p", cpus=1)]), out_dir=tmp_path / "probe2")
    assert res["sensitive"] is True


def _stop(payload, monkeypatch, capsys, fn):
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    fn()
    return json.loads(capsys.readouterr().out)


def test_stop_hook_end_to_end_with_a_real_watcher(h, monkeypatch, capsys):
    """stall #2/#5, watchdog #9, chaos G8: any watcher anywhere satisfied the Stop hook; subagents were never asked."""
    monkeypatch.setenv("MARBLE_HOME", str(h.home))
    h.sleep_file.write_text("20")
    run = h.runs / "live"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", "2", "--budget-usd", "2", "--supervise")
    h.wait(lambda: h.holder(run, "controller"), what="controller")
    payload = {"cwd": str(h.tmp), "session_id": "itest-session"}
    assert _stop(payload, monkeypatch, capsys, hooks.stop_check)["decision"] == "block"
    assert _stop(payload, monkeypatch, capsys, hooks.subagent_stop_check)["decision"] == "block"
    other = h.tmp / "other"
    other.mkdir()
    (other / "x").mkdir()
    h.start("patrol", "--root", str(other), "--watch", "--interval", "30", log="w1.log")
    h.wait(lambda: list((h.home / "watchers").glob("*.json")) if (h.home / "watchers").exists() else None,
           what="watcher registered")
    assert _stop(payload, monkeypatch, capsys, hooks.stop_check)["decision"] == "block"      # wrong root
    h.start("patrol", "--root", str(h.runs), "--watch", "--fix", "--interval", "5", log="w2.log")
    h.wait(lambda: len(list((h.home / "watchers").glob("*.json"))) >= 2, what="second watcher")
    assert _stop(payload, monkeypatch, capsys, hooks.stop_check) == {}
    assert _stop(payload, monkeypatch, capsys, hooks.subagent_stop_check) == {}
