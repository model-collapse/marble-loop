"""Regression tests for cases/2026-12-01-gitignored-protected-files: a tracked file matching an unanchored
.gitignore pattern vanished from every candidate, 38/39 candidates failed integrity silently, the campaign
ended as 'best = baseline', and nobody was woken."""
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from marble import evaluate, hooks, patrol as P, wake
from marble.cleanroom import IntegrityError, check_candidate, prepare_cleanroom, protected_manifest
from marble.report import build_report, not_a_result
from marble.runstate import RunConfig, RunState
from marble.scaffold import scaffold
from marble.search import Controller
from marble.spec import load_spec
from marble.workspace import Workspace, roundtrip_check

from . import test_explore as TE

MEASURE = 'import json,sys; json.dump({"score":1.0,"correct":True},open(sys.argv[1]+"/score.json","w"))\n'


def project(tmp: Path, gitignore="data/\n", attributes: str | None = None) -> Path:
    P_ = tmp / "proj"
    (P_ / "pkg" / "data").mkdir(parents=True)
    (P_ / "data").mkdir()
    (P_ / "lib").mkdir()
    (P_ / ".gitignore").write_text(gitignore)
    (P_ / "pkg/data/helper.py").write_text("def helper(): return 1\n")
    (P_ / "pkg/solve.py").write_text("from pkg.data.helper import helper\nprint(1)\n")
    (P_ / "lib/__init__.py").write_text("")
    (P_ / "notes.txt").write_text("line one\nline two\n")
    (P_ / "measure.py").write_text(MEASURE)
    (P_ / "data/big.txt").write_text("raw\n")
    if attributes:
        (P_ / ".gitattributes").write_text(attributes)
    g = lambda *a: subprocess.run(a, cwd=P_, check=True, capture_output=True)
    g("git", "init", "-q")
    g("git", "add", "-A")
    g("git", "add", "-f", "pkg/data/helper.py")          # tracked although it matches 'data/'
    g("git", "-c", "user.name=r", "-c", "user.email=r@r", "commit", "-qm", "init")
    return P_


def bench(tmp: Path, **kw) -> object:
    out, _ = scaffold(project(tmp, **kw), tmp / "bench", goal="repro", eval_cmd="python measure.py {out}",
                      direction="maximize", editable=["pkg/solve.py", "lib/**"],
                      protected=["pkg/data/**", "measure.py"], score_file="{out}/score.json", score_key="score",
                      correctness_key="correct")
    return load_spec(out)


def test_run_repo_keeps_tracked_ignored_files_and_candidates_pass(tmp_path):
    spec = bench(tmp_path)
    assert "pkg/data/helper.py" in (spec.repo / "pkg/data/helper.py").relative_to(spec.repo).as_posix()
    ws = Workspace(tmp_path / "run")
    root = ws.init(spec.repo)
    assert "pkg/data/helper.py" in ws.git("ls-files").split()
    wt = ws.add_worktree(2, root)
    (wt / "pkg/solve.py").write_text((wt / "pkg/solve.py").read_text() + "print(2)\n")
    (wt / "lib/data").mkdir()
    (wt / "lib/data/tables.py").write_text("X = 1\n")               # new editable file under an ignored path
    (wt / "lib/__pycache__").mkdir()
    (wt / "lib/__pycache__/t.pyc").write_bytes(b"x")
    sha = ws.commit(wt, "cand")
    assert sorted(ws.git("show", "--name-only", "--format=", sha).split()) == ["lib/data/tables.py", "pkg/solve.py"]
    cand = ws.export(sha, tmp_path / "cand")
    prepare_cleanroom(spec, candidate=cand, dest=tmp_path / "room", manifest=protected_manifest(spec))


def test_gitattributes_cannot_change_or_drop_files(tmp_path):
    spec = bench(tmp_path, attributes="* text eol=crlf\nnotes.txt export-ignore\n")
    errors, warnings = roundtrip_check(spec)
    assert errors == []
    ws = Workspace(tmp_path / "run")
    root = ws.export(ws.init(spec.repo), tmp_path / "root")
    assert (root / "notes.txt").read_bytes() == (spec.repo / "notes.txt").read_bytes()


def test_validate_warns_about_broad_ignore_patterns(tmp_path):
    errors, warnings = roundtrip_check(bench(tmp_path))
    assert not errors
    assert any("pkg/data/helper.py (.gitignore:1 'data/')" in w and "anchor it" in w for w in warnings)


def test_integrity_messages_distinguish_missing_modified_added(tmp_path):
    spec = bench(tmp_path)
    c = tmp_path / "c"
    shutil.copytree(spec.repo, c)
    (c / "pkg/data/helper.py").unlink()
    with pytest.raises(IntegrityError, match="missing protected files.*bench validate"):
        check_candidate(spec, c)
    shutil.rmtree(c)
    shutil.copytree(spec.repo, c)
    (c / "pkg/data/helper.py").write_text("tampered\n")
    with pytest.raises(IntegrityError, match="modifies protected files"):
        check_candidate(spec, c)
    (c / "pkg/data/helper.py").write_text((spec.repo / "pkg/data/helper.py").read_text())
    (c / "pkg/data/new.py").write_text("x\n")
    with pytest.raises(IntegrityError, match="adds files under protected paths"):
        check_candidate(spec, c)


def test_systematic_integrity_failure_stops_the_run_as_config_error(tmp_path, launcher, monkeypatch):
    real = evaluate.prepare_cleanroom

    def broken(spec, *, candidate=None, **kw):     # what the old workspace did: candidates lack a protected file
        if candidate is not None:
            raise IntegrityError("candidate is missing protected files: ['data/helper.py'] (…)")
        return real(spec, candidate=candidate, **kw)
    monkeypatch.setattr(evaluate, "prepare_cleanroom", broken)
    agent = TE.Agent(values=[2.0] * 10, families=["a", "b", "c", "d"])
    monkeypatch.setattr(TE.search, "run_agent", agent)
    ctl = TE._ctl(tmp_path, launcher, max_iterations=8, max_no_improve=3, search="greedy")
    ctl.run()
    stop = [e for e in ctl.state.events() if e["type"] == "run_stopped"][-1]["reason"]
    assert stop.startswith("config error: 2 candidates in a row") and "data/helper.py" in stop
    assert sum(1 for n in ctl.state.nodes() if n.kind != "root") == 2          # stopped early, money saved
    assert any(i["kind"] == "config_error" for i in ctl.incidents.all())
    rep = build_report(ctl.dir)
    assert "NOT A SEARCH RESULT" in rep and "does not mean the ideas failed" in rep


def test_failure_dominated_run_is_not_a_result():
    from marble.runstate import Node
    nodes = [Node(id=1, parent=None, sha="a", kind="root", finished=1.0)] + [
        Node(id=i, parent=1, sha=str(i), kind="improve", status="evaluated", eval_status="integrity_error", finished=1.0)
        for i in range(2, 6)] + [Node(id=6, parent=1, sha="6", kind="improve", status="evaluated", eval_status="ok",
                                      finished=1.0)]
    assert "only 1/5 candidates were measured" in not_a_result("no progress in 6 iterations", nodes)
    assert not_a_result("no progress", nodes[:1] + nodes[-1:]) is None


def test_patrol_flags_failed_setup_until_acknowledged(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "marble_processes", lambda: [])
    d = tmp_path / "runs" / "r"
    d.mkdir(parents=True)
    RunState(d).save_config(RunConfig(benchmark="x"))
    (d / "events.jsonl").write_text(json.dumps({"t": 1, "type": "node_created", "node": 2}) + "\n"
                                    + json.dumps({"t": 2, "type": "run_stopped", "reason": "config error: 2 …"}) + "\n")
    res = P.patrol(tmp_path / "runs")
    assert [t["state"] for t in res["tasks"]] == ["failed_setup"] and res["needs_human"]
    P.ack(d, "seen it")
    res = P.patrol(tmp_path / "runs")
    assert not res["needs_human"] and "(acknowledged)" in res["tasks"][0]["detail"]


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    log = tmp_path / "claude_calls.jsonl"
    exe = tmp_path / "claude"
    exe.write_text(f"#!{sys.executable}\nimport json,sys\nopen({str(log)!r},'a').write(json.dumps(sys.argv[1:])+'\\n')\n"
                   "print('bg-session-123')\n")
    exe.chmod(0o755)
    monkeypatch.setenv("MARBLE_CLAUDE", str(exe))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "sess-abc")
    monkeypatch.delenv("MARBLE_FAKE_AGENT", raising=False)
    calls = lambda: [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    return calls


def test_wake_resumes_the_recorded_session_once(tmp_path, monkeypatch, fake_claude):
    monkeypatch.setenv("MARBLE_WAKE", "resume")
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    assert wake.record(run)["session_id"] == "sess-abc"
    e = wake.notify(run, "run finished", "stop reason: config error")
    assert e["rc"] == 0 and wake.notify(run, "run finished", "stop reason: config error") is None   # once
    (args,) = fake_claude()
    assert args[:3] == ["--bg", "--resume", "sess-abc"] and "config error" in args[3] and "Do not start new runs" in args[3]
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID")
    assert wake.record(run)["session_id"] == "sess-abc"             # a restart without a session keeps the record


def test_wake_owner_and_modes(tmp_path, monkeypatch, fake_claude):
    camp = tmp_path / "camp"
    tree = camp / "trees" / "t0"
    tree.mkdir(parents=True)
    RunState(tree).save_config(RunConfig(benchmark="x", campaign_dir=str(camp)))
    assert wake.owner(tree) == camp.resolve()
    exp = tmp_path / "exp"
    (exp / "runs" / "c1").mkdir(parents=True)
    (exp / "experiment.yaml").write_text("name: e\n")
    assert wake.owner(exp / "runs" / "c1") == exp.resolve()
    monkeypatch.setenv("MARBLE_WAKE", "fresh")
    wake.record(exp)
    wake.notify(exp / "runs" / "c1", "experiment finished", "6 runs")
    assert fake_claude()[-1][0] == "--bg" and "--resume" not in fake_claude()[-1]
    monkeypatch.setenv("MARBLE_WAKE", "off")
    wake.record(camp)
    assert wake.notify(tree, "campaign finished", "x") is None


def _stop(payload, monkeypatch, capsys, fn=None):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    (fn or hooks.stop_check)()
    return json.loads(capsys.readouterr().out)


def _watcher(home: Path, roots):
    import psutil
    me = psutil.Process()
    (home / "watchers").mkdir(parents=True, exist_ok=True)
    (home / "watchers" / f"{me.pid}.json").write_text(json.dumps(
        {"pid": me.pid, "create_time": me.create_time(), "uid": __import__("os").getuid(),
         "roots": [str(Path(r).resolve()) for r in roots]}))


def test_stop_hook_requires_a_covering_watcher(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("MARBLE_HOME", str(home))
    root = (tmp_path / "runs").resolve()
    target = root / "argemb-c1" / "trees" / "t0"
    procs = [{"pid": 1, "role": "supervisor", "target": str(target), "cmdline": "x"}]
    monkeypatch.setattr(P, "marble_processes", lambda: procs)
    out = _stop({"cwd": str(tmp_path)}, monkeypatch, capsys)
    assert out["decision"] == "block" and f"--root {root}" in out["reason"] and "run_in_background" in out["reason"]
    assert _stop({"cwd": str(tmp_path), "stop_hook_active": True}, monkeypatch, capsys) == {}
    _watcher(home, [tmp_path / "elsewhere"])                       # a watcher on another root does not count
    assert _stop({"cwd": str(tmp_path)}, monkeypatch, capsys)["decision"] == "block"
    _watcher(home, [root])
    assert _stop({"cwd": str(tmp_path)}, monkeypatch, capsys) == {}
    sub = _stop({"cwd": str(tmp_path)}, monkeypatch, capsys, fn=hooks.subagent_stop_check)
    assert sub == {}                                               # covered: the subagent may finish


def test_stop_hook_sees_registered_tasks_outside_runs(tmp_path, monkeypatch, capsys):
    from marble import runlock, wake
    home = tmp_path / "home"
    monkeypatch.setenv("MARBLE_HOME", str(home))
    monkeypatch.setattr(P, "marble_processes", lambda: [])
    exp = tmp_path / "elsewhere" / "exp"
    exp.mkdir(parents=True)
    wake.register_task(exp, "experiment", "sess-1")
    with runlock.hold(exp, "driver"):
        out = _stop({"cwd": str(tmp_path), "session_id": "sess-1"}, monkeypatch, capsys)
        assert out["decision"] == "block" and str(exp.parent) in out["reason"]
        sub = _stop({"cwd": str(tmp_path), "session_id": "sess-1"}, monkeypatch, capsys, fn=hooks.subagent_stop_check)
        assert sub["decision"] == "block" and "Do not wait" in sub["reason"]
    assert _stop({"cwd": str(tmp_path), "session_id": "sess-1"}, monkeypatch, capsys) == {}   # driver gone
