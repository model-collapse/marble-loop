"""Variants of the gitignored-protected-files case found by the 2026-12-02 re-review (real code paths)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from marble import evaluate
from marble.agents import AgentResult
from marble.cleanroom import IntegrityError, prepare_cleanroom, protected_manifest
from marble.scaffold import scaffold
from marble.spec import load_spec
from marble.workspace import Workspace, WorkspaceError, roundtrip_check

from .. import test_explore as TE
from .conftest import N_ITERS

pytestmark = pytest.mark.integration


def test_snapshot_changed_during_a_run_is_named_and_stops_the_run(h):
    """V3: `bench init --force` / editing <bench>/repo mid-run made every candidate fail as 'candidate modifies
    protected files', blaming the agent again."""
    run = h.runs / "mid"
    h.sleep_file.write_text("1")
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", str(N_ITERS), "--budget-usd", "2",
            "--supervise")
    h.wait(lambda: any(e.get("type") == "verdict" for e in h.events(run)), timeout=120, what="first candidate")
    ev = h.bench / "repo" / "eval" / "eval.py"
    ev.write_text(ev.read_text() + "\n# edited during the run\n")
    h.sleep_file.write_text("0")
    h.wait(lambda: "run_stopped" in h.types(run) and not h.holder(run, "supervisor"), timeout=180, what="run end")
    stop = [e for e in h.events(run) if e.get("type") == "run_stopped"][-1]["reason"]
    assert stop.startswith("config error") and "benchmark snapshot changed since the run started" in stop, stop
    from marble.runstate import RunState
    errs = [n.error for n in RunState(run).nodes() if n.eval_status == "integrity_error"]
    assert errs and not any("modifies protected files" in e for e in errs)


def test_agents_failing_the_same_way_stop_the_run_early(tmp_path, launcher, monkeypatch):
    """V4: nodes that never reach evaluation (agent failing twice, e.g. expired auth) ran until max_no_improve."""
    class Broken(TE.Agent):
        def __call__(self, call, log_dir):
            if call.role == "implementer":
                return AgentResult(role="implementer", ok=False, error="API Error: 401 authentication_error")
            return super().__call__(call, log_dir)
    monkeypatch.setattr(TE.search, "run_agent", Broken(values=[2.0] * 20, families=["a", "b", "c"]))
    ctl = TE._ctl(tmp_path, launcher, max_iterations=20, max_no_improve=99, search="greedy")
    ctl.run()
    stop = [e for e in ctl.state.events() if e["type"] == "run_stopped"][-1]["reason"]
    assert stop.startswith("config error (suspected): 4 candidates in a row were not measured"), stop
    assert "401" in stop and sum(1 for n in ctl.state.nodes() if n.kind != "root") == 4


def test_every_edit_reverted_as_non_editable_stops_the_run(tmp_path, launcher, monkeypatch):
    """V4: editable globs that miss the code the agents edit: every node ended 'no change' with no warning."""
    class Outside(TE.Agent):
        def __call__(self, call, log_dir):
            if call.role == "implementer":
                (Path(call.cwd) / "eval.py").write_text("# agent edits the wrong file\n")
                return AgentResult(role="implementer", ok=True, output={"summary": "s", "files_changed": ["eval.py"],
                                                                       "self_check": "-"})
            return super().__call__(call, log_dir)
    monkeypatch.setattr(TE.search, "run_agent", Outside(values=[2.0] * 20, families=["a", "b", "c"]))
    ctl = TE._ctl(tmp_path, launcher, max_iterations=20, max_no_improve=99, search="greedy")
    ctl.run()
    stop = [e for e in ctl.state.events() if e["type"] == "run_stopped"][-1]["reason"]
    assert "outside the editable files" in stop, stop


def _snap(tmp_path, files):
    s = tmp_path / "snap"
    for rel, content in files.items():
        (s / rel).parent.mkdir(parents=True, exist_ok=True)
        (s / rel).write_bytes(content)
    return s


def test_non_utf8_file_name_is_a_clear_error(tmp_path):
    s = tmp_path / "snap"
    s.mkdir()
    (s / "ok.py").write_text("x\n")
    bad = os.fsdecode(b"caf\xe9.txt")
    (s / bad).write_text("x\n")
    with pytest.raises(WorkspaceError, match="not valid UTF-8"):
        Workspace(tmp_path / "run").init(s)


def test_symlinked_protected_file_fails_validation_and_bench_init_reports_dropped_links(tmp_path):
    proj = tmp_path / "proj"
    (proj / "eval").mkdir(parents=True)
    (proj / "real_eval.py").write_text("print('score: 1')\n")
    (proj / "solve.py").write_text("x = 1\n")
    (proj / "docs.md").write_text("d\n")
    os.symlink(proj / "docs.md", proj / "docs_link.md")
    out, warnings = scaffold(proj, tmp_path / "bench", goal="g", eval_cmd=f"{sys.executable} real_eval.py",
                             direction="maximize", editable=["solve.py"], protected=["real_eval.py"],
                             score_regex=r"score: ([0-9.]+)")
    assert any("symlink(s) not copied" in w and "docs_link.md" in w for w in warnings)
    spec = load_spec(out)
    (spec.repo / "eval").mkdir(exist_ok=True)
    os.symlink(spec.repo / "real_eval.py", spec.repo / "eval" / "linked.py")   # a hand-made snapshot with a link
    y = yaml.safe_load((out / "benchmark.yaml").read_text())
    y["protected"] = ["real_eval.py", "eval/**"]
    (out / "benchmark.yaml").write_text(yaml.safe_dump(y))
    errors, _ = roundtrip_check(load_spec(out))
    assert any("eval/linked.py is a symlink under a protected/editable path" in e for e in errors)
