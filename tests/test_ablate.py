"""ablate-best: per-change contributions of a run's best solution (synthetic run, deterministic benchmark)."""
import json
import shutil

import pytest

from marble import ablate
from marble.runstate import RunConfig, RunState
from marble.workspace import Workspace

from .conftest import ROOT

BASE = (ROOT / "benchmarks/toy/fit/repo/model.py").read_text()
HEAD, _, _ = BASE.partition("    A = np.stack")
POLY = HEAD + "    c = np.polyfit(x, y, 6)\n    return lambda xs: np.polyval(c, np.asarray(xs))\n"   # body-only change


def _synthetic_run(tmp_path):
    """root (linear) -> #2 (poly6: big gain) -> #3 (#2 + a harmless docstring), best = #3."""
    bench = tmp_path / "fit"
    shutil.copytree(ROOT / "benchmarks/toy/fit", bench)
    run = tmp_path / "run"
    st = RunState(run)
    st.save_config(RunConfig(benchmark=str(bench)))
    ws = Workspace(run)
    root_sha = ws.init(bench / "repo")
    wt = ws.add_worktree(2, root_sha)
    (wt / "model.py").write_text(POLY)
    sha2 = ws.commit(wt, "poly6")
    first, rest = POLY.split("\n", 1)
    (wt / "model.py").write_text('"""Polynomial model (docstring changed only)."""\n' + rest)   # line-1-only change
    sha3 = ws.commit(wt, "docstring")
    ws.remove_worktree(2)
    plan = lambda idea: json.dumps({"hypotheses": [{"id": "h", "family": "f", "idea": idea}], "chosen": "h"})
    for kind, sha, idea, parent in (("root", root_sha, None, None), ("draft", sha2, "degree-6 polynomial", 1),
                                    ("improve", sha3, "add a docstring", 2)):
        n = st.new_node(parent, kind, sha=sha)
        n.status, n.eval_status, n.plan, n.finished = "evaluated", "ok", plan(idea) if idea else None, 1.0
        st.update(n)
    st.set_best(st.get(3))
    return run


def test_split_hunks():
    d = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,2 @@\n-a\n+b\n c\n@@ -10,2 +10,2 @@\n-d\n+e\n f\n"
         "diff --git a/y.py b/y.py\n--- a/y.py\n+++ b/y.py\n@@ -1 +1 @@\n-p\n+q\n")
    h = ablate.split_hunks(d)
    assert [f for f, _ in h] == ["x.py", "x.py", "y.py"] and all(p.startswith("diff --git") for _, p in h)


def test_ablate_steps_attributes_the_gain(tmp_path, launcher):
    run = _synthetic_run(tmp_path)
    res = ablate.ablate(run, launcher, granularity="step", repeats=2, log=lambda s: None)
    by = {c["component"]: c for c in res["components"]}
    poly, doc = by["step2"], by["step3"]
    assert "polynomial" in poly["label"] and "docstring" in doc["label"]
    assert poly["contribution"]["factor"] > 10            # removing poly6 loses >10x in val_mse
    assert doc["contribution"]["within_noise"] or abs(doc["contribution"]["log_effect"]) < 1e-9
    assert poly["standalone"]["factor"] > 10              # poly6 alone on the baseline already gives the gain
    assert res["total"]["factor"] > 10
    assert (run / "ablation").exists() and "contribution" in next((run / "ablation").glob("*/report.md")).read_text()


def test_ablate_hunks_and_entangled(tmp_path, launcher):
    run = _synthetic_run(tmp_path)
    res = ablate.ablate(run, launcher, granularity="hunk", repeats=1, log=lambda s: None)
    assert res["components"] and all(c["without"]["status"] in ("ok", "entangled", "failed") for c in res["components"])


def test_nothing_to_ablate(tmp_path):
    run = _synthetic_run(tmp_path)
    st = RunState(run)
    st.set_best(st.get(1))
    with pytest.raises(ValueError, match="nothing to ablate"):
        ablate.components(run)
