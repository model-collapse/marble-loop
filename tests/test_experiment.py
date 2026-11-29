"""Ablation harness: matrix, dry run, parallel execution with fake agents, aggregation."""
import json
import os
import shutil
import subprocess

import yaml

from marble import experiment

from .conftest import PY, ROOT


def _exp(tmp_path):
    bench = tmp_path / "fit"
    shutil.copytree(ROOT / "benchmarks/toy/fit", bench)
    exp = {"name": "t", "benchmarks": [str(bench)], "seeds": [0, 1],
           "per_run": {"budget_usd": 1.0, "hours": 0.2, "max_iterations": 1, "inspector": "rule", "analyze": False},
           "variants": {"full": {}, "greedy": {"search": "greedy"}, "no_lessons": {"lessons": False}},
           "slots": [{"name": f"cpu{k}", "launcher": "local", "gpus": [], "cpus": 2} for k in range(3)]}
    p = tmp_path / "exp.yaml"
    p.write_text(yaml.safe_dump(exp))
    return p


def test_dry_run_counts_cost(tmp_path):
    p = experiment.plan(_exp(tmp_path))
    assert p["runs"] == 6 and p["max_cost_usd"] == 6.0


def test_unknown_variant_setting_rejected(tmp_path):
    import pytest
    from marble.spec import SpecError
    path = _exp(tmp_path)
    d = yaml.safe_load(path.read_text())
    d["variants"]["bad"] = {"no_such_knob": 1}
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(SpecError, match="unknown settings"):
        experiment.load(path)


def test_experiment_runs_matrix_and_aggregates(tmp_path):
    poly = "import numpy as np\n\ndef fit(x, y):\n    c = np.polyfit(x, y, 6)\n    return lambda xs: np.polyval(c, np.asarray(xs))\n"
    env = dict(os.environ, PYTHONPATH=str(ROOT), MARBLE_FAKE_AGENT="tests.fakes:subprocess_agent",
               MARBLE_FAKE_CODES=json.dumps([poly]), MARBLE_FAKE_TARGET="model.py")
    out = tmp_path / "out"
    r = subprocess.run([PY, "-m", "marble.cli", "experiment", "run", str(_exp(tmp_path)), "--out", str(out)],
                       env=env, capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads((out / "results.json").read_text())
    assert len(res["rows"]) == 6
    assert set(res["by_variant"]) == {"full", "greedy", "no_lessons"}
    assert all(row["improvement"] > 1.0 for row in res["rows"])       # log-improvement of poly6 over a line
    nl = json.loads((out / "runs" / "fit--no_lessons--s0" / "config.json").read_text())
    assert nl["lessons"] is False
    assert "median improvement" in (out / "report.md").read_text()
