"""Hypothesis contracts, step 1 of docs/DESIGN-hypothesis.md: parsing, static validation, the protected ablation
switch, the baseline's own Δ, and `bench init --hypothesis …` (issue #2)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from marble.launcher import LocalLauncher, Slot
from marble.probe import ablation_check
from marble.spec import SpecError, load_spec, validate_spec

EVAL = '''import json, os, sys
sys.path.insert(0, os.getcwd())
import mech
score = 1.0 + (0.0 if os.environ.get("MECH") == "off" else mech.contribution())
if os.environ.get("MECH") == "off" and os.environ.get("BREAK_OFF"):
    sys.exit(4)
json.dump({"score": score}, open(sys.argv[1] + "/score.json", "w"))
'''


def bench(tmp_path: Path, hypothesis: dict | None, *, mech="def contribution():\n    return 0.05\n",
          editable=("mech.py",), extra_files=None) -> Path:
    b = tmp_path / "bench"
    (b / "repo").mkdir(parents=True)
    (b / "repo" / "eval.py").write_text(EVAL)
    (b / "repo" / "mech.py").write_text(mech)
    (b / "repo" / "train.py").write_text("EPOCHS = 1\n")
    for k, v in (extra_files or {}).items():
        (b / "repo" / k).write_text(v)
    y = {"schema_version": 1, "name": "hyp", "repo": "repo", "editable": list(editable), "protected": ["eval.py"],
         "evaluate": {"quick": {"cmd": f"{sys.executable} eval.py {{out}}", "timeout": 30}},
         "score": {"file": "{out}/score.json", "key": "score", "direction": "maximize"},
         "noise": {"repeats": 1, "min_rel_improvement": 0.01}}
    if hypothesis is not None:
        y["hypothesis"] = hypothesis
    (b / "benchmark.yaml").write_text(yaml.safe_dump(y))
    return b


H = {"statement": "the mechanism improves the score because of the mechanism", "mechanism": ["mech.py"],
     "ablation": {"env": {"MECH": "off"}}, "delta": 0.01}


def test_good_contract_parses_and_validates(tmp_path):
    spec = load_spec(bench(tmp_path, H))
    assert spec.hypothesis.ablation_env == {"MECH": "off"} and spec.hypothesis.scaffold == "protected"
    assert not [w for w in validate_spec(spec) if "hypothesis" in w or "scaffold" in w]


@pytest.mark.parametrize("change,msg", [
    ({"statement": ""}, "statement"), ({"mechanism": []}, "mechanism"), ({"ablation": {"env": {}}}, "ablation.env"),
    ({"delta": 2}, "between 0 and 1"), ({"delta": "x"}, "delta must be a number"),
    ({"scaffold": "open"}, "scaffold_consent"), ({"ablation": {"env": {"MECH": "off"}, "mode": "nope"}}, "not an eval mode")])
def test_contract_errors(tmp_path, change, msg):
    with pytest.raises(SpecError, match=msg):
        load_spec(bench(tmp_path, {**H, **change}))


def test_protected_scaffold_means_only_the_mechanism_is_editable(tmp_path):
    """The case: the scaffold (scripts/train.py etc.) was editable via a 'Recommended' default."""
    spec = load_spec(bench(tmp_path, H, editable=("mech.py", "train.py")))
    with pytest.raises(SpecError, match="editable files must be the mechanism"):
        validate_spec(spec)
    spec = load_spec(bench(tmp_path / "o", {**H, "scaffold": "open", "scaffold_consent": "user accepts scaffold gains"},
                           editable=("mech.py", "train.py")))
    assert any("open board" in w for w in validate_spec(spec))


def test_mechanism_must_be_editable(tmp_path):
    spec = load_spec(bench(tmp_path, {**H, "mechanism": ["train.py"]}, editable=("mech.py",)))
    with pytest.raises(SpecError, match="mechanism files must be editable"):
        validate_spec(spec)


def test_the_switch_must_be_read_by_protected_code_only(tmp_path):
    spec = load_spec(bench(tmp_path, H, mech='import os\ndef contribution():\n    return 0 if os.environ.get("MECH") else 0.05\n'))
    with pytest.raises(SpecError, match="read by editable code"):
        validate_spec(spec)
    spec = load_spec(bench(tmp_path / "n", {**H, "ablation": {"env": {"NOBODY_READS_THIS": "1"}}}))
    with pytest.raises(SpecError, match="nothing protected reads"):
        validate_spec(spec)


def _launcher():
    return LocalLauncher([Slot("t", cpus=1)])


def test_ablation_check_reports_the_baselines_own_delta(tmp_path):
    spec = load_spec(bench(tmp_path, H))
    r = ablation_check(spec, launcher=_launcher(), out_dir=tmp_path / "ab")
    assert not r["errors"] and r["delta"] == pytest.approx(0.05) and not r["notes"]
    inert = load_spec(bench(tmp_path / "i", H, mech="def contribution():\n    return 0.0\n"))
    r = ablation_check(inert, launcher=_launcher(), out_dir=tmp_path / "ab2")
    assert r["delta"] == pytest.approx(0.0) and "inert" in r["notes"][0]


def test_ablation_that_breaks_the_evaluation_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("BREAK_OFF", "1")
    spec = load_spec(bench(tmp_path, H))
    r = ablation_check(spec, launcher=_launcher(), out_dir=tmp_path / "ab")
    assert r["errors"] and "switched off" in r["errors"][0]


def test_bench_init_and_validate_with_a_hypothesis(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "eval.py").write_text(EVAL)
    (proj / "mech.py").write_text("def contribution():\n    return 0.05\n")
    marble = [sys.executable, "-m", "marble.cli"]
    r = subprocess.run(marble + ["bench", "init", str(proj), "--out", str(tmp_path / "b"), "--goal", "g",
                                 "--eval-cmd", f"{sys.executable} eval.py {{out}}", "--score-file", "{out}/score.json",
                                 "--direction", "maximize", "--editable", "mech.py", "--protected", "eval.py",
                                 "--hypothesis", "mech helps because of mech", "--mechanism", "mech.py",
                                 "--ablation-env", "MECH=off", "--delta", "0.01"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    y = yaml.safe_load((tmp_path / "b" / "benchmark.yaml").read_text())
    assert y["hypothesis"]["ablation"] == {"env": {"MECH": "off"}} and y["hypothesis"]["scaffold"] == "protected"
    r = subprocess.run(marble + ["bench", "validate", str(tmp_path / "b"), "--probe"], capture_output=True, text=True,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "without:" in r.stdout and "Δ = +5.00%" in r.stdout
    r = subprocess.run(marble + ["bench", "init", str(proj), "--out", str(tmp_path / "c"), "--goal", "g",
                                 "--eval-cmd", "x", "--score-file", "{out}/s.json", "--direction", "maximize",
                                 "--editable", "mech.py", "--hypothesis", "h"], capture_output=True, text=True)
    assert r.returncode != 0 and "--mechanism GLOB" in r.stderr
