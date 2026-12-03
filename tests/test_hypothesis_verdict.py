"""Hypothesis goals, step 4 (docs/DESIGN-hypothesis.md §7): `marble research from-run` → pre-registered paired
test of the goal-best recipe against its ablated twin on fresh seeds → verdict (issue #2)."""
import json
import sys
import time
from pathlib import Path

import pytest
import yaml

from marble import search
from marble.director import Director
from marble.paired import propose, seeds_needed
from marble.research import Research, ResearchError

from . import test_hypothesis_search as HS

NOISY_EVAL = '''import json, os, random, sys
sys.path.insert(0, os.getcwd())
import mech, train
off = os.environ.get("MECH") == "off"
seed = int(os.environ.get("MARBLE_SEED", "0"))
noise = random.Random(seed * 2 + (1 if off else 0) + hash(os.getcwd()) % 1000).gauss(0, 0.01)
score = 1.0 + train.BONUS + (0.0 if off else mech.contribution()) + noise
json.dump({"score": score}, open(sys.argv[1] + "/score.json", "w"))
'''


def _bench(tmp_path, **kw):
    b = HS.bench(tmp_path, **kw)
    (b / "repo" / "eval.py").write_text(NOISY_EVAL)
    y = yaml.safe_load((b / "benchmark.yaml").read_text())
    y["noise"]["repeats"] = 2
    (b / "benchmark.yaml").write_text(yaml.safe_dump(y))
    return b


def test_seeds_needed_grows_with_noise_and_shrinks_with_delta():
    assert seeds_needed(0.005, 0.05)[0] < seeds_needed(0.02, 0.05)[0] <= seeds_needed(0.02, 0.01)[0]


def test_from_run_to_verdict_end_to_end(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(search, "run_agent", HS.Writer([{"mech.py": "def contribution():\n    return 0.2\n"}]))
    ctl = HS._ctl(tmp_path, launcher, _bench(tmp_path), max_iterations=1)
    ctl.cfg.repeats = 2
    ctl.state.save_config(ctl.cfg)
    best = ctl.run()
    assert best.id == 2 and best.attributed == 1
    assert f"marble research from-run {ctl.dir}" in (ctl.dir / "report.md").read_text()
    rd = tmp_path / "research"
    rec = propose(ctl.dir, rd)
    assert rec["kind"] == "paired_eval" and rec["numbers"]["seeds_per_arm"] >= 2
    r = Research(rd)
    reg = Director(r, agent_fn=lambda *a: None).approve(rec["id"])
    assert reg["prereg"] == "pre-registered"
    assert r.run(rec["id"]) == 0
    out = Path(r.load_plan(rec["id"])["sources"][0]["dir"])
    t0 = time.time()
    while time.time() - t0 < 120:
        res = out / "results.json"
        if res.exists() and not json.loads(res.read_text()).get("partial"):
            break
        time.sleep(0.3)
    rows = json.loads((out / "results.json").read_text())["rows"]
    assert len(rows) == 2 * rec["numbers"]["seeds_per_arm"] and all(x["status"] == "ok" for x in rows)
    verdicts = {f["claim"]: f["verdict"] for f in r.analyze(rec["id"])}
    assert verdicts == {f"{rec['id']}-better": "supported", f"{rec['id']}-delta": "supported"}, verdicts
    rep = r.report()
    assert "| pre-registered |" in rep and "**supported**" in rep


def test_from_run_refuses_without_an_attributed_recipe_or_a_hypothesis(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(search, "run_agent", HS.Writer([{"train.py": "BONUS = 0.3\n"}]))
    ctl = HS._ctl(tmp_path, launcher, HS.bench(tmp_path, contribution=0.0, scaffold="open"), max_iterations=1)
    ctl.run()
    with pytest.raises(ResearchError, match="no candidate passed the attribution gate"):
        propose(ctl.dir, tmp_path / "r1")
    from . import test_explore as TE
    monkeypatch.setattr(search, "run_agent", TE.Agent(values=[2.0], families=["a"]))
    plain = TE._ctl(tmp_path / "p", launcher, max_iterations=1, search="greedy")
    plain.run()
    with pytest.raises(ResearchError, match="no hypothesis contract"):
        propose(plain.dir, tmp_path / "r2")
