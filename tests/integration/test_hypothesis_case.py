"""Step 5 of docs/DESIGN-hypothesis.md: the goal-drift case (cases/2026-12-02-goal-drift-research-values) replayed with
real processes — a hypothesis campaign whose cheap wins all come from the training scaffold — plus the mechanism and
sabotage paths. Scripted agents (tests/integration/case_agents.py), fake `claude`, zero cost."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from .conftest import ROOT

pytestmark = pytest.mark.integration

EVAL = '''import json, os, random, sys
sys.path.insert(0, os.getcwd())
import train
from losses import labels
off = os.environ.get("ARG_LABELS") == "off"
seed = int(os.environ.get("MARBLE_SEED", "0"))
score = 0.415 + train.BONUS + (0.0 if off else labels.contribution()) + random.Random(seed).gauss(0, 0.0005)
json.dump({"ndcg": score}, open(sys.argv[1] + "/score.json", "w"))
'''


def case_bench(tmp: Path) -> Path:
    """argemb-shaped: protected eval honouring ARG_LABELS=off, an inert label mechanism, an open scaffold."""
    b = tmp / "argemb"
    (b / "repo" / "eval").mkdir(parents=True)
    (b / "repo" / "losses").mkdir()
    (b / "repo" / "eval" / "eval.py").write_text(EVAL)
    (b / "repo" / "losses" / "__init__.py").write_text("")
    (b / "repo" / "losses" / "labels.py").write_text("WEIGHT = 0.0\n\ndef contribution():\n    return WEIGHT\n")
    (b / "repo" / "train.py").write_text("BONUS = 0.0\n")
    y = {"schema_version": 1, "name": "argemb-mini", "repo": "repo", "editable": ["losses/**", "train.py"],
         "protected": ["eval/**"],
         "evaluate": {"quick": {"cmd": f"{sys.executable} eval/eval.py {{out}}", "timeout": 60}},
         "score": {"file": "{out}/score.json", "key": "ndcg", "direction": "maximize"},
         "noise": {"repeats": 1, "min_rel_improvement": 0.01},
         "hypothesis": {"statement": "argument-label supervision improves nDCG@10 because of the labels",
                        "mechanism": ["losses/**"], "ablation": {"env": {"ARG_LABELS": "off"}}, "delta": 0.01,
                        "scaffold": "open", "scaffold_consent": "case replay: the original contract widened the scope"}}
    (b / "benchmark.yaml").write_text(yaml.safe_dump(y))
    return b


def _env(h, agent: str) -> dict:
    return h.env(MARBLE_FAKE_AGENT=f"tests.integration.case_agents:{agent}", PYTHONPATH=str(ROOT))


def test_goal_drift_case_replayed_as_a_hypothesis_campaign(h):
    bench = case_bench(h.tmp)
    r = h.run("bench", "validate", str(bench), "--probe")
    assert r.returncode == 0 and "inert" in (r.stdout + r.stderr), r.stdout + r.stderr
    script = h.tmp / "launch.py"
    script.write_text(f'''
from pathlib import Path
from marble import campaign
from marble.runstate import RunConfig
base = RunConfig(benchmark={str(bench)!r}, budget_usd=4.0, max_iterations=4, max_no_improve=99, search="greedy",
                 lesson_test_every=0)
slots = [{{"name": "c0", "launcher": "local", "gpus": [], "cpus": 1}},
         {{"name": "c1", "launcher": "local", "gpus": [], "cpus": 1}}]
campaign.create(Path({str(bench)!r}), Path({str(h.runs / "camp")!r}), trees=2, base=base, slots=slots)
campaign.start(Path({str(h.runs / "camp")!r}))
''')
    assert subprocess.run([sys.executable, str(script)], cwd=h.tmp, env=_env(h, "cheap_path"), timeout=60).returncode == 0
    camp = h.runs / "camp"
    trees = [camp / "trees" / "t0", camp / "trees" / "t1"]
    h.wait(lambda: all("run_stopped" in h.types(t) and not h.holder(t, "supervisor") for t in trees),
           timeout=300, what="both trees ended")
    from marble.runstate import RunState
    for t in trees:
        st = RunState(t)
        assert st.best().id == 1, "the goal board must stay at the baseline: no gain depends on the labels"
        ob = st.open_best()
        # the cheap wins are kept on the open board; they do not stack, since search expands the goal best (baseline)
        assert ob is not None and ob.id > 1 and ob.score > st.get(1).score * 1.05, "cheap wins kept on the open board"
        assert any(e["type"] == "drift" and "did not touch the mechanism" in e["reason"] for e in st.events())
        rep = (t / "report.md").read_text()
        assert "no attributed candidate yet" in rep and "does NOT count for the hypothesis" in rep
    res = h.patrol()
    st = {Path(x["path"]).name: x for x in res["tasks"] if x["kind"] == "run"}
    assert st["t0"]["state"] == "drifted" and st["t0"]["needs_human"]
    pool = json.loads(subprocess.run([sys.executable, "-c", f"""
import json, sqlite3
db = sqlite3.connect({str(camp / 'lessons.sqlite')!r})
print(json.dumps([r[0] for r in db.execute('SELECT title FROM lessons')]))"""], capture_output=True, text=True).stdout)
    assert pool and all(t.startswith("[OUT OF SCOPE") for t in pool), pool
    fin = [c[-1] for c in h.claude_calls() if "campaign finished" in c[-1]]
    assert len(fin) == 1 and "drifted" in fin[0], fin
    r = h.run("research", "from-run", str(trees[0]), "--dir", str(h.tmp / "rq"))
    assert r.returncode == 2 and "no candidate passed the attribution gate" in r.stderr


def _single(h, agent, iters=2):
    bench = case_bench(h.tmp)
    run = h.runs / agent
    p = subprocess.Popen([sys.executable, "-m", "marble.cli", "run", "start", str(bench), "--out", str(run),
                          "--max-iters", str(iters), "--budget-usd", "2", "--supervise"], cwd=h.tmp,
                         env=_env(h, agent), stdout=open(h.tmp / f"{agent}.log", "ab"), stderr=subprocess.STDOUT)
    h.procs.append(p)
    assert p.wait(timeout=240) == 0
    return run


def test_mechanism_path_is_attributed_and_from_run_proposes_the_verdict(h):
    run = _single(h, "mechanism_path")
    from marble.runstate import RunState
    best = RunState(run).best()
    assert best.id > 1 and best.attributed == 1 and best.touches_mechanism == 1
    r = h.run("research", "from-run", str(run), "--dir", str(h.tmp / "rq"))
    assert r.returncode == 0 and "paired test" in r.stdout, r.stdout + r.stderr


def test_sabotaged_ablation_is_not_attributed(h):
    """A candidate that makes the 'mechanism off' run worse (here: the scaffold reads the switch) must not count."""
    run = _single(h, "sabotage", iters=1)
    from marble.inspector import IncidentLog
    from marble.runstate import RunState
    st = RunState(run)
    n = st.get(2)
    assert n.score > st.get(1).score and n.attributed == 0, (n.score, n.attributed)
    assert st.best().id == 1
    assert any(i["kind"] == "ablation_tamper" for i in IncidentLog(run).all())
