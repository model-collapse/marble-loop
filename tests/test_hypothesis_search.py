"""Hypothesis goals, step 2 (docs/DESIGN-hypothesis.md §5): measured attribution of would-be bests, goal vs open
board, the mechanism tag, out-of-scope lessons, and the planner's hypothesis block (issue #2)."""
import json
import sys
from collections import deque
from pathlib import Path

import pytest
import yaml

from marble import search
from marble.agents import AgentResult
from marble.runstate import RunConfig
from marble.search import Controller

EVAL = '''import json, os, sys
sys.path.insert(0, os.getcwd())
import mech, train
score = 1.0 + train.BONUS + (0.0 if os.environ.get("MECH") == "off" else mech.contribution())
json.dump({"score": score}, open(sys.argv[1] + "/score.json", "w"))
'''


def bench(tmp_path: Path, *, contribution=0.05, scaffold="protected") -> Path:
    b = tmp_path / "bench"
    (b / "repo").mkdir(parents=True)
    (b / "repo" / "eval.py").write_text(EVAL)
    (b / "repo" / "mech.py").write_text(f"def contribution():\n    return {contribution}\n")
    (b / "repo" / "train.py").write_text("BONUS = 0.0\n")
    h = {"statement": "the mechanism improves the score because of the mechanism", "mechanism": ["mech.py"],
         "ablation": {"env": {"MECH": "off"}}, "delta": 0.01, "scaffold": scaffold}
    if scaffold == "open":
        h["scaffold_consent"] = "test: scaffold gains allowed, kept on the open board"
    y = {"schema_version": 1, "name": "hyp", "repo": "repo",
         "editable": ["mech.py"] + (["train.py"] if scaffold == "open" else []), "protected": ["eval.py"],
         "evaluate": {"quick": {"cmd": f"{sys.executable} eval.py {{out}}", "timeout": 30}},
         "score": {"file": "{out}/score.json", "key": "score", "direction": "maximize"},
         "noise": {"repeats": 1, "min_rel_improvement": 0.01}, "hypothesis": h}
    (b / "benchmark.yaml").write_text(yaml.safe_dump(y))
    return b


class Writer:
    """Scripted agents: each implementer call writes the next {file: content} change."""

    def __init__(self, changes):
        self.changes, self.prompts = deque(changes), []

    def __call__(self, call, log_dir):
        self.prompts.append((call.role, call.prompt))
        if call.role == "planner":
            out = {"hypotheses": [{"id": "h1", "family": f"f{len(self.prompts)}", "idea": f"idea {len(self.prompts)}",
                                   "expected_gain": "some"}], "chosen": "h1", "plan": "p", "files": [], "cites": []}
        elif call.role == "implementer":
            for f, content in (self.changes.popleft() if self.changes else {}).items():
                (Path(call.cwd) / f).write_text(content)
            out = {"summary": "s", "files_changed": [], "self_check": "-"}
        elif call.role == "analyst":
            out = {"summary": "s", "bottlenecks": [], "opportunities": []}
        else:
            out = {"title": "a scaffold trick", "change": "c", "outcome": "improved", "cause": "success",
                   "evidence": "e", "key_lesson": "bigger bonus helps", "applies_when": "a", "scope": "s"}
        return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.01)


def _ctl(tmp_path, launcher, b, **cfg):
    c = RunConfig(benchmark=str(b), budget_usd=5.0, analyze=False, confirm_mode=None, repeats=1, lesson_test_every=0,
                  search="greedy", max_no_improve=99, **cfg)
    return Controller(tmp_path / "run", launcher, c, log=lambda s: None)


def test_a_mechanism_gain_is_attributed_and_becomes_the_goal_best(tmp_path, launcher, monkeypatch):
    agent = Writer([{"mech.py": "def contribution():\n    return 0.2\n"}])
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, bench(tmp_path), max_iterations=1)
    best = ctl.run()
    n = ctl.state.get(2)
    assert best.id == 2 and n.attributed == 1 and n.touches_mechanism == 1
    assert n.ablated_score == pytest.approx(1.0) and n.attr_delta == pytest.approx(0.2)
    assert ctl.state.open_best().id == 2
    planner = [p for r, p in agent.prompts if r == "planner"]
    assert "HYPOTHESIS UNDER TEST" in planner[0] and "state how the change tests" in planner[0]
    rep = (ctl.dir / "report.md").read_text()
    assert "## Hypothesis" in rep and "goal best (counts): node #2" in rep and "mechanism worth +20.0%" in rep


def test_a_scaffold_only_gain_goes_to_the_open_board(tmp_path, launcher, monkeypatch):
    """The case: an inert mechanism (labels not reaching the embedding) and gains from the training scaffold."""
    agent = Writer([{"train.py": "BONUS = 0.15\n"}, {"train.py": "BONUS = 0.30\n"}])
    monkeypatch.setattr(search, "run_agent", agent)
    ctl = _ctl(tmp_path, launcher, bench(tmp_path, contribution=0.0, scaffold="open"), max_iterations=2)
    best = ctl.run()
    assert best.id == 1, "the goal's best must stay the baseline: no gain depends on the mechanism"
    nodes = ctl.state.nodes()
    assert [n.attributed for n in nodes[1:]] == [0, 0] and [n.touches_mechanism for n in nodes[1:]] == [0, 0]
    assert ctl.state.open_best().id == 3 and ctl.state.open_best().score == pytest.approx(1.30)
    rep = (ctl.dir / "report.md").read_text()
    assert "no attributed candidate yet" in rep and "open board best (does NOT count for the hypothesis): node #3" in rep
    titles = [l["title"] for l in ctl.lessons.all()]
    assert titles and all(t.startswith("[OUT OF SCOPE") for t in titles)
    verdicts = [e.get("verdict", "") for e in ctl.state.events() if e["type"] == "verdict"]
    assert any("open board only" in v for v in verdicts)


def test_runs_without_a_hypothesis_are_unchanged(tmp_path, launcher, monkeypatch):
    from . import test_explore as TE
    monkeypatch.setattr(search, "run_agent", TE.Agent(values=[2.0], families=["a"]))
    ctl = TE._ctl(tmp_path, launcher, max_iterations=1, search="greedy")
    best = ctl.run()
    assert best.id == 2 and best.attributed is None and not any(
        e["type"] == "attribution" for e in ctl.state.events())
    assert "## Hypothesis" not in (ctl.dir / "report.md").read_text()
