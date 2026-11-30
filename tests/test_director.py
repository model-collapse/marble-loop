"""Research layer R3: the Research Director (LLM proposes, deterministic code validates, human approves)."""
import json

import pytest
import yaml

from marble.agents import AgentResult
from marble.director import Director, runconfig_doc, unverified_numbers
from marble.research import Research, ResearchError

from .test_research import make_results


def rows(variant, values, bench, cost=5.0):
    return [{"benchmark": bench, "variant": variant, "seed": f"s{i}", "improvement": v, "at": {"10": v},
             "cost_usd": cost} for i, v in enumerate(values)]


class FakeDirector:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def __call__(self, call, log_dir):
        self.calls.append(call)
        return AgentResult(role="director", ok=True, output=self.outputs.pop(0), cost_usd=0.3)


GOOD = {"id": "Fixes More Seeds", "rationale": "decides FIXES-better", "smallest_effect_of_interest": 0.3,
        "benchmarks": ["b1", "b2"], "seeds": 4, "per_run": {"budget_usd": 5, "hours": 3, "max_iterations": 25},
        "variants": {"fixes": {"family_ledger": True}}, "controls": [{"experiment": "old"}],
        "claims": [{"id": "FIXES-better", "text": "fixes beat greedy",
                    "compare": {"a": "fixes", "b": "old.greedy"}, "rule": {"type": "superiority"}}],
        "pilot_experiments": ["old"]}
BAD = {"id": "bad", "rationale": "r", "smallest_effect_of_interest": 0.3, "benchmarks": ["elsewhere"], "seeds": 2,
       "per_run": {"budget_usd": 5, "benchmark": "x"}, "variants": {"v": {"no_such_field": 1}},
       "claims": [{"id": "C", "text": "t", "compare": {"a": "v", "b": "ghost"}, "rule": {"type": "superiority"}}]}


@pytest.fixture
def research(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for b in ("b1", "b2"):
        (tmp_path / b).mkdir()
        (tmp_path / b / "benchmark.yaml").write_text(yaml.safe_dump(
            {"name": b, "score": {"key": "speedup", "direction": "maximize"}}))
    make_results(tmp_path / "old", rows("greedy", [1.0, 1.6, 0.4, 1.2], "b1") + rows("greedy", [3.0, 2.2, 3.8, 3.1], "b2"))
    r = Research.new(tmp_path / "q", "do the fixes help?")
    r.set_scope(benchmarks=["b1", "b2"], budget_usd=60)
    pf = tmp_path / "old.yaml"
    pf.write_text(yaml.safe_dump({"id": "old", "sources": [{"dir": "old"}], "claims": [
        {"id": "X", "text": "x", "compare": {"a": "greedy", "b": "greedy"}, "rule": {"type": "threshold", "fail_below": -1}}]}))
    r.register(pf, post_hoc=True)
    r.analyze("old")
    return r


def test_runconfig_vocabulary_lists_policy_fields():
    doc = runconfig_doc()
    assert "- search = " in doc and "family_ledger" in doc and "- benchmark" not in doc


def test_propose_validates_and_materialises(research):
    fake = FakeDirector([{"assessment": "a", "new_claims": [{"id": "FIXES-better", "text": "fixes beat greedy"}],
                          "proposals": [GOOD, BAD], "needs": ["a GPU benchmark with headroom"], "stop": False}])
    d = Director(research, agent_fn=fake)
    out = d.propose()
    good, bad = out["proposals"]
    assert good["id"] == "fixes-more-seeds" and good["status"] == "proposed" and not good["errors"]
    assert good["numbers"]["runs"] == 8 and good["numbers"]["cost_usd"] == 40
    assert good["proposal"]["per_run"]["wall_hours"] == 3                     # 'hours' alias normalised
    assert any(w.startswith("underpowered") for w in good["warnings"]) and good["numbers"]["seeds_needed"] > 4
    plan = yaml.safe_load((d.dir / good["id"] / "plan.yaml").read_text())
    assert plan["sources"][1] == {"dir": "old", "prefix": "old.", "historical": True}
    spec = yaml.safe_load((d.dir / good["id"] / "experiment.yaml").read_text())
    assert spec["seeds"] == [0, 1, 2, 3] and len(spec["benchmarks"]) == 2
    assert bad["status"] == "invalid"
    errs = " ".join(bad["errors"])
    assert "not in the scope allowlist" in errs and "per_run.benchmark" in errs and "no_such_field" in errs
    assert "'ghost'" in errs
    assert "FIXES-better" in {c["id"] for c in research.status()["claims"]}
    prompt = fake.calls[0].prompt
    assert "do the fixes help?" in prompt and "b1: b1 (speedup, maximize)" in prompt and "remaining 60.00" in prompt


def test_approve_preregisters_and_counts_budget(research):
    d = Director(research, agent_fn=FakeDirector([{"assessment": "a", "proposals": [GOOD, BAD], "stop": False}]))
    d.propose()
    reg = d.approve("fixes-more-seeds")
    assert reg["prereg"] == "pre-registered; historical controls known in advance"
    assert d.spent() == pytest.approx(40) and d.remaining() == pytest.approx(20)
    with pytest.raises(ResearchError, match="invalid"):
        d.approve("bad")
    with pytest.raises(ResearchError, match="approved"):
        d.approve("fixes-more-seeds")


def test_over_budget_is_an_error(research):
    research.set_scope(budget_usd=30)
    d = Director(research, agent_fn=FakeDirector([{"assessment": "a", "proposals": [GOOD], "stop": False}]))
    rec = d.propose()["proposals"][0]
    assert rec["status"] == "invalid" and any("exceeds the remaining budget" in e for e in rec["errors"])


def test_interpret_flags_numbers_not_in_findings(research):
    fake = FakeDirector([{"interpretation": "Greedy is stable; the effect is 0.00 and roughly 2.71 times larger.",
                          "limitations": ["two benchmarks"], "next_questions": ["more seeds"]}])
    out = Director(research, agent_fn=fake).interpret("old")
    assert "2.71" in out["unverified_numbers"] and "0.00" not in out["unverified_numbers"]
    assert "numbers not found in the findings: 2.71" in research.report()


def test_unverified_numbers_ignores_small_counts():
    assert unverified_numbers("3 seeds, effect 0.39, factor 1.48, p 0.5", "diff +0.391 factor x1.48") == ["0.5"]


def test_rationale_cost_mismatch_is_flagged(research):
    p = dict(GOOD, id="cheap", rationale="decides it; about $18 total at $5 per run")
    d = Director(research, agent_fn=FakeDirector([{"assessment": "a", "proposals": [p], "stop": False}]))
    w = d.propose()["proposals"][0]["warnings"]
    assert any("rationale mentions $18" in x for x in w) and not any("$5," in x for x in w)


def test_code_drift(tmp_path):
    import subprocess
    from pathlib import Path
    from marble.director import code_drift
    root = Path(__file__).resolve().parents[1]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    last_src = subprocess.run(["git", "log", "-1", "--format=%H", "--", "src"], cwd=root, capture_output=True,
                              text=True).stdout.strip()
    (tmp_path / "code_version.json").write_text(json.dumps({"commit": head}))
    assert code_drift(tmp_path) is None
    (tmp_path / "code_version.json").write_text(json.dumps({"commit": last_src + "~1"}))
    assert "the comparison measures all of them" in code_drift(tmp_path)


def test_machine_time_counts_when_the_user_says_so(research, tmp_path, monkeypatch):
    from marble import prices
    f = tmp_path / "prices.yaml"
    data = {"items": {}}
    for k, v in (("compute.machine_usd_per_hour", "96"), ("compute.counts_toward_budget", "yes")):
        prices.set_value(data, k, v)
    data["items"]["compute.cpus"] = prices.item(96, "vCPU", "discovered")
    prices.save(data, f)
    monkeypatch.setenv("MARBLE_PRICES", str(f))
    d = Director(research, agent_fn=FakeDirector([{"assessment": "a", "proposals": [GOOD], "stop": False}]))
    rec = d.propose()["proposals"][0]
    n = rec["numbers"]
    # 8 runs × 3 h (cap; no measured runs) × $96/h × 1/96 of the machine = $24 machine + $40 Claude
    assert n["compute_usd"] == pytest.approx(24) and n["budget_charge_usd"] == pytest.approx(64)
    assert rec["status"] == "invalid" and any("$64 exceeds the remaining budget $60" in e for e in rec["errors"])
