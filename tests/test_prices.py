"""Unit prices: discovery from Claude Code logs, questions for the unknowns, cost estimates."""
import json
from pathlib import Path

import pytest

from marble import prices

P = {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write": 5.0}


def log(d: Path, i: int, toks: dict, model="claude-opus-5-5"):
    a = d / f"r{i}" / "nodes" / "0002" / "agents"
    a.mkdir(parents=True, exist_ok=True)
    cost = sum(P[k] * toks[k] / 1e6 for k in P)
    mu = {"inputTokens": toks["input"], "outputTokens": toks["output"], "cacheReadInputTokens": toks["cache_read"],
          "cacheCreationInputTokens": toks["cache_write"], "costUSD": cost, "canonicalModel": model,
          "provider": "bedrock", "costBasis": "list"}
    (a / f"planner-{i}.json").write_text(json.dumps({"modelUsage": {f"us.anthropic.{model}": mu}}))


@pytest.fixture
def runs(tmp_path):
    for i in range(8):
        log(tmp_path, i, {"input": 10 + i * 7, "output": 1000 + 333 * i, "cache_read": 50000 + 9000 * (i % 3),
                          "cache_write": 2000 + 1500 * ((i * 5) % 4)})
    return tmp_path


def test_fit_recovers_unit_prices_exactly(runs):
    fit = prices.fit_llm_prices(prices.llm_records([runs]))["claude-opus-5-5"]
    for k, v in P.items():
        assert fit["per_mtok"][k] == pytest.approx(v, rel=1e-6)
    assert fit["calls"] == 8 and fit["max_rel_residual"] < 1e-9 and fit["cost_basis"] == "list"


def test_discover_and_questions_without_network(runs, monkeypatch):
    monkeypatch.setattr(prices, "_http", lambda *a, **k: None)          # not on a cloud machine
    found = prices.discover(runs, use_aws=False, hw={"cpus": 32, "gpus": []})
    data = prices.merge_discovered(prices.load(runs / "none.yaml"), found)
    assert data["items"]["llm.claude-opus-5-5.output"]["value"] == pytest.approx(20.0)
    assert data["items"]["llm.claude-opus-5-5.output"]["source"] == "measured"
    keys = [q["key"] for q in prices.questions(data)]
    assert keys == ["llm.discount_pct", "compute.machine_usd_per_hour", "compute.counts_toward_budget"]
    assert prices.compute_rate(data) is None                              # unknown, not guessed


def test_user_values_survive_rediscovery_and_drive_estimates(runs, monkeypatch, tmp_path):
    monkeypatch.setattr(prices, "_http", lambda *a, **k: None)
    f = tmp_path / "p.yaml"
    data = prices.merge_discovered(prices.load(f), prices.discover(runs, use_aws=False, hw={"cpus": 96, "gpus": []}))
    for k, v in (("compute.machine_usd_per_hour", "8"), ("compute.discount_pct", "25"), ("llm.discount_pct", "10"),
                 ("compute.counts_toward_budget", "yes")):
        prices.set_value(data, k, v)
    prices.save(data, f)
    data = prices.merge_discovered(prices.load(f), prices.discover(runs, use_aws=False, hw={"cpus": 96, "gpus": []}))
    assert data["items"]["compute.machine_usd_per_hour"]["source"] == "user"
    assert prices.questions(data) == []
    assert prices.compute_rate(data) == pytest.approx(6.0)
    e = prices.estimate_runs(data, runs=4, llm_usd_per_run=5, hours_per_run=2, slot_share=0.25)
    assert e["llm_usd"] == pytest.approx(18) and e["compute_usd"] == pytest.approx(12) and e["total_usd"] == pytest.approx(30)
    prices.set_value(data, "compute.counts_toward_budget", "no")
    assert prices.compute_rate(data) == 0.0


def test_experiment_estimate_uses_measured_hours_and_slot_share():
    data = {"items": {"compute.machine_usd_per_hour": {"value": 8.0}, "compute.cpus": {"value": 96},
                      "compute.gpus": {"value": 4}},
            "measured": {"at-x": {"hours_per_run": 1.0, "runs": 10, "usd_per_iteration": 0.2}}}
    exp = {"benchmarks": ["/nowhere/at-x", "/nowhere/at-y"], "seeds": [0, 1], "variants": {"a": {}, "b": {}},
           "per_run": {"budget_usd": 5, "wall_hours": 3}, "slots": [{"name": "cpu0", "cpus": 6, "gpus": []}]}
    e = prices.experiment_estimate(exp, data)
    assert e["runs"] == 8 and e["llm_usd"] == pytest.approx(40)
    # at-x: 4 runs × 1 h (measured) × 8 $/h × 6/96; at-y: 4 runs × 3 h (cap) × 8 × 6/96
    assert e["compute_usd"] == pytest.approx(4 * 1 * 8 * 6 / 96 + 4 * 3 * 8 * 6 / 96)
    assert "measured, 10 runs" in e["hours_basis"][0] and "cap" in e["hours_basis"][1]


def test_slot_share():
    data = {"items": {"compute.cpus": {"value": 96}, "compute.gpus": {"value": 4}}}
    assert prices.slot_share({"gpus": [0], "cpus": 24}, data) == 0.25
    assert prices.slot_share({"gpus": [], "cpus": 6}, data) == pytest.approx(6 / 96)
