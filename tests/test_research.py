"""Research layer R2: deterministic statistics, pre-registration integrity, findings."""
import json
import math
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from marble import stats
from marble.research import Research, ResearchError


def rows_for(variant, values, bench="b1", at10=None):
    return [{"benchmark": bench, "variant": variant, "seed": f"s{i}", "improvement": v,
             "at": {"10": (at10[i] if at10 else v)}} for i, v in enumerate(values)]


# ------------------------------------------------------------------ stats


def test_compare_stratified_difference_and_se():
    rows = rows_for("a", [2.0, 2.2, 2.4], "b1") + rows_for("b", [1.0, 1.2, 1.4], "b1") \
        + rows_for("a", [5.0, 5.0, 5.2], "b2") + rows_for("b", [5.0, 5.0, 5.2], "b2")
    r = stats.compare(rows, "a", "b")
    assert r["diff"] == pytest.approx(0.5)                       # mean of (1.0, 0.0) over strata
    assert r["se"] == pytest.approx(math.sqrt(2 * 0.04 / 3 + 2 * 0.013333 / 3) / 2, rel=1e-3)
    assert r["ci"][0] < 0.5 < r["ci"][1] and r["boot_ci"][0] <= r["diff"] <= r["boot_ci"][1]
    assert stats.compare(rows, "a", "b")["boot_ci"] == r["boot_ci"]          # fixed-seed bootstrap
    assert r["strata"]["b2"]["diff"] == pytest.approx(0.0)


def test_metric_at_k_and_missing_cells():
    rows = rows_for("a", [1, 1.1], at10=[0.5, 0.6]) + rows_for("b", [1, 1.1], at10=[0.1, 0.2])
    assert stats.compare(rows, "a", "b", at=10)["diff"] == pytest.approx(0.4)
    assert stats.compare(rows, "a", "zzz") is None


def test_holm_and_mde():
    adj = stats.holm({"c1": 0.01, "c2": 0.04, "c3": None, "c4": 0.03})
    assert adj["c1"] == pytest.approx(0.03) and adj["c4"] == pytest.approx(0.06) and adj["c2"] == pytest.approx(0.06)
    assert adj["c3"] is None
    assert stats.mde(0.25) == pytest.approx((1.96 + 0.8416) * 0.25)


def test_projected_se_matches_formula():
    rows = rows_for("a", [0.0, 1.0]) + rows_for("b", [0.0, 1.0])     # pooled sd = sqrt(0.5)
    assert stats.projected_se(rows, ("a", "b"), 8) == pytest.approx(math.sqrt(2 * 0.5 / 8))


def test_verdict_rules():
    est = {"diff": -0.45, "ci": [-0.89, -0.01], "p": 0.043, "alpha": 0.05}
    assert stats.verdict({"type": "threshold", "fail_below": -0.3}, est)[0] == "refuted"
    assert stats.verdict({"type": "noninferiority", "margin": 0.3}, est)[0] == "inconclusive"
    assert stats.verdict({"type": "noninferiority", "margin": 0.0}, est)[0] == "refuted"
    assert stats.verdict({"type": "superiority"}, est)[0] == "refuted"
    assert stats.verdict({"type": "superiority"}, est, p_adj=0.09)[0] == "inconclusive"
    assert stats.verdict({"type": "superiority", "direction": "less"}, est)[0] == "supported"
    assert stats.verdict({"type": "superiority"}, None)[0] == "inconclusive"


# ------------------------------------------------------------------ research store


def make_results(d: Path, rows, t0=None):
    (d / "runs" / "x--v--s0").mkdir(parents=True, exist_ok=True)
    (d / "runs" / "x--v--s0" / "events.jsonl").write_text(json.dumps({"t": t0 or time.time(), "type": "run_started"}) + "\n")
    (d / "results.json").write_text(json.dumps({"rows": rows, "by_variant": {}}))


PLAN = {"id": "e1", "sources": [{"dir": "res"}],
        "claims": [{"id": "C1", "text": "a beats b", "compare": {"a": "a", "b": "b"}, "rule": {"type": "superiority"}},
                   {"id": "C2", "text": "a not worse than b by 0.3 at 10", "compare": {"a": "a", "b": "b", "at": 10},
                    "rule": {"type": "noninferiority", "margin": 0.3}}]}


def _setup(tmp_path, monkeypatch, plan=PLAN):
    monkeypatch.chdir(tmp_path)
    r = Research.new(tmp_path / "q", "does a beat b?")
    pf = tmp_path / "plan.yaml"
    pf.write_text(yaml.safe_dump(plan))
    return r, pf


def test_register_before_results_then_analyze(tmp_path, monkeypatch):
    r, pf = _setup(tmp_path, monkeypatch)
    reg = r.register(pf)
    assert reg["prereg"] == "pre-registered"
    make_results(tmp_path / "res", rows_for("a", [2.0, 2.1, 2.2, 2.05]) + rows_for("b", [1.0, 1.1, 1.2, 1.05]))
    fs = {f["claim"]: f for f in r.analyze("e1")}
    assert fs["C1"]["verdict"] == "supported" and fs["C2"]["verdict"] == "supported"
    st = r.status()
    assert {c["id"]: c["status"] for c in st["claims"]} == {"C1": "supported", "C2": "supported"}
    rep = r.report()
    assert "| C1 | a beats b | **supported** |" in rep and "pre-registered" in rep


def test_register_refuses_when_results_exist(tmp_path, monkeypatch):
    r, pf = _setup(tmp_path, monkeypatch)
    make_results(tmp_path / "res", rows_for("a", [1, 2]) + rows_for("b", [1, 2]))
    with pytest.raises(ResearchError, match="would not be a pre-registration"):
        r.register(pf)
    assert r.register(pf, post_hoc=True)["prereg"] == "post-hoc"
    r.analyze("e1")
    assert all(c["status"].endswith("(post-hoc)") for c in r.status()["claims"])


def test_prereg_ref_must_predate_the_runs(tmp_path, monkeypatch):
    r, pf = _setup(tmp_path, monkeypatch)
    g = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    g("init", "-q")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "plan")
    sha = g("rev-parse", "HEAD")
    ct = float(g("show", "-s", "--format=%ct", sha))
    make_results(tmp_path / "res", rows_for("a", [1, 2]) + rows_for("b", [1, 2]), t0=ct - 3600)   # runs started earlier
    with pytest.raises(ResearchError, match="after runs"):
        r.register(pf, prereg_ref=sha)
    make_results(tmp_path / "res", rows_for("a", [1, 2]) + rows_for("b", [1, 2]), t0=ct + 3600)
    assert r.register(pf, prereg_ref=sha)["prereg"] == "pre-registered (git)"


def test_changed_plan_is_refused_and_plans_are_immutable(tmp_path, monkeypatch):
    r, pf = _setup(tmp_path, monkeypatch)
    r.register(pf)
    p = r.plan_path("e1")
    p.write_text(p.read_text().replace("a beats b", "a beats b by a lot"))
    with pytest.raises(ResearchError, match="changed after registration"):
        r.analyze("e1")
    with pytest.raises(ResearchError, match="already registered"):
        r.register(pf)


def test_prefix_and_historical_sources(tmp_path, monkeypatch):
    plan = {"id": "e2", "sources": [{"dir": "new"}, {"dir": "old", "prefix": "old.", "historical": True}],
            "claims": [{"id": "C9", "text": "new a not worse than old b", "compare": {"a": "a", "b": "old.b"},
                        "rule": {"type": "threshold", "fail_below": -0.3}}]}
    r, pf = _setup(tmp_path, monkeypatch, plan)
    make_results(tmp_path / "old", rows_for("b", [1.0, 1.2]))
    r.register(pf, post_hoc=True)
    make_results(tmp_path / "new", rows_for("a", [1.0, 1.1]))
    f = r.analyze("e2")[0]
    assert f["verdict"] == "supported" and f["estimate"]["diff"] == pytest.approx(-0.05)
    assert "historical controls" in r.report()


def test_power_estimate_at_registration(tmp_path, monkeypatch):
    plan = dict(PLAN, id="e3", pilot=[{"dir": "pilot"}], seeds_per_cell=8)
    r, pf = _setup(tmp_path, monkeypatch, plan)
    make_results(tmp_path / "pilot", rows_for("a", [0.0, 1.0]) + rows_for("b", [0.0, 1.0]))
    reg = r.register(pf)
    assert "MDE" in reg["mde"] and f"{stats.mde(math.sqrt(2 * 0.5 / 8)):.3f}" in reg["mde"]


def test_historical_controls_do_not_break_preregistration(tmp_path, monkeypatch):
    plan = {"id": "e4", "sources": [{"dir": "new"}, {"dir": "old", "prefix": "old.", "historical": True}],
            "claims": [{"id": "C1", "text": "t", "compare": {"a": "a", "b": "old.b"}, "rule": {"type": "superiority"}}]}
    r, pf = _setup(tmp_path, monkeypatch, plan)
    make_results(tmp_path / "old", rows_for("b", [1.0, 1.2]))
    reg = r.register(pf)
    assert reg["prereg"] == "pre-registered; historical controls known in advance"
