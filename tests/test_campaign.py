"""Campaigns: shared lesson pool rules and a real multi-process campaign (fake agents)."""

import json
import os
import shutil
import subprocess

import pytest

from marble import campaign
from marble.lessons import LessonStore, connect_pool

from .conftest import PY, ROOT
from .test_lessons import R


def stores(tmp_path, sharing="shared", n=3):
    p = tmp_path / "pool.sqlite"
    return [LessonStore(connect_pool(p), tree=f"t{k}", sharing=sharing) for k in range(n)]


def add(store, out, gain=0.5, failed=False, node=2):
    return store.add_reflection(out, node=node, parent=1, family="f", gain=gain, threshold=0.05,
                                node_failed=failed, iteration=1).lesson_id


def ids(store, k=10):
    return [l["id"] for l in store.for_prompt("", k)]


def test_ids_are_unique_per_tree(tmp_path):
    a, b, _ = stores(tmp_path)
    assert add(a, R()) == "L0001" and add(b, R(title="other", lesson="different rule entirely")) == "t1.L0001"


def test_canary_then_confirmed_then_shared(tmp_path):
    a, b, c = stores(tmp_path)
    lid = add(a, R())
    assert lid in ids(b)                       # first other tree to look becomes the canary
    assert b.get(lid)["exposed_to"] == "t1"
    assert lid not in ids(c)                   # nobody else until it is confirmed
    assert b.test_candidate(exclude_nodes=set())["id"] == lid     # canary tree tests the foreign lesson
    b.record_test(lid, helped=True, node=5)
    assert b.get(lid)["status"] == "confirmed" and lid in ids(c)


def test_visibility_by_type_and_mode(tmp_path):
    a, b, _ = stores(tmp_path)
    dbg = add(a, R(title="Fix dtype", lesson="cast class targets to int64", outcome="failed"), failed=True, node=2)
    neg = add(a, R(title="Tiling failed", lesson="no gain from tiling here", outcome="regressed", cause="E_idea_failure"),
              gain=-0.2, node=3)
    note = add(a, R(title="Untuned block", lesson="block 64 slower; sweep", outcome="regressed", cause="B_untuned"),
               gain=-0.2, node=4)
    seen = ids(b)
    assert dbg in seen and neg in seen and note not in seen     # implementation notes stay in their tree
    iso = LessonStore(b.db, tree="t1", sharing="isolated")
    assert ids(iso) == []
    dbo = LessonStore(b.db, tree="t1", sharing="debug_only")
    assert ids(dbo) == [dbg]


def test_quota_mixes_own_and_foreign(tmp_path):
    a, b, _ = stores(tmp_path)
    for i in range(4):
        add(a, R(title=f"a idea {i} alpha{i}", lesson=f"rule a{i} zeta{i}", outcome="failed"), failed=True, node=10 + i)
        add(b, R(title=f"b idea {i} beta{i}", lesson=f"rule b{i} omega{i}", outcome="failed"), failed=True, node=10 + i)
    picked = b.for_prompt("", 4)
    own = [l for l in picked if l["origin_tree"] == "t1"]
    assert len(picked) == 4 and len(own) == 2


def test_kill_switch_drops_to_debug_only(tmp_path):
    a, b, _ = stores(tmp_path)
    words = ["vectorize", "tiling", "prefetch", "unrolling"]
    lids = [add(a, R(title=f"{w} experiment", lesson=f"{w} changes throughput"), node=20 + i) for i, w in enumerate(words)]
    assert len(set(lids)) == 4
    for i, lid in enumerate(lids):
        a.record_test(lid, helped=(i == 0), node=30 + i)       # 3 of 4 tested lessons refuted
    assert b.effective_sharing() == "debug_only"


def test_campaign_two_trees_end_to_end(tmp_path):
    bench = tmp_path / "toyfit"
    shutil.copytree(ROOT / "benchmarks/toy/fit", bench)
    poly = "import numpy as np\n\ndef fit(x, y):\n    c = np.polyfit(x, y, 6)\n    return lambda xs: np.polyval(c, np.asarray(xs))\n"
    out = tmp_path / "camp"
    env = dict(os.environ, PYTHONPATH=str(ROOT), MARBLE_FAKE_AGENT="tests.fakes:subprocess_agent",
               MARBLE_FAKE_CODES=json.dumps([poly, poly.replace(", 6)", ", 7)")]), MARBLE_FAKE_TARGET="model.py")
    p = subprocess.run([PY, "-m", "marble.cli", "campaign", "start", str(bench), "--out", str(out), "--trees", "2",
                        "--cpus-per-tree", "2", "--budget-usd", "2", "--max-iters", "3", "--inspector", "rule",
                        "--target", "0.05", "--wait"], env=env, capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    assert p.returncode == 0, p.stdout + p.stderr
    s = campaign.status(out)
    assert [t["tree"] for t in s["trees"]] == ["t0", "t1"]
    assert all(t["nodes"] >= 2 for t in s["trees"])
    assert s["best"]["score"] <= 0.05
    assert set(s["lessons"]["by_tree"]) == {"t0", "t1"}                 # both trees wrote to one pool
    assert any("target reached" in (t["last_stop"] or "") for t in s["trees"])
    assert (out / "report.md").exists() and "Shared lesson pool" in (out / "report.md").read_text()
    cfg1 = json.loads((out / "trees" / "t1" / "config.json").read_text())
    assert cfg1["tree_id"] == "t1" and cfg1["lesson_db"].endswith("lessons.sqlite") and cfg1["budget_usd"] == 1.0
    # `run status` of a campaign tree reads the shared pool (it used to read the tree's own, empty, table)
    r = subprocess.run([PY, "-m", "marble.cli", "run", "status", str(out / "trees" / "t0")], env=env,
                       capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert f"lessons {s['lessons']['by_tree']['t0']} (shared pool" in r.stdout, r.stdout + r.stderr
