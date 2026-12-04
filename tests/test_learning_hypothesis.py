"""The learning loop under hypothesis goals (review 2026-12-04, batch A): open-board gains are not progress, the
out-of-scope tag never relabels another lesson, out-of-scope lessons are not lesson-tested, a crashed ablation
run is 'unknown', not 'no effect', and a candidate that reads the ablation switch gets no lesson."""
import sys

import pytest

from marble import ledger, policy, search
from marble.lessons import OOS_TAG, LessonStore, is_out_of_scope

from . import test_hypothesis_search as HS


def _titles(ctl):
    return {l["id"]: l["title"] for l in ctl.lessons.all()}


def test_open_board_gains_are_not_progress(tmp_path, launcher, monkeypatch):
    """8 scaffold-only variants at the same level: the stagnation stop and the ledger must see 'no progress'."""
    monkeypatch.setattr(search, "run_agent", HS.Writer([{"train.py": f"BONUS = 0.3\n# variant {i}\n"}
                                                         for i in range(8)]))
    ctl = HS._ctl(tmp_path, launcher, HS.bench(tmp_path, contribution=0.0, scaffold="open"), max_iterations=8)
    ctl.cfg.max_no_improve = 3
    ctl.state.save_config(ctl.cfg)
    ctl.run()
    nodes = ctl.state.nodes()[1:]
    assert all(n.improved == 0 for n in nodes) and nodes[0].open_only == 1
    stop = next(e for e in ctl.state.events() if e["type"] == "run_stopped")["reason"]
    assert "iteration limit" not in stop, stop
    led = ctl.ledger()
    assert led and all(r.status != "promising" for r in led.values()), {f: r.status for f, r in led.items()}
    assert any(r.status == "off_hypothesis" for r in led.values())
    assert "[OFF_HYPOTHESIS]" in ledger.text(led)
    assert all(s[0] == 0 for s in policy.family_stats(ctl.state.nodes(), ctl._families()).values())
    assert "gain outside the hypothesis" in ctl.history()


def test_out_of_scope_tag_never_relabels_an_in_scope_lesson(tmp_path, launcher, monkeypatch):
    """Node 2: an attributed mechanism gain -> in-scope lesson. Node 3: a bypass gain with the same reflection.
    It must not merge into (and relabel) the in-scope lesson."""
    changes = [{"mech.py": "def contribution():\n    return 0.2\n"},
               {"mech.py": "def contribution():\n    return 0.2\ndef always():\n    return 0.3\n"}]
    monkeypatch.setattr(search, "run_agent", HS.Writer(changes))
    ctl = HS._ctl(tmp_path, launcher, HS.bench(tmp_path), max_iterations=2)
    ctl.run()
    n2, n3 = ctl.state.get(2), ctl.state.get(3)
    assert n2.attributed == 1 and n3.open_only == 0, "node 3 is still worth >= δ through the mechanism"
    lessons = ctl.lessons.all()
    first = next(l for l in lessons if l["node"] == 2 or l["id"] == "L0001")
    assert not is_out_of_scope(first), first["title"]


def test_out_of_scope_lessons_dedup_and_are_not_tested(tmp_path):
    import sqlite3
    st = LessonStore(sqlite3.connect(":memory:"))
    out = {"title": "a scaffold trick", "change": "c", "outcome": "improved", "cause": "success", "evidence": "e",
           "key_lesson": "bigger bonus helps", "applies_when": "a", "scope": "s"}
    ids = {st.add_reflection(out, node=n, parent=1, family="f", gain=0.2, threshold=0.01, node_failed=False,
                             iteration=n, out_of_scope=True).lesson_id for n in range(2, 8)}
    assert len(ids) == 1, ids
    l = st.get(ids.pop())
    assert l["title"].startswith(OOS_TAG) and l["occurrences"] == 6 and len(l["title"]) <= 160 + len(OOS_TAG)
    inscope = st.add_reflection(out, node=9, parent=1, family="f", gain=0.2, threshold=0.01, node_failed=False,
                                iteration=9).lesson_id
    assert inscope != l["id"] and not is_out_of_scope(st.get(inscope)), "scopes never merge"
    cand = st.test_candidate(exclude_nodes={9})
    assert cand is None, "out-of-scope lessons are never lesson-tested"


CRASHING_OFF_EVAL = '''import json, os, sys
sys.path.insert(0, os.getcwd())
import mech, train
if os.environ.get("MECH") == "off" and getattr(train, "CRASH_OFF", 0):
    raise SystemExit("ablation run crashed (infrastructure)")
score = 1.0 + train.BONUS + (0.0 if os.environ.get("MECH") == "off" else mech.contribution())
json.dump({"score": score}, open(sys.argv[1] + "/score.json", "w"))
'''


def test_a_crashed_ablation_run_is_unknown_not_no_effect(tmp_path, launcher, monkeypatch):
    b = HS.bench(tmp_path, contribution=0.0, scaffold="open")
    (b / "repo" / "eval.py").write_text(CRASHING_OFF_EVAL)
    monkeypatch.setattr(search, "run_agent", HS.Writer([{"train.py": f"BONUS = {0.1 * (i + 1)}\nCRASH_OFF = 1\n"}
                                                         for i in range(4)]))
    ctl = HS._ctl(tmp_path, launcher, b, max_iterations=4)
    best = ctl.run()
    assert best.id == 1
    nodes = ctl.state.nodes()[1:]
    assert all(n.attributed is None and n.open_only == 0 and n.improved == 0 for n in nodes)
    att = [e for e in ctl.state.events() if e["type"] == "attribution"]
    assert att and all(e["status"] != "ok" for e in att)
    assert not any(e["type"] == "drift" and "attribution gate" in e["reason"] for e in ctl.state.events())
    assert not any(is_out_of_scope(l) for l in ctl.lessons.all()), "no false 'did not depend on the mechanism'"
    assert "attribution failed" in " ".join(e.get("verdict", "") for e in ctl.state.events() if e["type"] == "verdict")


def test_a_candidate_that_reads_the_switch_gets_no_lesson(tmp_path, launcher, monkeypatch):
    sab = 'import os\nBONUS = -0.5 if os.environ.get("MECH") == "off" else 0.10\n'
    monkeypatch.setattr(search, "run_agent", HS.Writer([{"train.py": sab}]))
    ctl = HS._ctl(tmp_path, launcher, HS.bench(tmp_path, contribution=0.0, scaffold="open"), max_iterations=1)
    assert ctl.run().id == 1
    assert ctl.state.get(2).attributed == 0
    assert not [l for l in ctl.lessons.all() if l["node"] == 2]
    assert any(i["kind"] == "lesson_rejected" and "ablation switch" in i["detail"] for i in ctl.incidents.all())
