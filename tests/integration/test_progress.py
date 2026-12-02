"""Progress wake-ups (GitHub issue #1): the session hears about healthy progress, not only end states."""
import json
import time
from pathlib import Path

import pytest

from .conftest import N_ITERS

pytestmark = pytest.mark.integration


def _watch(h, *extra, timeout=180):
    return h.run("patrol", "--root", str(h.runs), "--watch", "--interval", "0.5", *extra, timeout=timeout)


def _start(h, name, iters=N_ITERS, **env):
    run = h.runs / name
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", str(iters), "--budget-usd", "2",
            "--supervise", **env)
    h.wait(lambda: h.holder(run, "controller"), what="controller")
    return run


def test_first_measured_candidate_then_best_then_end(h):
    h.sleep_file.write_text("1")
    run = _start(h, "p1")
    r = _watch(h, "--min-interval", "0")
    assert r.returncode == 5 and "first measured candidate" in r.stdout and "Status:" in r.stdout, r.stdout
    seen = {l for l in r.stdout.splitlines() if l.startswith("- ")}
    for _ in range(12):                                  # re-arm until the run ends; nothing is reported twice
        r = _watch(h, "--min-interval", "0")
        lines = [l for l in r.stdout.splitlines() if l.startswith("- ")]
        assert not (set(lines) & seen), lines
        seen |= set(lines)
        if r.returncode == 0:
            break
        assert r.returncode == 5, r.stdout
    assert r.returncode == 0
    assert any("new best" in l for l in seen)
    assert json.loads((run / "progress_reported.json").read_text())


def test_rate_limit_defers_bests_but_not_urgent_events(h):
    h.sleep_file.write_text("1")
    _start(h, "p2")
    r = _watch(h, "--min-interval", "1h")
    assert r.returncode == 5 and "first measured" in r.stdout            # urgent: reported at once
    r = _watch(h, "--min-interval", "1h")
    assert r.returncode == 0 and "new best" not in r.stdout               # bests waited for the interval


def test_degrading_is_urgent(h):
    h.sleep_file.write_text("1")
    run = h.runs / "p3"
    h.start("run", "start", str(h.bench), "--out", str(run), "--max-iters", str(N_ITERS), "--budget-usd", "2",
            "--supervise")
    h.wait(lambda: any(e.get("type") == "node_created" and e.get("node") == 2 for e in h.events(run)),
           what="baseline evaluated")
    h.fail_file.write_text("1")                    # every candidate evaluation fails from now on
    r = _watch(h, "--min-interval", "1h", "--wake-on", "degrading")
    assert r.returncode == 5 and "last 3 evaluated candidates failed" in r.stdout, r.stdout


def test_a_run_stopping_while_others_run_is_reported(h):
    h.sleep_file.write_text("2")
    _start(h, "slow", iters=N_ITERS)
    quick = h.runs / "quick"
    p = h.start("run", "start", str(h.bench), "--out", str(quick), "--max-iters", "1", "--budget-usd", "2")
    p.wait(timeout=120)
    r = _watch(h, "--wake-on", "stopped", "--min-interval", "0")
    assert r.returncode == 5 and "quick: stopped" in r.stdout, r.stdout


def test_heartbeat_and_none(h):
    h.sleep_file.write_text("3")
    _start(h, "hb", iters=2)
    r = _watch(h, "--wake-on", "heartbeat=2s", "--min-interval", "2s")
    assert r.returncode == 5 and "heartbeat" in r.stdout
    r = _watch(h, "--wake-on", "none")
    assert r.returncode == 0 and "MARBLE progress" not in r.stdout


def test_status_line(h):
    h.sleep_file.write_text("3")
    _start(h, "sl", iters=2)
    h.wait(lambda: any(e.get("type") == "verdict" for e in h.events(h.runs / "sl")), what="a verdict")
    out = h.run("status", "--line", "--root", str(h.runs)).stdout.strip()
    assert out.startswith("MARBLE sl 1▶") and "$" in out, out


def test_out_of_session_progress_wake_is_fresh_and_suppressed_by_a_watcher(h, monkeypatch):
    h.sleep_file.write_text("1")
    run = _start(h, "oos", iters=N_ITERS, MARBLE_WAKE_PROGRESS="fresh", MARBLE_PROGRESS_POLL_S="1")
    msgs = h.wait(lambda: [c for c in h.claude_calls() if "[MARBLE] progress" in c[-1]], timeout=120,
                  what="out-of-session progress wake")
    assert msgs[0][0] == "--bg" and "--resume" not in msgs[0] and "first measured" in msgs[0][-1]
    # a second run under a covering watcher: no out-of-session progress wake
    h.start("patrol", "--root", str(h.runs), "--watch", "--wake-on", "none", "--interval", "5", log="w.log")
    h.wait(lambda: list((h.home / "watchers").glob("*.json")) if (h.home / "watchers").exists() else None,
           what="watcher")
    n0 = len([c for c in h.claude_calls() if "[MARBLE] progress" in c[-1]])
    run2 = _start(h, "oos2", iters=N_ITERS, MARBLE_WAKE_PROGRESS="fresh", MARBLE_PROGRESS_POLL_S="1")
    h.wait(lambda: "run_stopped" in h.types(run2) and not h.holder(run2, "supervisor"), timeout=180, what="run2 end")
    later = [c for c in h.claude_calls() if "[MARBLE] progress" in c[-1] and "oos2" in c[-1]]
    assert not later, later
