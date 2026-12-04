"""Run report (report.md) and run control (control.json).

The report is generated from on-disk state only, so it can be rebuilt at any time
(`marble run report <run>`, the MCP server, or the controller when it stops).

control.json lets an interactive session steer a running controller (checked before every iteration):
  {"action": "stop"}                 stop after the current iteration
  {"action": "pause"}                wait (heartbeat continues) until the action changes
  {"action": "run"}                  resume after a pause
  {"notes": ["..."]}                 human hints added to every planner prompt (pinned)
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .inspector import IncidentLog
from .lessons import LessonStore, open_store
from .runstate import Node, RunState


# --------------------------------------------------------------------------- control


def read_control(run_dir: Path) -> dict[str, Any]:
    p = Path(run_dir) / "control.json"
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_control(run_dir: Path, *, action: str | None = None, note: str | None = None,
                  clear_notes: bool = False) -> dict[str, Any]:
    if action not in (None, "stop", "pause", "run"):
        raise ValueError("action must be one of stop | pause | run")
    data = read_control(run_dir)
    if action:
        data["action"] = action
    notes = [] if clear_notes else list(data.get("notes") or [])
    if note:
        notes.append(str(note)[:1000])
    data["notes"] = notes[-10:]
    data["updated"] = time.time()
    p = Path(run_dir) / "control.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)
    return data


# --------------------------------------------------------------------------- summary


def run_summary(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    st = RunState(run_dir)
    cfg = st.load_config()
    nodes = st.nodes()
    best = st.best()
    ev = st.events()
    hb = run_dir / "heartbeat"
    hb_age = time.time() - hb.stat().st_mtime if hb.exists() else None
    stopped = [e for e in ev if e["type"] == "run_stopped"]
    started = [e for e in ev if e["type"] in ("node_created", "supervisor_start")]
    alive = hb_age is not None and hb_age < 60 and (not stopped or (started and started[-1]["t"] > stopped[-1]["t"]))
    root = nodes[0] if nodes else None
    return {
        "run": str(run_dir), "benchmark": Path(cfg.benchmark).name, "alive": bool(alive),
        "heartbeat_age_s": None if hb_age is None else round(hb_age),
        "cost_usd": round(st.total_cost(), 3), "budget_usd": cfg.budget_usd, "nodes": len(nodes),
        "baseline": root.score if root else None,
        "best": {"node": best.id, "score": best.score, "full_score": best.full_score} if best else None,
        "last_stop": stopped[-1].get("reason") if stopped else None,
        "control": read_control(run_dir),
        "search": cfg.search,
    }


def node_detail(run_dir: Path, nid: int) -> dict[str, Any]:
    st = RunState(run_dir)
    n = st.get(nid)
    d = Path(run_dir) / "nodes" / f"{nid:04d}"
    verdicts = [e for e in st.events() if e["type"] == "verdict" and e["node"] == nid]
    evals = [e for e in st.events() if e["type"] == "eval" and e["node"] == nid]
    lessons = [l for l in open_store(run_dir).all() if l["node"] == nid and (l.get("origin_tree") or "t0") == st.load_config().tree_id]
    out = {k: getattr(n, k) for k in ("id", "parent", "kind", "status", "eval_status", "score", "score_std",
                                       "full_score", "full_status", "family", "summary", "error", "is_best",
                                       "improved", "cost_usd")}
    out["plan"] = json.loads(n.plan) if n.plan else None
    out["verdict"] = verdicts[-1]["verdict"] if verdicts else None
    out["evals"] = [{k: e.get(k) for k in ("tag", "mode", "status", "score_mean", "score_std", "duration_mean_s")} for e in evals]
    out["diffstat"] = (d / "diffstat.txt").read_text() if (d / "diffstat.txt").exists() else None
    out["lessons"] = [{k: l[k] for k in ("id", "type", "status", "title", "claim")} for l in lessons]
    return out


# --------------------------------------------------------------------------- report


def _idea(n: Node) -> str:
    if not n.plan:
        return ""
    try:
        p = json.loads(n.plan)
    except json.JSONDecodeError:
        return ""
    ch = next((h for h in p.get("hypotheses", []) if h.get("id") == p.get("chosen")), {})
    return f"[{ch.get('family', '')}] {ch.get('idea', '')}"


def _fmt(x: float | None) -> str:
    return "-" if x is None else f"{x:.6g}"


def score_key_of(benchmark: str) -> str:
    """Score key from benchmark.yaml without env interpolation (works without KERNELBENCH_ROOT etc.)."""
    import yaml
    p = Path(benchmark)
    p = p / "benchmark.yaml" if p.is_dir() else p
    try:
        return str(yaml.safe_load(p.read_text())["score"]["key"])
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return "score"


FAILURE_STATUSES = {"integrity_error", "failed", "timeout", "invalid_output", "cancelled"}


def failure_share(nodes) -> tuple[int, int, dict[str, int]]:
    """(unmeasured, attempted, counts by reason) over finished non-root candidates. A candidate is *measured* when
    it was evaluated (status evaluated, any eval_status that produced a verdict: ok or incorrect). Everything else
    — integrity/eval failures, bugs, agent failures, no change, duplicates, interruptions — was not measured."""
    att = [n for n in nodes if n.kind != "root" and n.finished]
    counts: dict[str, int] = defaultdict(int)
    for n in att:
        if n.status == "evaluated" and n.eval_status in ("ok", "incorrect"):
            continue
        counts[n.eval_status if n.eval_status in FAILURE_STATUSES else (n.status or "unknown")] += 1
    return sum(counts.values()), len(att), dict(counts)


def not_a_result(stop: str | None, nodes) -> str | None:
    """Why a finished run's outcome must not be read as a search result (None if it may)."""
    unmeasured, att, counts = failure_share(nodes)
    measured = att - unmeasured
    if stop and stop.startswith("config error"):
        return (f"the run stopped on a configuration error ({stop[:260]}); {measured}/{att} candidates were measured"
                + (f" ({counts})" if counts else ""))
    if att >= 1 and measured == 0:
        return f"none of the {att} candidates was measured ({counts}); check the benchmark setup"
    if att >= 3 and measured / att < 0.4:
        return f"only {measured}/{att} candidates were measured ({counts}); check the benchmark setup"
    return None


def insensitive_eval(nodes, k: int = 3) -> str | None:
    """k measured candidates with code changes whose score is bit-identical to the baseline's: the evaluation may
    not be running the candidate (editable install, absolute path into the original project, cached results)."""
    root = nodes[0] if nodes else None
    if root is None or root.score is None:
        return None
    same = [n for n in nodes[1:] if n.status == "evaluated" and n.eval_status == "ok" and n.sha and n.sha != root.sha
            and n.score == root.score]
    ok = [n for n in nodes[1:] if n.status == "evaluated" and n.eval_status == "ok"]
    if len(same) >= k and len(same) == len(ok):
        return (f"all {len(same)} measured candidates scored exactly the baseline ({root.score!r}) although their code "
                "differs: the evaluation may not be running the candidate (editable install, absolute path, cache)")
    return None


def hypothesis_section(cfg, nodes, ev, best, score_key, run_dir: Path | None = None) -> list[str]:
    """Goal-relative reporting (docs/DESIGN-hypothesis.md §5-6): the goal board first, the open board apart."""
    try:
        from .spec import load_spec
        spec = load_spec(cfg.benchmark)
    except Exception:
        return []
    h = spec.hypothesis
    if h is None:
        return []
    root = nodes[0]
    rel = lambda n: None if not (n and n.score is not None and root.score) else (
        (n.score - root.score) / abs(root.score) * (1 if spec.score.direction == "maximize" else -1))
    pct = lambda x: "-" if x is None else f"{x:+.1%}"
    checks = [e for e in ev if e.get("type") == "attribution"]
    passed = sum(1 for e in checks if e.get("attributed"))
    ob = next((n for n in nodes if n.is_open_best), None)
    L = ["## Hypothesis", "", f"- claim: {h.statement}", f"- mechanism: {', '.join(h.mechanism)}; gate δ = {h.delta:.1%} "
         f"(switching the mechanism off must cost at least this); scaffold {h.scaffold}",
         f"- **goal best (counts): node #{best.id}, {score_key} {_fmt(best.score)} ({pct(rel(best))} vs baseline)"
         + (f", mechanism worth {pct(best.attr_delta)}**" if best.id != root.id else " — no attributed candidate yet**"),
         f"- attribution checks: {len(checks)}, passed {passed}"]
    L.append(f"- verdict: not from this search (selecting the best inflates Δ) — propose the pre-registered paired "
             f"test with `marble research from-run {run_dir or '<run>'}`")
    if ob and ob.id != best.id:
        L.append(f"- open board best (does NOT count for the hypothesis): node #{ob.id}, {score_key} {_fmt(ob.score)} "
                 f"({pct(rel(ob))} vs baseline), mechanism worth {pct(ob.attr_delta) if ob.attr_delta is not None else 'not measured'}")
    return L + [""]


def lesson_counters(lessons: list[dict], ev: list[dict]) -> str:
    """One line of learning-loop health (DESIGN.md §5.5.8): admission gates, lesson tests, outcomes."""
    from collections import Counter
    rej = Counter(l.get("cause") for l in lessons if l["status"] == "rejected")
    shown = [l for l in lessons if l["status"] not in ("rejected", "observation")]
    tested = [e for e in ev if e["type"] == "lesson_tested"]
    meth = Counter(e.get("method", "apply") for e in tested)
    st = Counter(l["status"] for l in shown)
    confirmed_once = {e["id"] for e in tested if e.get("status") == "confirmed"}
    false_conf = sum(1 for l in lessons if l["status"] == "refuted" and l["id"] in confirmed_once)
    parts = [f"admitted {len(shown)}",
             "rejected " + (", ".join(f"{g} {n}" for g, n in sorted(rej.items(), key=lambda x: str(x[0]))) or "0"),
             f"merged (G4) {sum(1 for e in ev if e['type'] == 'lesson_merged')}",
             f"within noise (G3) {sum(1 for l in lessons if l['status'] == 'observation')}",
             f"tests {len(tested)} ({', '.join(f'{m} {n}' for m, n in sorted(meth.items())) or 'none'}; "
             f"helped {sum(1 for e in tested if e.get('helped'))})",
             f"skipped tests {sum(1 for e in ev if e['type'] == 'lesson_test_skipped')}",
             f"confirmed {st.get('confirmed', 0)}, refuted {st.get('refuted', 0)}, unverified {st.get('unverified', 0)}",
             f"false confirms {false_conf}"]
    if any(e["type"] == "lesson_sharing_killed" for e in ev):
        parts.append("KILL SWITCH: sharing reduced to debug lessons")
    return "Learning loop: " + " · ".join(parts)


def build_report(run_dir: Path, score_key: str | None = None, stop: str | None = None) -> str:
    run_dir = Path(run_dir).resolve()
    st = RunState(run_dir)
    cfg = st.load_config()
    score_key = score_key or score_key_of(cfg.benchmark)
    nodes = st.nodes()
    if not nodes:
        return f"# MARBLE run report\n\n(no nodes yet in {run_dir})\n"
    ev = st.events()
    root = nodes[0]
    best = st.best() or root
    lessons = open_store(run_dir)
    incs = IncidentLog(run_dir).all()
    stop = stop or next((e.get("reason") for e in reversed(ev) if e["type"] == "run_stopped"), None)
    t0, t1 = ev[0]["t"], ev[-1]["t"]
    by_role: dict[str, float] = defaultdict(float)
    for e in ev:
        if e["type"] == "cost":
            by_role[e["role"]] += e.get("usd", 0.0)
    L = [f"# MARBLE run report: {Path(cfg.benchmark).name}", "",
         f"- run: `{run_dir}`", f"- search: {cfg.search}; stop reason: {stop}",
         f"- wall time: {(t1 - t0) / 60:.0f} min; cost: ${st.total_cost():.2f} of ${cfg.budget_usd:.2f} "
         f"({', '.join(f'{k} ${v:.2f}' for k, v in sorted(by_role.items(), key=lambda kv: -kv[1]))})",
         f"- nodes: {len(nodes)}; new bests: {sum(1 for e in ev if e['type'] == 'new_best') - 1}",
         *([f"- ⚠ **NOT A SEARCH RESULT: {why}.** 'best = baseline' here does not mean the ideas failed."]
           if (why := not_a_result(stop, nodes)) else []),
         *([f"- ⚠ **SUSPICIOUS: {sus}.**"] if (sus := insensitive_eval(nodes)) else []),
         f"- baseline: {score_key} = {_fmt(root.score)}",
         f"- **best: node #{best.id}, {score_key} = {_fmt(best.score)}**"
         + (f" (confirmation eval: {_fmt(best.full_score)})" if best.full_score is not None else ""), ""]
    L += hypothesis_section(cfg, nodes, ev, best, score_key, run_dir)
    # best path
    path, cur = [], best
    while cur is not None:
        path.append(cur)
        cur = st.get(cur.parent) if cur.parent is not None else None
    L += ["## Path to the best", ""]
    for n in reversed(path):
        L.append(f"1. #{n.id} {n.kind}: {_fmt(n.score)} {_idea(n)[:140]}")
    # timeline of bests
    bests = [e for e in ev if e["type"] == "new_best"]
    if len(bests) > 1:
        L += ["", "## Best score over time", "", "| min | node | " + score_key + " |", "|---|---|---|"]
        for e in bests:
            L.append(f"| {(e['t'] - t0) / 60:.0f} | #{e['node']} | {_fmt(e.get('score'))} |")
    # all nodes
    L += ["", "## Nodes", "", "| node | parent | kind | status | eval | score | confirm | beat parent | cost $ | idea |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n in nodes:
        conf = "" if not n.full_status else (_fmt(n.full_score) if n.full_status == "ok" else n.full_status)
        L.append(f"| {n.id}{' ★' if n.is_best else ''} | {n.parent if n.parent is not None else '-'} | {n.kind} | "
                 f"{n.status} | {n.eval_status or '-'} | {_fmt(n.score)} | {conf} | {'yes' if n.improved else ''} | "
                 f"{n.cost_usd:.2f} | {_idea(n)[:90].replace('|', '/')} |")
    if best.id != root.id and (run_dir / "best.patch").exists():
        L += ["", "Best change vs baseline: `best.patch`"]
    # lessons
    all_l = lessons.all()
    ls = [l for l in all_l if l["status"] != "observation"]
    if ls:
        L += ["", "## Lessons", "", lesson_counters(all_l, ev), "", "| id | type | status | trust | node | title |", "|---|---|---|---|---|---|"]
        for l in ls:
            p = l["trust_a"] / (l["trust_a"] + l["trust_b"])
            L.append(f"| {l['id']} | {l['type']} | {l['status']} | {p:.2f} | {l['node']} | {str(l['title'])[:100].replace('|', '/')} |")
        L.append(f"\n({sum(1 for l in lessons.all() if l['status'] == 'observation')} observations within noise not shown)")
    if incs:
        L += ["", f"## Inspector incidents ({len(incs)})", "", "| node | kind | action | detail |", "|---|---|---|---|"]
        for i in incs:
            L.append(f"| {i.get('node') or '-'} | {i['kind']} | {i['action']} | {str(i['detail'])[:160].replace('|', '/')} |")
    notes = read_control(run_dir).get("notes") or []
    if notes:
        L += ["", "## Human notes (control.json)", ""] + [f"- {n}" for n in notes]
    return "\n".join(L) + "\n"


def write_report(run_dir: Path, score_key: str | None = None, stop: str | None = None) -> Path:
    p = Path(run_dir) / "report.md"
    p.write_text(build_report(run_dir, score_key, stop))
    return p
