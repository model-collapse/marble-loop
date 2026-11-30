#!/usr/bin/env python3
"""Offline replay: at the final plateau of stalled runs, does the planner change mechanism with the fixes on?

For each run: copy the run directory, open a Controller on the copy (no evaluation is run), and ask the
analyst + planner for the next candidate of the current best, exactly as the loop would — once with the three
paradigm-switch fixes OFF (family_ledger, escalate_on_plateau, scoped_lessons) and once ON, `--samples` times.
Only LLM calls are paid for (planner; analyst only when ON re-analyses the plateau).

Metric (decided before running): share of chosen ideas that change the mechanism of the dominant cost
(native / C-API / C extension / Cython / compiled or JIT kernel) vs. another variant at the same level.
Secondary: chosen family blocked (saturated/closed) by the ledger. The text of every plan is saved for reading.

Usage: python experiments/replay_plateau.py OUT RUN_DIR... [--samples 2] [--max-usd 6]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marble import roles                                    # noqa: E402
from marble.agents import READ_TOOLS                        # noqa: E402
from marble import resources as R                          # noqa: E402
from marble.launcher import LocalLauncher                   # noqa: E402
from marble.runstate import RunState                        # noqa: E402
from marble.search import Controller                        # noqa: E402

MECHANISM = re.compile(r"\b(C[- ]API|PyList_GET_ITEM|Python\.h|ctypes|cffi|C extension|C function|in C\b|native|"
                       r"Cython|numba|@njit|\bjit\b|LLVM|compiled (kernel|loop|function))", re.I)
FLAGS = ("family_ledger", "escalate_on_plateau", "scoped_lessons")


def replay(run: Path, on: bool, sample: int, out: Path) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="marble-replay-"))
    try:
        cp = tmp / run.name
        shutil.copytree(run, cp, ignore=shutil.ignore_patterns("*.log", "heartbeat"))
        st = RunState(cp)
        cfg = st.load_config()
        for f in FLAGS:
            setattr(cfg, f, on)
        cfg.search = "greedy"
        cfg.budget_usd = st.total_cost() + 3.0
        res = run.parent / f"{run.name}.resources.yaml"
        launcher = LocalLauncher(R.slots_from(R.load_resources(res)))
        ctl = Controller(cp, launcher, cfg, log=lambda s: None)
        parent = ctl.state.best()
        node = ctl.state.new_node(parent.id, "improve")
        wt = ctl.ws.add_worktree(node.id, parent.sha)
        plateau = ""
        if on:
            plateau = ctl._plateau_reason(parent) or (
                f"The best (#{parent.id}) has not changed in the last "
                f"{sum(1 for n in ctl.state.nodes() if n.id > parent.id and n.finished)} candidates.")
        findings = ctl.findings_for(parent, node, wt, plateau=plateau)
        directive = ctl.directive(parent, "improve", node, escalate=findings.get("floor") if plateau else None)
        lq = json.dumps(findings)[:3000]
        sol = ("solution_pos", "solution_neg", "impl_note", "inspection")
        prompt = roles.planner_prompt(findings=findings, history=ctl.history(), lessons=ctl.lessons_text(lq, sol),
                                      best_label=f"node #{parent.id}", directive=directive)
        pr = ctl.agent("planner", node, cwd=wt, tools=READ_TOOLS, schema=roles.PLANNER_SCHEMA, prompt=prompt)
        plan = pr.output if pr.ok else None
        reconsidered = False
        if plan and on:
            p2 = ctl._reconsider_blocked(plan, node, findings, lq, sol, parent, wt, directive)
            reconsidered, plan = p2 is not plan, p2
        cost = ctl.state.total_cost() - RunState(run).total_cost()
        ch = next((h for h in (plan or {}).get("hypotheses", []) if h.get("id") == plan.get("chosen")), {}) if plan else {}
        rec = {"run": run.name, "fixes": "on" if on else "off", "sample": sample, "best": parent.id,
               "best_score": parent.score, "plateau": plateau, "floor": findings.get("floor"),
               "family": ch.get("family"), "idea": ch.get("idea"), "plan": (plan or {}).get("plan"),
               "hypotheses": (plan or {}).get("hypotheses"), "reconsidered": reconsidered,
               "mechanism_change": bool(MECHANISM.search(f"{ch.get('idea', '')} {(plan or {}).get('plan', '')}")),
               "cost_usd": round(cost, 4), "error": None if pr.ok else pr.error}
        (out / f"{run.name}--{rec['fixes']}--{sample}.json").write_text(json.dumps(rec, indent=2))
        (out / f"{run.name}--{rec['fixes']}--{sample}.prompt.txt").write_text(prompt)
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-usd", type=float, default=6.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spent, rows = 0.0, []
    for s in range(a.samples):
        for r in a.runs:
            for on in (False, True):
                if spent >= a.max_usd:
                    print(f"cost cap ${a.max_usd} reached; stopping")
                    break
                rec = replay(Path(r).resolve(), on, s, out)
                spent += rec["cost_usd"]
                rows.append(rec)
                print(f"{rec['run']:34} fixes={rec['fixes']:3} s{s} mech={'Y' if rec['mechanism_change'] else '-'} "
                      f"recons={'Y' if rec['reconsidered'] else '-'} ${rec['cost_usd']:.2f} [{rec['family']}] "
                      f"{(rec['idea'] or rec['error'] or '')[:110]}", flush=True)
    for f in ("off", "on"):
        rs = [r for r in rows if r["fixes"] == f]
        print(f"fixes {f}: mechanism change {sum(r['mechanism_change'] for r in rs)}/{len(rs)}")
    print(f"total ${spent:.2f}")
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
