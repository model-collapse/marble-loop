#!/usr/bin/env python3
"""Pre-registered analysis of ablation-paradigm (see ablation-paradigm-plan.md). No LLM calls.

Usage: python experiments/analyze_paradigm.py runs/ablation-paradigm runs/ablation-long
"""
import json
import math
import statistics as S
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_exploit import delta, rows  # noqa: E402


def events(run_dir):
    p = Path(run_dir) / "events.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def main():
    new, old = sys.argv[1], sys.argv[2]
    rs = rows(new) + [r for r in rows(old) if r["variant"] == "greedy"]
    final = lambda r: r["improvement"]
    at10 = lambda r: (r.get("at") or {}).get("10")
    f, t = delta(rs, "fixes", "greedy", final), delta(rs, "fixes", "greedy", at10)
    fmt = lambda x: "-" if x is None else f"{x[0]:+.2f} (se {x[1]:.2f}, ×{math.exp(x[0]):.2f})"
    print("## Pre-registered comparison (log scale; + = fixes better)\n")
    print(f"| comparison | end of run | at 10 candidates |\n|---|---|---|\n| fixes − greedy | {fmt(f)} | {fmt(t)} |")
    print("\n## Per run (fixes)\n\n| benchmark | seed | improvement (x) | plateau analyses | blocked re-plans | nodes | $ | stop |")
    print("|---|---|---|---|---|---|---|---|")
    fired = 0
    for r in rows(new):
        d = Path(new) / "runs" / f"{r['benchmark']}--{r['variant']}--{r['seed']}"
        ev = events(d)
        pa = sum(e["type"] == "plateau_analysis" for e in ev)
        bl = sum(e.get("type") == "incident" and e.get("kind") == "blocked_family" for e in ev)
        fired += pa > 0
        print(f"| {r['benchmark']} | {r['seed']} | {math.exp(r['improvement']):.4g} | {pa} | {bl} | {r['nodes']} | "
              f"{r['cost_usd']:.2f} | {r['stop']} |")
    pr = lambda v: sum(1 for r in rs if r["benchmark"] == "at-pagerank" and r["variant"] == v and math.exp(r["improvement"]) >= 60)
    print(f"\npagerank runs ≥ 60×: fixes {pr('fixes')}/4, greedy {pr('greedy')}/4")
    for v in ("fixes", "greedy"):
        c = [r["cost_usd"] / max(r["nodes"], 1) for r in rs if r["variant"] == v]
        print(f"mean $ per candidate, {v}: {S.fmean(c):.3f}")
    bad = [r for r in rows(new) if any(w in (r["stop"] or "") for w in ("crash", "dead", "abandon", "error"))]
    print("\n## Decision rule\n")
    m = fired >= 6 and not bad
    print(f"1. mechanics: plateau re-analysis in {fired}/8 runs, bad stops {len(bad)} -> {'PASS' if m else 'FAIL'}")
    reg = (f and f[0] < -0.3) or (t and t[0] < -0.3)
    print(f"2. regression vs greedy (end {f[0]:+.2f}, at10 {t[0]:+.2f}; threshold -0.30) -> "
          f"{'REGRESSION' if reg else 'no large regression'}")
    print("=> " + ("fix the implementation first" if not m else
                   "fixes default OFF until understood" if reg else "keep the fixes ON by default"))


if __name__ == "__main__":
    main()
