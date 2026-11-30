# MARBLE experiment report

| variant | runs | median improvement (x) | at 5 / 10 / 25 candidates | mean log-improvement | mean $ | mean min to best |
|---|---|---|---|---|---|---|
| fixes | 8 | 279.769 | 196.262 / 313.413 / - | 5.6702 | 4.881 | 51.8 |

| benchmark | variant | seed | baseline | best | improvement (x) | $ | nodes | stop |
|---|---|---|---|---|---|---|---|---|
| at-ode-brusselator | fixes | s0 | 0.9842 | 690.1 | 701 | 4.86 | 16 | budget pace: $0.14 left < typical iteration $0.30 |
| at-ode-brusselator | fixes | s1 | 0.9802 | 2135 | 2.18e+03 | 4.88 | 18 | budget pace: $0.12 left < typical iteration $0.27 |
| at-ode-brusselator | fixes | s2 | 0.9818 | 1156 | 1.18e+03 | 5.01 | 13 | budget exhausted before implementer (remaining $-0.01) |
| at-ode-brusselator | fixes | s3 | 0.9678 | 836 | 864 | 4.75 | 15 | budget pace: $0.24 left < typical iteration $0.32 |
| at-pagerank | fixes | s0 | 0.945 | 62.94 | 66.6 | 4.88 | 15 | budget pace: $0.12 left < typical iteration $0.33 |
| at-pagerank | fixes | s1 | 0.9421 | 105.2 | 112 | 4.89 | 13 | budget pace: $0.11 left < typical iteration $0.38 |
| at-pagerank | fixes | s2 | 0.9436 | 62.37 | 66.1 | 4.95 | 16 | budget nearly exhausted ($0.05 left) |
| at-pagerank | fixes | s3 | 0.9468 | 62.2 | 65.7 | 4.82 | 17 | budget pace: $0.18 left < typical iteration $0.28 |

# Pre-registered analysis (experiments/analyze_paradigm.py; plan: ablation-paradigm-plan.md)

## Pre-registered comparison (log scale; + = fixes better)

| comparison | end of run | at 10 candidates |
|---|---|---|
| fixes − greedy | +0.39 (se 0.25, ×1.48) | +0.37 (se 0.29, ×1.45) |

## Per run (fixes)

| benchmark | seed | improvement (x) | plateau analyses | blocked re-plans | nodes | $ | stop |
|---|---|---|---|---|---|---|---|
| at-ode-brusselator | s0 | 701.2 | 1 | 0 | 16 | 4.86 | budget pace: $0.14 left < typical iteration $0.30 |
| at-ode-brusselator | s1 | 2178 | 1 | 0 | 18 | 4.88 | budget pace: $0.12 left < typical iteration $0.27 |
| at-ode-brusselator | s2 | 1177 | 1 | 0 | 13 | 5.01 | budget exhausted before implementer (remaining $-0.01) |
| at-ode-brusselator | s3 | 863.9 | 0 | 0 | 15 | 4.75 | budget pace: $0.24 left < typical iteration $0.32 |
| at-pagerank | s0 | 66.6 | 1 | 0 | 15 | 4.88 | budget pace: $0.12 left < typical iteration $0.33 |
| at-pagerank | s1 | 111.6 | 0 | 0 | 13 | 4.89 | budget pace: $0.11 left < typical iteration $0.38 |
| at-pagerank | s2 | 66.1 | 2 | 0 | 16 | 4.95 | budget nearly exhausted ($0.05 left) |
| at-pagerank | s3 | 65.7 | 2 | 0 | 17 | 4.82 | budget pace: $0.18 left < typical iteration $0.28 |

pagerank runs ≥ 60×: fixes 4/4, greedy 3/4
mean $ per candidate, fixes: 0.322
mean $ per candidate, greedy: 0.295

## Decision rule

1. mechanics: plateau re-analysis in 6/8 runs, bad stops 0 -> PASS
2. regression vs greedy (end +0.39, at10 +0.37; threshold -0.30) -> no large regression
=> keep the fixes ON by default

## Attribution (post hoc, not pre-registered)
- pagerank s2/s3: plateau re-analysis at #9/#8, native C-kernel jump at #9/#12 (escalation preceded the switch).
- pagerank s0/s1: compiled-kernel jump at #5/#7, before any plateau (escalation not involved; ledger/scoped
  lessons or chance).
- ode_brusselator: plateau analyses late (#14-18), after most gains.
- To verify before claiming results: pagerank s1 used a multithreaded C kernel (fair vs controls on a 6-CPU
  slot?); ode s2 "limit cycle period skipping" passed the correctness check but may exploit problem structure.
