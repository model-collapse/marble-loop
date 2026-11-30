# Pre-registration: ablation-paradigm (written 2026-11-30, before any result)

## Question
Do the paradigm-switch fixes (DESIGN.md §5.6: scoped lessons, family ledger, plateau escalation) hurt or help a
greedy run in practice? Offline replay (replay-plateau-results.md) showed the planner switching mechanism more
often; this checks live runs, including implementation and evaluation.

## Design
- Variant `fixes`: current defaults (search greedy, lessons every 5th, history 25, all three fixes on).
- at-ode-brusselator, at-pagerank × seeds 0-3 = 8 runs; $5, 3 h, 25 iterations, max_no_improve 25 per run.
- Controls: the 8 `greedy` runs of ablation-long (same code except the fixes; historical, 2026-11-29).
- Cost: ≤ $40.

## Metric and analysis
Same as ablation-exploit: per-run log improvement; Δ = mean over benchmarks of the difference of means, SE
from per-benchmark variances; at the end and at 10 candidates. Also: pagerank runs ≥ 60× (greedy 3/4),
plateau re-analyses and blocked-family re-plans per run, $ per candidate, bad stops.

## Decision rule
1. Mechanics: plateau re-analysis fires in ≥ 6 of 8 runs and no run ends in a crash or dead loop; else fix first.
2. Regression: if Δ(fixes − greedy) < −0.3 at the end or at 10 candidates, the fixes default to OFF until the
   cause is understood.
3. Otherwise keep them ON by default. A positive Δ is reported but, at this power (≈ ±0.5 log detectable),
   is not claimed as an improvement.
