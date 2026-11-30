# Proposal fixes-m5-concurrent [proposed]

**Rationale.** This decides M5-FIXES-noregress, the only open claim and the only one that could change the default for short runs (whether fixes stay on at ~8 iterations). It addresses the human's review in two ways. First, the control is plain greedy on the current code, run at the same time (family_ledger, escalate_on_plateau and scoped_lessons all off), not the stale ablation-m5.greedy. That isolates the fixes from the commits that changed greedy and from model drift. Second, it uses only the 3 in-scope AlgoTune tasks from ablation-m5. The per-run settings match ablation-m5 ($1.5, 1 h, 8 iterations), so that experiment's run-to-run spread is the right pilot. 3 seeds × 3 tasks × 2 variants = 18 runs, at most $27. Two seeds ($18) would give a CI half-width of about 0.28, which leaves a 0.3 margin roughly a coin flip, so it would probably end inconclusive and waste the money.

- design: 3 benchmark(s) × 2 variant(s) × 3 seed(s) = 18 runs; per run {'budget_usd': 1.5, 'wall_hours': 1, 'max_iterations': 8, 'search': 'greedy'}
- variants: {'fixes': {'family_ledger': True, 'escalate_on_plateau': True, 'scoped_lessons': True}, 'plain': {'family_ledger': False, 'escalate_on_plateau': False, 'scoped_lessons': False}}
- controls: -
- **cost: up to $27**
- smallest effect of interest: 0.3 log; MDE (80% power) 0.44 log

## Claims

- M5-FIXES-noregress: With the paradigm-switch fixes on (family_ledger, escalate_on_plateau, scoped_lessons), greedy is not worse than plain greedy on the same code by more than 0.3 log after about 8 iterations on the in-scope ablation-m5 AlgoTune tasks (pagerank, ode_brusselator, count_connected_components). — compare {'a': 'fixes', 'b': 'plain', 'at': 'end'}, rule {'type': 'noninferiority', 'margin': 0.3}

## Warnings

- rationale mentions $18, but the computed cost is $27; the computed numbers are authoritative
- underpowered: MDE 0.44 log > smallest effect of interest 0.30; needs ~7 seeds per cell (≈ $63)
