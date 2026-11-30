# Proposal ablation-fixes-m5 [proposed]

**Rationale.** Decides M5-FIXES-noregress, the only open question that could change the default (greedy with the fixes on) within the question's range. If the fixes hurt short runs, the default needs a guard based on the iteration budget. The design repeats ablation-m5 exactly: same 6 tasks, 2 seeds, $1.5 per run, 1 hour, 8 iterations. That lets ablation-m5.greedy serve as a historical control, so we only run the fixes arm. Estimated cost is about $18, against $40.95 left. Spread in ablation-m5 was low (CI half-widths of about 0.1-0.3 with 2 seeds across 6 tasks), so a non-inferiority check with a 0.3 margin has a realistic chance of a decisive verdict, unlike any long-horizon superiority test we could afford. Caveat: the control was run on another day, so model drift is a confounder. This is pre-registered with the control known in advance, as in ablation-paradigm.

- design: 3 benchmark(s) × 1 variant(s) × 2 seed(s) = 6 runs; per run {'budget_usd': 1.5, 'wall_hours': 1, 'max_iterations': 8}
- variants: {'fixes': {'search': 'greedy', 'family_ledger': True, 'escalate_on_plateau': True, 'scoped_lessons': True}}
- controls: ['ablation-m5']
- **cost: up to $9**
- smallest effect of interest: 0.3 log; MDE (80% power) 0.54 log

## Claims

- M5-FIXES-noregress: With the fixes on, greedy is not worse than plain greedy (ablation-m5.greedy) by more than 0.3 log at about 8 iterations. — compare {'a': 'fixes', 'b': 'ablation-m5.greedy', 'at': 'end'}, rule {'type': 'noninferiority', 'margin': 0.3}

## Warnings

- rationale mentions $18, but the computed cost is $9; the computed numbers are authoritative
- control ablation-m5: ran on code 4421432 (inferred from its start time); 7 commit(s) since touch src/ or benchmarks/ (5bb9d84 Research layer R2: claims/evidence/findings store, deterministic stats, pre-registration; f4e0a74 Paradigm switching on a plateau: scoped lessons, family ledger, escalation; 0d93c2b Default search = greedy (pre-registered ablation-exploit + literature review); d3222c6 ablate: measure the baseline in its calibration-only mode; robust report …): the comparison measures all of them, not only the proposed variant
- underpowered: MDE 0.54 log > smallest effect of interest 0.30; needs ~7 seeds per cell (≈ $32)
