# Research: Which search configuration should MARBLE use by default for ~5-25-iteration runs?

- directory: `/home/ubuntu/autoresearch/research/search-policy`
- scope: AlgoTune ode_brusselator + pagerank (+ m5: 6 AlgoTune/KernelBench tasks); single machine; Claude 5.5 models

## Claims

| claim | text | status |
|---|---|---|
| M5-greedy | full MARBLE (MCTS + lessons + time penalty) beats greedy at ~5 iterations | **inconclusive (post-hoc)** |
| M5-lessons | lessons help at ~5 iterations (full beats no_lessons) | **inconclusive (post-hoc)** |
| M5-time-penalty | the MARS time penalty helps at ~5 iterations (full beats no_time_penalty) | **inconclusive (post-hoc)** |
| LONG-greedy | full MARBLE beats greedy at ~20 iterations (end of run) | **inconclusive (post-hoc)** |
| LONG-greedy-early | full MARBLE beats greedy after 10 candidates | **inconclusive (post-hoc)** |
| EXPLOIT-noregress-10 | exploit-first is not worse than greedy by more than 0.3 log after 10 candidates | **refuted (post-hoc)** |
| EXPLOIT-noregress-end | exploit-first is not worse than greedy by more than 0.3 log at the end of a ~20-iteration run | **supported (post-hoc)** |
| FIXES-better | the paradigm-switch fixes improve greedy at the end of a run (reported, not claimed) | **inconclusive** |
| FIXES-noregress-10 | the paradigm-switch fixes do not make greedy worse by more than 0.3 log after 10 candidates | **supported** |
| FIXES-noregress-end | the paradigm-switch fixes do not make greedy worse by more than 0.3 log at the end of a run | **supported** |
| M5-FIXES-noregress | With the paradigm-switch fixes on (family_ledger, escalate_on_plateau, scoped_lessons), greedy is not worse than plain greedy by more than 0.3 log after about 8 iterations on the six ablation-m5 tasks. | **open** |

## Findings

| experiment | registration | claim | verdict | effect (log) | 95% CI | p (Holm-adjusted for superiority claims) | why |
|---|---|---|---|---|---|---|---|
| ablation-m5 | post-hoc | M5-greedy | inconclusive | -0.059 | [-0.260, +0.141] | 1 | diff -0.059, p_adj 1 >= 0.05 |
| ablation-m5 | post-hoc | M5-lessons | inconclusive | -0.200 | [-0.510, +0.109] | 0.612 | diff -0.200, p_adj 0.612 >= 0.05 |
| ablation-m5 | post-hoc | M5-time-penalty | inconclusive | -0.028 | [-0.133, +0.077] | 1 | diff -0.028, p_adj 1 >= 0.05 |
| ablation-long | post-hoc | LONG-greedy | inconclusive | -0.240 | [-0.778, +0.298] | 0.382 | diff -0.240, p_adj 0.382 >= 0.05 |
| ablation-long | post-hoc | LONG-greedy-early | inconclusive | -0.471 | [-0.945, +0.002] | 0.102 | diff -0.471, p_adj 0.102 >= 0.05 |
| ablation-exploit | post-hoc | EXPLOIT-noregress-10 | refuted | -0.450 | [-0.886, -0.014] | 0.0433 | diff -0.450 < -0.3 |
| ablation-exploit | post-hoc | EXPLOIT-noregress-end | supported | -0.048 | [-0.543, +0.447] | 0.849 | diff -0.048 >= -0.3 |
| ablation-paradigm | pre-registered (git); historical controls known in advance | FIXES-better | inconclusive | +0.391 | [-0.100, +0.882] | 0.118 | diff +0.391, p_adj 0.118 >= 0.05 |
| ablation-paradigm | pre-registered (git); historical controls known in advance | FIXES-noregress-10 | supported | +0.372 | [-0.190, +0.934] | 0.195 | diff +0.372 >= -0.3 |
| ablation-paradigm | pre-registered (git); historical controls known in advance | FIXES-noregress-end | supported | +0.391 | [-0.100, +0.882] | 0.118 | diff +0.391 >= -0.3 |

## Experiments

| id | registration | status | cost estimate | power |
|---|---|---|---|---|
| ablation-m5 | post-hoc | analyzed | $72 | - |
| ablation-long | post-hoc | analyzed | $80 | - |
| ablation-exploit | post-hoc | analyzed | $40 | - |
| ablation-paradigm | pre-registered (git); historical controls known in advance | analyzed | $40 | - |

## Deviations and notes

- ablation-m5: registration note: registered 2026-11-30 after the results (retrospective)
- ablation-long: registration note: registered 2026-11-30 after the results (retrospective)
- ablation-exploit: registration note: decision rule written in experiments/ablation-exploit-plan.md before the runs, but only committed afterwards (0d93c2b); not verifiable, so post-hoc
- ablation-m5: analysis data snapshot data.json sha256 14df5ed5e38aa01d (48 runs)
- ablation-long: analysis data snapshot data.json sha256 7337533674ba3474 (16 runs)
- ablation-exploit: analysis data snapshot data.json sha256 2a1b83a268a282c0 (24 runs)
- ablation-paradigm: analysis data snapshot data.json sha256 a856cadff5885bbd (24 runs)
- ablation-long: CORRECTION: DESIGN.md §12.7 called greedy 'significantly ahead early' (-0.47, se 0.16) from a seed-paired analysis; seeds do not pair LLM runs, so the registered stratified unpaired analysis applies: -0.47, se 0.24, Holm p 0.10 -> inconclusive.
- ablation-exploit: CORRECTION: the plan's power note said the design detects ~±0.5 log (~1.7x); that is the CI half-width. The 80%-power minimum detectable effect with 4 seeds per cell is ~0.77 log (~2.2x).
- ablation-paradigm: CORRECTION: same power note as ablation-exploit: MDE (80% power) ~0.77 log (~2.2x), not ~0.5.

## Limitations

- historical controls (run on another day; model drift is an unmeasured confounder): ablation-exploit: runs/ablation-long; ablation-paradigm: runs/ablation-long
- verdicts are three-valued; *inconclusive* means the data cannot decide, not that effects are equal
- post-hoc findings were registered after their results existed and are exploratory
