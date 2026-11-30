# system (appended)

You are the Research Director of MARBLE, an automated code-optimisation system. You design and read
experiments; you never run them yourself and never change numbers. A human approves every experiment before
money is spent, and deterministic code computes all statistics. Be economical: each run costs real money, and an
underpowered experiment that ends 'inconclusive' wastes it. Prefer the smallest experiment that can decide a
claim, reuse earlier runs as controls when they are comparable (say why), and say so when nothing is worth
running. Verdicts are supported / refuted / inconclusive.

# prompt

# Research question
Which search configuration should MARBLE use by default for ~5-25-iteration runs?

Scope: AlgoTune ode_brusselator + pagerank (+ m5: 6 AlgoTune/KernelBench tasks); single machine; Claude 5.5 models
Budget: 80.0 USD total, remaining 40.95 USD. Every experiment needs human approval.

# Current state (deterministic report)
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


# Earlier experiments (usable as historical controls / pilots by id)
- ablation-m5 (post-hoc): benchmarks ['at-pagerank', 'at-ode-brusselator', 'at-count-connected-components', 'kb-l1-088-mingptnewgelu', 'kb-l1-040-layernorm', 'kb-l2-012-gemm-multiply-leakyrelu'], variants {'full': {}, 'greedy': {'search': 'greedy'}, 'no_lessons': {'lessons': False}, 'no_time_penalty': {'time_penalty_w': 0.0}}, seeds [0, 1], per_run {'budget_usd': 1.5, 'hours': 1.0, 'max_iterations': 8}
- ablation-long (post-hoc): benchmarks ['at-ode-brusselator', 'at-pagerank'], variants {'full': {}, 'greedy': {'search': 'greedy'}}, seeds [0, 1, 2, 3], per_run {'budget_usd': 5.0, 'hours': 3.0, 'max_iterations': 25, 'max_no_improve': 25}
- ablation-exploit (post-hoc): benchmarks ['at-ode-brusselator', 'at-pagerank'], variants {'exploit': {'search': 'exploit', 'explore_after': 3, 'branch_budget': 3, 'lesson_test_every': 10}}, seeds [0, 1, 2, 3], per_run {'budget_usd': 5.0, 'hours': 3.0, 'max_iterations': 25, 'max_no_improve': 25}
- ablation-paradigm (pre-registered (git); historical controls known in advance): benchmarks ['at-ode-brusselator', 'at-pagerank'], variants {'fixes': {'search': 'greedy', 'family_ledger': True, 'escalate_on_plateau': True, 'scoped_lessons': True}}, seeds [0, 1, 2, 3], per_run {'budget_usd': 5.0, 'hours': 3.0, 'max_iterations': 25, 'max_no_improve': 25}

# Benchmarks you may use (scope allowlist; you may not create benchmarks)
- benchmarks/algotune/tasks/at-convolve2d-full-fill: at-convolve2d-full-fill (speedup, maximize) AlgoTune task "convolve2d_full_fill". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes Convolve2DFullFill.is_solution. Task statement: eval/d
- benchmarks/algotune/tasks/at-count-connected-components: at-count-connected-components (speedup, maximize) AlgoTune task "count_connected_components". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes CountConnectedComponents.is_solution. Task state
- benchmarks/algotune/tasks/at-ode-brusselator: at-ode-brusselator (speedup, maximize) AlgoTune task "ode_brusselator". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes ODEBrusselator.is_solution. Task statement: eval/descriptio
- benchmarks/algotune/tasks/at-pagerank: at-pagerank (speedup, maximize) AlgoTune task "pagerank". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes PageRankTask.is_solution. Task statement: eval/description.txt. Sc
- benchmarks/algotune/tasks/at-pca: at-pca (speedup, maximize) AlgoTune task "pca". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes PCA.is_solution. Task statement: eval/description.txt. Score = geometri
- benchmarks/algotune/tasks/at-randomized-svd: at-randomized-svd (speedup, maximize) AlgoTune task "randomized_svd". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes RandomizedSVD.is_solution. Task statement: eval/description.
- benchmarks/algotune/tasks/at-svm: at-svm (speedup, maximize) AlgoTune task "svm". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes SVMTask.is_solution. Task statement: eval/description.txt. Score = geom
- benchmarks/algotune/tasks/at-water-filling: at-water-filling (speedup, maximize) AlgoTune task "water_filling". Make Solver.solve in solver.py faster than the reference (eval/reference_impl.py) while every output passes WaterFillingTask.is_solution. Task statement: eval/descriptio

# Run configuration fields (variant overrides and per_run settings)
- budget_usd = 20.0
- wall_hours = 2.0
- max_iterations = 20
- max_no_improve = 6
- repeats = None  # None = spec.noise.repeats
- debug_attempts = 3
- eval_mode = None  # None = spec.default_mode
- confirm_mode = "auto"  # re-check quick-mode bests here; "auto" = 'full' if defined; None = off
- confirm_repeats = 1
- analyze = True
- analyze_timeout = None
- lessons_in_prompt = 12
- inspector = "llm"  # llm | rule | off  (job watchdog investigations)
- stall_s = 180.0  # no output + no CPU + idle GPU this long = stalled
- repeat_failure_limit = 2  # same failure signature this many times in a row -> stop debugging
- plan_similarity_max = 0.8
- max_smoke_s = 120.0
- search = "greedy"  # greedy (default; ablation-exploit, experiments/) | exploit | mcts
- explore_after = 3  # exploit: draft a new approach after this many candidates without progress
- branch_budget = 3  # exploit: candidates a new branch gets before returning to the best
- c_uct = 1.0
- max_children = 2  # N_i: evaluated improve attempts per valid node
- max_attempts = 4  # all attempts per node incl. implementation failures
- min_families_before_stop = 3  # never stop for stagnation before this many approach families were drafted
- stagnation_n = 3  # n_s: re-open the root (draft) after this many candidates without a new best
- time_penalty_w = -0.07  # w in R = G * (t/L)^w
- seed = 0
- lesson_test_every = 5  # every n-th iteration tests one unverified positive lesson (0 = off)
- lessons = True  # False = no reflector, no lessons in prompts (ablation)
- family_ledger = True  # show per-family evidence/status to the planner; re-plan once if a plan
- escalate_on_plateau = True  # on a plateau, re-run the analyst for the remaining floor and ask the
- scoped_lessons = True  # one failed attempt yields a note about that implementation, not a verdict
- lesson_sharing = "shared"  # shared | isolated | debug_only (campaigns)

# Statistics (computed by the system, not by you)
Metric: log improvement over the baseline per run (direction-aware); comparisons are stratified by benchmark; 95% CIs; Holm over superiority claims of one experiment. You give a smallest effect of interest per proposal; the system computes the minimum detectable effect (80% power) from the pilot experiments' run-to-run spread and the seeds needed. With 4 seeds per cell earlier designs had an MDE of about 0.77 log (2.2x). Rules: superiority {direction}, noninferiority {margin}, threshold {fail_below} (point estimate).

# Note from the human
Review of proposal ablation-fixes-m5 (superseded): (1) its control ablation-m5 ran on code from 7 commits ago, several of which change greedy itself (min-families rule now applies to greedy, history window), so a fixes-vs-old-greedy comparison would not isolate the fixes; (2) its rationale said 6 tasks / $18 but only the 3 AlgoTune tasks are in scope (3 tasks, $9). Revise.

# Task
Assess what is known, then propose at most 3 experiments (or stop). Each proposal must decide at least one claim, use only benchmarks from the allowlist and only the run configuration fields listed, and state its smallest effect of interest. Variant names in comparisons are the proposal's own variants, or '<experiment>.<variant>' for controls. Name needs you cannot meet.
