# Literature review: search policy and memory for budget-limited LLM optimization agents

Status: 2026-11-30. Question: which default search policy (greedy / exploit-first / MCTS / evolutionary) and
how much experience memory should MARBLE use at ~10–50 candidate evaluations per run? Full texts were read
(arXiv HTML/PDF); values marked ≈ are read off figures. Extraction was done by four parallel readers and
not every number was re-checked by hand — cite the papers, not this page.

## 1. Search policy

| Paper | Comparison | Budget | Result | Noise / caveats |
|---|---|---|---|---|
| AIRA-dojo (2507.02554) | greedy vs MCTS vs evolutionary × operator sets | 24 h (90 h appendix), MLE-bench Lite | AIDE operators: policies tied (34.6–39.8%); AIRA operators: greedy 45.5 / MCTS 47.0 / evo 42.7 (R1), 47.7 / 47.3 / 43.6 (o3); at 90 h MCTS overfits after ~50 h, greedy peaks ≈53% | 10–20 seeds, bootstrap CIs ±3–5; better operators +5.7 pts > any policy effect; greedy overfits validation most (top-3 re-selection recovers ≈10 pts) |
| MARS (2602.02660) | greedy vs vanilla MCTS vs budget-aware MCTS | 24 h | ≈0.59 / 0.64 / 0.74 (Lite); greedy > vanilla on the High split | 3 runs; greedy also lacks the time penalty (confounded) |
| AIRA₂ (2603.26499) | evolution vs independent best-of-K | 3–72 h | best-of-K leads early, evo later (76.0 vs 65.2 at 72 h) | 3 seeds; no greedy arm |
| Ideation diversity (2511.15593) | "be similar" prompt in greedy & MCTS | 24 h | −6.9 / −8.4 pts | CIs; half from 2 tasks; temperature alone no effect |
| ShinkaEvolve (2509.19349) | hill climbing vs weighted vs best-of-N | 150 evals | hill climbing leads until ≈20 evals, weighted ahead after (≈2.63 vs 2.57) | 1 run, one task |
| Snell et al. (2408.03314) | sequential vs parallel; beam vs best-of-N | 4–256 samples | sequential/beam best at low budget and easy problems | MATH; no CIs |
| LLM-EPS (2407.10873) | (1+1) hill climbing vs FunSearch/EoH/ReEvo | 500–10k evals | no consistent winner; hill climbing competitive, high variance | 5 runs |
| Hill Sampling (2609.25510) | batched hill climbing vs diversity/archive variants | ≥5k completions | hill climbing best or tied; diversity mechanisms no significant gain | 3 seeds; very large budgets |
| Scattered Forest Search (2411.05010) | line/MCTS/BoN/GA vs diverse forest | 10–40 solutions | diverse seeding +7 pts; line worst pass@1 but best pass@any | no seeds; noisy tests |
| SWE-Search (2410.20285) | MCTS vs linear agent | 100 iterations | +23% rel., but ≈ equal to 5 linear runs with oracle pick; 5–14× cost | no seeds |
| AdaExplore (2604.16625) | tree vs chain; memory | 50–200 steps | chain + memory ≈ tree at ~25 steps; tree ahead from 100 steps (3.11 vs 2.88) | no seeds |
| CudaForge (2511.01884) | judge feedback; rounds | 10–30 rounds | 1.11× → 1.68× with judge; 24 NCU metrics beat full NCU (1.77 vs 1.41); gains slow after 10 rounds | no seeds |
| MLE-STAR (2506.15692) | targeted block refinement vs AIDE | 24 h | 43.9 ± 6.2 vs 25.8 ± 5.4 | 3 seeds; multiple components differ |
| R&D-Agent (2505.14738) | tree vs chain; memory; RAG | 12 h | chain 25.3 vs 35.1 (but 19 vs 46 loops); no memory 32.0; RAG hurt | single-run ablations |

**Reading.** No paper shows a robust policy-only effect at our budget. Low-exploration methods tie or lead
early; exploratory methods catch up or lead after tens to hundreds of evaluations (hours), when evaluation
noise is controlled. Larger and more consistent levers: operator quality and feedback, diversity of ideas,
and reliability of the score (final re-selection).

## 2. Memory / reflection

| Paper | Mechanism vs baseline | Result | Conditions |
|---|---|---|---|
| Reflexion (2303.11366) | reflections vs none | gains with oracle signal/tests; reflection without tests hurt (0.52 vs 0.60); null for weak models | no CIs |
| ExpeL (2308.10144) | insights + retrieval | +11 / +19 pts; feeding reflections into extraction hurt (39 → 29) | large experience sets |
| AWM (2409.07429) | induced workflows | 35.5 vs 15.0; raw-trajectory rule variant 35.6 | over-following workflows |
| ReasoningBank (2509.25140) | strategies from successes + failures | +4.6–8.3 SR; 1 retrieved item best (49.7), 4 items 44.4 | hundreds of tasks |
| MARS (2602.02660) | comparative lessons vs none | ≈+0.22 medal rate (Lite); ≈12% of lessons causally wrong | 24 h, 3 runs |
| Huang et al. (2310.01798) | intrinsic self-correction | accuracy drops without oracle labels | reasoning only |
| Olausson et al. (2306.09896) | self-repair vs resampling, equal budget | 0.97–1.08×, often null at small budgets | feedback quality is the bottleneck |
| Xiong et al. (2505.16067) | add-all episodic memory | worse than fixed memory; error propagation | thousands of tasks |
| ReEvo (2402.01145) | reflections in evolutionary search | small gains, black-box within ± | 100 evals; budget/model dependent |

**Reading.** Memory pays off with reliable feedback and long horizons; at small budgets it is often null, and
wrong or excessive memories hurt. Keep lessons few, comparative and tied to measurements.

## 3. Consequences for MARBLE (2026-11-30)

- Our data agree: ablation-m5 (~5 iterations) and ablation-long (~20) found no benefit from MCTS or lessons;
  greedy was ahead early. A pre-registered confirmation of an exploit-first hybrid (experiments/
  ablation-exploit-*) tied greedy at the end but trailed after 10 candidates (−0.45, se 0.22), so per the
  pre-registered rule the default is **greedy + the min-families anti-give-up rule**; `exploit`/`mcts` opt-in.
- Not yet acted on: fewer injected lessons; top-k re-selection at the end for proxy-scored benchmarks;
  investing in operators (profiler/judge feedback, targeted refinement) rather than policy.
- Detecting policy differences reliably needs ≥ 10 seeds per task (AIRA-dojo App. I); our designs only
  detect ≈1.7× effects.
