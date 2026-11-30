# Design: the research layer (MARBLE → research engine)

Status: v0.3 · 2026-11-30 (R1-R3 implemented) · builds on DESIGN.md (the optimizer: runs, campaigns, experiments)

## 1. Why

MARBLE today is an **autonomous optimizer**: given a metric and a budget it finds code that scores better.
It answers *"what scores best?"*. A research engine answers *"what is true here, why, and how sure are we?"*
— and produces findings with evidence, not just a best patch.

Example questions it should handle (all computational, with automatic evaluators):
- "Which changes to `train.py` improve val_bpb at a fixed 5-minute budget, and why?"
- "When does kernel fusion pay off on this GPU — and when does it not?"
- "Does full MARBLE beat greedy search once runs are long?" (the question we are answering by hand now)
- "Why did Strassen give 1.25x on this GEMM, what does it cost in accuracy, does it transfer to other shapes?"

Non-goals (v1): research without an automatic measurement (human studies, wet lab), literature-only reviews,
fully autonomous paper writing.

## 2. Core concepts

```
Question ──► Claims (falsifiable hypotheses) ──► Experiments (pre-registered) ──► Evidence ──► Findings
   ▲                                                                                         │
   └──────────────────── next question / refinement ◄────────────────────────────────────────┘
```

| Concept | What it is | Stored as |
|---|---|---|
| **Question** | the user's research question + scope + budget | `research.json` |
| **Claim** | a falsifiable statement, e.g. "full MARBLE reaches a ≥30% higher best score than greedy at 25 iterations on benchmarks with headroom" | claims table: text, status (open / supported / refuted / inconclusive), confidence, evidence links |
| **Experiment** | a pre-registered test of one or more claims: design, variables, controls, seeds, metric, analysis plan, decision rule, cost | `experiments/<id>/plan.json` written **before** any result |
| **Evidence** | measurements with uncertainty (per run / per seed), linked to exact commits, configs, hardware | evidence table + run directories |
| **Finding** | a claim with a verdict, effect size + confidence interval, limitations | findings in the report |

## 3. Experiment types (all executed by existing MARBLE machinery)

| Type | Answers | Executor |
|---|---|---|
| **optimize** | "how far can it go?" | `marble run` / `marble campaign` |
| **ablate-best** | "which parts of the best solution matter?" — revert each change (or group of diff hunks) of the best patch, measure the loss | new, mostly deterministic: diff hunks → components (LLM groups hunks), `marble bench eval` per variant, repeats |
| **compare** | "is A better than B?" (methods, configs, variants) | `marble experiment` (paired designs, seeds) |
| **sweep** | "how does the metric depend on X?" | `marble experiment` over a parameter grid / candidate set |
| **transfer** | "does finding F hold elsewhere?" (other shapes, tasks, GPUs) | apply the change to other benchmarks; held-out benchmarks for generalization claims |
| **measure** | "what is the bottleneck / accuracy cost / variance?" | analyze tools (profilers), correctness-error measurements, calibration |

`ablate-best` is the cheapest high-value piece: it turns "the best node is 1.25x" into "Strassen accounts for
+22%, batching the 49 products for +3%, the epilogue fold for ~0%".

## 4. Architecture

```
            ┌──────────────── Research Director (LLM, Opus) ────────────────┐
 question ─►│ decompose → claims → design experiments → read analyses →      │─► findings report
            │ update claims → choose next experiment (value of information) │
            └───────┬───────────────────────────────▲───────────────────────┘
                    │ pre-registered plans           │ analyses (numbers + CIs)
            ┌───────▼──────────────┐        ┌───────┴──────────────┐
            │ Experiment executor   │        │ Analyst (deterministic│
            │ run / campaign /      │──────► │ statistics + LLM      │
            │ experiment / ablate   │ runs   │ interpretation)       │
            └───────────────────────┘        └───────────────────────┘
                    │                                 │
            ┌───────▼─────────────────────────────────▼──────────────┐
            │ Evidence & knowledge store: claims, evidence, findings, │
            │ lessons promoted across runs/projects, provenance       │
            └─────────────────────────────────────────────────────────┘
```

- **Director**: the only new agent role. Works in rounds; each round it may propose experiments, but the
  plan is fixed (pre-registered) before execution, and all numbers it sees come from the deterministic analyst.
- **Executor**: existing MARBLE commands; nothing new for optimize/compare/sweep; `ablate-best` is new.
- **Analyst**: deterministic statistics (paired differences, bootstrap CIs, effect sizes, power estimates,
  multiple-comparison control) + a short LLM interpretation that may not change numbers.
- **Store**: SQLite like the rest of MARBLE; claims and evidence link to run/node ids and commits.

## 5. Statistical and integrity rules (what makes conclusions trustworthy)

1. **Pre-registration**: hypothesis, design, metric, analysis and decision rule are written before results;
   changes after seeing data are recorded as deviations.
2. **Power before spending**: from calibration and earlier runs, estimate the detectable effect for a given
   number of seeds; show it with the cost before asking for approval (as done for ablation-long).
3. **Paired designs and seeds**: compare variants on the same benchmark/seed; report effect sizes with
   confidence intervals, never just "A won".
4. **Verdicts are three-valued**: supported / refuted / **inconclusive**; inconclusive is a valid result.
5. **Multiple comparisons**: correct across the claims of a question (Holm), report how many were tested.
6. **Negative results are kept** and reported (they are evidence too).
7. **Generalization needs held-out cases**: a transfer claim is tested on benchmarks not used to find it.
8. **Reproducibility bundle**: commits, configs, seeds, hardware, costs; one command re-runs an experiment.
9. **Integrity guards inherited** from MARBLE (clean rooms, protected evaluators, probes like the AlgoTune
   slow-solver check) — a finding built on an unverified evaluator is marked as such.

## 6. Knowledge across runs

- Lessons confirmed in ≥ 2 independent runs (or a lesson test plus a transfer experiment) are promoted to a
  **project knowledge base**, with scope (benchmark family, hardware) and provenance.
- New runs and Director rounds retrieve from it (same visibility and trust rules as the lesson pool);
  findings link the lessons that support them.

## 7. Literature (v2)

Optional web/arXiv search for prior work: novelty check of claims ("is this known?"), baselines to compare
against, and citations in the report. Always marked as external context, never as evidence.

## 8. Human in the loop

- Approve the question's decomposition into claims and the budget (one confirmation, like resources).
- Approve each experiment whose cost exceeds a threshold, seeing its pre-registered plan and power estimate.
- Review the final findings report; everything else runs unattended under the Inspector and Supervisor.

## 9. User interface

- `marble research new "<question>" --scope <benchmarks/repo> --budget-usd B` → decomposition for approval
- `marble research status|report|approve <id>`; plugin: `/marble research "<question>"`
- Report: question → findings (claim, verdict, effect ± CI, evidence links, limitations) → open questions.

## 10. Milestones

| Phase | Deliverable | Notes |
|---|---|---|
| R1 | **ablate-best**: per-change contribution of a run's best patch, with repeats and CIs | deterministic core, small LLM part; immediately useful on existing runs |
| R2 | claims / evidence / findings store; deterministic analyst (paired stats, bootstrap CIs, power); pre-registered `compare` experiments | **done 2026-11-30** (marble/stats.py, marble/research.py; `marble research new/register/run/analyze/report/status/deviate`). First use: research/search-policy (4 experiments; paradigm pre-registered via git, others post-hoc). |
| R3 | Research Director loop with approvals and value-of-information scheduling | **done 2026-11-30** (marble/director.py; `marble research scope/direct/proposals/approve/interpret`). LLM proposes; deterministic validation of scope, config fields, variants, cost vs budget, power (MDE vs smallest effect of interest, seeds needed), rationale-vs-cost consistency and code drift of controls; approval pre-registers. First use on research/search-policy: round 1 proposed a $9 short-run check whose control ran on code 7 commits older (flagged); round 2 (with that review) proposed a concurrent control, which needs ~7 seeds ($63 > $41 left) -> no experiment run. |
| R4 | project knowledge base (promotion of confirmed lessons, retrieval in runs) | |
| R5 | literature grounding and paper-style write-up | |

## 11. Decisions (2026-11-30) and open questions

Decided for v1: every experiment needs explicit approval (`approve_below_usd` = 0); the Director may not
create benchmarks (it lists them under *needs*); the first target question is research/search-policy.
Budget is set per question with `marble research scope --budget-usd` (provisional $80 for search-policy).

Original questions:

1. First target question to build around (proposal: "why did Strassen help on the GEMM and does it transfer",
   or "does full MARBLE beat greedy" — the latter reuses the running ablation).
2. Default research budget and approval threshold per experiment.
3. Should the Director be allowed to create new benchmarks (e.g. other GEMM shapes) itself, or only with approval?
