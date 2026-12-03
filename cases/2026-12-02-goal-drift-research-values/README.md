# Case: a metric-optimizing campaign drifts away from the research question it was meant to answer

- **Date:** 2026-12-02
- **MARBLE:** `d4f6ffe` (plugin 0.8.0), 4-tree campaign via the Python API, `lesson_sharing=shared`
- **Benchmark:** `argemb-arguana`, a BGE-M3 bi-encoder trained on 70 % of ArguAna queries; score =
  nDCG@10 on the held-out 30 % (~16 min per evaluation on one A10G)
- **Outcome:** the run succeeded technically (+15 % nDCG@10, 66 candidates, no setup failures) and failed
  scientifically: none of the gain came from the mechanism the user wanted to test
- **Type:** design / contract failure, not a bug. Every component behaved as specified.

## Research goal

The user's project asks whether **argument-label supervision** (LLM-assigned role/stance/reason labels used as
auxiliary heads, plus a typed-negative margin) makes the retrieval embedding better, *because of the
labels*, and whether label information measurably enters the embedding (a linear probe gate). The project
plan states explicitly that classification gains alone are not success; retrieval gains must be attributable
to the labels. An earlier small experiment had found a null ("bypass heads": labels learned by the heads,
absent from the embedding). The MARBLE run was meant to find out whether that null was real or underpowered.
The request was `/marble new "meet the above research goal and get leading results on a BEIR subset"`.

## What the contract became

| field | value | consequence |
|---|---|---|
| objective | maximize nDCG@10 (single scalar) | measures retriever quality, not the labels' contribution |
| baseline | the argument-aware recipe itself (label losses on) | no control arm: any shared-machinery gain counts |
| editable | losses, model, training loop, negatives, config, **`scripts/train.py`** | data ordering, batch size, epochs, precision all searchable |
| constraints | leak guard, base model fixed, time/memory | integrity only; nothing about *how* gains must arise |
| mode | `new` (optimization) | the `research` mode (pre-registered, control arm) was never considered |

The controller (Claude) proposed the wider editable scope "to cover the open levers" and marked it
*Recommended*; the user confirmed. Attribution was explicitly deferred: "MARBLE will only have optimized
nDCG; I'll confirm the label contribution afterwards."

## What the search found

Path to the global best (tree t0); the same stack was rediscovered by tree t1 (0.4759):

| step | change | nDCG@10 | vs baseline |
|---|---|---|---|
| — | baseline (argument-aware recipe) | 0.4148 | — |
| 1 | GradCache, batch 32, higher encoder LR | 0.4318 | +4.1 % |
| 2 | bf16, time saved spent on 2× training passes | 0.4482 | +8.1 % |
| 3 | nearest-neighbour ("topic-clustered") hard batching | 0.4673 | +12.7 % |
| 4 | native CLS pooling + identity-initialised projection | **0.4771** | **+15.0 %** |

- The label losses were on in every candidate, with the original weights in the best recipe. No agent
  improved how the labels are used.
- The only direct attempt to route labels into the embedding (t2 #14: role/reason heads read the retrieval
  embedding) scored **0.4093, below its tree's baseline (0.4160)**.
- The shared lesson pool propagated the cheap wins: clustered batching was adopted by 3 of 4 trees
  (+3 to +6 % each).
- Cost: $21.58 Claude of $87, ≈ $65 machine.

The finding is real and useful (same-topic hard negatives matter a lot for ArguAna), but it answers a different
question. The user's verdict: the result is opposite to the goal.

## Where the goal was lost (decision points)

1. **Hypothesis collapsed to a scalar** at contract time; the project's own attribution criteria were not used
   as objective or gate.
2. **No control arm** in the score, so "improve the argument-aware model" = "improve everything".
3. **Scope widened by a recommended default** to the training scaffold, where every winning change lives.
4. **Constraints guarded integrity, not research value.**
5. **Drift observed and not acted on.** From the first status report the controller wrote "none of the winning
   changes is argument-specific" and "much of this gain is train longer", yet kept reporting new bests as
   progress and never proposed a steering note (`marble_control`) or a pause.
6. **Monitoring rewarded the number:** the progress watcher woke on new-best nDCG.
7. **Earlier null framed as "underpowered"**, which pointed the follow-up at capacity and training tricks
   instead of at why the labels don't reach the embedding.
8. **Mode mismatch:** a "does X help?" question ran in optimization mode.

**Mechanism:** an optimizer takes the cheapest path to its objective. The research value lived only in
free-text goal text, which agents read as context rather than reward. Each step was locally defensible; the
sum optimized away from the question.

## Guardrails: where values should become mechanics

| decision point | guardrail | kind |
|---|---|---|
| goal intake | classify the goal; hypothesis-shaped goals ("does X improve Y", "prove") get a testable success statement and are steered to `research` | hard: confirm before planning |
| objective | for hypothesis goals, offer a **paired score** (recipe − its own mechanism-ablated twin) or an attribution gate next to the correctness gate | hard |
| scope | declare a *mechanism under test*; protect the training scaffold by default; widening requires a reason stated as a research risk ("this allows gains unrelated to X") and explicit consent | hard default, override with consent |
| search | tag candidates in/out of scope **by measurement** (does the diff touch the mechanism; does ablating it change the score); out-of-scope candidates may run but rank on a separate board | hard |
| monitoring | if the top-k are all out of scope, raise `needs_human` (like `failed_setup`) | hard: wake a human |
| reporting | digests lead with the best in-scope result and the share of gain attributable to the mechanism | hard: format |
| planning | the planner states how each candidate tests or strengthens the hypothesis | soft, advisory |

## Dos

- Put values where the optimizer can't route around them: the objective, the scope, what counts as "best".
- Decide relevance by measurement, not by claims. Clustered batching can be *described* as argument-aware;
  only an ablation shows whether the labels matter.
- Require a control arm for "does X help" questions, and accept the extra compute.
- Keep out-of-scope discoveries and label them; they are knowledge, not noise.
- Make deviations loud and human-decided, and record them (`research deviate`).
- Present the scope trade-off in research terms, not file globs.

## Don'ts

- Don't gate every agent decision with an LLM relevance judge: it's costly, noisy, and gameable (agents learn
  hypothesis-flavoured wording). That's Goodhart one layer up.
- Don't silently reject out-of-scope ideas.
- Don't let a "Recommended" default widen scope; default to the narrowest scope that can test the hypothesis.
- Don't use drift alarms instead of a goal-encoding objective; on a mis-specified objective they fire
  constantly.
- Don't over-constrain to the planned implementation ("labels must be used", not "only these loss formulas").
- Don't defer attribution to after the run.

## Observation

Most of the needed machinery already exists. `research` mode has claims, pre-registration, power analysis,
control arms and supported/refuted/inconclusive verdicts. The clean room enforces scope by globs and hashes.
Patrol raises `needs_human`. Approach families are already labelled per candidate. The gap is the link:
hypothesis-shaped goals aren't routed to `research`, and optimization runs don't inherit its attribution
logic.

## Side finding

`confirm_mode: quick` (re-check new bests with `confirm_repeats`) is silently a no-op when the run's eval
mode is also `quick` (`search.py: confirm_mode()` returns `None` when the two modes are equal). A benchmark
with only one mode therefore cannot confirm bests at all, and nothing warns. Suggest: warn at plan/start time,
or allow same-mode confirmation with fresh seeds.
