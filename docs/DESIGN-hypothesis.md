# Design: hypothesis goals — research values the optimizer cannot route around (issue #2)

Status: agreed design; steps 1-5 implemented (contract, attribution + boards, drift alarm + goal-relative
digests, `research from-run` paired verdict, end-to-end case replay in `tests/integration/test_hypothesis_case.py`;
candidates whose editable files read the ablation switch are not attributed: `ablation_tamper` incident) · 2026-12-03 · case: `cases/2026-12-02-goal-drift-research-values/`

## 1. Problem and principle

A campaign raised nDCG@10 by 15 % and answered nothing about the question it was run for ("does argument-label
supervision help *because of the labels*?"): every gain came from shared training machinery; the label losses
were on and untouched. The research value lived in free text; the optimizer took the cheapest path to the score.

Principle: **encode the value where the optimizer cannot route around it — in what may change, what is measured,
and what counts as "best" — and decide relevance by measurement, not by the agents' descriptions.** No per-action
LLM relevance judge (costly, noisy, gameable).

Decisions taken with the user (2026-12-03): the ablation is a **user-provided protected switch**; the gate is a
**fixed δ from the user**; out-of-scope gains go to a **separate board**; this note is agreed before building.

## 2. Goal intake (`/marble new`)

The skill classifies the goal once, at intake, and shows the classification to the user:
- **optimize** ("make X faster", "get val loss below Y"): today's contract.
- **hypothesis** ("does X improve Y", "prove that X …", "is the gain due to X"): a hypothesis contract (§3) is
  required, or the user explicitly chooses optimize mode with a recorded note that attribution is out of scope.

No silent fallback: if the user cannot name an ablation switch, the run is optimize mode and every report says so.

## 3. The hypothesis contract (`benchmark.yaml`, protected)

```yaml
hypothesis:
  statement: "argument-label supervision improves nDCG@10 because of the labels"
  mechanism: ["src/argemb/losses/labels/**", "src/argemb/heads/**"]   # where X lives (editable)
  ablation:                          # how to evaluate the SAME candidate with X off (user-provided, protected)
    env: {ARGEMB_LABELS: "off"}      # or: mode: ablated  (an eval mode of the benchmark)
  delta: 0.01                        # X must be worth at least this (relative score) for a candidate to count
  scaffold: protected                # default; "open" only with recorded consent (§4)
```

`marble bench validate` (and `bench init --hypothesis …`) checks the contract before any spend:
1. The baseline evaluates with the switch on **and** off.
2. **The switch is consumed by protected code**: the env name / mode appears in a protected file (hash-checked),
   and no editable file reads it. Otherwise an agent could make the ablated twin ignore the switch (Δ → 0,
   harmless) or sabotage it (Δ inflated). This is a static check plus the next one.
3. **Sensitivity of the switch**: report Δ of the baseline. Δ ≈ 0 is not an error, it is information (the
   mechanism is inert in the baseline — the earlier "bypass heads" null); the user confirms.
4. Mechanism globs ⊆ editable; scaffold = editable minus mechanism.

## 4. Scope

- **Scaffold protected by default**: the editable set is the mechanism globs. Agents can only improve the result
  through X.
- Widening (`scaffold: open`) is offered only as a research-risk question — "this allows gains unrelated to X
  (batching, precision, epochs); they will be measured and kept on a separate board" — never as a *Recommended*
  default, and the consent is recorded in the run (`research deviate`-style note).
- With an attribution gate (§5) an open scaffold is less dangerous (scaffold gains lift both arms and do not
  increase Δ), but not harmless (a scaffold change can amplify or mask X), hence the default.

## 5. Search: measured attribution and two boards

- **Structural tag on every candidate** (free): `touches_mechanism` = the candidate's diff vs its parent
  intersects the mechanism globs.
- **Attribution evaluation on candidates that would become a new best** (like confirmation): evaluate the same
  commit with the ablation switch, `attribution_repeats` (default = `confirm_repeats`) evaluations. Record
  `ablated_score`, `delta = rel(score vs ablated_score)`, `attributed = delta >= hypothesis.delta`.
  Cost: one extra evaluation per new best (≈ 10-20 % more evaluations), not 2× per candidate.
- **Two boards.** The *goal board* ranks attributed candidates; its best is the run's best (`is_best`,
  `best.patch`, reports, progress digests, campaign comparisons). The *open board* ranks everything; its best is
  recorded as `open_best` and reported as an out-of-scope finding ("knowledge, not noise"), never as the goal's
  result and never as a progress wake.
- **Parent selection**: the search improves the goal-best (falls back to the baseline while none exists), so
  effort stays on X. Open-board candidates remain in the tree and in lessons, labelled out of scope.
- **Learning counts only goal progress** (learning-loop review 2026-12-04). A gain that fails the gate is
  `open_only`: not `improved`, so it neither resets stagnation nor hides a plateau, its family is
  `off_hypothesis` in the ledger (never `promising`), Thompson odds and lesson tests/citations count it as no
  help, and its lesson is tagged out of scope *at creation* (dedup only merges lessons of the same scope, so a
  merge never relabels another lesson). Out-of-scope lessons are shared but never lesson-tested. A crashed
  ablation run (retried once) is *unknown* (`attributed` NULL): no out-of-scope claim, no drift count, no lesson
  verdict. A candidate whose editable code reads the ablation switch is not attributed (`ablation_tamper`) and
  its lesson is not admitted.
- **The objective is not Δ.** Optimizing Δ invites weakening the control arm and doubles the noise; the score with
  X on is optimized, Δ is a gate.

## 6. Alarms and monitoring

- **Drift alarm** (needs_human, like `failed_setup`): the last 3 candidates that improved the open board did not
  touch the mechanism, or the last 3 attribution evaluations failed the gate. In the case it would have fired at the
  first new best (~1 h in). The patrol state is `drifting`; the session is woken.
- **Progress digests** (issue #1) lead with the goal board: best attributed score, its Δ, share of the gain that
  survives ablation; open-board gains appear as one "out of scope" line.
- Existing: config-error stops, `not_a_result`, sensitivity probe — unchanged.

## 7. Verdict: link to the research layer

An optimization run cannot give the verdict: picking the best of many candidates inflates its Δ (winner's curse).
At the end, the run report proposes — and `marble research from-run <run>` creates — a research question with the
claim "X improves Y by ≥ δ over its ablated twin" and a pre-registered paired experiment (goal-best recipe vs its
ablation, fresh seeds, seeds-per-cell from the power estimate), for the user's approval. The verdict
(supported / refuted / inconclusive) comes from that experiment, not from the search.

## 8. Planner (soft)

The hypothesis block is in every planner prompt; each plan states how it tests or strengthens the hypothesis;
the family ledger marks families as mechanism / scaffold. Advisory only — measurement (§5) decides.

## 9. Does not do

- No LLM judging whether a change "is about X" (agents would learn hypothesis-flavoured wording).
- No silent rejection of out-of-scope ideas (open board).
- No requirement to use one planned implementation of X ("labels must matter", not "only these loss formulas").
- No deferring attribution to after the run.

## 10. Implementation plan

| step | change |
|---|---|
| 1 | contract: `hypothesis` block in spec + validation (§3); `bench init --hypothesis-*` flags; skill intake classification (§2) and scope question (§4) |
| 2 | search: structural tag, attribution evaluation for would-be bests, goal/open boards, parent selection (§5) |
| 3 | patrol `drifting` + digests and reports goal-relative (§6) |
| 4 | `marble research from-run` (§7) |
| 5 | integration tests: an agent that improves only the scaffold (must land on the open board, raise the drift alarm, leave the goal board empty); one that improves via X (attributed, goal-best); a sabotaging ablation path (blocked by the protected-switch check); the case's contract replayed |

## 11. Decisions on the open questions (2026-12-03)

1. **Campaign lesson pool**: lessons from open-board candidates are still shared, but tagged "out of scope for the
   hypothesis" in other trees' prompts, so planners know they do not serve the goal.
2. **No attributed candidate for a long time**: raise needs_human (patrol state `drifting`) after N failed
   attribution checks and keep searching; the human decides whether to stop, steer or widen.
3. **Multi-metric hypotheses** (e.g. a linear-probe gate): not in v1; the contract leaves room for a list of gates
   (`gates: [{mode: probe, delta: …}]`) so a probe gate can be added without changing the format.
