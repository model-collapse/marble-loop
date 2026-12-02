# Incident report: repeated subagent stalls at async hand-offs

**Scope:** The Claude Code *subagent-dispatch* workflow (the orchestration used to build/run the
experiment), not the MARBLE plugin (which had not started). Reported by the controller
(main session) that dispatched the subagents.

## Summary
Three times, a dispatched subagent did useful setup work, launched a long-running background job
(training / eval / labeling), emitted an intermediate "I'll wait for the completion notification"
turn, went **idle**, and then **never re-woke to verify, commit, or report its result**. The
background job in some cases completed with nobody consuming its output, in others crashed or never
produced output — and in every case the GPUs went idle while the workflow silently halted. The
controller only discovered each stall by checking ground truth (`ps`, `nvidia-smi`, logs, `git log`)
and then took the task over manually. No wrong results shipped (everything was re-verified), but
hours of wall-clock were lost and uncommitted work was at risk.

## Failure signature (the repeating pattern)
1. Subagent edits code / sets up a job.
2. Subagent starts a long job — either detached (`nohup … &`) or as a "tracked" background job.
3. Subagent ends its turn on a message like *"I'll wait for the completion notification / the monitor
   will notify me."* → goes **idle**.
4. The completion signal never re-invokes *that subagent* (see root cause). It stays idle.
5. Post-job steps (verify output, commit, assemble, report) never happen. Work is left **uncommitted**
   and **unverified**; GPUs idle.

## Instances (evidence)
1. **`fix-exp1`** (label-merge recalibration). Wrote recalibrated `merge.py` + tests but **left them
   uncommitted**, launched a 300-segment smoke, posted "I'll wait…", went idle. Controller found: no
   process, GPUs idle, no output, nothing committed. Controller ran the smoke (→ 9% needs_review),
   committed.
2. **`mvp-eval`** (A/B/C evaluation). Committed one fix, launched the eval, posted "waiting on tracked
   job," went idle. The eval first **crashed** on a real seam (`Evaluator(similarity_metric=…)`); the
   subagent never surfaced the crash. A later re-run finished (`EXIT=0`, wrote `eval_fragments.json`)
   but the subagent **never did the final assembly/verdict** and sat idle across a ~6-hour timestamp
   gap. Controller read the fragments and produced the verdict manually.
3. **`build-measure`** (MARBLE eval wrapper). Wrote `eval/measure.py` + `configs/marble.yaml`
   (**uncommitted**), posted "I'll wait for the completion notification," went idle. ~2.75 h later:
   GPUs idle, no test output, no report, uncommitted. Controller sanity-checked the wrapper and ran the
   baseline itself.

## Root cause
A subagent that launches an asynchronous job and then **yields its turn** depends on an external wake
to resume. That wake was not guaranteed to reach the *subagent*:
- **Detached launches** (`nohup … &`, `setsid`) return immediately, so the harness tracks the *launcher*
  (which exits 0 at once), not the real worker process. The real job runs — and finishes — detached,
  and no completion event is bound to the agent that must act on it. (The controller hit this exact
  bug too: an `&`-backgrounded command produced a spurious early "exit 0".)
- **Tracked background jobs / monitors** deliver their completion notification to the session that
  must consume it, but a subagent that has gone idle on "waiting" is not reliably re-invoked by that
  notification — the result surfaces (if at all) to the controller, not back into the subagent's own
  turn. The subagent therefore never runs its own post-job code.

In short: **"start async job → end turn → assume I'll be re-woken" has no delivery guarantee for the
waiting agent.** The turn boundary and the job-completion event are decoupled.

### Contributing factors
- **No commit/persist before yielding** — completed edits sat uncommitted, so a reap/crash would have
  lost them (and made "did it finish?" unknowable from git).
- **Intermediate "I'll wait" turns** instead of either blocking until done or doing the post-step in the
  same invocation.
- **No controller-side liveness check by default** — the controller initially trusted subagents to
  report; stalls were invisible until it polled ground truth.

## Impact
- Hours of idle wall-clock across three hand-offs; a ~6-hour idle gap in one case.
- Uncommitted work repeatedly left at risk (survived only because nothing reaped it).
- Crashes/failed runs not surfaced by the agent that owned them.
- Correctness preserved only because the controller independently re-verified every result.

## What the controller did to recover / mitigate
- Detected stalls via `nvidia-smi` / `ps` / logs / `git status`; took the task over and finished it.
- Switched to **harness-tracked background jobs** (no `nohup &` inside them) so completion routes to the
  controller.
- Added **independent waiters** (`until ! kill -0 <pid>; …`) so the controller is notified on job exit
  regardless of the subagent.
- Committed subagents' work itself when they left it uncommitted.

## Recommended framework changes
1. **Bind the completion wake to the waiting agent.** A background job started by a subagent must
   re-invoke *that* subagent on completion (or the framework must reassign the task to the controller).
   "You'll be notified" needs a defined, agent-scoped delivery target.
2. **Provide a blocking `wait_for(job)` primitive.** Let an agent block its turn until a job finishes
   (bounded), so the post-job step runs in the same logical flow instead of relying on an external wake.
3. **Ban detached launches in tracked contexts** (or wrap them): `nohup/&/setsid` decouple the tracked
   handle from the real process and emit false early-exit signals. The background mechanism should track
   the real worker and bind its exit to a wake.
4. **Require persist-before-yield.** Enforce a commit or durable checkpoint before an agent ends a turn
   that leaves modified files, so an un-woken/reaped agent loses nothing and liveness is checkable.
5. **Controller-side liveness/timeout by default.** The orchestrator should watch every dispatched
   subagent + its job (idle + job-not-running + no-result ⇒ reclaim/resume), not trust self-reporting.
6. **Surface failures, not just completions.** A crashed/exited job must notify the owning agent with
   the failure (exit code + log tail), so a crash isn't indistinguishable from "still running."

## One-line takeaway
Don't let an agent "start a long job and go to sleep" unless the framework guarantees that *that same
agent* is woken with the job's result (success **or** failure) — and make it commit before it sleeps.
