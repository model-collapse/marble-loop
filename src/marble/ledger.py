"""Family ledger: a deterministic record of every approach family tried in a run, and what is known about it.

Why (pagerank analysis, docs/literature-search-policy.md, 2026-11-30): in 5 stalled runs the agent tried the
winning direction early, its first implementation lost, a single-attempt lesson turned that into a general
verdict, and the search then spent its budget on variants of an exhausted family. The ledger separates
"this implementation lost" from "this direction is dead" and makes saturation visible.

Per family (canonical labels from policy.canonical_family):
  attempts      every finished candidate of the family, with its outcome:
                improved | no_gain (ran correctly, no improvement) | no_change (implementer measured / made no
                edit) | impl_failure (bug, crash, agent failure, duplicate)
  causes        reflector causes of the no-gain attempts (A/B/C = implementation, D = noise, E = idea failure)
Status (first matching rule wins):
  closed        >= 2 no-gain attempts with cause E since the family's last improvement (E only from shared
                idea-failure lessons, not from failures scoped to one implementation), or >= MAX_FRUITLESS
                measured (evaluated, no-gain) attempts and never improved; reopened by revival probes
  saturated     improved before, but the last SATURATION_RUN attempts gave no gain / no change: variants at this
                level are exhausted -> change the mechanism, not the variant
  promising     improved at least once
  retry         never improved; every no-gain attempt was explained by implementation causes (A/B/C) or the
                attempts failed for implementation reasons -> a fresh implementation is a legitimate direction
  open          one measured idea failure (E) or no evidence yet: a second, independent attempt is needed to close
  off_hypothesis  (hypothesis runs) never improved for the goal, but gained outside it: the gains did not depend on
                the mechanism (open board only, outcome `out_of_scope`); they do not count for the hypothesis
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .runstate import Node

IMPL_CAUSES = {"A_not_applied_or_buggy", "B_untuned", "C_interaction"}
IMPL_STATUSES = ("buggy", "aborted", "duplicate")
SATURATION_RUN = 3
MAX_FRUITLESS = 4
BLOCKING = ("saturated", "closed")


@dataclass
class Attempt:
    node: int
    outcome: str           # improved | no_gain | no_change | impl_failure | out_of_scope | started
    cause: str | None = None
    score: float | None = None
    rel_gain: float | None = None   # vs parent, direction-aware (positive = better)


@dataclass
class FamilyRecord:
    family: str
    attempts: list[Attempt] = field(default_factory=list)
    status: str = "open"
    best_score: float | None = None

    @property
    def n_improved(self) -> int:
        return sum(a.outcome == "improved" for a in self.attempts)

    def reason(self) -> str:
        if self.status == "closed":
            e = sum(a.cause == "E_idea_failure" for a in _since_last_improvement(self.attempts) if a.outcome == "no_gain")
            n = sum(a.outcome == "no_gain" for a in self.attempts)
            return (f"{e} measured idea failures" + (" since its last improvement" if self.n_improved else "")
                    if e >= 2 else f"{n} measured attempts, never improved")
        if self.status == "saturated":
            return (f"last {SATURATION_RUN} attempts gave no gain or no change: variants at this level are exhausted; "
                    "only a change of mechanism (not another variant) can help")
        if self.status == "retry":
            return "failed only for implementation reasons so far: a fresh implementation addressing the cause is a valid direction"
        if self.status == "off_hypothesis":
            k = sum(a.outcome == "out_of_scope" for a in self.attempts)
            return (f"{k} gain(s), none depending on the mechanism (open board only): they do not count for the "
                    "hypothesis; only a change that works through the mechanism can")
        if self.status == "open":
            if any(a.cause == "E_idea_failure" for a in self.attempts):
                return "1 measured failure: one attempt does not rule a direction out; an independent attempt is needed"
            return "not enough evidence yet"
        return f"improved {self.n_improved}x"


def _outcome(n: Node) -> str:
    if n.status == "no_change":
        return "no_change"
    if n.status in IMPL_STATUSES or n.eval_status not in (None, "ok"):
        return "impl_failure"
    if getattr(n, "open_only", 0):
        return "out_of_scope"
    return "improved" if n.improved else "no_gain"


def build(nodes: list[Node], families: dict[int, str], causes: dict[int, str], direction: str = "maximize"
          ) -> dict[str, FamilyRecord]:
    by_id = {n.id: n for n in nodes}
    sign = 1.0 if direction == "maximize" else -1.0
    led: dict[str, FamilyRecord] = {}
    for n in nodes:
        fam = families.get(n.id)
        if not fam or n.kind == "root" or not n.finished:
            continue
        rec = led.setdefault(fam, FamilyRecord(fam))
        par = by_id.get(n.parent) if n.parent is not None else None
        rel = None
        if n.score is not None and par is not None and par.score:
            rel = sign * (n.score - par.score) / abs(par.score)
        out = _outcome(n)
        if out == "no_gain" and n.kind == "draft" and rel is not None and rel > 0:
            out = "started"      # a new direction above the baseline but below the best: neither win nor failure
        rec.attempts.append(Attempt(n.id, out, causes.get(n.id), n.score, rel))
        if n.score is not None and n.eval_status == "ok" and (
                rec.best_score is None or sign * (n.score - rec.best_score) > 0):
            rec.best_score = n.score
    for rec in led.values():
        rec.status = _status(rec)
    return led


def _since_last_improvement(att: list[Attempt]) -> list[Attempt]:
    last = max((i for i, a in enumerate(att) if a.outcome == "improved"), default=-1)
    return att[last + 1:]


def _status(rec: FamilyRecord) -> str:
    att = rec.attempts
    # idea failures only count after the family's last improvement: a family that won again is not closed by
    # failures that happened before it won
    e = sum(a.cause == "E_idea_failure" for a in _since_last_improvement(att) if a.outcome == "no_gain")
    measured = sum(a.outcome == "no_gain" for a in att)   # crashes / no-change say nothing about the idea
    if not rec.n_improved and any(a.outcome == "out_of_scope" for a in att):
        return "off_hypothesis"
    if e >= 2 or (measured >= MAX_FRUITLESS and rec.n_improved == 0):
        return "closed"
    if rec.n_improved:
        tail = att[-SATURATION_RUN:]
        if len(tail) == SATURATION_RUN and all(a.outcome in ("no_gain", "no_change", "out_of_scope", "started") for a in tail):
            return "saturated"
        return "promising"
    if att and all(a.outcome == "impl_failure" or (a.outcome == "no_gain" and a.cause in IMPL_CAUSES) for a in att):
        return "retry"
    return "open"


def text(led: dict[str, FamilyRecord]) -> str:
    """Planner-facing view: one line per family, with the evidence and what it means."""
    if not led:
        return "none yet"
    order = {"promising": 0, "retry": 1, "open": 2, "off_hypothesis": 3, "saturated": 4, "closed": 5}
    lines = []
    for rec in sorted(led.values(), key=lambda r: (order.get(r.status, 9), r.family)):
        ev = []
        for a in rec.attempts[-6:]:
            g = f" {a.rel_gain:+.0%}" if a.rel_gain is not None else ""
            c = f" {a.cause.split('_')[0]}" if a.cause and a.outcome == "no_gain" else ""
            ev.append(f"#{a.node} {a.outcome}{g}{c}")
        more = f" (+{len(rec.attempts) - 6} earlier)" if len(rec.attempts) > 6 else ""
        lines.append(f"- '{rec.family}' [{rec.status.upper()}] {len(rec.attempts)} attempt(s): {', '.join(ev)}{more}"
                     f" -> {rec.reason()}")
    return "\n".join(lines)


def blocking(led: dict[str, FamilyRecord], family: str | None) -> FamilyRecord | None:
    """The ledger record if `family` is saturated or closed (a plan choosing it should be reconsidered)."""
    rec = led.get(family or "")
    return rec if rec is not None and rec.status in BLOCKING else None
