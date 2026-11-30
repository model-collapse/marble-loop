"""Search policy: budget-aware MCTS over candidate nodes (DESIGN.md §5.1; MARS §4.4).

Pure functions over the node table, so they can be tested without agents.

Actions: `draft`  - a new approach family started from the baseline (root)
         `improve` - a targeted change to a valid node
(debug attempts happen inside a node; failed nodes are terminal.)

Reward  R(v) = G(v) * clip(t/L, eps, 1)^w / eps^w        (w < 0 favours fast candidates; R in [0, 1])
  G(v) = direction-aware min-max normalised score over valid nodes (0.5 if all equal); 0 if not valid.
  t    = mean eval duration of v, L = timeout of the eval mode.
Q(v) = mean reward over the evaluated nodes of v's subtree; N(v) = number of evaluated nodes in it.
UCT(child) = Q + c * sqrt(ln N(parent) / N(child)).
Expansion: root is expandable when it has no children or the best has not improved in the last
`stagnation_n` finished candidates; a valid node while it has < `max_children` children.
Draft family choice: Thompson sampling over families (Beta from improved / not-improved children)
plus a "new family" arm, so a family with a bad first try keeps a real chance (§5.5.11).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass

from .runstate import Node

EPS = 0.01
NEW_FAMILY = None


IMPL_FAILURE = ("buggy", "aborted", "no_change", "duplicate")   # says nothing about the idea itself


@dataclass
class PolicyConfig:
    c_uct: float = 1.0
    max_children: int = 2          # evaluated (valid) improve attempts per node
    max_attempts: int = 4          # all attempts per node, incl. implementation failures (bugs do not use up slots)
    stagnation_n: int = 3
    time_penalty_w: float = -0.07


def valid(n: Node) -> bool:
    return n.eval_status == "ok" and n.score is not None and n.status in ("evaluated",)


def children_map(nodes: list[Node]) -> dict[int, list[Node]]:
    ch: dict[int, list[Node]] = defaultdict(list)
    for n in nodes:
        if n.parent is not None:
            ch[n.parent].append(n)
    return ch


def rewards(nodes: list[Node], direction: str, durations: dict[int, float], timeout_s: float,
            w: float) -> dict[int, float]:
    vs = [n for n in nodes if valid(n)]
    if not vs:
        return {n.id: 0.0 for n in nodes}
    scores = [n.score for n in vs]
    lo, hi = min(scores), max(scores)
    out = {}
    for n in nodes:
        if not valid(n):
            out[n.id] = 0.0
            continue
        if hi == lo:
            g = 0.5
        else:
            g = (n.score - lo) / (hi - lo)
            if direction == "minimize":
                g = 1.0 - g
        t = durations.get(n.id)
        frac = min(1.0, max(EPS, (t / timeout_s) if (t and timeout_s) else EPS))
        out[n.id] = g * (frac ** w) / (EPS ** w)
    return out


def subtree_stats(root_id: int, ch: dict[int, list[Node]], by_id: dict[int, Node],
                  r: dict[int, float]) -> dict[int, tuple[int, float]]:
    """node id -> (N evaluated nodes in subtree, sum of rewards)."""
    stats: dict[int, tuple[int, float]] = {}

    def visit(nid: int) -> tuple[int, float]:
        n = by_id[nid]
        cnt, tot = (1, r[nid]) if (n.eval_status is not None and n.status not in ("created",)) else (0, 0.0)
        for c in ch.get(nid, []):
            cn, ct = visit(c.id)
            cnt, tot = cnt + cn, tot + ct
        stats[nid] = (cnt, tot)
        return cnt, tot

    visit(root_id)
    return stats


def select(nodes: list[Node], *, direction: str, durations: dict[int, float], timeout_s: float,
           cfg: PolicyConfig, new_best_ids: set[int] | None = None) -> tuple[int, str]:
    """Return (node id to expand, action)."""
    by_id = {n.id: n for n in nodes}
    root = next(n for n in nodes if n.kind == "root")
    ch = children_map(nodes)
    if not ch.get(root.id):
        return root.id, "draft"
    done = [x for x in nodes if x.kind != "root" and x.finished]
    recent = done[-cfg.stagnation_n:]
    if len(done) >= cfg.stagnation_n and not any(x.id in (new_best_ids or set()) for x in recent):
        return root.id, "draft"
    r = rewards(nodes, direction, durations, timeout_s, cfg.time_penalty_w)
    st = subtree_stats(root.id, ch, by_id, r)

    def expandable(n: Node) -> bool:
        kids = ch.get(n.id, [])
        evaluated = [c for c in kids if c.status == "evaluated"]
        return (n.kind != "root" and valid(n) and len(evaluated) < cfg.max_children
                and len(kids) < cfg.max_attempts)

    def has_frontier(n: Node) -> bool:
        return expandable(n) or any(has_frontier(c) for c in ch.get(n.id, []))

    v = root
    while True:
        if v is not root and expandable(v):
            return v.id, "improve"
        cand = [c for c in ch.get(v.id, []) if has_frontier(c)]
        if not cand:
            return root.id, "draft"          # nothing left below: re-open the root
        n_parent = max(1, st[v.id][0])

        def uct(c: Node) -> float:
            cnt, tot = st[c.id]
            if cnt == 0:
                return math.inf
            return tot / cnt + cfg.c_uct * math.sqrt(math.log(n_parent + 1) / cnt)

        v = max(cand, key=lambda c: (uct(c), -c.id))


def family_stats(nodes: list[Node], families: dict[int, str]) -> dict[str, tuple[int, int, int]]:
    """family -> (successes, failures, implementation failures).

    Only *evaluated* attempts are evidence about an idea: success = it improved on its parent, failure = it
    ran correctly and did not. Bugs, crashes, no-change and duplicates are counted separately and never
    lower the family's odds (DESIGN.md §5.5.11: a failed implementation is not a failed idea).
    """
    st: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for n in nodes:
        f = families.get(n.id)
        if not f or n.kind == "root" or not n.finished:
            continue
        if n.status in IMPL_FAILURE:
            st[f][2] += 1
        else:
            st[f][0 if n.improved else 1] += 1
    return {k: (v[0], v[1], v[2]) for k, v in st.items()}


def choose_family(stats: dict[str, tuple[int, int]], rng: random.Random, new_prior: tuple[float, float] = (1.0, 1.0)
                  ) -> str | None:
    """Thompson sampling over known families plus a 'new family' arm (returns None for new)."""
    best, best_v = NEW_FAMILY, rng.betavariate(*new_prior)
    for fam, st in stats.items():
        s, f = st[0], st[1]
        v = rng.betavariate(1.0 + s, 1.0 + f)
        if v > best_v:
            best, best_v = fam, v
    return best


def normalize_family(f: str | None) -> str:
    return " ".join((f or "").lower().replace("/", " ").replace("-", " ").split())[:60]


_STOP = {"the", "and", "for", "with", "via", "of", "a", "an", "to", "in", "on", "by", "custom", "new", "use", "using"}


def _fam_words(f: str) -> set[str]:
    return {w for w in normalize_family(f).replace("(", " ").replace(")", " ").replace(",", " ").split()
            if w not in _STOP and len(w) > 1}


def canonical_family(label: str | None, existing: list[str], threshold: float = 0.5) -> str:
    """Map a planner's free-text family to an existing family when it is the same approach.

    Exact (normalised) match first, then word overlap (Jaccard) >= threshold; otherwise a new short label.
    Keeps the family statistics meaningful instead of one label per node.
    """
    norm = normalize_family(label)
    if not norm:
        return "unlabelled"
    if norm in existing:
        return norm
    w = _fam_words(norm)
    best, best_j = None, 0.0
    for e in existing:
        we = _fam_words(e)
        j = len(w & we) / len(w | we) if w and we else 0.0
        if j > best_j:
            best, best_j = e, j
    if best is not None and best_j >= threshold:
        return best
    return " ".join(norm.split()[:6])


# --------------------------------------------------------------------------- exploit-first policy (opt-in)


def _subtree_ids(root_id: int, ch: dict[int, list[Node]]) -> set[int]:
    out, stack = set(), [root_id]
    while stack:
        x = stack.pop()
        out.add(x)
        stack.extend(c.id for c in ch.get(x, []))
    return out


def exploit_select(nodes: list[Node], *, direction: str, new_best_ids: set[int], explore_after: int = 3,
                   branch_budget: int = 3) -> tuple[int, str]:
    """Exploit first, explore on a plateau (opt-in; ablation-exploit: ties greedy at the end, slower early).

    - Normally improve the global best node (like greedy).
    - After `explore_after` main-line candidates without progress (new best, or beat its parent), draft a new
      approach from the baseline.
    - A fresh draft rarely beats the best immediately, so the branch gets up to `branch_budget` candidates of its
      own (improving the branch's best valid node). If the branch takes over the global best it becomes the main
      line; otherwise the search returns to the best.
    """
    root = next(n for n in nodes if n.kind == "root")
    finished = [n for n in nodes if n.kind != "root" and n.finished]
    if not finished:
        return root.id, "draft"
    ch = children_map(nodes)
    best = next((n for n in nodes if n.is_best), root)
    drafts = [n for n in nodes if n.kind == "draft"]
    better = (lambda a, b: a > b) if direction == "maximize" else (lambda a, b: a < b)

    # 1. an exploration branch still has budget
    if drafts:
        d = drafts[-1]
        sub = _subtree_ids(d.id, ch)
        if best.id not in sub:
            branch = [n for n in nodes if n.id in sub]
            valid_nodes = [n for n in branch if valid(n)]
            if len(branch) < branch_budget and valid_nodes:
                top = valid_nodes[0]
                for n in valid_nodes[1:]:
                    if better(n.score, top.score):
                        top = n
                return top.id, "improve"

    # 2. main line: count trailing candidates without progress since the last exploration branch
    dead = set()
    for d in drafts:
        sub = _subtree_ids(d.id, ch)
        if best.id not in sub:
            dead |= sub
    main = [n for n in finished if n.id not in dead]
    last_draft_id = drafts[-1].id if drafts else 0
    trail = 0
    for n in reversed(main):
        if n.id < last_draft_id:
            break
        if n.id in new_best_ids or n.improved:
            break
        trail += 1
    if trail >= explore_after:
        return root.id, "draft"
    return best.id, "improve"
