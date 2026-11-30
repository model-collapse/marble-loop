"""Deterministic statistics for the research layer (docs/DESIGN-research.md §5). No LLM, no randomness
except a fixed-seed bootstrap.

Data: rows as produced by marble.experiment.results(): {"benchmark", "variant", "seed", "improvement",
"at": {"5": .., "10": ..}, ...}; the metric is log-improvement (direction-aware), so effects are log factors.

Comparison of variant A vs B, stratified by benchmark (benchmarks differ wildly in scale, so A and B are only
compared within a benchmark): diff = mean over strata of (mean_A - mean_B), SE from the per-stratum Welch
variances, normal 95% CI and two-sided p, plus a stratified bootstrap CI.
"""

from __future__ import annotations

import math
import random
import statistics as S
from typing import Any, Callable

Z = {0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}
Z_POWER80 = 0.8416


def metric_fn(at: str | int | None) -> Callable[[dict], float | None]:
    """'end' -> final log-improvement; k -> best log-improvement after k candidates."""
    if at in (None, "end"):
        return lambda r: r.get("improvement")
    k = str(at)
    return lambda r: (r.get("at") or {}).get(k, (r.get("at") or {}).get(int(k)) if k.isdigit() else None)


def _cells(rows: list[dict], a: str, b: str, key: Callable, stratum: str) -> dict[str, tuple[list[float], list[float]]]:
    cells: dict[str, tuple[list[float], list[float]]] = {}
    for r in rows:
        v = key(r)
        if v is None or r.get("variant") not in (a, b):
            continue
        xa, xb = cells.setdefault(r.get(stratum, "all"), ([], []))
        (xa if r["variant"] == a else xb).append(float(v))
    return {s: c for s, c in cells.items() if c[0] and c[1]}


def _norm_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def compare(rows: list[dict], a: str, b: str, *, at: str | int | None = "end", stratum: str = "benchmark",
            alpha: float = 0.05, n_boot: int = 10000, seed: int = 0) -> dict[str, Any] | None:
    key = metric_fn(at)
    cells = _cells(rows, a, b, key, stratum)
    if not cells:
        return None
    diffs, vars_, per = [], [], {}
    for s, (xa, xb) in sorted(cells.items()):
        d = S.fmean(xa) - S.fmean(xb)
        va = S.variance(xa) / len(xa) if len(xa) > 1 else float("nan")
        vb = S.variance(xb) / len(xb) if len(xb) > 1 else float("nan")
        diffs.append(d)
        vars_.append(va + vb)
        per[s] = {"diff": d, "n_a": len(xa), "n_b": len(xb), "mean_a": S.fmean(xa), "mean_b": S.fmean(xb)}
    k = len(diffs)
    diff = S.fmean(diffs)
    se = math.sqrt(sum(vars_)) / k if all(not math.isnan(v) for v in vars_) else float("nan")
    z = Z.get(1 - alpha, 1.96)
    out = {"a": a, "b": b, "at": at if at is not None else "end", "diff": diff, "factor": math.exp(diff), "se": se,
           "ci": [diff - z * se, diff + z * se] if not math.isnan(se) else None,
           "p": _norm_p(diff / se) if se and not math.isnan(se) else None,
           "n_a": sum(c["n_a"] for c in per.values()), "n_b": sum(c["n_b"] for c in per.values()),
           "strata": per, "alpha": alpha}
    out["boot_ci"] = bootstrap_ci(cells, alpha=alpha, n_boot=n_boot, seed=seed)
    return out


def bootstrap_ci(cells: dict[str, tuple[list[float], list[float]]], *, alpha: float = 0.05, n_boot: int = 10000,
                 seed: int = 0) -> list[float] | None:
    """Stratified percentile bootstrap of the stratified mean difference (resample runs within each cell)."""
    if not cells or any(len(xa) < 2 or len(xb) < 2 for xa, xb in cells.values()):
        return None
    rng = random.Random(seed)
    items = sorted(cells.items())
    stats = []
    for _ in range(n_boot):
        ds = []
        for _, (xa, xb) in items:
            ma = sum(rng.choice(xa) for _ in xa) / len(xa)
            mb = sum(rng.choice(xb) for _ in xb) / len(xb)
            ds.append(ma - mb)
        stats.append(sum(ds) / len(ds))
    stats.sort()
    lo = stats[int(math.floor(alpha / 2 * n_boot))]
    hi = stats[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return [lo, hi]


def holm(pvals: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni adjusted p-values (None stays None)."""
    known = sorted(((p, k) for k, p in pvals.items() if p is not None))
    m = len(known)
    out: dict[str, float | None] = {k: None for k, p in pvals.items() if p is None}
    running = 0.0
    for i, (p, k) in enumerate(known):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def projected_se(rows: list[dict], variants: tuple[str, str], n_per_cell: int, *, at: str | int | None = "end",
                 stratum: str = "benchmark", n_strata: int | None = None) -> float | None:
    """SE of a future stratified comparison with n_per_cell runs per (stratum, variant), using the pooled
    per-run SD of the pilot rows (all variants pooled within strata)."""
    key = metric_fn(at)
    by: dict[tuple, list[float]] = {}
    for r in rows:
        v = key(r)
        if v is not None and r.get("variant") in variants:
            by.setdefault((r.get(stratum, "all"), r["variant"]), []).append(float(v))
    ss, df = 0.0, 0
    for xs in by.values():
        if len(xs) > 1:
            m = S.fmean(xs)
            ss += sum((x - m) ** 2 for x in xs)
            df += len(xs) - 1
    if df == 0:
        return None
    sd = math.sqrt(ss / df)
    k = n_strata or len({s for s, _ in by}) or 1
    return math.sqrt(k * 2 * sd ** 2 / n_per_cell) / k


def mde(se: float, alpha: float = 0.05, power_z: float = Z_POWER80) -> float:
    """Minimum detectable effect (two-sided alpha, 80% power by default) for a comparison with this SE."""
    return (Z.get(1 - alpha, 1.96) + power_z) * se


def verdict(rule: dict, est: dict | None, p_adj: float | None = None) -> tuple[str, str]:
    """Three-valued verdict for a claim from a pre-registered rule. Returns (verdict, explanation).

    rule types:
      superiority     {type, direction: greater|less}   supported if the (Holm-adjusted) p < alpha with the
                                                        claimed sign; refuted if significant the other way
      noninferiority  {type, margin}                    supported if CI lower > -margin; refuted if CI upper
                                                        < -margin; else inconclusive
      threshold       {type, fail_below}                point-estimate rule (as in ablation-exploit/paradigm):
                                                        refuted if diff < fail_below, else supported
    """
    if est is None:
        return "inconclusive", "no data for this comparison"
    t = rule.get("type")
    d, ci, alpha = est["diff"], est.get("ci"), est.get("alpha", 0.05)
    if t == "superiority":
        p = p_adj if p_adj is not None else est.get("p")
        sign = 1 if rule.get("direction", "greater") == "greater" else -1
        if p is None:
            return "inconclusive", "no variance estimate"
        if p < alpha and sign * d > 0:
            return "supported", f"diff {d:+.3f}, p_adj {p:.3g} < {alpha}"
        if p < alpha and sign * d < 0:
            return "refuted", f"significant in the opposite direction (diff {d:+.3f}, p_adj {p:.3g})"
        return "inconclusive", f"diff {d:+.3f}, p_adj {p:.3g} >= {alpha}"
    if t == "noninferiority":
        m = float(rule["margin"])
        if ci is None:
            return "inconclusive", "no CI"
        if ci[0] > -m:
            return "supported", f"CI lower {ci[0]:+.3f} > -{m}"
        if ci[1] < -m:
            return "refuted", f"CI upper {ci[1]:+.3f} < -{m}"
        return "inconclusive", f"CI [{ci[0]:+.3f}, {ci[1]:+.3f}] contains -{m}"
    if t == "threshold":
        fb = float(rule["fail_below"])
        return ("refuted", f"diff {d:+.3f} < {fb}") if d < fb else ("supported", f"diff {d:+.3f} >= {fb}")
    raise ValueError(f"unknown rule type {t!r}")
