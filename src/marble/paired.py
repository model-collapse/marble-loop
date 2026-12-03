"""The verdict for a hypothesis run (docs/DESIGN-hypothesis.md §7): a pre-registered paired test of the goal-best
recipe against its own ablated twin, on fresh seeds.

An optimization run cannot give the verdict: picking the best of many candidates inflates its Δ (winner's curse).
`marble research from-run <run>` freezes the run's goal best (its commit) and writes a *proposal* into a research
directory: two arms (`with` = the recipe, `without` = the same recipe with the protected ablation switch), N seeds
per arm (from the run's measured noise, so the test can detect δ), and two claims:
  <id>-better   the recipe beats its ablated twin (superiority, two-sided α)
  <id>-delta    the mechanism is worth at least δ (point estimate ≥ log(1 + δ))
`marble research approve <dir> <id>` pre-registers it; `marble research run <dir> <id>` starts the executor as a
tracked job (`marble research _paired`: lock, exit code, log, wakes the session when done); `marble research
analyze <dir> <id>` gives supported / refuted / inconclusive. Each evaluation gets MARBLE_SEED=<seed> (benchmarks
should use it for training/evaluation randomness); the arms are interleaved per seed so slow drift affects both.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import yaml

from . import stats


def _goal_best(run_dir: Path):
    from .runstate import RunState
    st = RunState(run_dir)
    nodes = st.nodes()
    best = st.best()
    if not nodes or best is None:
        raise ValueError(f"{run_dir} has no evaluated baseline")
    return st, nodes[0], best


def seeds_needed(rel_sd: float, delta: float, alpha: float = 0.05, cap: int = 20) -> tuple[int, float]:
    """Smallest n (per arm) whose MDE (80 % power, log scale, paired arms) is <= log(1 + delta)."""
    target = math.log1p(delta)
    sd = max(rel_sd, 1e-6)
    for n in range(2, cap + 1):
        se = math.sqrt(2 * sd ** 2 / n)
        if stats.mde(se, alpha) <= target:
            return n, stats.mde(se, alpha)
    return cap, stats.mde(math.sqrt(2 * sd ** 2 / cap), alpha)


def propose(run_dir: Path, rdir: Path, *, seeds: int | None = None, alpha: float = 0.05) -> dict:
    """Write the paired-test proposal for a hypothesis run's goal best. Returns the proposal record."""
    from .research import Research, ResearchError
    from .spec import load_spec
    run_dir = Path(run_dir).resolve()
    st, root, best = _goal_best(run_dir)
    cfg = st.load_config()
    spec = load_spec(cfg.benchmark)
    h = spec.hypothesis
    if h is None:
        raise ResearchError(f"{run_dir.name}: the benchmark has no hypothesis contract (nothing to attribute)")
    if best.id == root.id:
        raise ResearchError(f"{run_dir.name}: no candidate passed the attribution gate; the goal best is the baseline. "
                            "There is no recipe to test (consider testing the baseline itself with `--node 1`)")
    rd = Path(rdir)
    r = Research(rd) if (rd / "research.json").exists() else Research.new(rd, h.statement,
                                                                         scope=f"{spec.name} (from run {run_dir.name})")
    rel_sd = next((x for x in (best.score_rel_std, root.score_rel_std) if x), None)
    assumed = rel_sd is None
    rel_sd = rel_sd or 0.02
    n, mde = seeds_needed(rel_sd, h.delta, alpha)
    n = seeds or n
    eval_s = (best.eval_seconds or 60) / max(1, (best.n_ok or 1) + 2)      # rough per-evaluation time
    eid = f"paired-{run_dir.name}-n{best.id}"[:60]
    out = rd / "data" / eid
    plan = {"id": eid, "kind": "paired_eval", "run": str(run_dir), "node": best.id, "commit": best.sha,
            "benchmark": str(Path(cfg.benchmark).resolve()), "mode": cfg.eval_mode, "seeds": n,
            "arms": {"with": {}, "without": dict(h.ablation_env)}, "ablation_mode": h.ablation_mode,
            "sources": [{"dir": str(out.resolve())}], "alpha": alpha,
            "claims": [
                {"id": f"{eid}-better", "text": f"{h.statement} — the recipe beats its ablated twin",
                 "compare": {"a": "with", "b": "without"}, "rule": {"type": "superiority"}},
                {"id": f"{eid}-delta", "text": f"the mechanism is worth at least {h.delta:.1%} in the recipe",
                 "compare": {"a": "with", "b": "without"},
                 "rule": {"type": "threshold", "fail_below": math.log1p(h.delta)}}]}
    d = rd / "proposals" / eid
    d.mkdir(parents=True, exist_ok=True)
    (d / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
    warn = [f"noise assumed ({rel_sd:.0%} relative): no repeated evaluations to estimate it"] if assumed else []
    if seeds and seeds < seeds_needed(rel_sd, h.delta, alpha)[0]:
        warn.append(f"underpowered: {seeds} seeds per arm; ~{seeds_needed(rel_sd, h.delta, alpha)[0]} needed to "
                    f"detect δ {h.delta:.1%}")
    rec = {"id": eid, "kind": "paired_eval", "status": "proposed", "created": time.time(), "errors": [],
           "warnings": warn, "proposal": {"run": str(run_dir), "node": best.id},
           "numbers": {"runs": 2 * n, "seeds_per_arm": n, "mde_log": mde, "rel_sd": rel_sd,
                       "eval_hours": 2 * n * eval_s / 3600, "cost_usd": 0.0}}
    (d / "proposal.json").write_text(json.dumps(rec, indent=2))
    (d / "proposal.md").write_text(
        f"# Proposal {eid} (paired test)\n\n- claim: {h.statement}\n- recipe: run `{run_dir.name}` node #{best.id} "
        f"(commit {best.sha[:10]}), {spec.score.key} {best.score:.6g}; in the search the mechanism was worth "
        f"{best.attr_delta:+.1%} (inflated by selection: this test re-measures it)\n- arms: with | without "
        f"({h.ablation_env}), {n} fresh seeds each (MARBLE_SEED), interleaved\n- claims: beats its ablated twin "
        f"(α {alpha}); worth ≥ δ {h.delta:.1%}\n- power: MDE {mde:.3f} log at {rel_sd:.1%} relative noise"
        f"{' (assumed)' if assumed else ''}\n- cost: {2 * n} evaluations, ≈ {2 * n * eval_s / 3600:.1f} h machine "
        "time, no Claude calls\n" + "".join(f"- ⚠ {w}\n" for w in warn))
    return rec


def execute(rdir: Path, eid: str) -> int:
    """The executor (`marble research _paired <dir> <id>`), run as a tracked job."""
    from .evaluate import run_repeats
    from .research import Research
    from .spec import load_spec
    from .workspace import Workspace
    r = Research(Path(rdir))
    r._check_frozen(eid)
    plan = r.load_plan(eid)
    out = Path(plan["sources"][0]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    spec = load_spec(plan["benchmark"])
    run = Path(plan["run"])
    tmp = Path(tempfile.mkdtemp(prefix="marble-paired-"))
    rows = []
    try:
        cand = Workspace(run).export(plan["commit"], tmp / "cand")
        launcher = _launcher(run, spec)
        root_score = _goal_best(run)[1].score
        sign = 1 if spec.score.direction == "maximize" else -1
        for seed in range(int(plan["seeds"])):
            for arm in ("with", "without"):
                env = {**plan["arms"][arm], "MARBLE_SEED": str(seed)}
                mode = plan.get("ablation_mode") if (arm == "without" and plan.get("ablation_mode")) else plan.get("mode")
                s = run_repeats(spec, launcher=launcher, out_dir=out / "evals" / f"s{seed}-{arm}", repeats=1,
                                mode=mode, candidate=cand, extra_env=env)
                sc = s.scores[0] if s.scores else None
                imp = sign * math.log(sc / root_score) if (sc and root_score and sc > 0 and root_score > 0) else None
                rows.append({"benchmark": spec.name, "variant": arm, "seed": f"s{seed}", "score": sc,
                             "status": s.status, "improvement": imp, "cost_usd": 0.0})
                (out / "results.json").write_text(json.dumps({"rows": rows, "partial": True}, indent=1))
        (out / "results.json").write_text(json.dumps({"rows": rows, "by_variant": {}}, indent=1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def _launcher(run: Path, spec):
    from . import resources as R
    from .launcher import LocalLauncher
    res = next((p for p in (run / "resources.yaml", run.parent / f"{run.name}.resources.yaml") if p.exists()), None)
    if res:
        return LocalLauncher(R.slots_from(R.load_resources(res)))
    from .cli import _probe_launcher
    return _probe_launcher(spec)
