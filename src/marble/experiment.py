"""Experiments / ablations: a matrix of (benchmark x variant x seed) runs, executed in parallel on slots.

experiment.yaml:
  name: ablation-1
  benchmarks: [benchmarks/toy/pairwise, ...]
  seeds: [0, 1]
  per_run: {budget_usd: 2, hours: 0.5, max_iterations: 8}     # any RunConfig field
  variants:                                                    # name -> RunConfig overrides
    full: {}
    greedy: {search: greedy}
    no_lessons: {lessons: false}
    no_time_penalty: {time_penalty_w: 0.0}
  slots: [{name: gpu0, launcher: local, gpus: [0], cpus: 24}, ...]   # optional; default: one per GPU / CPU split
Results: improvement = log(best/baseline) (sign-flipped for minimize), so speedups and losses are comparable.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from .runstate import RunConfig, RunState
from .spec import SpecError, load_spec

CONFIG_FIELDS = {f.name for f in fields(RunConfig)}


def load(path: Path) -> dict:
    exp = yaml.safe_load(Path(path).read_text())
    for key in ("name", "benchmarks", "variants"):
        if not exp.get(key):
            raise SpecError(f"{path}: `{key}` is required")
    for section in [exp.get("per_run") or {}] + [o or {} for o in exp["variants"].values()]:
        if "hours" in section:                       # friendly alias
            section["wall_hours"] = section.pop("hours")
    for v, over in exp["variants"].items():
        bad = set(over or {}) - CONFIG_FIELDS
        if bad:
            raise SpecError(f"{path}: variant {v}: unknown settings {sorted(bad)}")
    bad = set(exp.get("per_run") or {}) - CONFIG_FIELDS
    if bad:
        raise SpecError(f"{path}: per_run: unknown settings {sorted(bad)}")
    exp.setdefault("seeds", [0])
    return exp


def matrix(exp: dict, base_dir: Path) -> list[dict]:
    out = []
    for b in exp["benchmarks"]:
        bench = (base_dir / b).resolve() if not Path(b).is_absolute() else Path(b)
        for v in exp["variants"]:
            for s in exp["seeds"]:
                out.append({"benchmark": str(bench), "variant": v, "seed": int(s),
                            "id": f"{bench.name}--{v}--s{s}"})
    return out


def plan(exp_path: Path) -> dict:
    exp = load(exp_path)
    cells = matrix(exp, Path(exp_path).resolve().parent)
    per = float((exp.get("per_run") or {}).get("budget_usd", 20.0))
    hours = float((exp.get("per_run") or {}).get("wall_hours", 2.0))
    return {"runs": len(cells), "max_cost_usd": round(per * len(cells), 2), "per_run_budget_usd": per,
            "per_run_hours": hours, "cells": cells}


def _slots(exp: dict, needs_gpu: bool) -> list[dict]:
    if exp.get("slots"):
        return exp["slots"]
    from .launcher import detect_gpus
    if needs_gpu:
        ncpu = os.cpu_count() or 1
        g = detect_gpus()
        return [{"name": f"gpu{i}", "launcher": "local", "gpus": [i], "cpus": max(1, ncpu // max(1, len(g)))} for i in g]
    avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    per = 8
    return [{"name": f"cpu{k}", "launcher": "local", "gpus": [], "cpus": per, "cpu_ids": avail[k * per:(k + 1) * per]}
            for k in range(max(1, len(avail) // per))]


def _cell_live(d: Path) -> bool:
    from . import runlock
    return bool(runlock.holder(d, "supervisor") or runlock.holder(d, "controller"))


def _cell_done(d: Path) -> bool:
    p = d / "events.jsonl"
    if not p.exists():
        return False
    types = [json.loads(l).get("type") for l in p.read_text().splitlines() if l.strip()]
    if "run_stopped" not in types:
        return False
    last = len(types) - 1 - types[::-1].index("run_stopped")
    return not any(t in ("supervisor_start", "node_created") for t in types[last + 1:]) and not _cell_live(d)


def _drive(exp: dict, cells: list[dict], out: Path, env: dict | None, poll_s: float) -> None:
    """Run the cells on the slots. Each cell runs under its own supervisor; the driver records its exit code.
    A restarted driver adopts the cells it had started: live ones keep their slot, dead unfinished ones are resumed."""
    queue = list(cells)
    running: dict[str, tuple[subprocess.Popen | None, dict]] = {}   # slot name -> (process or None if adopted, cell)
    child_env = dict(os.environ, PYTHONUNBUFFERED="1")
    child_env.update(env or {})
    by_gpu: dict[bool, list[dict]] = {}
    cells_log = out / "cells.jsonl"
    for cell in list(queue):                          # adopt (driver restart)
        d = out / "runs" / cell["id"]
        if not (d / "tree.sqlite").exists():
            continue
        if _cell_done(d):
            queue.remove(cell)
        elif _cell_live(d):
            res = d.parent / f"{cell['id']}.resources.yaml"
            slot = ((yaml.safe_load(res.read_text()) or {}).get("slots") or [{}])[0] if res.exists() else {}
            running[slot.get("name", cell["id"])] = (None, cell)
            queue.remove(cell)
    while queue or running:
        for name, (p, cell) in list(running.items()):
            d = out / "runs" / cell["id"]
            if p is None:
                if not _cell_live(d):
                    del running[name]
                continue
            rc = p.poll()
            if rc is not None:
                del running[name]
                with cells_log.open("a") as f:
                    f.write(json.dumps({"cell": cell["id"], "rc": rc, "t": time.time()}) + "\n")
        for cell in list(queue):
            needs_gpu = load_spec(cell["benchmark"]).mode(None).resources.gpu > 0
            slots = by_gpu.setdefault(needs_gpu, _slots(exp, needs_gpu))
            free = [s for s in slots if s["name"] not in running and bool(s.get("gpus")) == needs_gpu]
            if not free:
                continue
            slot = free[0]
            d = out / "runs" / cell["id"]
            res_p = d.parent / f"{cell['id']}.resources.yaml"
            if not (d / "tree.sqlite").exists():        # new cell (an existing, unfinished one is resumed as it is)
                d.mkdir(parents=True, exist_ok=True)
                res_p.write_text(yaml.safe_dump({"schema_version": 1, "slots": [slot]}, sort_keys=False))
                cfg = RunConfig(benchmark=cell["benchmark"], seed=cell["seed"])
                for k, v in {**(exp.get("per_run") or {}), **(exp["variants"][cell["variant"]] or {})}.items():
                    setattr(cfg, k, v)
                RunState(d).save_config(cfg)
            else:
                res_p.write_text(yaml.safe_dump({"schema_version": 1, "slots": [slot]}, sort_keys=False))
            cmd = [sys.executable, "-m", "marble.cli", "run", "supervise", str(d), "--resources", str(res_p)]
            with open(d.parent / f"{cell['id']}.log", "ab") as log:
                p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True, env=child_env)
            running[slot["name"]] = (p, cell)
            queue.remove(cell)
        if queue or running:
            time.sleep(poll_s)


def code_version() -> dict:
    """The MARBLE commit an experiment runs on (and whether the working tree had uncommitted changes)."""
    root = Path(__file__).resolve().parents[2]
    g = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True)
    sha = g("rev-parse", "HEAD")
    dirty = g("status", "--porcelain", "--", "src", "benchmarks")
    return {"commit": sha.stdout.strip() if sha.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None, "recorded": time.time()}


def run(exp_path: Path, out: Path, env: dict | None = None, poll_s: float = 5.0) -> dict:
    exp = load(exp_path)
    cells = matrix(exp, Path(exp_path).resolve().parent)
    out = Path(out).resolve()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    from . import runlock
    runlock.acquire(out, "driver")                 # RunLocked if another driver already runs this experiment
    (out / "experiment.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
    (out / "code_version.json").write_text(json.dumps(code_version(), indent=2))   # comparability of controls
    from . import wake
    wake.record(out)
    (out / "driver.json").write_text(json.dumps({"pid": os.getpid(), "spec": str(Path(exp_path).resolve()),
                                                 "started": time.time()}))           # lets `marble patrol` resume it
    try:
        _drive(exp, cells, out, env, poll_s)
    finally:
        runlock.release(out, "driver")
    res = results(out)
    try:
        from . import wake
        from .report import not_a_result
        bad = [d.name for d in sorted((out / "runs").iterdir()) if (d / "tree.sqlite").exists()
               and not_a_result(next((e.get("reason") for e in reversed(RunState(d).events())
                                      if e["type"] == "run_stopped"), None), RunState(d).nodes())]
        wake.notify(out, "experiment finished", f"{len(res['rows'])} runs" + (
            f"; {len(bad)} are NOT search results (setup/integrity failures): {bad[:8]}" if bad else ""))
    except Exception as e:      # waking is best effort
        print(f"experiment: wake failed: {e}")
    return res


def _improvement(direction: str, base: float | None, best: float | None) -> float | None:
    if base is None or best is None or base <= 0 or best <= 0:
        return None
    r = math.log(best / base)
    return r if direction == "maximize" else -r


def results(out: Path) -> dict:
    out = Path(out)
    exp = yaml.safe_load((out / "experiment.yaml").read_text())
    rows = []
    for d in sorted((out / "runs").iterdir()):
        if not (d / "tree.sqlite").exists():
            continue
        st = RunState(d)
        nodes = st.nodes()
        if not nodes:
            continue
        bench, variant, seed = d.name.split("--")
        raw = yaml.safe_load((Path(st.load_config().benchmark) / "benchmark.yaml").read_text())
        direction = raw["score"]["direction"]
        best = st.best()
        ev = st.events()
        bests = [e for e in ev if e["type"] == "new_best"]
        t_best = (bests[-1]["t"] - ev[0]["t"]) / 60 if len(bests) > 1 else 0.0
        if best is None:                    # baseline never evaluated (failed or interrupted): not a search result
            val = None
        else:
            val = best.full_score if best.full_score is not None else best.score
        # best (quick-mode) score after k candidates: when do variants diverge?
        better = (lambda a, b: a > b) if direction == "maximize" else (lambda a, b: a < b)
        traj, cur = {}, nodes[0].score
        for i, n in enumerate(nodes[1:], start=1):
            if n.eval_status == "ok" and n.status == "evaluated" and n.score is not None and better(n.score, cur):
                cur = n.score
            if i in (5, 10, 25):
                traj[i] = cur
        rows.append({"benchmark": bench, "variant": variant, "seed": seed, "baseline": nodes[0].score, "best": val,
                     "at": {k: _improvement(direction, nodes[0].score, v) for k, v in traj.items()},
                     "improvement": _improvement(direction, nodes[0].score, val), "cost_usd": round(st.total_cost(), 3),
                     "nodes": len(nodes) - 1, "minutes_to_best": round(t_best, 1),
                     "stop": next((e.get("reason") for e in reversed(ev) if e["type"] == "run_stopped"), None)})
    table: dict[str, dict[str, Any]] = {}
    for v in exp["variants"]:
        rs = [r for r in rows if r["variant"] == v]
        imps = [r["improvement"] for r in rs if r["improvement"] is not None]
        table[v] = {"runs": len(rs), "mean_log_improvement": round(statistics.fmean(imps), 4) if imps else None,
                    "median_factor": round(math.exp(statistics.median(imps)), 3) if imps else None,
                    "mean_cost_usd": round(statistics.fmean([r["cost_usd"] for r in rs]), 3) if rs else None,
                    "mean_minutes_to_best": round(statistics.fmean([r["minutes_to_best"] for r in rs]), 1) if rs else None,
                    "median_factor_at": {k: round(math.exp(statistics.median(xs)), 3)
                                         for k in (5, 10, 25)
                                         if (xs := [r["at"][k] for r in rs if r.get("at", {}).get(k) is not None])}}
    res = {"rows": rows, "by_variant": table}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    return res


def report(out: Path) -> str:
    res = results(out)
    L = ["# MARBLE experiment report", "", "| variant | runs | median improvement (x) | at 5 / 10 / 25 candidates | mean log-improvement | mean $ | mean min to best |",
         "|---|---|---|---|---|---|---|"]
    for v, t in res["by_variant"].items():
        at = " / ".join(str(t.get("median_factor_at", {}).get(k, "-")) for k in (5, 10, 25))
        L.append(f"| {v} | {t['runs']} | {t['median_factor']} | {at} | {t['mean_log_improvement']} | {t['mean_cost_usd']} | "
                 f"{t['mean_minutes_to_best']} |")
    L += ["", "| benchmark | variant | seed | baseline | best | improvement (x) | $ | nodes | stop |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        f = "-" if r["improvement"] is None else f"{math.exp(r['improvement']):.3g}"
        L.append(f"| {r['benchmark']} | {r['variant']} | {r['seed']} | {r['baseline']:.4g} | {r['best']:.4g} | {f} | "
                 f"{r['cost_usd']:.2f} | {r['nodes']} | {r['stop']} |")
    text = "\n".join(L) + "\n"
    (Path(out) / "report.md").write_text(text)
    return text
