"""Campaigns: several search trees on one benchmark, in parallel, sharing one lesson pool (DESIGN.md §5.5).

Layout:
  <campaign>/campaign.json      benchmark, trees, slots, budget split, sharing mode, supervisor pids
  <campaign>/lessons.sqlite     the shared lesson pool (WAL; every tree writes ids prefixed with its tree id)
  <campaign>/trees/t0 … tN-1    normal run directories (tree.sqlite, repo, nodes, config.json, resources.yaml)
Each tree runs under its own supervisor on its own slot (one GPU each, or disjoint pinned CPU ranges).
Diversity: each tree's drafts are told which approach families the other trees explore; a tree's first draft
must pick a different family; a tree whose recent work only repeats families of an older tree is forced to
draft a new one. When any tree reaches the target, the whole campaign stops.
"""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from . import report as rep
from .runstate import RunConfig, RunState

SCHEMA_VERSION = 1


def tree_dirs(campaign_dir: Path) -> list[Path]:
    return sorted((Path(campaign_dir) / "trees").glob("t*"), key=lambda p: int(p.name[1:]))


def create(benchmark: Path, out: Path, *, trees: int, base: RunConfig, slots: list[dict]) -> dict:
    out = Path(out).resolve()
    if (out / "campaign.json").exists():
        raise FileExistsError(f"{out} already contains a campaign")
    if trees < 1 or len(slots) < trees:
        raise ValueError(f"need one slot per tree ({trees} trees, {len(slots)} slots)")
    (out / "trees").mkdir(parents=True, exist_ok=True)
    pool = out / "lessons.sqlite"
    per_tree_usd = base.budget_usd / trees
    for k in range(trees):
        d = out / "trees" / f"t{k}"
        d.mkdir(parents=True, exist_ok=True)
        cfg = RunConfig.from_dict(asdict(base))
        cfg.benchmark = str(Path(benchmark).resolve())
        cfg.budget_usd = per_tree_usd
        cfg.tree_id = f"t{k}"
        cfg.lesson_db = str(pool)
        cfg.campaign_dir = str(out)
        cfg.seed = base.seed + k
        RunState(d).save_config(cfg)
        (d / "resources.yaml").write_text(yaml.safe_dump({"schema_version": 1, "slots": [slots[k]]}, sort_keys=False))
    meta = {"schema_version": SCHEMA_VERSION, "benchmark": str(Path(benchmark).resolve()), "trees": trees,
            "budget_usd": base.budget_usd, "per_tree_usd": per_tree_usd, "wall_hours": base.wall_hours,
            "lesson_sharing": base.lesson_sharing, "slots": slots[:trees], "goal": base.goal,
            "target": base.target, "created": time.time(), "pids": {}}
    (out / "campaign.json").write_text(json.dumps(meta, indent=2))
    return meta


def start(campaign_dir: Path, env: dict[str, str] | None = None, max_restarts: int = 3) -> dict:
    """Launch one detached supervisor per tree."""
    campaign_dir = Path(campaign_dir).resolve()
    meta = json.loads((campaign_dir / "campaign.json").read_text())
    from . import wake
    wake.record(campaign_dir)          # the session to wake when the last tree ends (also via the Python API)
    child_env = dict(os.environ)
    child_env.update(env or {})
    for d in tree_dirs(campaign_dir):
        cmd = [sys.executable, "-m", "marble.cli", "run", "supervise", str(d), "--resources", str(d / "resources.yaml"),
               "--max-restarts", str(max_restarts)]
        with open(d / "supervisor.log", "ab") as log:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, env=child_env)
        meta["pids"][d.name] = p.pid
    (campaign_dir / "campaign.json").write_text(json.dumps(meta, indent=2))
    return meta


def wait(campaign_dir: Path, timeout_s: float | None = None, poll_s: float = 5.0) -> bool:
    meta = json.loads((Path(campaign_dir) / "campaign.json").read_text())
    t0 = time.time()
    while True:
        alive = [pid for pid in meta["pids"].values() if _alive(pid)]
        if not alive:
            return True
        if timeout_s is not None and time.time() - t0 > timeout_s:
            return False
        time.sleep(poll_s)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # reap if it is our child that already exited
        r, _ = os.waitpid(pid, os.WNOHANG)
        return r == 0
    except ChildProcessError:
        return True


def stop(campaign_dir: Path, reason: str = "stopped by operator") -> None:
    """Ask every tree to stop after its current iteration."""
    for d in tree_dirs(campaign_dir):
        rep.write_control(d, action="stop", note=None)
    p = Path(campaign_dir) / "campaign.json"
    meta = json.loads(p.read_text())
    meta["stop_reason"] = reason
    p.write_text(json.dumps(meta, indent=2))


def other_tree_families(campaign_dir: Path, exclude: str) -> dict[str, set[str]]:
    """tree id -> approach families used so far (read-only peek into sibling trees)."""
    out: dict[str, set[str]] = {}
    for d in tree_dirs(campaign_dir):
        if d.name == exclude or not (d / "tree.sqlite").exists():
            continue
        try:
            db = sqlite3.connect(f"file:{d / 'tree.sqlite'}?mode=ro", uri=True, timeout=10)
            fams = {r[0] for r in db.execute("SELECT family FROM nodes WHERE family IS NOT NULL").fetchall()}
            db.close()
        except sqlite3.Error:
            continue
        out[d.name] = fams
    return out


def status(campaign_dir: Path) -> dict[str, Any]:
    campaign_dir = Path(campaign_dir).resolve()
    meta = json.loads((campaign_dir / "campaign.json").read_text())
    trees, best = [], None
    for d in tree_dirs(campaign_dir):
        if not (d / "tree.sqlite").exists() or not RunState(d).nodes():
            trees.append({"tree": d.name, "state": "starting"})
            continue
        s = rep.run_summary(d)
        trees.append({"tree": d.name, "alive": s["alive"], "nodes": s["nodes"], "cost_usd": s["cost_usd"],
                      "best": s["best"], "last_stop": s["last_stop"]})
        b = s["best"]
        if b and b.get("score") is not None:
            if best is None or _better(meta, b["score"], best["score"]):
                best = {"tree": d.name, **b}
    pool = campaign_dir / "lessons.sqlite"
    lessons: dict[str, Any] = {}
    if pool.exists():
        db = sqlite3.connect(f"file:{pool}?mode=ro", uri=True, timeout=10)
        rows = db.execute("SELECT origin_tree, type, status, exposed_to FROM lessons").fetchall()
        db.close()
        lessons = {"total": len(rows),
                   "by_tree": {t: sum(1 for r in rows if r[0] == t) for t in sorted({r[0] for r in rows})},
                   "canaries": sum(1 for r in rows if r[3]),
                   "confirmed": sum(1 for r in rows if r[2] == "confirmed"),
                   "refuted": sum(1 for r in rows if r[2] == "refuted")}
    return {"campaign": str(campaign_dir), "benchmark": Path(meta["benchmark"]).name, "trees": trees, "best": best,
            "cost_usd": round(sum(t.get("cost_usd", 0) or 0 for t in trees), 3), "budget_usd": meta["budget_usd"],
            "lessons": lessons, "stop_reason": meta.get("stop_reason")}


def _better(meta: dict, a: float, b: float) -> bool:
    try:
        raw = yaml.safe_load((Path(meta["benchmark"]) / "benchmark.yaml").read_text())
        maximize = raw["score"]["direction"] == "maximize"
    except Exception:
        maximize = True
    return a > b if maximize else a < b


def report(campaign_dir: Path) -> str:
    s = status(campaign_dir)
    L = [f"# MARBLE campaign report: {s['benchmark']}", "",
         f"- campaign: `{s['campaign']}`", f"- trees: {len(s['trees'])}; cost ${s['cost_usd']:.2f} of ${s['budget_usd']:.2f}",
         f"- **best: tree {s['best']['tree']} node #{s['best']['node']}, score {s['best']['score']:.6g}**" if s["best"] else "- best: -",
         "", "| tree | nodes | best | cost $ | stop |", "|---|---|---|---|---|"]
    for t in s["trees"]:
        b = (t.get("best") or {}).get("score")
        L.append(f"| {t['tree']} | {t.get('nodes', '-')} | {'-' if b is None else f'{b:.6g}'} | {t.get('cost_usd', 0):.2f} | "
                 f"{t.get('last_stop') or t.get('state', '')} |")
    if s["lessons"]:
        lz = s["lessons"]
        L += ["", "## Shared lesson pool", "", f"- lessons: {lz['total']} (by tree: {lz['by_tree']}); canaries: "
              f"{lz['canaries']}; confirmed: {lz['confirmed']}; refuted: {lz['refuted']}"]
    L += ["", "Per-tree reports: `trees/t*/report.md`."]
    text = "\n".join(L) + "\n"
    (Path(campaign_dir) / "report.md").write_text(text)
    return text
