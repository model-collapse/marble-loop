#!/usr/bin/env python3
"""Score a MARBLE run's best AlgoTune solver with AlgoTune's own evaluator, next to the published numbers.

Usage:
  ALGOTUNE_ROOT=/path/to/AlgoTune python official_eval.py runs/<run> [--label "MARBLE (<run>)"]

Copies the best node's editable files (solver.py, solver_lib/) to
$ALGOTUNE_ROOT/results/<label>/<task>/, runs `scripts/evaluate_results.py --models <label> --tasks <task>`
with the AlgoTune venv, and prints the official speedup plus the leaderboard entries for that task from
reports/agent_summary.json. Note: published entries were measured on AlgoTune's hardware; the official
speedup here is measured on this machine (both are ratios against the reference on the same machine).
Requires the AlgoTune harness patch in benchmarks/patches/ on current package versions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def best_solver_dir(run: Path) -> tuple[Path, str]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from marble.runstate import RunState
    from marble.workspace import Workspace
    st = RunState(run)
    cfg = st.load_config()
    bench = Path(cfg.benchmark)
    m = re.search(r'--task\s+(\S+)', (bench / "benchmark.yaml").read_text())
    if not m:
        raise SystemExit(f"{bench} does not look like an AlgoTune benchmark (no --task in its commands)")
    out = Path(tempfile.mkdtemp(prefix="marble-official-"))
    Workspace(run).export(st.best().sha, out / "best")
    return out / "best", m.group(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--algotune", default=os.environ.get("ALGOTUNE_ROOT"))
    ap.add_argument("--label")
    ap.add_argument("--timeout", type=float, default=7200)
    a = ap.parse_args()
    if not a.algotune:
        ap.error("set --algotune or ALGOTUNE_ROOT")
    root, run = Path(a.algotune).resolve(), Path(a.run).resolve()
    src, task = best_solver_dir(run)
    label = a.label or f"MARBLE {run.name}"
    dest = root / "results" / label / task
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(src / "solver.py", dest / "solver.py")
    if (src / "solver_lib").is_dir():
        shutil.copytree(src / "solver_lib", dest / "solver_lib")
    py = root / ".venv" / "bin" / "python"
    summary = root / "reports" / f"evaluate_summary_{re.sub(r'[^A-Za-z0-9]+', '_', label)}.json"
    env = dict(os.environ, PATH=f"{root / '.venv' / 'bin'}:{os.environ['PATH']}")
    print(f"official AlgoTune evaluation of {label} on {task} (this can take a while) …", flush=True)
    p = subprocess.run([str(py), "scripts/evaluate_results.py", "--models", label, "--tasks", task,
                        "--output", str(summary)], cwd=root, env=env, capture_output=True, text=True, timeout=a.timeout)
    if p.returncode != 0 or not summary.exists():
        print(p.stdout[-3000:], p.stderr[-3000:], sep="\n")
        return 1
    ours = json.loads(summary.read_text()).get(task, {}).get(label, {}).get("final_speedup")
    published = json.loads((root / "reports" / "agent_summary.json").read_text()).get(task, {})
    rows = []
    for model, v in published.items():
        try:
            rows.append((float(v.get("final_speedup")), model))
        except (TypeError, ValueError):
            pass
    rows.sort(reverse=True)
    print(f"\n{task}: {label} official speedup = {ours}  (this machine)")
    print("published (AlgoTune leaderboard, their hardware):")
    for sp, model in rows[:8]:
        print(f"  {sp:10.2f}  {model}")
    if rows:
        better = sum(1 for sp, _ in rows if ours not in (None, "N/A") and float(ours) > sp)
        print(f"MARBLE is above {better} of {len(rows)} published entries for this task")
    (run / "official_eval.json").write_text(json.dumps({"task": task, "label": label, "official_speedup": ours,
                                                         "published": {m: s for s, m in rows}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
