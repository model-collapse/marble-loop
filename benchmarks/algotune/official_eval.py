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

SANITY CHECK (on by default): AlgoTune's evaluator is first run on a deliberately slow probe solver
(reference + 0.3 s per call). If it does not report clearly < 1x, the evaluator is not timing submitted
solvers in this setup and no number is reported. On our 2026-11 setup this check FAILED (the probe scored
0.9992x; every solver scored ~1.0x), so this tool currently refuses to report; see DESIGN.md §12.7.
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


PROBE = """import time
from AlgoTuneTasks.{task}.{task} import {cls} as _Ref


class Solver:
    def solve(self, problem, **kwargs):
        time.sleep(0.3)
        return _Ref().solve(problem)
"""


def probe_ok(root: Path, task: str, timeout: float) -> bool:
    impl = (root / "AlgoTuneTasks" / task / f"{task}.py").read_text()
    m = re.search(r'@register_task\(\s*["\']' + re.escape(task) + r'["\']\s*\)\s*\nclass\s+(\w+)', impl)
    label = "MARBLE probe slow"
    d = root / "results" / label / task
    d.mkdir(parents=True, exist_ok=True)
    (d / "solver.py").write_text(PROBE.format(task=task, cls=m.group(1)))
    out = root / "reports" / "evaluate_summary_MARBLE_probe.json"
    env = dict(os.environ, PATH=f"{root / '.venv' / 'bin'}:{os.environ['PATH']}")
    print("sanity check: evaluating a deliberately slow probe solver with AlgoTune's evaluator …", flush=True)
    subprocess.run([str(root / ".venv" / "bin" / "python"), "scripts/evaluate_results.py", "--models", label,
                    "--tasks", task, "--output", str(out)], cwd=root, env=env, capture_output=True, timeout=timeout)
    try:
        sp = float(json.loads(out.read_text())[task][label]["final_speedup"])
    except Exception:
        return False
    print(f"  probe speedup: {sp:.4f}x (must be clearly below 1x)")
    return sp < 0.8


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--algotune", default=os.environ.get("ALGOTUNE_ROOT"))
    ap.add_argument("--label")
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--skip-probe", action="store_true", help="skip the evaluator sanity check (not recommended)")
    a = ap.parse_args()
    if not a.algotune:
        ap.error("set --algotune or ALGOTUNE_ROOT")
    root, run = Path(a.algotune).resolve(), Path(a.run).resolve()
    src, task = best_solver_dir(run)
    if not a.skip_probe and not probe_ok(root, task, a.timeout):
        print("✗ AlgoTune's evaluator did not detect a deliberately slow solver (probe ~1x): it is not timing submitted "
              "solvers in this setup. Refusing to report an 'official' number. See DESIGN.md §12.7.")
        return 2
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
