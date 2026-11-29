"""ablate-best (research layer R1): which changes in a run's best solution matter, and how much?

Components = the steps on the path root → best (each step = all commits of one node, labelled with its plan),
or, with granularity="hunk", the individual diff hunks of the best patch.
For each component c, with `repeats` clean-room evaluations each:
  leave-one-out   best − c     : how much is lost when c is removed (git apply -R of c's diff onto best)
  add-one-in      baseline + c : what c does on its own (git apply of c's diff onto the baseline)
A component whose diff no longer applies (later changes build on it) is reported as `entangled`.
Effects are on the log scale (direction-aware), with a normal-approximation 95% CI from the repeats; an effect
whose CI contains 0 is reported as within noise. No LLM calls.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .evaluate import run_repeats
from .launcher import LocalLauncher
from .runstate import Node, RunState
from .spec import load_spec
from .workspace import Workspace


@dataclass
class Component:
    id: str
    label: str
    patch: str
    node: int | None = None
    files: list[str] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)   # step components: the node's commits (oldest first)


@dataclass
class Measurement:
    status: str                 # ok | entangled | failed
    scores: list[float] = field(default_factory=list)
    mean: float | None = None
    error: str | None = None


def _idea(n: Node) -> str:
    if not n.plan:
        return n.summary or ""
    try:
        p = json.loads(n.plan)
    except json.JSONDecodeError:
        return ""
    ch = next((h for h in p.get("hypotheses", []) if h.get("id") == p.get("chosen")), {})
    return f"[{ch.get('family', '')}] {ch.get('idea', '')}".strip()


def best_path(st: RunState) -> list[Node]:
    path, cur = [], st.best()
    while cur is not None:
        path.append(cur)
        cur = st.get(cur.parent) if cur.parent is not None else None
    return list(reversed(path))


_HUNK_FILE = re.compile(r"^diff --git a/(.+?) b/", re.M)


def split_hunks(diff: str) -> list[tuple[str, str]]:
    """Unified diff -> [(file, single-hunk patch)]."""
    out = []
    for block in re.split(r"(?=^diff --git )", diff, flags=re.M):
        if not block.startswith("diff --git"):
            continue
        m = _HUNK_FILE.match(block)
        fname = m.group(1) if m else "?"
        parts = re.split(r"(?=^@@ )", block, flags=re.M)
        header, hunks = parts[0], parts[1:]
        if not hunks:                      # e.g. new/deleted file without content hunks
            out.append((fname, block))
            continue
        for h in hunks:
            out.append((fname, header + h))
    return out


def components(run_dir: Path, granularity: str = "step") -> tuple[list[Component], Node, Node]:
    st, ws = RunState(run_dir), Workspace(run_dir)
    path = best_path(st)
    root, best = path[0], path[-1]
    if best.id == root.id:
        raise ValueError("the best node is the baseline: nothing to ablate")
    comps = []
    if granularity == "step":
        for prev, cur in zip(path, path[1:]):
            d = ws.git("diff", "--no-color", prev.sha, cur.sha)
            commits = ws.git("rev-list", "--reverse", f"{prev.sha}..{cur.sha}").split()
            comps.append(Component(id=f"step{cur.id}", label=_idea(cur) or f"node #{cur.id}", patch=d, node=cur.id,
                                   files=sorted(set(_HUNK_FILE.findall(d))), commits=commits))
    elif granularity == "hunk":
        d = ws.git("diff", "--no-color", "-U3", root.sha, best.sha)
        for i, (f, h) in enumerate(split_hunks(d), start=1):
            first = next((l[1:].strip() for l in h.splitlines() if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))), "")
            comps.append(Component(id=f"hunk{i}", label=f"{f}: {first[:80]}", patch=h, files=[f]))
    else:
        raise ValueError("granularity must be 'step' or 'hunk'")
    return comps, root, best


def _apply(base_dir: Path, patch: str, reverse: bool) -> str | None:
    """Apply a patch in base_dir (no git repo needed). Returns None on success, else the error."""
    args = ["git", "apply", "--whitespace=nowarn"] + (["-R"] if reverse else []) + ["-"]
    p = subprocess.run(args, cwd=str(base_dir), input=patch, text=True, capture_output=True)
    return None if p.returncode == 0 else (p.stderr or p.stdout).strip()[:500]


def _git_variant(ws: Workspace, base_sha: str, commits: list[str], reverse: bool, dest: Path) -> str | None:
    """3-way variant via git: revert (reverse=True) or cherry-pick the commits onto base_sha in a temporary
    worktree, then copy the files to dest. Returns None on success, else the conflict message."""
    wt = dest.parent / f".wt-{dest.name}"
    ws.git("worktree", "add", "-q", "--detach", "-f", str(wt), base_sha)
    try:
        cmd = (["revert", "--no-commit", "--no-edit"] + list(reversed(commits)) if reverse
               else ["cherry-pick", "--no-commit"] + commits)
        p = subprocess.run(["git", *cmd], cwd=str(wt), capture_output=True, text=True,
                           env={**__import__("os").environ, "GIT_AUTHOR_NAME": "MARBLE", "GIT_AUTHOR_EMAIL": "m@l",
                                "GIT_COMMITTER_NAME": "MARBLE", "GIT_COMMITTER_EMAIL": "m@l"})
        if p.returncode != 0:
            return (p.stderr or p.stdout).strip()[:500]
        shutil.copytree(wt, dest, ignore=shutil.ignore_patterns(".git"))
        return None
    finally:
        ws.git("worktree", "remove", "--force", str(wt), check=False)
        shutil.rmtree(wt, ignore_errors=True)
        ws.git("worktree", "prune", check=False)


def _measure(spec, launcher, cand: Path | None, out: Path, repeats: int, mode: str | None, manifest) -> Measurement:
    s = run_repeats(spec, launcher=launcher, out_dir=out, repeats=repeats, mode=mode, candidate=cand,
                    manifest=manifest, stop_on_failure=True)
    scores = [r.score for r in s.results if r.ok and r.score is not None]
    if s.status != "ok" or not scores:
        bad = next((r for r in s.results if not r.ok), None)
        return Measurement("failed", scores, error=(bad.error if bad else "no score"))
    return Measurement("ok", scores, statistics.fmean(scores))


def _log_effect(direction: str, a: list[float], b: list[float]) -> dict[str, Any] | None:
    """Effect of going from b to a on the log scale (positive = a better), with a 95% CI."""
    if not a or not b or min(a + b) <= 0:
        return None
    la, lb = [math.log(x) for x in a], [math.log(x) for x in b]
    sign = 1.0 if direction == "maximize" else -1.0
    d = sign * (statistics.fmean(la) - statistics.fmean(lb))
    va = statistics.variance(la) if len(la) > 1 else 0.0
    vb = statistics.variance(lb) if len(lb) > 1 else 0.0
    se = math.sqrt(va / len(la) + vb / len(lb))
    return {"log_effect": d, "factor": math.exp(d), "ci95": [math.exp(d - 1.96 * se), math.exp(d + 1.96 * se)],
            "within_noise": abs(d) <= 1.96 * se}


def ablate(run_dir: Path, launcher: LocalLauncher, *, granularity: str = "step", repeats: int = 3,
           mode: str | None = None, out: Path | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    st, ws = RunState(run_dir), Workspace(run_dir)
    spec = load_spec(st.load_config().benchmark)
    from .cleanroom import protected_manifest
    manifest = protected_manifest(spec)
    comps, root, best = components(run_dir, granularity)
    out = Path(out or run_dir / "ablation" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="marble-ablate-"))
    try:
        best_dir = ws.export(best.sha, tmp / "best")
        root_dir = ws.export(root.sha, tmp / "root")
        log(f"ablate {run_dir.name}: {len(comps)} component(s) ({granularity}), {repeats} repeats each")
        m_best = _measure(spec, launcher, best_dir, out / "best", repeats, mode, manifest)
        # the unmodified baseline may only be measurable in a calibration-only mode (e.g. KernelBench 'reference')
        calib = [m for m, c in spec.evaluate.items() if c.calibration_only]
        m_root = _measure(spec, launcher, None, out / "root", repeats, calib[0] if calib else mode, manifest)
        log(f"  best  #{best.id}: {m_best.mean}   baseline: {m_root.mean}")
        rows = []
        for c in comps:
            row: dict[str, Any] = {"component": c.id, "label": c.label, "node": c.node, "files": c.files}
            for kind, base, base_sha, reverse in (("without", best_dir, best.sha, True), ("alone", root_dir, root.sha, False)):
                v = tmp / f"{c.id}-{kind}"
                if c.commits:   # step: 3-way revert / cherry-pick in the run repo
                    err = _git_variant(ws, base_sha, c.commits, reverse, v)
                else:           # hunk: plain patch application
                    shutil.copytree(base, v)
                    err = _apply(v, c.patch, reverse)
                if err:
                    m = Measurement("entangled", error=err)
                else:
                    m = _measure(spec, launcher, v, out / f"{c.id}-{kind}", repeats, mode, manifest)
                row[kind] = asdict(m)
            # contribution = how much better the best is than best-without-c; standalone = alone vs baseline
            row["contribution"] = (_log_effect(spec.score.direction, m_best.scores, row["without"]["scores"])
                                   if row["without"]["status"] == "ok" else None)
            row["standalone"] = (_log_effect(spec.score.direction, row["alone"]["scores"], m_root.scores)
                                 if row["alone"]["status"] == "ok" else None)
            rows.append(row)
            cs = row["contribution"]
            log(f"  {c.id:8} without: {row['without']['status']:9} "
                + (f"contribution x{cs['factor']:.3f} [{cs['ci95'][0]:.3f}, {cs['ci95'][1]:.3f}]" if cs else "")
                + f"  | {c.label[:70]}")
        total = _log_effect(spec.score.direction, m_best.scores, m_root.scores)
        res = {"run": str(run_dir), "benchmark": spec.name, "metric": spec.score.key, "direction": spec.score.direction,
               "granularity": granularity, "repeats": repeats, "best_node": best.id, "best": asdict(m_best),
               "baseline": asdict(m_root), "total": total, "components": rows}
        (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
        (out / "report.md").write_text(report_md(res))
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def report_md(res: dict) -> str:
    def f(e):
        if not e:
            return "-"
        return f"×{e['factor']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]" + (" (noise)" if e["within_noise"] else "")

    t = res["total"]
    g = lambda x: "-" if x is None else f"{x:.6g}"
    L = [f"# Ablation of the best solution: {res['benchmark']}", "",
         f"- run: `{res['run']}`, best node #{res['best_node']}, metric `{res['metric']}` ({res['direction']})",
         f"- best {g(res['best']['mean'])} vs baseline {g(res['baseline']['mean'])}: total effect {f(t)}",
         f"- {res['granularity']}-level components, {res['repeats']} repeats per measurement; 95% CIs", "",
         "| component | change | contribution (best vs best−c) | standalone (baseline+c vs baseline) |",
         "|---|---|---|---|"]
    for r in res["components"]:
        contrib = f(r["contribution"]) if r["without"]["status"] == "ok" else r["without"]["status"]
        alone = f(r["standalone"]) if r["alone"]["status"] == "ok" else r["alone"]["status"]
        L.append(f"| {r['component']} | {r['label'][:90].replace('|', '/')} | {contrib} | {alone} |")
    L += ["", "*contribution* > 1 means removing the change makes the result worse by that factor; *entangled* means the "
          "change cannot be removed/added on its own because other changes build on it."]
    return "\n".join(L) + "\n"
