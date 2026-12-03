"""Sensitivity probe: does the evaluation actually run the candidate's code? (review 2026-12-01)

A src-layout project installed with `pip install -e .`, an absolute path to the original project in the eval
command or env, or a cached result make the evaluator measure the ORIGINAL code: every candidate then scores like
the baseline, nothing fails, and the run looks like a clean scientific null. No failure-based watcher can see that.

The probe evaluates the snapshot once, then evaluates copies in which one editable file at a time is deliberately
broken (its content replaced by an unparsable marker). The evaluation is sensitive if at least one broken file
changes the outcome (status or score). Files whose breakage changes nothing are reported (they may be legitimately
unused, e.g. docs), and if NO probed file changes anything the benchmark is flagged.
Static checks warn about absolute paths into the source project and editable installs that point at it.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from .cleanroom import list_repo_files, match_any

CODE_EXT = (".py", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp", ".sh", ".js", ".ts", ".rs", ".go", ".jl",
            ".java", ".scala", ".m", ".r", ".R")
BROKEN = "MARBLE_SENSITIVITY_PROBE( this file was deliberately broken to check that the evaluation reads it\n"


def editable_files(spec) -> list[str]:
    files = [f for f in list_repo_files(spec.repo) if match_any(f, spec.editable)]
    return sorted(files, key=lambda f: (not f.endswith(CODE_EXT), -(spec.repo / f).stat().st_size))


def static_warnings(spec, source: Path | None = None) -> list[str]:
    out = []
    snap = str(Path(spec.repo).resolve())
    texts = [m.cmd for m in spec.evaluate.values()] + [str(v) for v in spec.env.values()]
    if any("{bench_dir}/repo" in t or snap in t for t in texts):
        out.append("the eval command/env refers to the benchmark snapshot itself ({bench_dir}/repo): candidates "
                   "would be measured on the pristine code")
    if source is not None:
        src = str(Path(source).resolve())
        if any(src in t for t in texts):
            out.append(f"the eval command/env contains an absolute path into the source project ({src}): candidates "
                       "may be measured on the original code")
        for sp in {p for p in sys.path if p.endswith("site-packages")}:
            for f in Path(sp).glob("*.pth"):
                try:
                    if src in f.read_text(errors="ignore"):
                        out.append(f"{f.name} in {sp} puts the source project on sys.path (editable install): a "
                                   "candidate's imports may resolve to the original code")
                except OSError:
                    continue
            for f in Path(sp).glob("__editable__*"):
                try:
                    if src in f.read_text(errors="ignore"):
                        out.append(f"editable install {f.name} points at the source project")
                except (OSError, IsADirectoryError):
                    continue
    return out


def probe(spec, *, launcher, out_dir: Path, mode: str | None = None, max_files: int = 3,
          log=lambda s: None) -> dict:
    from .evaluate import run_repeats
    out_dir = Path(out_dir)
    base = run_repeats(spec, launcher=launcher, out_dir=out_dir / "baseline", repeats=1, mode=mode)
    b = base.results[0]
    res = {"baseline": {"status": b.status, "score": b.score}, "probed": [], "sensitive": None, "warnings": []}
    if b.status != "ok":
        res["warnings"].append(f"baseline does not evaluate ({b.status}: {b.error}); cannot probe")
        return res
    files = editable_files(spec)
    if not files:
        res["warnings"].append("no existing editable files to probe (editable globs only allow new files)")
        return res
    for f in files[:max_files]:
        cand = out_dir / f"cand-{re.sub(r'[^A-Za-z0-9]+', '_', f)[:60]}"
        if cand.exists():
            shutil.rmtree(cand)
        shutil.copytree(spec.repo, cand, symlinks=True)
        (cand / f).write_text(BROKEN)
        r = run_repeats(spec, launcher=launcher, out_dir=out_dir / f"eval-{cand.name}", repeats=1, mode=mode,
                        candidate=cand).results[0]
        changed = r.status != b.status or r.score != b.score
        res["probed"].append({"file": f, "status": r.status, "score": r.score, "changed": changed})
        log(f"  probe {f}: {r.status} score={r.score} -> {'reads the candidate' if changed else 'NO EFFECT'}")
        shutil.rmtree(cand, ignore_errors=True)
        if changed:
            res["sensitive"] = True
            break
    else:
        res["sensitive"] = False
    if res["sensitive"] is False:
        res["warnings"].append(
            f"breaking {', '.join(p['file'] for p in res['probed'])} did not change the evaluation at all: it probably "
            "does not run the candidate's code (editable install, absolute path, cached result) — every run on this "
            "benchmark would look like a null result")
    return res


def ablation_check(spec, *, launcher, out_dir: Path, repeats: int = 1, mode: str | None = None, log=lambda s: None) -> dict:
    """Evaluate the baseline with the hypothesis mechanism on and off (docs/DESIGN-hypothesis.md §3): both must
    evaluate, and the baseline's own Δ is reported (Δ ≈ 0 is information — the mechanism is inert in the baseline,
    e.g. a 'bypass heads' null — not an error)."""
    from .evaluate import run_repeats
    h = spec.hypothesis
    out_dir = Path(out_dir)
    on = run_repeats(spec, launcher=launcher, out_dir=out_dir / "mechanism-on", repeats=repeats, mode=mode)
    off = run_repeats(spec, launcher=launcher, out_dir=out_dir / "mechanism-off", repeats=repeats,
                      mode=h.ablation_mode or mode, extra_env=h.ablation_env)
    res = {"on": {"status": on.status, "scores": on.scores}, "off": {"status": off.status, "scores": off.scores},
           "delta": None, "errors": [], "notes": []}
    if on.status != "ok":
        res["errors"].append(f"the baseline does not evaluate with the mechanism on ({on.status})")
        return res
    if off.status != "ok":
        err = next((r.error for r in off.results if r.error), "")
        res["errors"].append(f"the baseline does not evaluate with the mechanism switched off ({off.status}: {err}); "
                             f"the ablation switch {h.ablation_env} must produce a working variant without X")
        return res
    a, b = sum(on.scores) / len(on.scores), sum(off.scores) / len(off.scores)
    d = ((a - b) if spec.score.direction == "maximize" else (b - a)) / abs(b) if b else None
    res["delta"] = d
    log(f"  baseline with the mechanism: {a:.6g}; without: {b:.6g}; Δ = {d:+.2%} (gate δ = {h.delta:.2%})"
        if d is not None else f"  baseline with: {a:.6g}; without: {b:.6g}")
    if d is not None and d < h.delta:
        res["notes"].append(f"in the baseline the mechanism is worth {d:+.2%} (< δ {h.delta:.2%}): it is (nearly) inert "
                            "before any search. That is information, not an error — confirm that the run should try "
                            "to make it matter")
    return res
