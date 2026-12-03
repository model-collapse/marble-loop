"""`marble bench init`: turn an existing repo + a goal into a MARBLE benchmark directory.

Creates <out>/repo (a snapshot of the repo = the pristine baseline) and <out>/benchmark.yaml, then
validates it. The evaluation command runs from the snapshot's root (a clean copy per evaluation), so
any existing script works; the score is read from its output with a regex, or from a JSON file.
The editable / protected split is the key safety decision and must come from the user (the /marble
skill proposes it and asks for confirmation).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from .cleanroom import list_repo_files
from .spec import SpecError, load_spec, validate_spec

DEFAULT_MAX_MB = 500


def _repo_files(repo: Path) -> list[str]:
    """Tracked + untracked-but-not-ignored files for git repos; otherwise all files minus caches."""
    if (repo / ".git").exists():
        p = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=str(repo),
                           capture_output=True, check=True)
        files = [f for f in p.stdout.decode().split("\0") if f]
        return [f for f in files if (repo / f).is_file() and not (repo / f).is_symlink()]
    return list_repo_files(repo)


def _dropped(repo: Path) -> list[str]:
    """What the snapshot leaves out, so nobody is surprised later: symlinks and git submodules."""
    out = []
    links = [p.relative_to(repo).as_posix() for p in repo.rglob("*") if p.is_symlink() and ".git" not in p.parts]
    if links:
        out.append(f"{len(links)} symlink(s) not copied into the snapshot, e.g. {', '.join(links[:3])}")
    if (repo / ".git").exists():
        r = subprocess.run(["git", "ls-files", "-s"], cwd=repo, capture_output=True, text=True)
        subs = [l.split("\t", 1)[1] for l in r.stdout.splitlines() if l.startswith("160000")]
        if subs:
            out.append(f"{len(subs)} git submodule(s) not copied into the snapshot: {', '.join(subs[:3])}")
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-").lower()[:60] or "benchmark"


def scaffold(repo: Path, out: Path, *, goal: str, eval_cmd: str, direction: str, editable: list[str],
             protected: list[str] | None = None, score_regex: str | None = None, score_file: str | None = None,
             score_key: str = "score", name: str | None = None, full_cmd: str | None = None,
             timeout: float = 600.0, full_timeout: float | None = None, repeats: int = 3,
             min_rel_improvement: float = 0.02, gpu: int = 0, cpu: int = 1,
             correctness_key: str | None = None, env: dict[str, str] | None = None,
             max_mb: float = DEFAULT_MAX_MB, force: bool = False,
             hypothesis: dict | None = None) -> tuple[Path, list[str]]:
    repo, out = Path(repo).resolve(), Path(out).resolve()
    if not repo.is_dir():
        raise SpecError(f"repo not found: {repo}")
    if direction not in ("maximize", "minimize"):
        raise SpecError("direction must be maximize or minimize")
    if not (score_regex or score_file):
        raise SpecError("give --score-regex (parse the metric from the output) or --score-file (JSON written by the command)")
    if not editable:
        raise SpecError("give at least one --editable glob (what the agents may change)")
    if out.exists() and any(out.iterdir()):
        if not force:
            raise SpecError(f"{out} exists and is not empty (use --force to replace it)")
        shutil.rmtree(out)
    files = _repo_files(repo)
    if not files:
        raise SpecError(f"no files found in {repo}")
    dropped = _dropped(repo)
    size_mb = sum((repo / f).stat().st_size for f in files) / 2**20
    if size_mb > max_mb:
        raise SpecError(f"repo snapshot would be {size_mb:.0f} MB (> {max_mb:.0f} MB); move large data out of the repo "
                        "and reference it by absolute path, or raise --max-mb")
    dst = out / "repo"
    for f in files:
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / f, dst / f)

    res = {"gpu": gpu, "cpu": cpu} if gpu or cpu != 1 else None
    def mode(cmd: str, t: float) -> dict:
        m = {"cmd": cmd, "timeout": t}
        if res:
            m["resources"] = dict(res)
        return m

    evaluate = {"quick": mode(eval_cmd, timeout)}
    if full_cmd:
        evaluate["full"] = mode(full_cmd, full_timeout or 3 * timeout)
    score: dict = {"key": score_key, "direction": direction}
    if score_file:
        score["file"] = score_file
    if score_regex:
        score["regex"] = score_regex
    spec = {
        "schema_version": 1,
        "name": _slug(name or repo.name),
        "description": goal.strip() + f"\nBaseline: snapshot of {repo} (created by `marble bench init`).",
        "repo": "repo",
        "editable": list(editable),
        "protected": list(protected or []),
    }
    if env:
        spec["env"] = dict(env)
    spec["evaluate"] = evaluate
    spec["default_mode"] = "quick"
    spec["score"] = score
    if correctness_key:
        spec["correctness"] = {"key": correctness_key, "equals": True}
    spec["noise"] = {"repeats": repeats, "min_rel_improvement": min_rel_improvement}
    if hypothesis:
        spec["hypothesis"] = hypothesis
    (out / "benchmark.yaml").write_text(
        "# Generated by `marble bench init`. Review the editable/protected split and the metric before running.\n"
        + yaml.safe_dump(spec, sort_keys=False, width=110))
    (out / "source.json").write_text(json.dumps({"source": str(Path(repo).resolve())}))   # for the sensitivity probe
    spec_obj = load_spec(out)
    warnings = validate_spec(spec_obj)
    from .workspace import roundtrip_check
    rt_err, rt_warn = roundtrip_check(spec_obj)   # candidates must receive the snapshot byte for byte
    if rt_err:
        raise SpecError("candidates would not receive the snapshot faithfully: " + "; ".join(rt_err[:5]))
    return out, warnings + rt_warn + dropped + ([f"snapshot: {len(files)} files, {size_mb:.1f} MB"])
