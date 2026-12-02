"""Per-run git workspace: one commit per node, one worktree per node being worked on.

The run repo starts with a single commit = the pristine baseline. Every candidate is a commit whose
parent is the node it was derived from, so `git diff parent child` is the exact change a lesson
talks about. Worktrees are created on demand and pruned when no longer needed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .cleanroom import IGNORED_DIRS, IGNORED_SUFFIXES, list_repo_files, match_any

GIT_ENV = {
    "GIT_AUTHOR_NAME": "MARBLE", "GIT_AUTHOR_EMAIL": "marble@localhost",
    "GIT_COMMITTER_NAME": "MARBLE", "GIT_COMMITTER_EMAIL": "marble@localhost",
    "GIT_TERMINAL_PROMPT": "0",
    # The machine's git configuration must not change what a candidate contains (review 2026-12-01): no system or
    # global config, no global excludes, no hooks, no signing, no path quoting (also for runs created earlier).
    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_COUNT": "6",
    "GIT_CONFIG_KEY_0": "core.excludesFile", "GIT_CONFIG_VALUE_0": os.devnull,
    "GIT_CONFIG_KEY_1": "core.hooksPath", "GIT_CONFIG_VALUE_1": os.devnull,
    "GIT_CONFIG_KEY_2": "commit.gpgSign", "GIT_CONFIG_VALUE_2": "false",
    "GIT_CONFIG_KEY_3": "core.quotePath", "GIT_CONFIG_VALUE_3": "false",
    "GIT_CONFIG_KEY_4": "core.fileMode", "GIT_CONFIG_VALUE_4": "true",
    "GIT_CONFIG_KEY_5": "core.symlinks", "GIT_CONFIG_VALUE_5": "true",
}


class WorkspaceError(RuntimeError):
    pass


FAITHFUL_ATTRIBUTES = "* -text -eol -filter -ident -export-ignore -export-subst\n"


class Workspace:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir).resolve()
        self.repo = self.run_dir / "repo"
        self.nodes_dir = self.run_dir / "nodes"

    # ------------------------------------------------------------------ git plumbing
    def git(self, *args: str, cwd: Path | None = None, check: bool = True, input: str | None = None) -> str:
        env = dict(os.environ)
        env.update(GIT_ENV)
        p = subprocess.run(["git", *args], cwd=str(cwd or self.repo), env=env, capture_output=True, text=True,
                           input=input)
        if check and p.returncode != 0:
            raise WorkspaceError(f"git {' '.join(args)} failed: {p.stderr.strip()[:2000]}")
        return p.stdout

    # ------------------------------------------------------------------ lifecycle
    def init(self, baseline: Path) -> str:
        """Create the run repo from the pristine baseline; returns the root commit sha."""
        if self.repo.exists():
            raise WorkspaceError(f"workspace already initialised: {self.repo}")
        self.repo.mkdir(parents=True)
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "--template=", "-b", "marble")      # no template hooks
        # Ignore caches via info/exclude (a .gitignore would itself be a non-editable change).
        excl = self.repo / ".git" / "info" / "exclude"
        excl.parent.mkdir(parents=True, exist_ok=True)
        excl.write_text("".join(f"{d}/\n" for d in sorted(IGNORED_DIRS)) +
                        "".join(f"*{s}\n" for s in sorted(IGNORED_SUFFIXES)))
        # The run repo must be a byte-faithful copy of the snapshot (cases/2026-12-01-gitignored-protected-files):
        # the snapshot's .gitattributes must not convert line endings, run filters (LFS), expand keywords or
        # drop/rewrite files on export. info/attributes has the highest precedence and covers all worktrees.
        (self.repo / ".git" / "info" / "attributes").write_text(FAITHFUL_ATTRIBUTES)
        self.git("config", "core.autocrlf", "false")
        files = list_repo_files(baseline)
        for rel in files:
            try:
                rel.encode("utf-8")
            except UnicodeEncodeError:
                raise WorkspaceError(f"file name is not valid UTF-8: {rel.encode('utf-8', 'surrogateescape')!r}; "
                                     "rename it in the benchmark snapshot") from None
        for rel in files:
            dst = self.repo / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(baseline) / rel, dst)
        # Add the snapshot's explicit file list with -f: the snapshot's own .gitignore must not drop files that
        # were tracked in the source project (it would silently remove them from every candidate).
        if files:
            self.git("--literal-pathspecs", "add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul",
                     input="\0".join(files) + "\0")
        self.git("commit", "-q", "--allow-empty", "-m", "baseline")
        tracked = set(self.git("ls-files", "-z").split("\0")) - {""}
        missing = sorted(set(files) - tracked)
        if missing:
            raise WorkspaceError(f"run repo does not contain {len(missing)} snapshot file(s): {missing[:10]}")
        return self.head()

    def head(self, cwd: Path | None = None) -> str:
        return self.git("rev-parse", "HEAD", cwd=cwd).strip()

    def worktree_path(self, node_id: int) -> Path:
        return self.nodes_dir / f"{node_id:04d}" / "wt"

    def add_worktree(self, node_id: int, base_sha: str) -> Path:
        wt = self.worktree_path(node_id)
        if wt.exists():
            self.remove_worktree(node_id)
        wt.parent.mkdir(parents=True, exist_ok=True)
        self.git("worktree", "add", "-q", "--detach", "-f", str(wt), base_sha)
        return wt

    def remove_worktree(self, node_id: int) -> None:
        wt = self.worktree_path(node_id)
        if wt.exists():
            self.git("worktree", "remove", "--force", str(wt), check=False)
            shutil.rmtree(wt, ignore_errors=True)
        self.git("worktree", "prune", check=False)

    # ------------------------------------------------------------------ changes
    def changed_files(self, wt: Path) -> list[str]:
        """Files changed in the worktree relative to its HEAD: tracked, untracked, and untracked files that the
        project's .gitignore hides (an agent's new file must not vanish because it matches e.g. `data/`);
        MARBLE's own cache patterns (info/exclude) stay ignored."""
        out = self.git("status", "--porcelain=v1", "-z", "-uall", "--no-renames", cwd=wt)
        files = [entry[3:] for entry in out.split("\0") if len(entry) > 3]
        return sorted(set(files) | set(self.ignored_new_files(wt)))

    def ignored_new_files(self, wt: Path) -> list[str]:
        """Untracked files hidden by the project's ignore rules (not by MARBLE's cache patterns)."""
        out = self.git("ls-files", "-z", "-o", "-i", "--exclude-per-directory=.gitignore", cwd=wt, check=False)
        keep = []
        for f in (x for x in out.split("\0") if x):
            parts = f.split("/")
            if any(p in IGNORED_DIRS for p in parts[:-1]) or any(parts[-1].endswith(s) for s in IGNORED_SUFFIXES):
                continue
            keep.append(f)
        return keep

    def enforce_editable(self, wt: Path, editable: list[str]) -> list[str]:
        """Revert every change outside the editable globs; returns the reverted paths."""
        reverted = []
        for f in self.changed_files(wt):
            if match_any(f, editable):
                continue
            tracked = self.git("ls-files", "--error-unmatch", "--", f, cwd=wt, check=False).strip()
            if tracked:
                self.git("checkout", "-q", "HEAD", "--", f, cwd=wt)
            else:
                p = wt / f
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
            reverted.append(f)
        return reverted

    def commit(self, wt: Path, message: str) -> str | None:
        """Commit all changes in the worktree; returns the new sha, or None if nothing changed."""
        if not self.changed_files(wt):
            return None
        self.git("add", "-A", cwd=wt)
        hidden = self.ignored_new_files(wt)
        if hidden:   # editable files the agent created under an ignored path (enforce_editable removed the rest)
            self.git("--literal-pathspecs", "add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul", cwd=wt,
                     input="\0".join(hidden) + "\0")
        self.git("commit", "-q", "--no-verify", "-m", message, cwd=wt)
        left = self.changed_files(wt)
        if left:      # what is evaluated (the worktree) must be exactly what is recorded (the commit)
            raise WorkspaceError(f"worktree differs from its commit after committing: {left[:10]}")
        return self.head(cwd=wt)

    def diff(self, a: str, b: str, max_chars: int = 40_000) -> str:
        d = self.git("diff", "--no-color", "-U3", a, b)
        if len(d) > max_chars:
            d = d[:max_chars] + f"\n... [diff truncated, {len(d) - max_chars} more chars]\n"
        return d

    def diffstat(self, a: str, b: str) -> str:
        return self.git("diff", "--stat", a, b).strip()

    def export(self, sha: str, dest: Path) -> Path:
        """Materialise a commit as a plain directory (used as an eval candidate)."""
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        archive = subprocess.run(["git", "archive", sha], cwd=str(self.repo), capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
        return dest


def roundtrip_check(spec) -> tuple[list[str], list[str]]:
    """Build a run repo from the benchmark snapshot exactly as a run does, export its root commit (what every
    candidate starts from) and compare byte for byte with the snapshot. Returns (errors, warnings).
    Errors mean candidates would not receive the snapshot faithfully (every one would fail integrity)."""
    import tempfile

    from .cleanroom import diff_candidate
    errors, warnings = [], []
    for dirpath, dirnames, filenames in os.walk(spec.repo):     # symlinks are dereferenced by the clean room but
        for n in dirnames + filenames:                         # skipped by the manifest: a protected link fails later
            p = Path(dirpath) / n
            if p.is_symlink():
                rel = p.relative_to(spec.repo).as_posix()
                if match_any(rel, spec.protected) or match_any(rel, spec.editable):
                    errors.append(f"{rel} is a symlink under a protected/editable path: snapshot symlinks are not "
                                  "supported there; replace it with the file itself")
    with tempfile.TemporaryDirectory(prefix="marble-roundtrip-") as tmp:
        ws = Workspace(Path(tmp) / "run")
        try:
            root = ws.init(spec.repo)
        except WorkspaceError as e:
            return [f"cannot build a run repo from the snapshot: {e}"], warnings
        d = diff_candidate(spec.repo, ws.export(root, Path(tmp) / "root"))
        why = _ignore_reasons(ws, d.deleted)
        for f in d.deleted[:20]:
            kind = "protected" if match_any(f, spec.protected) else "editable" if match_any(f, spec.editable) else "snapshot"
            errors.append(f"{kind} file {f} would be missing from every candidate" + (f" ({why[f]})" if f in why else ""))
        for f in d.modified[:20]:
            errors.append(f"file {f} changes on its way into a candidate (line endings / filters / attributes)")
        for f in d.added[:20]:
            errors.append(f"file {f} appears in candidates but is not in the snapshot")
        files = list_repo_files(spec.repo)
        hidden = _ignore_reasons(ws, files)
        if hidden:
            key = [f for f in hidden if match_any(f, spec.protected) or match_any(f, spec.editable)]
            sample = key or sorted(hidden)
            warnings.append(f"{len(hidden)} snapshot file(s) match the project's ignore rules, e.g. "
                            + "; ".join(f"{f} ({hidden[f]})" for f in sample[:5])
                            + ". MARBLE keeps them, but the pattern is probably too broad (anchor it, e.g. '/data/')")
    return errors, warnings


def _ignore_reasons(ws: Workspace, files: list[str]) -> dict[str, str]:
    if not files:
        return {}
    out = ws.git("check-ignore", "-v", "-z", "--no-index", "--stdin", input="\0".join(files) + "\0", check=False)
    parts = out.split("\0")
    res = {}
    for i in range(0, len(parts) - 3, 4):          # source, linenum, pattern, path
        src, line, pat, path = parts[i:i + 4]
        if src.endswith("info/exclude"):
            continue
        res[path] = f"{src}:{line} '{pat}'"
    return res
