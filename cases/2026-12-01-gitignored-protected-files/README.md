# Case: tracked-but-gitignored protected files fail every candidate silently, and nobody is woken

- **Date:** 2026-12-01
- **MARBLE:** checkout `fa51edd` (CLI 0.3.0, plugin 0.5.0), `marble campaign` via the Python API
- **Benchmark:** `argemb-arguana` (BGE-M3 bi-encoder, maximize nDCG@10 on a held-out ArguAna split;
  ~16 min per evaluation on one A10G)
- **Severity:** a whole 4-tree campaign produced no valid search, and the failure went unnoticed for ~5.75 h
- **Repro:** `bash repro.sh` in this directory (seconds, no GPU, no Claude calls)

## Summary

Two failures compounded:

1. **Silent configuration failure.** A source package `src/argemb/data/` was declared `protected`. The
   project's `.gitignore` had an unanchored `data/` line (meant for the top-level dataset folder), which
   also matches `src/argemb/data/`. Because those files were already *tracked* in the project repo,
   `bench init` snapshotted them and `bench validate` passed. But each run creates a fresh git repo from
   the snapshot with `git add -A`, which re-applies `.gitignore` and drops them. Every candidate worktree
   therefore lacked the protected files, and the clean room rejected **38 of 39 candidates** with
   `integrity_error` before training. The search counted these as "no progress", and all four trees
   stopped after six of them.
2. **No wake-up.** The campaign ended 06:13–06:56. The controlling Claude Code session had no tracked
   watcher (`marble patrol --watch` was not running), so nothing woke it. The user found four idle GPUs
   at 12:41 with `nvidia-smi`.

## Impact

- Campaign `argemb-c1` (4 trees, 8 h wall, $100 cap) ran ~1–1.5 h and tested 1 real candidate.
- Spend: $12.66 Claude + ≈ $10 machine time, plus ~5.75 h of four idle A10Gs.
- Misleading outcome: every tree reported "best = baseline". This looked like a scientific null (the
  research hypothesis failing) when it was a configuration error. Without inspecting node statuses it
  would have been reported as a negative result.

## Timeline (UTC)

| Time | Event |
|---|---|
| 05:29 | Campaign starts; each tree evaluates its baseline on the pristine snapshot — passes (score ≈ 0.412–0.415). |
| ~06:00 → | Candidates assembled from git worktrees; each fails `candidate modifies protected files: ['src/argemb/data/__init__.py', …]`. |
| 06:13–06:56 | Trees stop: "no progress in 6 iterations after 3 approach families (…)". Supervisors exit. |
| 06:56–12:41 | Nothing running. No watcher, no notification. |
| 12:41 | User runs `nvidia-smi`, sees idle GPUs, asks. Diagnosis takes minutes (node table → identical error on all 38). |

## Evidence

```
eval_status counts: integrity_error: 38, ok: 5   (the 5 ok = 4 baselines + 1 candidate)
error (all 38):  candidate modifies protected files: ['src/argemb/data/__init__.py',
                 'src/argemb/data/ingest.py', 'src/argemb/data/manifest.py', 'src/argemb/data/query_slots.py', …]
in the run repo: git ls-files src/argemb/data           -> (nothing)
                 git check-ignore -v src/argemb/data/ingest.py  -> .gitignore:15:data/
patrol (after):  12:45:17 done 4
```

No agent touched `src/argemb/data/`. One agent (tree t0, node 11) noticed and wrote in its summary
*"Restored the protected src/argemb/data files byte-identical (gitignored, so absent from git status)"*.
That was the only candidate that passed integrity. So the system contained the diagnosis, but nothing
escalated it.

## Root cause (precise)

- `bench init` snapshots `git ls-files -co --exclude-standard`. That includes **tracked files even when they
  match an ignore pattern**, so the snapshot contains `src/argemb/data/*`.
- The per-run repo is rebuilt from the snapshot with `git add -A`. For a fresh repo every file is untracked,
  so ignore rules now apply and the same files are dropped. Candidate worktrees are checked out from that
  repo, so they never contain them.
- `prepare_cleanroom` diffs the candidate against the pristine snapshot. The missing files land in
  `d.changed`, and the error says *"modifies"*, though they were absent. The wording pointed diagnosis at
  agent misbehaviour instead of the build.

`repro.sh` reproduces this with a three-file project. It also shows that the *untracked*-and-ignored variant
is caught (`protected glob matches no files`). Only the tracked-but-ignored variant slips through.

## Detection gaps

| Layer | What it did | What would have caught it |
|---|---|---|
| `bench validate` | ✓ valid | check that every snapshot file survives `git add -A` in a fresh repo |
| `bench calibrate` / `run plan` | ✓ baseline ok | baseline is scored on the snapshot directly, not via the candidate path — calibrate one no-op candidate through the worktree path too |
| search | counted 6 × integrity_error as "no progress", stopped | treat repeated integrity errors on files the agent did not touch as a configuration error |
| Inspector | silent | — |
| patrol | `done 4` | classify failure-dominated runs as `needs_human` |
| session | nobody woken | run-end wake-up (below) |

## Suggested fixes

1. **Make the run repo a faithful copy of the snapshot.** Build it from the snapshot's explicit file list
   with `git add -f -- <files>` (or commit with a neutralised `core.excludesFile`), so ignore rules cannot
   drop snapshot files.
2. **Validate it.** In `bench validate`/`bench init`, create the run repo the same way a run does and fail
   with a clear message if any editable or protected file is not tracked:
   `protected file src/argemb/data/ingest.py is git-ignored (.gitignore:15 'data/') and would be missing
   from every candidate`.
3. **Distinguish missing from modified** in `IntegrityError`: "candidate is missing protected files" vs
   "modifies" vs "adds".
4. **Halt on systematic integrity failure.** If ≥ 2–3 candidates in a row fail integrity on the *same*
   files and those files are not in the candidates' diffs, stop the run as `config_error` /
   `needs_human`. Don't count these toward `max_no_improve`, and don't report the tree's outcome as
   "best = baseline".
5. **Patrol:** report a finished run whose non-baseline nodes are mostly `integrity_error` (or `failed`) as
   `needs_human`, not `done`.
6. **Wake the controller when a run ends.** `run start`/`campaign start` are launched from a Claude Code
   Bash call, which inherits `CLAUDE_CODE_SESSION_ID`. Record it in the run. When the supervisor exits or
   patrol reaches `needs_human`, call `claude --bg --resume <id> "<run> ended: <reason>; inspect and report"`.
   A fresh `claude --bg` in the project directory is a cheaper alternative, because long transcripts make
   resuming expensive. If the session is still open, Claude Code starts a copy; the copy can notify the
   user.
7. **Enforce the watcher inside the session.** A plugin `Stop` hook can block the agent from ending a turn
   while a live run has no running `marble patrol --watch`, with instructions to start one as a tracked
   background task.

## Workaround used

Anchor the ignore patterns (`/data/`, `/outputs/`, …), re-run `bench init --force`, and verify with
`prepare_cleanroom` on a git-worktree candidate: an editable change passes, and tampering with a protected
file is still caught.

## Related

- `../../stall-incident-report.md` — earlier subagent/background-job stalls in the same project
  (async hand-offs without a bound wake-up).

## Status (2026-12-02)

Fixed: 646de19 (faithful run repo, round-trip validation, config-error stop, not-a-result banner, patrol,
wake) and c6dee05 (review hardening). Re-reviewed on 2026-12-02 with real processes: every link of the chain is
closed; the re-review also fixed a double wake when campaign trees end together, immediate wakes for a failing
tree while others still run, and retries of undelivered wakes.

Note: `repro.sh` builds its own run repo with `git add -A`, i.e. it reproduces the *old* mechanism, not current
MARBLE. The regression tests that exercise MARBLE's real code paths are
`tests/integration/test_original_cases.py` (end-to-end run, Python-API campaign) and
`tests/test_case_ignored_protected.py`.
