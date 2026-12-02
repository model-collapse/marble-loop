#!/usr/bin/env bash
# Minimal repro: an unanchored .gitignore pattern hides protected files from MARBLE's
# per-run git repo, so every candidate fails the clean-room integrity check, while
# `marble bench validate` reports the benchmark as valid.
# Usage: bash repro.sh   (needs `marble` on PATH; uses MARBLE's python for the API part)
set -euo pipefail
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
mkdir -p "$W/proj/pkg/data" "$W/proj/data"
cat > "$W/proj/.gitignore" <<'EOF'
data/
EOF
echo 'def helper(): return 1'                            > "$W/proj/pkg/data/helper.py"   # protected SOURCE
echo 'from pkg.data.helper import helper'              > "$W/proj/pkg/solve.py"          # editable
echo 'print(1)'                                        >> "$W/proj/pkg/solve.py"
echo 'import json,sys; json.dump({"score":1.0,"correct":True},open(sys.argv[1]+"/score.json","w"))' > "$W/proj/measure.py"
echo "raw dataset" > "$W/proj/data/big.txt"                                               # what data/ was meant for
# Trigger: the protected file is TRACKED although it matches .gitignore (committed before the
# pattern existed, or force-added). Tracked files survive ignore rules in the source repo ...
( cd "$W/proj" && git init -q && git add -A && git add -f pkg/data/helper.py && git -c user.name=r -c user.email=r@r commit -qm init )

marble bench init "$W/proj" --out "$W/bench" --goal "repro" --eval-cmd "python measure.py {out}" \
  --score-file '{out}/score.json' --score-key score --correctness-key correct --direction maximize \
  --editable 'pkg/solve.py' --protected 'pkg/data/**' --protected 'measure.py' >/dev/null
echo "== marble bench validate =="; marble bench validate "$W/bench" | head -1

MPY=$(head -1 "$(command -v marble)" | sed 's/^#!//')
"$MPY" -I - "$W" <<'PY'
import shutil, subprocess, sys
from pathlib import Path
from marble.spec import load_spec
from marble.cleanroom import prepare_cleanroom, protected_manifest, IntegrityError
W = Path(sys.argv[1]); spec = load_spec(W / "bench")
repo = W / "runrepo"; shutil.copytree(spec.repo, repo)            # what a run does: snapshot -> fresh git repo
r = lambda *a: subprocess.run(a, cwd=repo, check=True, capture_output=True)
r("git", "init", "-q"); r("git", "add", "-A"); r("git", "-c", "user.name=r", "-c", "user.email=r@r", "commit", "-qm", "base")
tracked = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True).stdout.split()
print("== fresh run repo tracks:", tracked, "(pkg/data/helper.py missing)" if "pkg/data/helper.py" not in tracked else "")
wt = W / "cand"; r("git", "worktree", "add", "-q", str(wt))
(wt / "pkg/solve.py").write_text((wt / "pkg/solve.py").read_text() + "print(2)\n")    # a legal editable change
try:
    prepare_cleanroom(spec, candidate=wt, dest=W / "room", manifest=protected_manifest(spec)); print("== candidate: OK")
except IntegrityError as e:
    print("== candidate: IntegrityError:", e)
PY
