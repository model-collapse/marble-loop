"""Integration harness: real `marble` processes on a copy of the toy-fit benchmark, the replay agent (recorded
Claude outputs, no API calls) and a fake `claude` binary for wake-ups. Zero cost; every test cleans up what it
started (and everything tagged with its run directories)."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "replay-toyfit"
MARBLE = [sys.executable, "-m", "marble.cli"]
N_ITERS = json.loads((FIXTURE / "meta.json").read_text())["nodes"] - 1

EVAL_HOOK = '''
_sf = os.environ.get("MARBLE_TEST_SLEEP_FILE")
if _sf and os.path.exists(_sf):
    import time as _t
    _t.sleep(float(open(_sf).read().strip() or 0))
_ff = os.environ.get("MARBLE_TEST_FAIL_FILE")
if _ff and os.path.exists(_ff):
    _only = open(_ff).read().strip()           # empty/"1": fail everywhere; a slot name: fail only on that slot
    if _only in ("", "1") or _only == os.environ.get("MARBLE_SLOT"):
        sys.exit(3)
'''

FAKE_CLAUDE = '''#!{py}
import json, os, sys
log = {log!r}
open(log, "a").write(json.dumps(sys.argv[1:]) + "\\n")
rc_file = {rc!r}
rc = int(open(rc_file).read().strip()) if os.path.exists(rc_file) else 0
print("bg-session-fake")
sys.exit(rc)
'''


class Harness:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.runs = tmp / "runs"
        self.runs.mkdir()
        self.home = tmp / "home"
        self.sleep_file = tmp / "eval_sleep"
        self.fail_file = tmp / "eval_fail"
        self.claude_log = tmp / "claude_calls.jsonl"
        self.claude_rc = tmp / "claude_rc"
        self.procs: list[subprocess.Popen] = []
        self.bench = self._bench()
        exe = tmp / "fakeclaude"
        exe.write_text(FAKE_CLAUDE.format(py=sys.executable, log=str(self.claude_log), rc=str(self.claude_rc)))
        exe.chmod(0o755)
        self.fake_claude = exe

    def _bench(self) -> Path:
        b = self.tmp / "fit"
        shutil.copytree(ROOT / "benchmarks" / "toy" / "fit", b)
        ev = b / "repo" / "eval" / "eval.py"
        src = ev.read_text()
        src = src.replace("import numpy as np\n", "import numpy as np\n" + EVAL_HOOK, 1)
        ev.write_text(src)
        return b

    def env(self, **extra) -> dict:
        e = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_SESSION_ID", "MARBLE_WAKE")}
        e.update(MARBLE_FAKE_AGENT="marble.replay:agent", MARBLE_REPLAY_FIXTURE=str(FIXTURE),
                 MARBLE_HOME=str(self.home), MARBLE_CLAUDE=str(self.fake_claude), MARBLE_WAKE="resume",
                 CLAUDE_CODE_SESSION_ID="itest-session", MARBLE_TEST_SLEEP_FILE=str(self.sleep_file),
                 MARBLE_TEST_FAIL_FILE=str(self.fail_file), PYTHONUNBUFFERED="1",
                 PATH=f"{Path(sys.executable).parent}:{e.get('PATH', '')}")
        e.update({k: str(v) for k, v in extra.items()})
        return e

    def start(self, *args, log="proc.log", **env) -> subprocess.Popen:
        p = subprocess.Popen([*MARBLE, *args], cwd=self.tmp, env=self.env(**env), stdin=subprocess.DEVNULL,
                             stdout=open(self.tmp / log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append(p)
        return p

    def run(self, *args, timeout=120, **env) -> subprocess.CompletedProcess:
        return subprocess.run([*MARBLE, *args], cwd=self.tmp, env=self.env(**env), capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)

    def patrol(self, *extra, fix=False) -> dict:
        r = self.run("patrol", "--root", str(self.runs), "--all", "--json", *(["--fix"] if fix else []), *extra)
        assert r.stdout.strip(), r.stderr
        return json.loads(r.stdout)

    def state(self, run: Path) -> str:
        res = self.patrol()
        return next(t["state"] for t in res["tasks"] if t["kind"] == "run" and Path(t["path"]) == run.resolve())

    def events(self, run: Path) -> list[dict]:
        p = run / "events.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

    def types(self, run: Path) -> list[str]:
        return [e.get("type") for e in self.events(run)]

    def claude_calls(self) -> list[list[str]]:
        return [json.loads(l) for l in self.claude_log.read_text().splitlines()] if self.claude_log.exists() else []

    def holder(self, run: Path, role: str):
        from marble import runlock
        return runlock.holder(run, role)

    def wait(self, pred, timeout=120, step=0.3, what="condition"):
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = pred()
            if r:
                return r
            time.sleep(step)
        raise AssertionError(f"timed out after {timeout}s waiting for {what}")

    def cleanup(self):
        tmp = str(self.tmp.resolve())
        victims = []
        for p in psutil.process_iter(["pid"]):
            try:
                env = p.environ()
                if env.get("MARBLE_HOME") == str(self.home) or (env.get("MARBLE_RUN_DIR") or "").startswith(tmp):
                    victims.append(p)
            except psutil.Error:
                continue
        for p in self.procs:
            with_kids = []
            try:
                with_kids = [psutil.Process(p.pid), *psutil.Process(p.pid).children(recursive=True)]
            except psutil.Error:
                pass
            victims += with_kids
        for v in victims:
            if v.pid == os.getpid():
                continue
            try:
                v.send_signal(signal.SIGCONT)
                v.kill()
            except psutil.Error:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


@pytest.fixture
def h(tmp_path):
    hz = Harness(tmp_path)
    try:
        yield hz
    finally:
        hz.cleanup()
