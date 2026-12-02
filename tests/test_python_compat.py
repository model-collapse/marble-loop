"""The package declares requires-python >= 3.10, and the installed `marble` (uv tool, plugin hooks) may run on an
older interpreter than the test venv. A 3.12-only f-string (nested same quotes) once made every installed
`marble` command — including the plugin's Stop hook — fail with SyntaxError while all tests passed under 3.12
(review 2026-12-02). Compile and smoke-run the CLI with every older interpreter that is available."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _interpreters() -> list[str]:
    found = []
    for v in ("3.10", "3.11"):
        exe = shutil.which(f"python{v}")
        if not exe and shutil.which("uv"):
            r = subprocess.run(["uv", "python", "find", v], capture_output=True, text=True)
            exe = r.stdout.strip() if r.returncode == 0 else None
        if exe and Path(exe).exists():
            found.append(exe)
    return found


INTERPRETERS = _interpreters()


@pytest.mark.skipif(not INTERPRETERS, reason="no Python 3.10/3.11 interpreter available")
@pytest.mark.parametrize("py", INTERPRETERS)
def test_sources_compile_on_older_pythons(py):
    r = subprocess.run([py, "-m", "compileall", "-q", str(ROOT / "src" / "marble")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(not shutil.which("uv") or not INTERPRETERS, reason="needs uv and an older interpreter")
@pytest.mark.parametrize("py", INTERPRETERS)
def test_cli_and_hooks_run_on_older_pythons(py, tmp_path):
    env = {"PATH": "/usr/bin:/bin:" + str(Path(shutil.which("uv")).parent), "PYTHONPATH": str(ROOT / "src"),
           "HOME": str(tmp_path), "MARBLE_HOME": str(tmp_path / "mh"), "UV_CACHE_DIR": str(Path.home() / ".cache" / "uv")}
    base = ["uv", "run", "-q", "--no-project", "--python", py, "--with", "pyyaml", "--with", "psutil", "python", "-m",
            "marble.cli"]
    for args, stdin in ((["patrol", "--root", str(tmp_path), "--json"], None), (["hook", "stop-check"], "{}"),
                        (["hook", "subagent-stop-check"], "{}"), (["--help"], None)):
        r = subprocess.run(base + args, input=stdin, capture_output=True, text=True, env=env, timeout=180)
        if r.returncode != 0 and "Failed to" in r.stderr and "download" in r.stderr.lower():
            pytest.skip("uv cannot fetch dependencies offline")
        assert r.returncode == 0, (args, r.stdout[-500:], r.stderr[-1500:])
