"""No detached jobs from worker agents; whatever they leave running is reaped (stall-incident-report.md)."""
import subprocess
import time
from pathlib import Path

import pytest

from marble.agents import AgentCall, _settings, reap
from marble.hooks import check_bash

B = lambda c, **k: check_bash({"tool_name": "Bash", "tool_input": {"command": c, **k}})


@pytest.mark.parametrize("cmd", ["nohup python train.py &", "python a.py &", "python a.py & sleep 1",
                                 "setsid python x.py", "(python x.py &)", "cmd; disown",
                                 "tmux new -s x -d 'python a.py'", "screen -dmS x python a.py", "foo &>/dev/null &"])
def test_detached_launches_are_blocked(cmd):
    assert B(cmd)


@pytest.mark.parametrize("cmd", ["python a.py > log 2>&1", "make && ./run", "python a.py |& tee log", "echo 'a & b'",
                                 "timeout 600 python bench.py", "grep -n '&' file", "cmd &>out.txt",
                                 'echo "nohup is a word"', "x=1 && y=2", "ls"])
def test_foreground_commands_are_allowed(cmd):
    assert B(cmd) is None


def test_background_flag_is_blocked_and_bash_is_hooked():
    assert B("ls", run_in_background=True)
    call = AgentCall(role="implementer", model="m", prompt="p", system="s", cwd=Path("."),
                     tools=["Read", "Edit", "Bash"], editable=["*.py"])
    assert "Bash" in _settings(call)["hooks"]["PreToolUse"][0]["matcher"]


def test_reap_kills_group_members_and_setsid_escapes(tmp_path):
    p = subprocess.Popen(["bash", "-c", "sleep 300 >/dev/null 2>&1 & setsid sleep 301 >/dev/null 2>&1 & echo ok"],
                         cwd=tmp_path, start_new_session=True, stdout=subprocess.PIPE, text=True)
    p.communicate()
    time.sleep(0.5)
    killed = reap(p, tmp_path)
    assert len(killed) == 2 and any("sleep 300" in k for k in killed) and any("sleep 301" in k for k in killed)
