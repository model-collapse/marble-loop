"""Goal intake: score from command output, `marble bench init`, goal/constraints/target in runs."""

import shutil
import subprocess
import sys
import textwrap

import pytest
import yaml

from marble import search
from marble.evaluate import run_eval
from marble.resources import apply_to_config
from marble.roles import system_prompt
from marble.runstate import RunConfig
from marble.scaffold import scaffold
from marble.search import Controller
from marble.spec import SpecError, load_spec

from .conftest import PY, ROOT
from .test_loop import POLY_MODEL, FakeAgent


def _regex_bench(tmp_path, prints: str, regex=r"metric: ([-+0-9.eE]+)"):
    b = tmp_path / "b"
    (b / "repo").mkdir(parents=True)
    (b / "repo" / "run.py").write_text(f"print('warming up')\nprint({prints!r})\n")
    (b / "benchmark.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "name": "rx", "repo": "repo", "editable": ["run.py"],
        "evaluate": {"quick": {"cmd": f"{PY} run.py", "timeout": 30}},
        "score": {"key": "metric", "direction": "maximize", "regex": regex}}))
    return b


def test_score_from_output_regex(tmp_path, launcher):
    spec = load_spec(_regex_bench(tmp_path, "metric: 1.5\nmetric: 2.25"))
    r = run_eval(spec, launcher=launcher, out_dir=tmp_path / "ev")
    assert r.status == "ok" and r.score == 2.25            # last match wins


@pytest.mark.parametrize("prints,status", [("no number here", "invalid_output"), ("metric: abc", "invalid_output")])
def test_score_regex_failures(tmp_path, launcher, prints, status):
    spec = load_spec(_regex_bench(tmp_path, prints, regex=r"metric: (\S+)"))
    assert run_eval(spec, launcher=launcher, out_dir=tmp_path / "ev").status == status


def test_score_spec_errors(tmp_path):
    with pytest.raises(SpecError, match="capture group"):
        load_spec(_regex_bench(tmp_path, "x", regex=r"metric: \d+"))
    b = _regex_bench(tmp_path / "2", "metric: 1")
    raw = yaml.safe_load((b / "benchmark.yaml").read_text())
    raw["correctness"] = {"key": "ok"}
    (b / "benchmark.yaml").write_text(yaml.safe_dump(raw))
    from marble.spec import validate_spec
    with pytest.raises(SpecError, match="correctness needs score.file"):
        validate_spec(load_spec(b))
    del raw["correctness"], raw["score"]["regex"]
    (b / "benchmark.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(SpecError, match="needs `file`"):
        load_spec(b)


def _user_repo(tmp_path):
    repo = tmp_path / "myproject"
    repo.mkdir()
    (repo / "algo.py").write_text("def work(n):\n    return sum(i * i for i in range(n))\n")
    (repo / "bench.py").write_text(textwrap.dedent("""\
        import time, algo
        t = time.perf_counter(); v = algo.work(200000); dt = time.perf_counter() - t
        assert v == sum(i * i for i in range(200000))
        print(f"elapsed_ms: {dt * 1000:.4f}")
        """))
    (repo / ".gitignore").write_text("big.bin\n")
    (repo / "big.bin").write_bytes(b"\0" * 1000)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "algo.py", "bench.py", ".gitignore"], cwd=repo, check=True)
    return repo


def test_bench_init_scaffolds_a_working_benchmark(tmp_path, launcher):
    repo = _user_repo(tmp_path)
    out, warnings = scaffold(repo, tmp_path / "bench", goal="Make algo.work faster without changing its result.",
                             eval_cmd=f"{PY} bench.py", direction="minimize", editable=["algo.py"],
                             protected=["bench.py"], score_regex=r"elapsed_ms: ([0-9.]+)", score_key="elapsed_ms",
                             repeats=2)
    assert (out / "repo" / "algo.py").exists() and not (out / "repo" / "big.bin").exists()   # ignored file left out
    spec = load_spec(out)
    assert spec.score.key == "elapsed_ms" and spec.protected == ["bench.py"] and "faster" in spec.description
    r = run_eval(spec, launcher=launcher, out_dir=tmp_path / "ev")
    assert r.status == "ok" and r.score > 0
    with pytest.raises(SpecError, match="not empty"):
        scaffold(repo, out, goal="g", eval_cmd="x", direction="minimize", editable=["algo.py"], score_regex="(x)")


def test_bench_init_cli(tmp_path):
    repo = _user_repo(tmp_path)
    p = subprocess.run([PY, "-m", "marble.cli", "bench", "init", str(repo), "--out", str(tmp_path / "b2"),
                        "--goal", "faster algo", "--eval-cmd", f"{PY} bench.py", "--score-regex", r"elapsed_ms: ([0-9.]+)",
                        "--score-key", "elapsed_ms", "--direction", "minimize", "--editable", "algo.py",
                        "--protected", "bench.py"], capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr
    assert "created" in p.stdout and (tmp_path / "b2" / "benchmark.yaml").exists()


def test_goal_reaches_agents_and_target_stops_run(tmp_path, launcher, monkeypatch):
    bench = tmp_path / "toyfit"
    shutil.copytree(ROOT / "benchmarks/toy/fit", bench)
    systems = []
    fake = FakeAgent([(POLY_MODEL, {})] * 3)
    orig = fake.__call__
    monkeypatch.setattr(search, "run_agent", lambda call, log_dir: (systems.append(call.system), orig(call, log_dir))[1])
    cfg = RunConfig(benchmark=str(bench), budget_usd=1.0, max_iterations=5, max_no_improve=10,
                    goal="Fit the curve as closely as possible.", constraints=["numpy only"], target=0.05)
    ctl = Controller(tmp_path / "run", launcher, cfg, log=lambda s: None)
    best = ctl.run()
    assert best.score <= 0.05 and len(ctl.state.nodes()) == 2          # stopped right after reaching the target
    stop = [e for e in ctl.state.events() if e["type"] == "run_stopped"][-1]["reason"]
    assert stop.startswith("target reached")
    assert all("Fit the curve as closely as possible." in s and "numpy only" in s and "val_mse <= 0.05" in s
               for s in systems)


def test_goal_in_resources_and_prompt():
    cfg = apply_to_config({"goal": {"text": "go fast", "constraints": ["c1"], "target": 3}}, RunConfig(benchmark="x"))
    assert cfg.goal == "go fast" and cfg.constraints == ["c1"] and cfg.target == 3.0
    spec = load_spec(ROOT / "benchmarks/toy/pairwise")
    s = system_prompt("planner", spec, "go fast", ["c1"], 3.0)
    assert "Research goal" in s and "speedup >= 3" in s
    assert "Research goal" not in system_prompt("planner", spec)
