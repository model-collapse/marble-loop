"""M1 controller: greedy analyze→plan→implement→evaluate→debug→reflect loop.

Greedy = always expand the current best node (budget-aware MCTS replaces this in M3).
One iteration:
  1. Analyst   - analyze tools are run on the best node in a clean room, the Analyst turns them into facts
                 (cached per node: re-expanding the same best node reuses its findings)
  2. Planner   - picks one targeted change, given findings, attempt history and recent lessons
  3. Implementer edits a fresh worktree of the best node; non-editable changes are reverted; commit
  4. Evaluate  - clean-room eval with repeats; on failure the Debugger gets up to `debug_attempts` tries
  5. Compare   - noise-aware: relative gain must exceed max(min_rel_improvement, 2 x rel. std)
  6. Reflector - comparative lesson (parent vs candidate, with the diff)
Stops on: iteration limit, $ budget, wall clock, or `max_no_improve` iterations without improvement.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import random

from . import inspector as insp
from . import ledger as fledger
from . import policy
from . import report
from . import roles
from .agents import EDIT_TOOLS, READ_TOOLS, AgentCall, AgentResult, run_agent
from .cleanroom import list_repo_files, match_any, protected_manifest
from .evaluate import EvalSummary, run_repeats, run_tool
from .launcher import LocalLauncher
from .lessons import LessonStore
from .runstate import Node, RunConfig, RunState
from .spec import BenchmarkSpec, load_spec, render, validate_spec
from .workspace import Workspace, WorkspaceError

FAILED_STATUSES = {"failed", "incorrect", "invalid_output", "timeout", "cancelled"}
HEARTBEAT_S = 10.0


def _agent_fn():
    """The worker runner; MARBLE_FAKE_AGENT=module:callable substitutes a scripted agent (tests, CI)."""
    spec = os.environ.get("MARBLE_FAKE_AGENT")
    if spec:
        mod, _, attr = spec.partition(":")
        return getattr(importlib.import_module(mod), attr)
    return run_agent


def _full(n: Node) -> str:
    if not n.full_status:
        return ""
    return f"{n.full_score:.6g}" if n.full_status == "ok" and n.full_score is not None else n.full_status


class BudgetExhausted(Exception):
    pass


def improvement(spec: BenchmarkSpec, best: Node, cand: Node) -> tuple[bool, float, float]:
    """(is_improvement, relative_gain, threshold)."""
    if cand.score is None or best.score is None:
        return False, 0.0, 0.0
    denom = abs(best.score) or 1.0
    gain = (cand.score - best.score) / denom
    if spec.score.direction == "minimize":
        gain = -gain
    thr = max(spec.noise.min_rel_improvement, 2.0 * max(best.score_rel_std or 0.0, cand.score_rel_std or 0.0))
    return gain > thr, gain, thr


def kill_run_processes(run_dir: Path, exclude: set[int] | None = None) -> list[str]:
    """Kill processes started for this run (tagged MARBLE_RUN_DIR) other than this process and its ancestors."""
    import psutil
    me = {os.getpid(), *(p.pid for p in psutil.Process().parents()), *(exclude or set())}
    rd, killed = str(Path(run_dir).resolve()), []
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.pid in me:
            continue
        try:
            if p.environ().get("MARBLE_RUN_DIR") != rd:
                continue
            if any(x.pid in me for x in p.parents()) :
                continue                      # our own (new) children
            killed.append(f"pid {p.pid}: {' '.join(p.info.get('cmdline') or [])[:120]}")
            p.kill()
        except psutil.Error:
            continue
    return killed


class Controller:
    def __init__(self, run_dir: Path, launcher: LocalLauncher, cfg: RunConfig | None = None,
                 log: Callable[[str], None] = print):
        self.dir = Path(run_dir).resolve()
        self.state = RunState(self.dir)
        if cfg is not None:
            self.state.save_config(cfg)
        self.cfg = self.state.load_config()
        self.spec = load_spec(self.cfg.benchmark)
        validate_spec(self.spec)
        self.ws = Workspace(self.dir)
        self.launcher = launcher
        self.log = log
        self.t_start = time.monotonic()
        self.manifest_path = self.dir / "protected_manifest.json"
        self.incidents = insp.IncidentLog(self.dir, self.state.event)
        self._tampered: set[int] = set()     # nodes whose code reads the ablation switch (lesson not admitted)
        from .lessons import open_store
        self.lessons = open_store(self.dir, self.state.event)
        self._lesson_test: dict | None = None
        self._last_watches: list[insp.JobWatch] = []
        if self.cfg.inspector == "llm":
            self.investigator = insp.make_llm_investigator(
                lambda call, log_dir: _agent_fn()(call, log_dir), model=self.cfg.models.get("inspector", "us.anthropic.claude-haiku-5-5"),
                cwd=self.dir, log_dir=self.dir / "inspector",
                budget_usd=self.cfg.role_budget_usd.get("inspector", 0.15),
                cost_cb=lambda usd: self.state.add_cost("inspector", usd))
        else:
            self.investigator = insp.rule_investigator

    # ------------------------------------------------------------------ helpers
    def node_dir(self, nid: int) -> Path:
        d = self.dir / "nodes" / f"{nid:04d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def manifest(self) -> dict[str, str]:
        return json.loads(self.manifest_path.read_text())

    def remaining_usd(self) -> float:
        return self.cfg.budget_usd - self.state.total_cost()

    def elapsed_h(self) -> float:
        return (time.monotonic() - self.t_start) / 3600.0

    def _gpu_env(self) -> dict[str, str]:
        # Agents may smoke-test on the GPU that evals use; the loop is sequential so it is free then.
        mode = self.spec.mode(self.cfg.eval_mode)
        slot = next((s for s in self.launcher.slots if s.fits(mode.resources)), self.launcher.slots[0])
        env = {k: v for k, v in slot.env().items() if k != "MARBLE_SLOT"}
        return env

    def agent(self, role: str, node: Node, *, prompt: str, cwd: Path, tools: list[str], schema: dict,
              editable: bool = False) -> AgentResult:
        remaining = self.remaining_usd()
        if remaining < 0.05:
            raise BudgetExhausted(f"budget exhausted before {role} (remaining ${remaining:.2f})")
        call = AgentCall(
            role=role, model=self.cfg.models[role], prompt=prompt,
            system=roles.system_prompt(role, self.spec, self.cfg.goal, self.cfg.constraints, self.cfg.target),
            cwd=cwd, tools=tools, schema=schema,
            max_budget_usd=min(self.cfg.role_budget_usd.get(role, 1.0), remaining),
            timeout_s=self.cfg.role_timeout_s.get(role, 600),
            editable=self.spec.editable if editable else None, env=self._gpu_env(),
        )
        self.log(f"    · {role} ({call.model.split('.')[-1]}) …")
        log_dir = self.node_dir(node.id) / "agents"
        res = _agent_fn()(call, log_dir)
        if not res.log_path:  # scripted / replayed agents: keep the same on-disk record as real ones
            log_dir.mkdir(parents=True, exist_ok=True)
            p = log_dir / f"{role}-{time.time_ns() % 10**12:012d}.json"
            p.write_text(json.dumps({"structured_output": res.output if isinstance(res.output, dict) else None,
                                     "result": res.text, "total_cost_usd": res.cost_usd, "is_error": not res.ok,
                                     "source": os.environ.get("MARBLE_FAKE_AGENT", "in-process")}, default=str))
            res.log_path = str(p)
        self.state.add_cost(role, res.cost_usd, node=node.id, turns=res.num_turns, ok=res.ok,
                            seconds=round(res.duration_s, 1), error=res.error)
        if res.leftovers:   # the worker left processes running (blocked by the guard, or it slipped through)
            self.incidents.add(insp.Incident("leftover_process", node.id, f"{role} left {len(res.leftovers)} "
                                             f"process(es) running after it exited; killed: "
                                             f"{'; '.join(res.leftovers)[:600]}", action="killed"))
        node.cost_usd = (node.cost_usd or 0.0) + res.cost_usd
        self.log(f"      {'ok' if res.ok else 'FAILED'}  ${res.cost_usd:.3f}  {res.duration_s:.0f}s  {res.num_turns} turns"
                 + (f"  {res.error}" if res.error else ""))
        return res

    def confirm_mode(self) -> str | None:
        m = self.cfg.confirm_mode
        if m in (None, "", "none", "off"):
            return None
        if m == "auto":
            m = "full" if "full" in self.spec.evaluate else None
            if m is None or m == (self.cfg.eval_mode or self.spec.default_mode):
                return None
            return m
        # An explicit confirm_mode is honoured even when it equals the search's eval mode: the new best is then
        # re-measured with confirm_repeats fresh evaluations (issue #2 side finding: this used to be a silent no-op).
        return m if m in self.spec.evaluate else None

    def _warn_no_confirmation(self) -> None:
        if self.confirm_mode() is None and self.cfg.confirm_mode not in (None, "", "none", "off"):
            msg = (f"new bests will NOT be re-measured: confirm_mode={self.cfg.confirm_mode!r} resolves to nothing on "
                   f"this benchmark (modes: {sorted(self.spec.evaluate)}); set confirm_mode to "
                   f"'{self.cfg.eval_mode or self.spec.default_mode}' with confirm_repeats >= 2 to confirm them")
            self.log(f"  warning: {msg}")
            if not any(i.get("kind") == "no_confirmation" for i in self.incidents.all()):
                self.incidents.add(insp.Incident("no_confirmation", None, msg, action="warn"))

    def expected_eval_s(self, mode: str | None) -> float | None:
        """Expected duration of one eval in `mode`: the calibrated baseline duration (root node).

        The root may have been timed in a calibration-only mode that mirrors the default mode
        (e.g. KernelBench 'reference' for 'quick'); that duration is used for the default mode too."""
        mode = mode or self.spec.default_mode
        base = [e for e in self.state.events() if e["type"] == "eval" and e.get("tag") == "baseline"]
        if not base or not base[0].get("duration_mean_s"):
            return None
        base_mode = base[0].get("mode") or self.spec.default_mode
        if mode == base_mode or (self.spec.evaluate.get(base_mode) and self.spec.evaluate[base_mode].calibration_only
                                 and mode == self.spec.default_mode):
            return float(base[0]["duration_mean_s"])
        return None

    def evaluate(self, node: Node, candidate: Path | None, *, mode: str | None, tag: str,
                 record: bool = True, repeats: int | None = None, extra_env: dict | None = None) -> EvalSummary:
        out = self.node_dir(node.id) / "eval" / tag
        if out.exists():
            shutil.rmtree(out)
        expected = self.expected_eval_s(mode) if node.kind != "root" else None
        code = self._changed_code(node) if node.kind != "root" else ""
        self._last_watches = []

        def watch(i: int):
            if self.cfg.inspector == "off":
                return None
            w = insp.JobWatch(node=node.id, label=f"eval[{tag}] rep{i} of node #{node.id}", expected_s=expected,
                              incidents=self.incidents, investigator=self.investigator, stall_s=self.cfg.stall_s,
                              context={"candidate_code": code})
            self._last_watches.append(w)
            return w

        summary = run_repeats(self.spec, launcher=self.launcher, out_dir=out, repeats=repeats or self.cfg.repeats,
                              mode=mode, candidate=candidate, manifest=self.manifest(), on_sample_factory=watch,
                              extra_env=extra_env)
        st = summary.stats()
        (out / "summary.json").write_text(json.dumps(st, indent=2))
        first_bad = next((r for r in summary.results if not r.ok), None)
        node.eval_seconds = (node.eval_seconds or 0.0) + sum(r.duration_s for r in summary.results)
        if record:
            node.eval_status = st["status"]
            node.score, node.score_std, node.score_rel_std, node.n_ok = (
                st["score_mean"], st["score_std"], st["score_rel_std"], st["n_ok"])
            node.error = first_bad.error if first_bad else None
        self.state.event("eval", node=node.id, tag=tag, mode=mode or self.spec.default_mode,
                         **{k: st[k] for k in ("status", "score_mean", "score_std", "n_ok", "duration_mean_s")})
        s = f"{st['score_mean']:.6g}" if st["score_mean"] is not None else "-"
        err = first_bad.error if first_bad else None
        self.log(f"    · eval[{tag}] {st['status']}  {self.spec.score.key}={s}"
                 + (f" ± {st['score_std']:.3g}" if st["n_ok"] > 1 else "") + (f"  ({err})" if err else ""))
        return summary

    def history(self, limit: int = 25) -> str:
        """Best path + the `limit` most recent attempts (bounded prompt growth on long runs)."""
        rows = []
        nodes = self.state.nodes()
        best = self.state.best()
        keep = {n.id for n in nodes[-limit:]} | (self._lineage(best) if best else set())
        omitted = sum(1 for n in nodes if n.id not in keep)
        if omitted:
            rows.append(f"({omitted} older attempts not shown; their lessons are in the lesson list)")
        for n in (x for x in nodes if x.id in keep):
            idea = ""
            if n.plan:
                try:
                    p = json.loads(n.plan)
                    ch = next((h for h in p.get("hypotheses", []) if h.get("id") == p.get("chosen")), {})
                    idea = f"[{ch.get('family', '?')}] {ch.get('idea', '')}"[:160]
                except json.JSONDecodeError:
                    idea = n.plan[:160]
            s = f"{n.score:.6g}" if n.score is not None else "-"
            verdict = self._outcome(n)
            full = f" full={_full(n)}" if n.full_status else ""
            impl = (f"  | implementer: {' '.join((n.summary or '').split())[:200]}"
                    if n.status == "no_change" and n.summary else "")
            rows.append(f"#{n.id} (from #{n.parent}) {n.kind:<7} {n.eval_status or '-':<14} score={s:<12}{full} {verdict:<9} {idea}{impl}")
        return "\n".join(rows) or "(none yet)"

    def _outcome(self, n: Node) -> str:
        """Short outcome for the planner's history, separating implementation failures from idea outcomes."""
        if n.kind == "root":
            return "baseline" + (" (BEST)" if n.is_best else "")
        if n.is_best:
            return "BEST"
        if n.status in policy.IMPL_FAILURE:
            if n.status == "no_change":
                return "no change made (the implementer's reason/measurements follow)"
            why = {"buggy": "bug/crash", "aborted": "agent failure", "duplicate": "duplicate code"}[n.status]
            return f"failed: implementation ({why}; idea untested)"
        if n.open_only:
            return "gain outside the hypothesis (open board only; did not depend on the mechanism, does not count)"
        if n.improved:
            return "improved on parent"
        causes = {l["cause"] for l in self.lessons.all() if l["node"] == n.id and l.get("cause")}
        if "E_idea_failure" in causes:
            return "no gain: idea failed (measured)"
        if causes & {"B_untuned", "A_not_applied_or_buggy", "C_interaction"}:
            return "no gain: likely implementation/tuning"
        return "no gain"

    def ledger(self) -> dict[str, fledger.FamilyRecord]:
        causes = {}
        for l in self.lessons.all():
            if l.get("node") is not None and l.get("cause") and l.get("origin_tree", self.cfg.tree_id) == self.cfg.tree_id:
                cause = l["cause"]
                if cause == "E_idea_failure" and l.get("type") != "solution_neg":
                    cause = "E_scoped"   # scoped to this implementation (impl_note) or within noise: not a verdict
                causes.setdefault(l["node"], cause)
        return fledger.build(self.state.nodes(), self._families(), causes, self.spec.score.direction)

    def _plateau_reason(self, parent: Node) -> str:
        """Why the search counts as plateaued at `parent` ('' if it does not)."""
        done = [n for n in self.state.nodes() if n.kind != "root" and n.finished]
        recent = done[-self.cfg.stagnation_n:]
        if len(recent) == self.cfg.stagnation_n and not any(n.is_best or n.improved for n in recent):
            return (f"The last {self.cfg.stagnation_n} candidates (#{', #'.join(str(n.id) for n in recent)}) made no "
                    "progress.")
        if self.cfg.family_ledger and parent.family:
            rec = self.ledger().get(parent.family)
            if rec is not None and rec.status == "saturated":
                return f"The family of the current best ('{parent.family}') is saturated: {rec.reason()}."
        return ""

    def _drafted_families(self) -> set[str]:
        return {n.family for n in self.state.nodes() if n.kind == "draft" and n.family and n.finished}

    def _plateau_note(self, parent: Node) -> str:
        kids = [c for c in self.state.nodes() if c.parent == parent.id and c.status == "evaluated"]
        if kids and not any(c.improved for c in kids):
            return ("An earlier change from this node ran correctly but gave no gain: prefer a structurally different "
                    "mechanism over another small variation.")
        done = [n for n in self.state.nodes() if n.kind != "root" and n.finished]
        recent = done[-self.cfg.stagnation_n:]
        if len(recent) == self.cfg.stagnation_n and not any(n.is_best or n.improved for n in recent):
            return "The search has plateaued: look for a bottleneck or mechanism not yet addressed."
        return ""

    def lessons_text(self, query: str = "", types: tuple[str, ...] | None = None) -> str:
        if not self.cfg.lessons:
            return "(lessons disabled for this run)"
        return self.lessons.format(self.lessons.for_prompt(query, self.cfg.lessons_in_prompt, types))

    def smoke_cmd(self) -> str | None:
        mode = self.spec.mode(self.cfg.eval_mode)
        cmd = render(mode.cmd, out="/tmp/marble-smoke", workdir=".", bench_dir=self.spec.bench_dir)
        env = " ".join(f"{k}={json.dumps(render(v, out='/tmp/marble-smoke', workdir='.', bench_dir=self.spec.bench_dir))}"
                       for k, v in self.spec.env.items())
        return f"{env} {cmd}".strip()

    # ------------------------------------------------------------------ run
    def recover(self) -> None:
        """After a crash/restart: kill what the previous controller left running for this run (its evals and
        agents are in their own sessions), then close iterations that were interrupted mid-way."""
        left = kill_run_processes(self.dir)
        if left:
            self.incidents.add(insp.Incident("leftover_process", None, f"killed {len(left)} process(es) left by the "
                                             f"previous controller: {'; '.join(left)[:500]}", action="killed"))
        for n in self.state.nodes():
            if n.status == "created" and n.kind != "root":
                n.status, n.error, n.finished = "aborted", "interrupted (controller restarted)", time.time()
                self.state.update(n)
                self.ws.remove_worktree(n.id)
                self.incidents.add(insp.Incident("interrupted", n.id, "iteration interrupted by a controller restart",
                                                 action="aborted node"))

    def _heartbeat(self, stop: threading.Event) -> None:
        hb = self.dir / "heartbeat"
        while not stop.is_set():
            hb.write_text(json.dumps({"t": time.time(), "pid": os.getpid()}))
            stop.wait(HEARTBEAT_S)

    def start(self) -> Node | None:
        """Initialise the workspace and evaluate the baseline as the root node (idempotent). Returns the best node,
        or None if the baseline cannot be evaluated (a configuration error, reported by _run)."""
        if self.state.nodes():
            self.recover()
            root = self.state.nodes()[0]
            if self.state.best() is None:      # the baseline was interrupted, or failed earlier: evaluate it again
                return self._baseline(root)
            return self.state.best()
        self.log(f"Starting run {self.dir.name} on {self.spec.name}")
        self.manifest_path.write_text(json.dumps(protected_manifest(self.spec), indent=2))
        root_sha = self.ws.init(self.spec.repo)
        root = self.state.new_node(None, "root", sha=root_sha)
        return self._baseline(root)

    def _baseline(self, root: Node) -> Node | None:
        calib = [m for m, c in self.spec.evaluate.items() if c.calibration_only]
        mode = calib[0] if calib else self.cfg.eval_mode
        self.log(f"  root #{root.id}: evaluating baseline (mode {mode or self.spec.default_mode})")
        self.evaluate(root, None, mode=mode, tag="baseline")
        root.status, root.finished = "evaluated", time.time()
        self.state.update(root)
        if root.eval_status != "ok":
            return None
        self.state.set_best(root)
        return root

    def run(self) -> Node:
        from . import runlock
        runlock.acquire(self.dir, "controller")           # RunLocked if another controller drives this run
        os.environ["MARBLE_RUN_DIR"] = str(self.dir)        # inherited by every agent and eval: lets us find leftovers
        hb_stop = threading.Event()
        threading.Thread(target=self._heartbeat, args=(hb_stop,), daemon=True).start()
        try:
            return self._run()
        finally:
            hb_stop.set()
            runlock.release(self.dir, "controller")

    def pace(self) -> insp.Pace:
        done = [n for n in self.state.nodes() if n.kind != "root" and n.finished]
        secs = sum(max(0.0, (n.finished or 0) - (n.created or 0)) for n in done)
        return insp.Pace(len(done), sum(n.cost_usd or 0.0 for n in done), secs)

    def _run(self) -> Node:
        if self.start() is None:
            root = self.state.nodes()[0]
            stop = (f"config error: baseline evaluation failed ({root.eval_status}): {(root.error or '')[:300]} — "
                    "the unmodified benchmark does not evaluate; fix the benchmark (`marble bench calibrate`)")
            self.incidents.add(insp.Incident("config_error", root.id, stop, action="stop run"))
            self.state.event("run_stopped", reason=stop, cost=self.state.total_cost())
            self.log(f"\nStopped: {stop}")
            self.write_report(stop)
            return root
        self._warn_no_confirmation()
        no_improve, it = 0, sum(1 for n in self.state.nodes() if n.kind != "root")
        stop = None
        while stop is None:
            ctl = report.read_control(self.dir)
            if ctl.get("action") == "stop":
                stop = "stopped by operator (control.json)"
                break
            if ctl.get("action") == "pause":
                self.state.event("paused")
                self.log("paused by operator (control.json); waiting …")
                while report.read_control(self.dir).get("action") == "pause":
                    time.sleep(5)
                self.state.event("unpaused")
                continue
            usd_it, s_it = self.pace().per_iter()
            if self.target_reached():
                b = self.state.best()
                stop = f"target reached: {self.spec.score.key} = {self._best_value(b):.6g} (target {self.cfg.target:g})"
                if self.cfg.campaign_dir:
                    from . import campaign
                    campaign.stop(Path(self.cfg.campaign_dir), reason=f"tree {self.cfg.tree_id}: {stop}")
            elif it >= self.cfg.max_iterations:
                stop = f"iteration limit ({self.cfg.max_iterations})"
            elif self.elapsed_h() >= self.cfg.wall_hours:
                stop = f"wall clock limit ({self.cfg.wall_hours} h)"
            elif no_improve >= self.cfg.max_no_improve:
                drafted = self._drafted_families()
                if len(drafted) < self.cfg.min_families_before_stop:
                    # Do not give up on a plateau before trying enough genuinely different approaches.
                    self._force_draft = True
                    no_improve = self.cfg.max_no_improve - 1
                    self.incidents.add(insp.Incident(
                        "stagnation", None, f"no progress in {self.cfg.max_no_improve} iterations, but only "
                        f"{len(drafted)}/{self.cfg.min_families_before_stop} approach families drafted "
                        f"({', '.join(sorted(drafted)) or 'none'}); drafting a new direction instead of stopping",
                        action="explore"))
                else:
                    stop = (f"no progress in {no_improve} iterations after {len(drafted)} approach families "
                            f"({', '.join(sorted(drafted))})")
            elif self.remaining_usd() < 0.1:
                # small floor; the pace rule below stops when the rest cannot pay for a typical iteration
                stop = f"budget nearly exhausted (${self.remaining_usd():.2f} left)"
            elif usd_it and self.remaining_usd() < 0.8 * usd_it:
                stop = f"budget pace: ${self.remaining_usd():.2f} left < typical iteration ${usd_it:.2f}"
            elif s_it and (self.cfg.wall_hours - self.elapsed_h()) * 3600 < 0.8 * s_it:
                stop = f"wall pace: {(self.cfg.wall_hours - self.elapsed_h()) * 60:.0f} min left < typical iteration {s_it / 60:.0f} min"
            if stop:
                break
            it += 1
            best = self.state.best()
            parent, action = self.select()
            self.log(f"\n[iter {it}] {action} from #{parent.id}"
                     + (f" ({self.spec.score.key}={parent.score:.6g})" if parent.score is not None else "")
                     + f"; best #{best.id}={best.score:.6g}; spent ${self.state.total_cost():.2f}/{self.cfg.budget_usd:.0f}, "
                     f"{self.elapsed_h() * 60:.0f} min")
            try:
                improved = self.iteration(parent, action)
            except BudgetExhausted as e:
                stop = str(e)
                break
            last = self.state.nodes()[-1]
            self._drift_check()
            cfg_err = self._config_error()
            if cfg_err:
                self.incidents.add(insp.Incident("config_error", last.id, cfg_err, action="stop run"))
                stop = cfg_err
                break
            if last.eval_status == "integrity_error":
                continue        # says nothing about the search; must not count as stagnation either
            # progress = a new best, or a branch that is still climbing (beat its parent): a new direction that
            # starts below the best must not count as stagnation while it improves
            no_improve = 0 if (improved or last.improved) else no_improve + 1
        self.state.event("run_stopped", reason=stop, cost=self.state.total_cost())
        self.log(f"\nStopped: {stop}")
        best = self.state.best()
        self.write_report(stop)
        self._wake_if_orphaned(stop)
        return best

    def _wake_if_orphaned(self, stop: str | None) -> None:
        """The supervisor normally wakes the session when the run ends. If it died (OOM, SIGKILL) while this
        controller kept going, nobody would: then the controller does it itself."""
        from . import runlock, wake
        if (self.dir / "supervisor.lock").exists() and not runlock.holder(self.dir, "supervisor"):
            try:
                wake.notify(self.dir, "run finished (its supervisor had died)", f"stop reason: {stop}")
            except Exception as e:
                self.log(f"wake failed: {e}")

    REVIVAL_P = 0.05          # share of drafts that re-open a closed/saturated family (revival probe)
    DRIFT_N = 3

    def _drift_check(self) -> None:
        """Hypothesis runs: raise a drift alarm (needs a human; the run keeps searching) when the last DRIFT_N
        open-board improvements did not touch the mechanism, or the last DRIFT_N attribution checks all failed
        (docs/DESIGN-hypothesis.md §6). Once per episode: the basis (node ids) is recorded with the event."""
        if self.spec.hypothesis is None:
            return
        ev = self.state.events()
        k = self.DRIFT_N
        opens = [e["node"] for e in ev if e.get("type") == "new_open_best"][-k:]
        atts = [e for e in ev if e.get("type") == "attribution" and e.get("status") in ("ok", "switch_read")][-k:]
        reason, basis = None, None
        if len(opens) == k and all(not (self.state.get(n).touches_mechanism or 0) for n in opens):
            reason, basis = (f"the last {k} improvements did not touch the mechanism "
                             f"({', '.join(self.spec.hypothesis.mechanism)}): nodes {opens}"), ("open", tuple(opens))
        elif len(atts) == k and not any(e.get("attributed") for e in atts):
            ds = ", ".join("n/a" if e.get("delta") is None else f"{e['delta']:+.1%}" for e in atts)
            reason, basis = (f"the last {k} candidates that beat the goal's best failed the attribution gate "
                             f"(mechanism worth {ds}; δ {self.spec.hypothesis.delta:.1%})"), (
                "attr", tuple(e["node"] for e in atts))
        if not reason:
            return
        key = (basis[0],) + basis[1]
        prev = [e.get("basis") or [] for e in ev if e.get("type") == "drift" and (e.get("basis") or [None])[0] == basis[0]]
        if prev and min(basis[1]) <= max(prev[-1][1:] or [0]):
            return                     # same episode: remind only after DRIFT_N further such candidates
        self.state.event("drift", reason=reason, basis=list(key))
        self.incidents.add(insp.Incident("drift", None, reason + " — the search is drifting away from the hypothesis; "
                                         "steer (marble_control note), narrow the scope, or accept", action="needs human"))
        self.log(f"    DRIFT: {reason}")

    def _touches_mechanism(self, parent: Node, node: Node) -> bool:
        if not (parent.sha and node.sha and parent.sha != node.sha):
            return False
        changed = [x for x in self.ws.git("diff", "--name-only", "-z", parent.sha, node.sha).split("\0") if x]
        return any(match_any(f, self.spec.hypothesis.mechanism) for f in changed)

    def _reads_switch(self, wt: Path) -> list[str]:
        """Editable files of the candidate that mention the ablation switch: code that could change what
        'mechanism off' means at run time (validation only checked the baseline)."""
        h, hits = self.spec.hypothesis, []
        for f in list_repo_files(wt):
            if not match_any(f, self.spec.editable):
                continue
            try:
                text = (wt / f).read_text(errors="ignore")
            except OSError:
                continue
            if any(k in text for k in h.ablation_env):
                hits.append(f)
        return hits

    def _attribute(self, node: Node, wt: Path) -> None:
        """Evaluate the same commit with the mechanism switched off (the protected ablation switch)."""
        h = self.spec.hypothesis
        tamper = self._reads_switch(wt)
        if tamper:
            self._tampered.add(node.id)
            node.ablated_score, node.attr_delta, node.attributed = None, None, 0
            self.incidents.add(insp.Incident("ablation_tamper", node.id, f"candidate code reads the ablation switch "
                                             f"{sorted(h.ablation_env)} in {tamper[:5]}: it could change what 'mechanism "
                                             "off' means, so it cannot be attributed", action="not attributed"))
            self.state.event("attribution", node=node.id, score=node.score, ablated=None, delta=None,
                             attributed=False, status="switch_read", files=tamper[:10])
            return
        for attempt in range(2):        # a crashed ablation run says nothing about the mechanism: retry once
            st = self.evaluate(node, wt, mode=h.ablation_mode or self.cfg.eval_mode, tag=f"ablation{attempt or ''}",
                               record=False, repeats=self.cfg.attribution_repeats, extra_env=h.ablation_env).stats()
            if st["status"] == "ok" and st["score_mean"] is not None:
                break
        on = node.full_score if (node.full_score is not None and h.ablation_mode is None
                                 and self.confirm_mode() == self.cfg.eval_mode) else node.score
        if st["status"] != "ok" or st["score_mean"] is None or not on:
            # unknown (None), not "the gain did not depend on the mechanism" (0): no out-of-scope tag, no drift
            node.ablated_score, node.attr_delta, node.attributed = None, None, None
        else:
            off = st["score_mean"]
            d = ((on - off) if self.spec.score.direction == "maximize" else (off - on)) / abs(off) if off else None
            node.ablated_score, node.attr_delta = off, d
            node.attributed = int(d is not None and d >= h.delta)
        self.state.event("attribution", node=node.id, score=on, ablated=node.ablated_score, delta=node.attr_delta,
                         attributed=bool(node.attributed), status=st["status"])

    def _config_error(self) -> str | None:
        """Systematic failures that point at the benchmark/workspace, not the search (cases/2026-12-01-...):
        (a) the last k evaluated candidates failed integrity on the same files, none of which they changed;
        (b) the last k2 evaluated candidates failed with the same error signature after debugging (e.g. the same
            import error caused by the environment). Computed from the stored nodes, so restarts and unevaluated
            nodes (no change, duplicates, agent failures) neither reset nor trigger it."""
        import ast
        import re as _re
        k, k2 = self.cfg.config_error_after, self.cfg.config_failure_after
        evald = [n for n in self.state.nodes() if n.kind != "root" and n.finished and n.eval_status is not None]
        if k:
            trail = []
            for n in reversed(evald):
                if n.eval_status != "integrity_error":
                    break
                trail.append(n)
            if len(trail) >= k:
                sets = []
                for n in trail[:k]:
                    m = _re.search(r"\[(.*?)\]", n.error or "")
                    try:
                        files = set(ast.literal_eval(f"[{m.group(1)}]")) if m else set()
                    except (ValueError, SyntaxError):
                        files = set()
                    parent = self.state.get(n.parent) if n.parent is not None else None
                    touched = set()
                    if parent and parent.sha and n.sha and parent.sha != n.sha:
                        touched = set(x for x in self.ws.git("diff", "--name-only", "-z", parent.sha, n.sha).split("\0") if x)
                    sets.append(files - touched)
                common = set.intersection(*sets) if sets else set()
                if common:
                    return (f"config error: {k} candidates in a row failed the integrity check on files no agent "
                            f"changed ({sorted(common)[:5]}): {(trail[0].error or '')[:300]} — fix the "
                            "benchmark/workspace (`marble bench validate`), not the search")
        if k2:
            trail = []
            for n in reversed(evald):
                if n.eval_status not in FAILED_STATUSES - {"incorrect"}:
                    break
                trail.append(n)
            if len(trail) >= k2:
                sigs = {insp.failure_signature(n.error, "") for n in trail[:k2]}
                trees = {self._tree(n.sha) for n in trail[:k2] if n.sha}
                if len(sigs) == 1 and len(trees) == k2:
                    return (f"config error (suspected): {k2} different candidates in a row failed the same way "
                            f"({trail[0].eval_status}): {(trail[0].error or '')[:300]} — check the benchmark's "
                            "environment (missing dependency, cache, path); if it is a real search outcome, resume")
            nodes = self.state.nodes()
            # (c) candidates that never reach evaluation for the same reason (agent failing twice, workspace errors,
            #     every edit reverted as non-editable): systematic, not search outcomes (re-review V4)
            reverted = {e.get("node") for e in self.state.events() if e.get("type") == "reverted_non_editable"}
            done = [n for n in nodes if n.kind != "root" and n.finished]
            un = []
            for n in reversed(done):
                if n.eval_status is not None:
                    break
                if n.status == "aborted" and not (n.error or "").startswith(("interrupted", "budget")):
                    un.append(insp.failure_signature(n.error, ""))
                elif n.status == "no_change" and n.id in reverted:
                    un.append("reverted-non-editable")
                else:
                    break
            if len(un) >= k2 and len(set(un[:k2])) == 1:
                last = done[-1]
                why = ("every change was outside the editable files and was reverted (check the editable globs)"
                       if un[0] == "reverted-non-editable" else (last.error or "")[:300])
                return (f"config error (suspected): {k2} candidates in a row were not measured for the same reason: "
                        f"{why}")
            sus = report.insensitive_eval(nodes)
            if sus:
                if nodes[0].score_std:   # noisy benchmark: bit-identical scores cannot be real measurements
                    return (f"config error (suspected): {sus} — check that the evaluation runs the candidate's code "
                            "(`marble bench validate --probe`); if these changes truly cannot alter the score, resume")
                if not any(i.get("kind") == "insensitive_eval" for i in self.incidents.all()):
                    self.incidents.add(insp.Incident("insensitive_eval", None, f"{sus} (deterministic benchmark, so "
                                                     "this may be a real plateau)", action="warn"))
        return None

    # ------------------------------------------------------------------ goal / target
    def _best_value(self, n: Node) -> float:
        # prefer the confirmation (full-mode) score when there is one: a quick-mode fluke must not end the run
        return n.full_score if n.full_score is not None else n.score

    def target_reached(self) -> bool:
        if self.cfg.target is None:
            return False
        b = self.state.best()
        if b is None or b.score is None:
            return False
        v = self._best_value(b)
        return v >= self.cfg.target if self.spec.score.direction == "maximize" else v <= self.cfg.target

    # ------------------------------------------------------------------ search policy
    def _durations(self) -> dict[int, float]:
        d: dict[int, float] = {}
        for e in self.state.events():
            if e["type"] == "eval" and e.get("status") == "ok" and e.get("tag") != "confirm" and e.get("duration_mean_s"):
                d[e["node"]] = float(e["duration_mean_s"])
        return d

    def _new_best_ids(self) -> set[int]:
        return {e["node"] for e in self.state.events() if e["type"] == "new_best"}

    def _lineage(self, node: Node) -> set[int]:
        ids, cur = set(), node
        while cur is not None:
            ids.add(cur.id)
            cur = self.state.get(cur.parent) if cur.parent is not None else None
        return ids

    def select(self) -> tuple[Node, str]:
        self._lesson_test = None
        if getattr(self, "_force_draft", False):
            self._force_draft = False
            return self.state.nodes()[0], "draft"
        # lesson tests come before the diversity check: a tree that adopted shared lessons must still test them
        done = sum(1 for n in self.state.nodes() if n.kind != "root" and n.finished)
        every = self.cfg.lesson_test_every
        if self.cfg.lessons and every and done and done % every == every - 1:
            best = self.state.best()
            lineage = self._lineage(best)
            adopted = self._adopted_lessons(lineage)
            spent = self._spent_lessons()
            cand = self.lessons.test_candidate(exclude_nodes=lineage, exclude_ids=set(adopted) | spent)
            if cand is not None:
                self._lesson_test = cand
                return best, "lesson_test"
            # revert tests only once the best has moved past the lesson's node: reverting the best's own change
            # would just repeat the measurement that created the lesson; on later code it is new evidence
            older = lineage - {best.id}
            rc = self.lessons.revert_candidate(older, {k: v for k, v in adopted.items() if v != best.id}, spent)
            if rc is not None:       # the change is already in the best: measure it by taking it out (no agent)
                self._revert_test(best, *rc)
        if self._diversity_check():
            self._diverge = True
            self.incidents.add(insp.Incident("diversity", None, f"tree {self.cfg.tree_id}: last 3 candidates only "
                                             "repeat approach families of an older tree; drafting a new family",
                                             action="explore"))
            return self.state.nodes()[0], "draft"
        if self.cfg.search == "greedy":
            return self.state.best(), "improve"
        if self.cfg.search == "exploit":
            nid, action = policy.exploit_select(self.state.nodes(), direction=self.spec.score.direction,
                                                new_best_ids=self._new_best_ids(), explore_after=self.cfg.explore_after,
                                                branch_budget=self.cfg.branch_budget)
            return self.state.get(nid), action
        pc = policy.PolicyConfig(c_uct=self.cfg.c_uct, max_children=self.cfg.max_children, max_attempts=self.cfg.max_attempts,
                                 stagnation_n=self.cfg.stagnation_n, time_penalty_w=self.cfg.time_penalty_w)
        nid, action = policy.select(self.state.nodes(), direction=self.spec.score.direction, durations=self._durations(),
                                    timeout_s=self.spec.mode(self.cfg.eval_mode).timeout, cfg=pc,
                                    new_best_ids=self._new_best_ids())
        return self.state.get(nid), action

    def _families(self) -> dict[int, str]:
        return {n.id: n.family for n in self.state.nodes() if n.family}

    # ------------------------------------------------------------------ campaign (parallel trees)
    def _sibling_families(self) -> dict[str, set[str]]:
        if not self.cfg.campaign_dir:
            return {}
        from .campaign import other_tree_families
        return other_tree_families(Path(self.cfg.campaign_dir), self.cfg.tree_id)

    def _adopted_lessons(self, lineage: set[int]) -> dict[str, int]:
        """Lessons cited by an improving node in the best's lineage: already applied there (lesson id -> node)."""
        out: dict[str, int] = {}
        for e in self.state.events():
            if e.get("type") == "lesson_cited" and e.get("helped") and e.get("node") in lineage:
                out.setdefault(e["id"], e["node"])
        return out

    def _spent_lessons(self) -> set[str]:
        """Lessons this tree already tried to test MAX_TEST_ATTEMPTS times without a verdict (counted per tree:
        another tree, e.g. the canary, keeps its own attempts)."""
        from .lessons import MAX_TEST_ATTEMPTS
        n: dict[str, int] = {}
        for e in self.state.events():
            if e.get("type") in ("lesson_test", "lesson_test_skipped") and e.get("lesson"):
                n[e["lesson"]] = n.get(e["lesson"], 0) + 1
        return {k for k, v in n.items() if v >= MAX_TEST_ATTEMPTS}

    def _revert_test(self, best: Node, lesson: dict, node_id: int) -> None:
        """Leave-one-out lesson test: the best with node `node_id`'s change reverted, evaluated like a candidate.
        helped = the best beats its reverted twin significantly (the change matters here)."""
        from .ablate import _apply
        lid = lesson["id"]
        n = self.state.get(node_id)
        par = self.state.get(n.parent) if n and n.parent is not None else None
        if not (n and par and n.sha and par.sha and best.sha) or n.sha == par.sha:
            self.state.event("lesson_test_skipped", lesson=lid, node=node_id, reason="no change to revert")
            return
        tmp = Path(tempfile.mkdtemp(prefix="marble-revert-"))
        try:
            cand = self.ws.export(best.sha, tmp / "cand")
            err = _apply(cand, self.ws.git("diff", "--no-color", "--binary", par.sha, n.sha), reverse=True)
            if err:
                self.state.event("lesson_test_skipped", lesson=lid, node=node_id, reason=f"entangled: {err[:200]}")
                self.log(f"    lesson revert test {lid}: change of #{node_id} no longer reverts cleanly; skipped")
                return
            st = self.evaluate(best, cand, mode=self.cfg.eval_mode, tag=f"revert-{lid}", record=False).stats()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if st["status"] != "ok" or st["score_mean"] is None:
            self.state.event("lesson_test_skipped", lesson=lid, node=node_id, reason=f"revert eval {st['status']}")
            return
        twin = Node(id=-1, parent=None, sha=None, kind="ref", score=st["score_mean"],
                    score_rel_std=st.get("score_rel_std"))
        helped, gain, thr = improvement(self.spec, twin, best)
        t = self.lessons.record_test(lid, helped=bool(helped), node=best.id, method="revert")
        self.log(f"    lesson revert test {lid} (#{node_id} taken out of best #{best.id}): best {gain:+.2%} vs reverted "
                 f"(threshold {thr:.2%}) → {'helped' if helped else 'did not help'} → {t['status']}")

    def _diversity_check(self) -> bool:
        """True if this tree's recent work only repeats families of an older tree (force a new family)."""
        if not self.cfg.campaign_dir or self.cfg.tree_id == "t0":
            return False
        mine = [n for n in self.state.nodes() if n.kind != "root" and n.finished and n.family]
        recent = mine[-3:]
        if len(recent) < 3:
            return False
        k = int(self.cfg.tree_id[1:]) if self.cfg.tree_id[1:].isdigit() else 0
        older = set().union(*[f for t, f in self._sibling_families().items() if t[1:].isdigit() and int(t[1:]) < k] or [set()])
        return all(n.family in older for n in recent)

    def directive(self, parent: Node, action: str, node: Node, escalate: dict | bool | None = None) -> str:
        return self._directive(parent, action, node, escalate) + self._hypothesis_text()

    def _hypothesis_text(self) -> str:
        h = self.spec.hypothesis
        if h is None:
            return ""
        return (f"\n\nHYPOTHESIS UNDER TEST: {h.statement}\nThe mechanism lives in {', '.join(h.mechanism)}. A candidate "
                f"counts as this run's result only if switching the mechanism off costs at least {h.delta:.1%} of the "
                "score (measured automatically with a protected switch); gains that do not depend on the mechanism "
                "are kept on a separate board and do not count. In your plan, state how the change tests or "
                "strengthens the hypothesis (e.g. makes the mechanism carry more of the result).")

    def _directive(self, parent: Node, action: str, node: Node, escalate: dict | bool | None = None) -> str:
        if action == "lesson_test" and self._lesson_test:
            self.state.event("lesson_test", node=node.id, lesson=self._lesson_test["id"])
            return roles.lesson_test_directive(self._lesson_test, f"node #{parent.id}")
        stats = policy.family_stats(self.state.nodes(), self._families())
        led_text = fledger.text(self.ledger()) if self.cfg.family_ledger else None
        if action != "draft":
            note = (roles.escalate_text(escalate if isinstance(escalate, dict) else None)
                    if escalate is not None else self._plateau_note(parent))
            return roles.improve_directive(f"node #{parent.id}", stats, note, ledger_text=led_text)
        rng = random.Random(self.cfg.seed * 7919 + node.id)
        led = self.ledger() if self.cfg.family_ledger else {}
        blocked = {f: r for f, r in led.items() if r.status in fledger.BLOCKING}
        # Thompson over the families the ledger does not block; a blocked family is never at probability 0:
        # REVIVAL_P of the drafts re-open one with a structurally different implementation (DESIGN §5.5.11 (7))
        fam = policy.choose_family({f: st for f, st in stats.items() if f not in blocked}, rng)
        revival = None
        if blocked and rng.random() < self.REVIVAL_P:
            revival = rng.choice(sorted(blocked))
            fam = revival
        self._revival = revival
        sib = self._sibling_families()
        taken = sorted(set().union(*sib.values())) if sib else []
        first_draft = not any(n.kind == "draft" and n.id != node.id for n in self.state.nodes())
        if taken and (first_draft or getattr(self, "_diverge", False) or fam in taken):
            fam = revival = self._revival = None   # must open a direction no parallel tree is exploring
        self._diverge = False
        self.state.event("draft_family", node=node.id, family=fam, stats=stats, sibling_families=taken,
                         revival=bool(revival))
        d = roles.draft_directive(fam, stats)
        if revival:
            rec = blocked[revival]
            d += (f" REVIVAL PROBE: the ledger marks '{revival}' {rec.status.upper()} ({rec.reason()}). Earlier "
                  "attempts may have failed for reasons that no longer hold: try ONE structurally different "
                  "implementation of this direction (not a variant of the earlier ones), and say what is different.")
        if led_text is not None:
            d += roles.ledger_block(led_text)
        if taken:
            d += (f" Parallel trees in this campaign already explore: {', '.join(repr(t) for t in taken)}."
                  + (" Choose a family that is NOT in that list." if fam is None else ""))
        return d

    def iteration(self, parent: Node, action: str = "improve") -> bool:
        node = self.state.new_node(parent.id, action)
        nd = self.node_dir(node.id)
        wt = self.ws.add_worktree(node.id, parent.sha)
        try:
            return self._iteration(parent, node, nd, wt, action)
        except BudgetExhausted:
            node.status, node.finished = "aborted", time.time()
            node.error = "budget exhausted"
            self.state.update(node)
            raise
        except WorkspaceError as e:      # e.g. a commit that cannot be recorded faithfully: not the agent's idea
            node.status, node.finished, node.error = "aborted", time.time(), f"workspace error: {e}"
            self.state.update(node)
            self.incidents.add(insp.Incident("workspace_error", node.id, str(e)[:500], action="aborted node"))
            self.log(f"    workspace error: {e}")
            return False
        finally:
            self.ws.remove_worktree(node.id)

    def _iteration(self, parent: Node, node: Node, nd: Path, wt: Path, action: str = "improve") -> bool:
        # 1. analysis (cached per parent node; re-done once per parent when the search plateaus)
        plateau = self._plateau_reason(parent) if (self.cfg.escalate_on_plateau and action == "improve") else ""
        findings = self.findings_for(parent, node, wt, plateau=plateau)
        # 2. plan
        directive = self.directive(parent, action, node, escalate=(findings.get("floor") or True) if plateau else None)
        lq = json.dumps(findings)[:3000]
        notes = report.read_control(self.dir).get("notes") or []
        if notes:
            directive += ("\n\nNotes from the human operator (pinned; take them into account):\n"
                          + "\n".join(f"- {n}" for n in notes))
        sol_types = ("solution_pos", "solution_neg", "impl_note", "inspection")
        pr = self.agent("planner", node, cwd=wt, tools=READ_TOOLS, schema=roles.PLANNER_SCHEMA,
                        prompt=roles.planner_prompt(findings=findings, history=self.history(),
                                                    lessons=self.lessons_text(lq, sol_types), best_label=f"node #{parent.id}",
                                                    directive=directive))
        if not pr.ok:   # one retry: a transient failure must not cost the whole iteration
            self.log(f"    planner failed ({pr.error}); retrying once")
            pr = self.agent("planner", node, cwd=wt, tools=READ_TOOLS, schema=roles.PLANNER_SCHEMA,
                            prompt=roles.planner_prompt(findings=findings, history=self.history(),
                                                        lessons=self.lessons_text(lq, sol_types), best_label=f"node #{parent.id}",
                                                        directive=directive) + "\n\nKeep the plan short and concrete.")
            if not pr.ok:
                return self._abort(node, f"planner failed twice: {pr.error}")
        plan = pr.output
        similar = self._similar_plan(plan, exclude=node.id) if action != "lesson_test" else None
        if similar is not None:
            sim_node, sim = similar
            self.incidents.add(insp.Incident("repeated_idea", node.id, f"plan {sim:.0%} similar to node #{sim_node.id} "
                                             f"({sim_node.status}/{sim_node.eval_status}); asking for a different idea",
                                             action="re-plan"))
            note = (f"\n\nIMPORTANT: your previous answer repeated the idea of node #{sim_node.id}, which ended as "
                    f"'{sim_node.status}/{sim_node.eval_status}' (score {sim_node.score}). Propose a clearly different idea, "
                    "or explain concretely what is different this time.")
            pr2 = self.agent("planner", node, cwd=wt, tools=READ_TOOLS, schema=roles.PLANNER_SCHEMA,
                             prompt=roles.planner_prompt(findings=findings, history=self.history(),
                                                         lessons=self.lessons_text(lq, sol_types), best_label=f"node #{parent.id}",
                                                         directive=directive) + note)
            if pr2.ok:
                plan = pr2.output
        if self.cfg.family_ledger and action != "lesson_test" and not (action == "draft" and getattr(self, "_revival", None)):
            plan = self._reconsider_blocked(plan, node, findings, lq, sol_types, parent, wt, directive)
        node.plan = json.dumps(plan)
        (nd / "plan.json").write_text(json.dumps(plan, indent=2))
        chosen = next((h for h in plan["hypotheses"] if h["id"] == plan["chosen"]), plan["hypotheses"][0])
        node.family = policy.canonical_family(chosen.get("family"), sorted(set(self._families().values())))
        self.log(f"    plan: [{chosen.get('family')}] {chosen.get('idea')[:150]}")
        # 3. implement
        ir = self.agent("implementer", node, cwd=wt, tools=EDIT_TOOLS, schema=roles.IMPLEMENTER_SCHEMA, editable=True,
                        prompt=roles.implementer_prompt(plan=plan, smoke_cmd=self.smoke_cmd(),
                                                        expected_s=self.expected_eval_s(self.cfg.eval_mode),
                                                        max_smoke_s=self.cfg.max_smoke_s))
        if not ir.ok:   # one retry with a smaller scope before giving up on the idea
            self.log(f"    implementer failed ({ir.error}); retrying once with a smaller scope")
            ir = self.agent("implementer", node, cwd=wt, tools=EDIT_TOOLS, schema=roles.IMPLEMENTER_SCHEMA, editable=True,
                            prompt=roles.implementer_prompt(plan=plan, smoke_cmd=self.smoke_cmd(),
                                                            expected_s=self.expected_eval_s(self.cfg.eval_mode),
                                                            max_smoke_s=self.cfg.max_smoke_s)
                            + f"\n\nA previous attempt did not finish ({ir.error}). Implement the smallest complete "
                              "version of the plan first; skip optional extras and long self-tests.")
            if not ir.ok:
                return self._abort(node, f"implementer failed twice: {ir.error}")
        node.summary = ir.output.get("summary")
        if not self._commit(node, wt, f"node {node.id}: {chosen.get('idea', '')[:60]}"):
            node.status, node.finished = "no_change", time.time()
            self.state.update(node)
            self.log("    implementer made no change")
            return False
        dup = self._duplicate_of(node)
        if dup is not None:
            node.status, node.finished = "duplicate", time.time()
            node.error = f"code identical to node #{dup.id}"
            self.state.update(node)
            self.incidents.add(insp.Incident("duplicate_code", node.id, f"candidate code is identical to node #{dup.id} "
                                             f"({dup.eval_status}, score {dup.score}); not re-evaluated", action="rejected"))
            self.log(f"    → duplicate of node #{dup.id}; not evaluated")
            self.state.event("verdict", node=node.id, improved=False, gain=0.0, threshold=0.0,
                             verdict=f"duplicate of node #{dup.id}")
            return False
        # 4. evaluate + debug loop
        summary = self.evaluate(node, wt, mode=self.cfg.eval_mode, tag="try0")
        attempt, signatures = 0, []
        while node.eval_status in FAILED_STATUSES and attempt < self.cfg.debug_attempts:
            bad = next(r for r in summary.results if not r.ok)
            log_tail = self._log_tail(Path(bad.out_dir) / "eval.log")
            if any(w.abandon for w in self._last_watches):
                self.log("    inspector: abandon this approach; no debugging")
                break
            signatures.append(insp.failure_signature(bad.error, log_tail))
            k = self.cfg.repeat_failure_limit
            if len(signatures) >= k and len(set(signatures[-k:])) == 1 and attempt > 0:
                self.incidents.add(insp.Incident("repeated_failure", node.id, f"same failure {k}x in a row after debugging "
                                                 f"(signature {signatures[-1]}): {(bad.error or '')[:200]}",
                                                 action="stop debugging"))
                self.log(f"    same failure {k}x in a row; stop debugging this node")
                break
            attempt += 1
            dr = self.agent("debugger", node, cwd=wt, tools=EDIT_TOOLS, schema=roles.DEBUGGER_SCHEMA, editable=True,
                            prompt=roles.debugger_prompt(plan=plan, status=bad.status, error=bad.error or "",
                                                         log_tail=log_tail, attempt=attempt, smoke_cmd=self.smoke_cmd(),
                                                         expected_s=self.expected_eval_s(self.cfg.eval_mode),
                                                         max_smoke_s=self.cfg.max_smoke_s,
                                                         lessons=self.lessons_text(f"{bad.error} {log_tail[-1500:]}",
                                                                                   ("debug", "inspection"))))
            if not dr.ok:
                break
            self.state.event("debug", node=node.id, attempt=attempt, diagnosis=dr.output.get("diagnosis"))
            if not self._commit(node, wt, f"node {node.id}: debug {attempt}"):
                break
            summary = self.evaluate(node, wt, mode=self.cfg.eval_mode, tag=f"try{attempt}")
        node.status = "evaluated" if node.eval_status == "ok" else "buggy"
        # 5. compare: vs parent (tree statistics) and vs the global best (new best?)
        ok = node.eval_status == "ok"
        beat_parent, gain, thr = improvement(self.spec, parent, node) if ok else (False, 0.0, 0.0)
        best = self.state.best()
        beat_best, gain_b, thr_b = improvement(self.spec, best, node) if ok else (False, 0.0, 0.0)
        beat_best0 = beat_best
        confirm_note = ""
        confirm_rejected = False
        cm = self.confirm_mode()
        if beat_best and cm:
            # Quick mode can over- or under-state a gain (problem subset, fewer trials): re-check before
            # accepting a new best. Compare full-vs-full when the best has a full score, else vs its score.
            st = self.evaluate(node, wt, mode=cm, tag="confirm", record=False, repeats=self.cfg.confirm_repeats).stats()
            node.full_status, node.full_score = st["status"], st["score_mean"]
            if st["status"] != "ok":
                beat_best = beat_parent = False
                confirm_note = f"; rejected: {cm} eval {st['status']}"
            else:
                ref = Node(id=best.id, parent=None, sha=None, kind="ref",
                           score=best.full_score if best.full_score is not None else best.score,
                           score_rel_std=best.score_rel_std)
                cand = Node(id=node.id, parent=None, sha=None, kind="cand", score=node.full_score,
                            score_rel_std=node.score_rel_std)
                ok_full, gain_full, thr_full = improvement(self.spec, ref, cand)
                confirm_note = f"; {cm}: {node.full_score:.6g} ({gain_full:+.2%})"
                if not ok_full:
                    beat_best = False
                    confirm_rejected = True
                    confirm_note += f" below threshold {thr_full:.2%} → not a new best"
        h = self.spec.hypothesis
        attr_ran = False
        if h is not None and ok:
            node.touches_mechanism = int(self._touches_mechanism(parent, node))
            if beat_best:              # would become the goal's best: measure what the mechanism is worth in it
                self._attribute(node, wt)
                attr_ran = True
                if not node.attributed:
                    beat_best = False
                    confirm_note += (f"; attribution: mechanism worth {node.attr_delta:+.2%} (< δ {h.delta:.2%}) "
                                     "→ open board only, not the goal's best" if node.attr_delta is not None
                                     else "; attribution failed → open board only")
                else:
                    confirm_note += f"; attribution: mechanism worth {node.attr_delta:+.2%} (≥ δ {h.delta:.2%})"
            ob = self.state.open_best() or self.state.nodes()[0]
            if improvement(self.spec, ob, node)[0] and not (confirm_note and "rejected" in confirm_note):
                self.state.set_open_best(node)
        progress = beat_parent
        if node.kind == "draft" and parent.id != best.id and not beat_best0:
            # a new direction started from the baseline: beating the baseline is not progress (it would reset
            # stagnation and make a saturated family look promising); its later improvements climb normally
            progress = False
        if h is not None and ok and progress:
            # hypothesis runs: a gain counts as progress (stagnation, plateau, family ledger, Thompson odds, lesson
            # tests) only if it depends on the mechanism; otherwise it lives on the open board only
            if attr_ran:
                progress = node.attributed == 1
            elif not node.touches_mechanism:
                progress = False         # climbing outside the mechanism (no attribution run below the best)
            # known not to depend on the mechanism (an unknown attribution, a crashed ablation run, is not a claim)
            node.open_only = int(not progress and not (attr_ran and node.attributed is None))
        node.improved = int(progress)
        node.finished = time.time()
        self.state.update(node)
        if beat_best:
            self.state.set_best(node)
            verdict = f"new best: {gain_b:+.2%} vs best #{best.id} (threshold {thr_b:.2%}){confirm_note}"
        elif confirm_note and not cm:
            verdict = f"gain {gain_b:+.2%} vs best{confirm_note}"
        elif confirm_note:
            verdict = f"quick-mode gain {gain_b:+.2%} vs best not confirmed{confirm_note}"
        elif ok and beat_parent:
            verdict = f"improved on parent #{parent.id}: {gain:+.2%}, but not on best #{best.id} ({gain_b:+.2%})"
        elif ok:
            verdict = f"no significant gain: {gain:+.2%} vs parent (threshold {thr:.2%})"
        else:
            verdict = f"failed: {node.eval_status} after {attempt} debug attempt(s): {node.error}"
        is_imp = beat_best
        self.log(f"    → {verdict}")
        self.state.event("verdict", node=node.id, improved=is_imp, gain=gain, threshold=thr, verdict=verdict)
        # 6. lessons: citations, lesson test outcome, inspection lessons, reflection, expiry
        unknown = h is not None and attr_ran and node.attributed is None
        if confirm_rejected:
            progress = False        # the full-mode re-check rejected the quick-mode gain: no evidence for a lesson
        helped = bool(progress) if ok and not unknown else None
        tested = self._lesson_test["id"] if action == "lesson_test" and self._lesson_test else None
        cites = [c for c in (plan.get("cites") or []) if str(c).strip() != tested]   # the test is its evidence
        self.lessons.record_citations(cites, helped=helped, node=node.id)
        if action == "lesson_test" and self._lesson_test and helped is not None:
            t = self.lessons.record_test(self._lesson_test["id"], helped=helped, node=node.id)
            self.log(f"    lesson test {self._lesson_test['id']}: {'helped' if helped else 'did not help'} → {t['status']}")
        for w in self._last_watches:
            if w.lesson:
                self.lessons.add_inspection(w.lesson, node=node.id, iteration=node.id)
        self.reflect(parent, node, plan, outcome=verdict, gain=gain, threshold=thr)
        self.lessons.expire(iteration=node.id)
        return is_imp

    # ------------------------------------------------------------------ steps
    def _reconsider_blocked(self, plan: dict, node: Node, findings: dict, lq: str, sol_types: tuple, parent: Node,
                            wt: Path, directive: str) -> dict:
        """If the chosen hypothesis belongs to a SATURATED or CLOSED family, ask the planner once to reconsider."""
        chosen = next((h for h in plan.get("hypotheses", []) if h.get("id") == plan.get("chosen")), None)
        if not chosen:
            return plan
        led = self.ledger()
        fam = policy.canonical_family(chosen.get("family"), sorted(led))
        rec = fledger.blocking(led, fam)
        if rec is None:
            return plan
        self.incidents.add(insp.Incident("blocked_family", node.id, f"plan chose '{fam}' which is {rec.status}: "
                                         f"{rec.reason()}; asking for a different mechanism", action="re-plan"))
        note = (f"\n\nIMPORTANT: your chosen hypothesis belongs to the family '{fam}', which the ledger marks "
                f"{rec.status.upper()} ({rec.reason()}). Choose a different mechanism, or a RETRY/OPEN family; keep "
                f"'{fam}' only if you state concretely why this attempt removes a cost the earlier ones could not.")
        pr = self.agent("planner", node, cwd=wt, tools=READ_TOOLS, schema=roles.PLANNER_SCHEMA,
                        prompt=roles.planner_prompt(findings=findings, history=self.history(),
                                                    lessons=self.lessons_text(lq, sol_types), best_label=f"node #{parent.id}",
                                                    directive=directive) + note)
        return pr.output if pr.ok else plan

    def findings_for(self, parent: Node, node: Node, wt: Path, plateau: str = "") -> dict:
        cache = self.node_dir(parent.id) / ("findings_plateau.json" if plateau else "findings.json")
        if cache.exists():
            return json.loads(cache.read_text())
        extra = ""
        if plateau:
            led = fledger.text(self.ledger()) if self.cfg.family_ledger else roles.families_text(
                policy.family_stats(self.state.nodes(), self._families()))
            extra = roles.PLATEAU_ANALYSIS.format(why=plateau, families=led)
            self.state.event("plateau_analysis", node=node.id, parent=parent.id, reason=plateau)
            self.log(f"    plateau: {plateau} → re-analysing the floor")
        tool_outputs = {}
        if self.cfg.analyze:
            for tool in self.spec.analyze:
                self.log(f"    · analyze tool '{tool.name}' on #{parent.id} …")
                r = run_tool(self.spec, tool, launcher=self.launcher, out_dir=self.node_dir(parent.id) / "analyze" / tool.name,
                             candidate=wt, manifest=self.manifest(), timeout=self.cfg.analyze_timeout)
                self.state.event("analyze_tool", node=parent.id, tool=tool.name, status=r["status"], seconds=r.get("duration_s"))
                tool_outputs[f"{tool.name} ({r['status']})"] = r["output"]
        eval_summary, metrics = self._latest_eval(parent)
        ar = self.agent("analyst", node, cwd=wt, tools=READ_TOOLS, schema=roles.ANALYST_SCHEMA,
                        prompt=roles.analyst_prompt(node_label=f"node #{parent.id}", eval_summary=eval_summary,
                                                    metrics=metrics, tool_outputs=tool_outputs, history=self.history(),
                                                    plateau=extra))
        findings = ar.output if ar.ok else {"summary": f"(analysis unavailable: {ar.error})", "bottlenecks": [], "opportunities": []}
        if ar.ok:
            cache.write_text(json.dumps(findings, indent=2))
        return findings

    def reflect(self, parent: Node, node: Node, plan: dict, outcome: str, gain: float = 0.0,
                threshold: float = 0.0) -> None:
        if not self.cfg.lessons:
            return
        child = self.state.get(node.id)
        diff = self.ws.diff(parent.sha, child.sha) if child.sha and parent.sha and child.sha != parent.sha else "(no change)"
        brief = lambda n: {"id": n.id, "score": n.score, "score_std": n.score_std, "eval_status": n.eval_status,
                           "error": n.error, "summary": n.summary}
        try:
            rr = self.agent("reflector", node, cwd=self.dir, tools=[], schema=roles.REFLECTOR_SCHEMA,
                            prompt=roles.reflector_prompt(parent=brief(parent), child=brief(child), plan=plan,
                                                          diff=diff[:20000], outcome_hint=outcome)
                            + (roles.SCOPED_REFLECTION if self.cfg.scoped_lessons else ""))
        except BudgetExhausted:
            return
        self.state.update(node)  # persist reflector cost
        if rr.ok and node.id in self._tampered:
            self.incidents.add(insp.Incident("lesson_rejected", node.id, "candidate code reads the ablation switch; its "
                                             f"lesson is not admitted: {rr.output.get('title')}", action="rejected"))
            self.log(f"    lesson rejected (candidate reads the ablation switch): {rr.output.get('title')}")
            return
        if rr.ok:
            oos = self.spec.hypothesis is not None and bool(child.open_only)
            g = self.lessons.add_reflection(rr.output, node=node.id, parent=parent.id, family=child.family, gain=gain,
                                            threshold=threshold, node_failed=child.eval_status != "ok", iteration=node.id,
                                            out_of_scope=oos)
            if g.gate in ("G1", "G2"):
                self.incidents.add(insp.Incident("lesson_rejected", node.id, f"{g.gate}: {g.reason}: {rr.output.get('title')}",
                                                 action="rejected"))
            l = self.lessons.get(g.lesson_id) if g.lesson_id else None
            self.log(f"    lesson {g.lesson_id or '-'}: {(l or {}).get('type', '')}/{(l or {}).get('status', '')} "
                     f"{rr.output.get('title')}" + (f"  [{g.gate}: {g.reason}]" if g.gate else ""))

    def _commit(self, node: Node, wt: Path, msg: str) -> bool:
        reverted = self.ws.enforce_editable(wt, self.spec.editable)
        if reverted:
            self.state.event("reverted_non_editable", node=node.id, files=reverted)
            self.log(f"    reverted non-editable changes: {reverted[:5]}")
        sha = self.ws.commit(wt, msg)
        if sha:
            node.sha = sha
            self.state.update(node)
            (self.node_dir(node.id) / "diffstat.txt").write_text(self.ws.diffstat(self.state.get(node.parent).sha, sha))
        return sha is not None  # True only if a new commit was made

    def _changed_code(self, node: Node, max_chars: int = 6000) -> str:
        """Diff of the candidate against its parent (what the Inspector should read when a job looks stuck)."""
        if not node.sha or node.parent is None:
            return ""
        parent = self.state.get(node.parent)
        return self.ws.diff(parent.sha, node.sha, max_chars=max_chars) if parent.sha else ""

    def _tree(self, sha: str | None) -> str | None:
        return self.ws.git("rev-parse", f"{sha}^{{tree}}").strip() if sha else None

    def _duplicate_of(self, node: Node) -> Node | None:
        """Earlier node whose code tree is identical to this node's (oscillation / repeated attempt)."""
        tree = self._tree(node.sha)
        for n in self.state.nodes():
            if n.status in ("aborted", "created") or (n.eval_status is None and n.kind != "root"):
                continue      # never measured (e.g. interrupted by a restart): regenerating it is not a repeat
            if n.id != node.id and n.sha and self._tree(n.sha) == tree:
                return n
        return None

    def _similar_plan(self, plan: dict, exclude: int) -> tuple[Node, float] | None:
        text = insp.chosen_text(plan)
        best = None
        for n in self.state.nodes():
            # a retry of an idea whose earlier attempt failed for implementation reasons is allowed
            if n.id == exclude or not n.plan or n.status in policy.IMPL_FAILURE:
                continue
            try:
                sim = insp.plan_similarity(text, insp.chosen_text(json.loads(n.plan)))
            except json.JSONDecodeError:
                continue
            if sim >= self.cfg.plan_similarity_max and (best is None or sim > best[1]):
                best = (n, sim)
        return best

    def _abort(self, node: Node, why: str) -> bool:
        node.status, node.error, node.finished = "aborted", why, time.time()
        self.state.update(node)
        self.state.event("aborted", node=node.id, error=why)
        self.log(f"    aborted: {why}")
        return False

    def _latest_eval(self, node: Node) -> tuple[dict, dict]:
        evdir = self.node_dir(node.id) / "eval"
        tags = sorted(evdir.glob("*/summary.json"), key=lambda p: p.stat().st_mtime) if evdir.exists() else []
        if not tags:
            return {}, {}
        summ = json.loads(tags[-1].read_text())
        res = sorted(tags[-1].parent.glob("rep*/result.json"))
        metrics = json.loads(res[0].read_text()).get("metrics", {}).get("raw", {}) if res else {}
        return summ, metrics

    @staticmethod
    def _log_tail(path: Path, n: int = 6000) -> str:
        try:
            t = path.read_text(errors="replace")
        except OSError:
            return "(no log)"
        return t[-n:]

    # ------------------------------------------------------------------ report
    def write_report(self, stop: str | None) -> Path:
        root = self.state.nodes()[0]
        best = self.state.best() or root
        if best.id != root.id:
            (self.dir / "best.patch").write_text(self.ws.diff(root.sha, best.sha, max_chars=10**7))
        return report.write_report(self.dir, self.spec.score.key, stop)
