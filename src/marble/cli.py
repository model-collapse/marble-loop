"""Command-line interface: `marble bench validate|calibrate|eval`."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import __version__
from .calibrate import calibrate
from .cleanroom import IntegrityError, check_candidate, list_repo_files, match_any, protected_manifest
from .evaluate import run_repeats
from .launcher import LocalLauncher, default_slots
from .spec import SpecError, load_spec, validate_spec


def _launcher(args) -> LocalLauncher:
    if getattr(args, "resources", None):
        from . import resources as R
        return LocalLauncher(R.slots_from(R.load_resources(Path(args.resources))))
    gpus = None
    if args.gpus is not None:
        gpus = [] if args.gpus in ("", "none") else [int(g) for g in args.gpus.split(",")]
    slots = default_slots(gpus=gpus, cpu_slots=args.cpu_slots, cpus_per_slot=args.cpus_per_slot, pin=args.pin)
    return LocalLauncher(slots)


def _default_out(spec_name: str, kind: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("runs") / f"{spec_name}-{kind}-{stamp}"


def _print(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str))


def _hypothesis_arg(args) -> dict | None:
    if not args.hypothesis:
        if args.mechanism or args.ablation_env:
            raise SpecError("--mechanism / --ablation-env need --hypothesis \"<statement>\"")
        return None
    abl = {}
    for kv in args.ablation_env:
        k, sep, v = kv.partition("=")
        if not sep:
            raise SpecError(f"--ablation-env expects KEY=VALUE, got {kv!r}")
        abl[k] = v
    if not args.mechanism or not abl or args.delta is None:
        raise SpecError("a hypothesis needs --mechanism GLOB (repeatable), --ablation-env KEY=VALUE (the protected "
                        "switch that turns the mechanism off) and --delta (minimum relative effect, e.g. 0.01)")
    h = {"statement": args.hypothesis, "mechanism": list(args.mechanism), "ablation": {"env": abl},
         "delta": args.delta, "scaffold": args.scaffold}
    if args.ablation_mode:
        h["ablation"]["mode"] = args.ablation_mode
    if args.scaffold == "open":
        h["scaffold_consent"] = args.scaffold_consent or ""
    return h


def cmd_bench_init(args) -> int:
    from .scaffold import scaffold

    env = {}
    for kv in args.env:
        k, sep, v = kv.partition("=")
        if not sep:
            raise SpecError(f"--env expects KEY=VALUE, got {kv!r}")
        env[k] = v
    out, warnings = scaffold(
        Path(args.repo), Path(args.out), goal=args.goal, eval_cmd=args.eval_cmd, full_cmd=args.full_cmd,
        direction=args.direction, editable=args.editable, protected=args.protected, score_regex=args.score_regex,
        score_file=args.score_file, score_key=args.score_key, name=args.name, timeout=args.timeout,
        full_timeout=args.full_timeout, repeats=args.repeats, min_rel_improvement=args.min_rel_improvement,
        gpu=args.gpu, cpu=args.cpu, correctness_key=args.correctness_key, env=env or None,
        hypothesis=_hypothesis_arg(args),
        max_mb=args.max_mb, force=args.force)
    print(f"✓ created {out / 'benchmark.yaml'}")
    for w in warnings:
        print(f"  ! {w}")
    print(f"next: marble bench calibrate {out} --repeats 2   (checks the command runs and measures noise)")
    return 0


def _probe_launcher(spec):
    from .launcher import LocalLauncher, Slot, detect_gpus
    gpus = detect_gpus() if spec.mode(None).resources.gpu > 0 else []
    return LocalLauncher([Slot("probe", gpus=tuple(gpus[:max(1, spec.mode(None).resources.gpu)]) if gpus else (),
                               cpus=os.cpu_count() or 1)])


def cmd_validate(args) -> int:
    spec = load_spec(args.benchmark)
    warnings = validate_spec(spec)
    files = list_repo_files(spec.repo)
    manifest = protected_manifest(spec)
    editable = [f for f in files if match_any(f, spec.editable)]
    info = {
        "name": spec.name, "repo": str(spec.repo), "files": len(files), "editable": editable,
        "protected": sorted(manifest), "modes": {m: c.timeout for m, c in spec.evaluate.items()},
        "default_mode": spec.default_mode, "score": f"{spec.score.key} ({spec.score.direction})",
        "warnings": warnings,
    }
    from .workspace import roundtrip_check
    rt_err, rt_warn = roundtrip_check(spec)
    info["warnings"] = warnings = warnings + rt_warn
    if rt_err:
        info["errors"] = rt_err
        if args.json:
            _print(info, True)
        else:
            print(f"✗ {spec.name}: candidates would not receive the snapshot faithfully:", file=sys.stderr)
            for e in rt_err:
                print(f"  - {e}", file=sys.stderr)
        return 2
    from . import probe as PR
    src = None
    if (spec.bench_dir / "source.json").exists():
        src = Path(json.loads((spec.bench_dir / "source.json").read_text())["source"])
    info["warnings"] = warnings = warnings + PR.static_warnings(spec, src)
    if getattr(args, "probe", False):
        if not args.json:
            print(f"probing whether the evaluation reads the editable files (up to 3 evaluations) …", flush=True)
        pr = PR.probe(spec, launcher=_probe_launcher(spec), out_dir=_default_out(spec.name, "probe"),
                      log=(lambda s: None) if args.json else print)
        info["probe"] = pr
        if spec.hypothesis is not None:
            if not args.json:
                print("checking the hypothesis ablation switch on the baseline (2 evaluations) …", flush=True)
            ab = PR.ablation_check(spec, launcher=_probe_launcher(spec), out_dir=_default_out(spec.name, "ablation"),
                                   log=(lambda s: None) if args.json else print)
            info["ablation"] = ab
            if ab["errors"]:
                info["errors"] = ab["errors"]
                if args.json:
                    _print(info, True)
                else:
                    print(f"✗ {spec.name}: {ab['errors'][0]}", file=sys.stderr)
                return 2
            warnings += ab["notes"]
        if pr["sensitive"] is False:
            info["errors"] = pr["warnings"]
            if args.json:
                _print(info, True)
            else:
                print(f"✗ {spec.name}: {pr['warnings'][0]}", file=sys.stderr)
            return 2
        warnings += pr["warnings"]
    if args.candidate:
        try:
            d = check_candidate(spec, Path(args.candidate))
            info["candidate_changes"] = d.changed
        except IntegrityError as e:
            info["candidate_error"] = str(e)
    if args.json:
        _print(info, True)
    else:
        print(f"✓ {spec.name}: valid (schema v{spec.schema_version})")
        print(f"  repo:      {spec.repo}  ({len(files)} files)")
        print(f"  editable:  {len(editable)} file(s): {', '.join(editable[:8])}{' …' if len(editable) > 8 else ''}")
        print(f"  protected: {len(manifest)} file(s), SHA-256 manifest computed")
        print(f"  modes:     " + ", ".join(f"{m} (timeout {c.timeout:.0f}s{', default' if m == spec.default_mode else ''})"
                                         for m, c in spec.evaluate.items()))
        print(f"  score:     {spec.score.key} → {spec.score.direction}"
              + (f"; gate {spec.correctness.key} == {spec.correctness.equals!r}" if spec.correctness else ""))
        for w in warnings:
            print(f"  ! {w}")
        if "candidate_changes" in info:
            print(f"  candidate: OK, changes {info['candidate_changes']}")
        if "candidate_error" in info:
            print(f"  candidate: REJECTED: {info['candidate_error']}")
    return 1 if "candidate_error" in info else 0


def cmd_eval(args) -> int:
    spec = load_spec(args.benchmark)
    validate_spec(spec)
    launcher = _launcher(args)
    out = Path(args.out) if args.out else _default_out(spec.name, "eval")
    repeats = args.repeats or spec.noise.repeats

    def progress(i, r):
        if not args.json:
            s = f"{r.score:.6g}" if r.score is not None else "-"
            print(f"  [{i + 1}/{repeats}] {r.status:<15} score={s:<12} {r.duration_s:7.1f}s"
                  + (f"  {r.error}" if r.error else ""), flush=True)

    if not args.json:
        print(f"Evaluating {spec.name} [{args.mode or spec.default_mode}] x{repeats}"
              + (f" candidate={args.candidate}" if args.candidate else " (baseline)") + f" → {out}")
    summary = run_repeats(spec, launcher=launcher, out_dir=out, repeats=repeats, mode=args.mode,
                          candidate=Path(args.candidate) if args.candidate else None,
                          keep_workdir=args.keep_workdir, on_result=progress)
    stats = summary.stats()
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    if args.json:
        _print(stats, True)
    else:
        if stats["n_ok"]:
            std = f" ± {stats['score_std']:.4g}" if stats["n_ok"] > 1 else ""
            print(f"{stats['status']}: {spec.score.key} = {stats['score_mean']:.6g}{std} "
                  f"({stats['n_ok']}/{stats['n']} ok, mean {stats['duration_mean_s']:.1f}s)")
        else:
            print(f"{stats['status']}: no successful run; see {out}")
    return 0 if stats["status"] == "ok" else 2


def cmd_calibrate(args) -> int:
    spec = load_spec(args.benchmark)
    validate_spec(spec)
    launcher = _launcher(args)
    out = Path(args.out) if args.out else _default_out(spec.name, "calibrate")
    calib_modes = [m for m, c in spec.evaluate.items() if c.calibration_only]
    modes = args.mode or calib_modes or [spec.default_mode]

    def progress(m, i, r):
        if not args.json:
            s = f"{r.score:.6g}" if r.score is not None else "-"
            print(f"  {m} [{i + 1}/{args.repeats}] {r.status:<15} score={s:<12} {r.duration_s:7.1f}s"
                  + (f"  {r.error}" if r.error else ""), flush=True)

    if not args.json:
        print(f"Calibrating {spec.name}: modes={modes} repeats={args.repeats} → {out}")
    t0 = time.monotonic()
    report = calibrate(spec, launcher=launcher, out_dir=out, modes=modes, repeats=args.repeats, on_result=progress)
    if args.json:
        _print(report, True)
    else:
        for m, st in report["modes"].items():
            sug = st["suggestions"]
            score = (f"{st['score_mean']:.6g} ± {st['score_std']:.3g} (rel {st['score_rel_std']:.2%})"
                     if st["score_mean"] is not None and st["score_rel_std"] is not None
                     else f"{st['score_mean']}")
            print(f"{m}: {st['status']}  score {score}  duration {st['duration_mean_s']:.1f}s "
                  f"(max {st['duration_max_s']:.1f}s)")
            if sug:
                print(f"   expected {sug.get('expected_duration_s')}s, soft limit {sug.get('soft_limit_s')}s, "
                      f"suggested timeout {sug.get('suggested_timeout_s')}s, "
                      f"min_rel_improvement {sug.get('suggested_min_rel_improvement')}")
                if "warning" in sug:
                    print(f"   ! {sug['warning']}")
        print(f"wrote {out / 'calibration.json'} ({time.monotonic() - t0:.0f}s)")
    return 0 if report["status"] == "ok" else 2


def cmd_run_start(args) -> int:
    from .runstate import RunConfig
    from .search import Controller

    out = Path(args.out) if args.out else None
    if out is None:
        spec = load_spec(args.benchmark)
        out = _default_out(spec.name, "run")
    cfg = RunConfig(benchmark=str(Path(args.benchmark).resolve()), budget_usd=args.budget_usd,
                    goal=args.goal or "", constraints=list(args.constraint or []), target=args.target,
                    wall_hours=args.hours, max_iterations=args.max_iters, max_no_improve=args.max_no_improve,
                    repeats=args.repeats, debug_attempts=args.debug_attempts, eval_mode=args.mode,
                    analyze=not args.no_analyze)
    for kv in args.model or []:
        role, _, model = kv.partition("=")
        if role not in cfg.models or not model:
            raise SpecError(f"--model expects role=model-id with role in {sorted(cfg.models)}")
        cfg.models[role] = model
    cfg.inspector = args.inspector
    launcher = None
    if args.resources:
        from . import resources as R

        data = R.load_resources(Path(args.resources))
        R.apply_to_config(data, cfg)
        launcher = LocalLauncher(R.slots_from(data))
        # explicit flags win over the plan file
        if args.goal:
            cfg.goal = args.goal
        if args.constraint:
            cfg.constraints = list(args.constraint)
        if args.target is not None:
            cfg.target = args.target
    if (out / "tree.sqlite").exists():
        print(f"✗ {out} already contains a run; use `marble run resume {out}`", file=sys.stderr)
        return 1
    ctl = Controller(out, launcher or _launcher(args), cfg)
    if args.supervise:
        return _supervise(out, args)
    from . import wake
    wake.record(out)      # unsupervised too: the Stop hook and the registry must see it (review 2026-12-02)
    best = ctl.run()
    print(f"\nbest: node #{best.id} {ctl.spec.score.key}={best.score if best.score is None else format(best.score, '.6g')}; report: {out / 'report.md'}")
    return 0


def cmd_run_plan(args) -> int:
    import yaml

    from . import resources as R
    from .evaluate import run_tool

    spec = load_spec(args.benchmark)
    validate_spec(spec)
    out = Path(args.out) if args.out else _default_out(spec.name, "plan")
    out.mkdir(parents=True, exist_ok=True)
    hw = R.probe()
    launcher = _launcher(args)
    calib_modes = [m for m, c in spec.evaluate.items() if c.calibration_only] or [spec.default_mode]
    print(f"Planning {spec.name}: probing hardware, calibrating baseline ({calib_modes[0]}, x{args.repeats}) …", flush=True)
    cal = calibrate(spec, launcher=launcher, out_dir=out / "calibration", modes=calib_modes[:1], repeats=args.repeats)
    if cal["status"] != "ok":
        print(f"✗ baseline calibration failed: {cal['modes']}", file=sys.stderr)
        return 2
    if not args.no_probe:
        from . import probe as PR
        print("checking that the evaluation reads the editable files (sensitivity probe) …", flush=True)
        pr = PR.probe(spec, launcher=launcher, out_dir=out / "probe", mode=calib_modes[0], log=print)
        (out / "probe.json").write_text(json.dumps(pr, indent=2, default=str))
        if pr["sensitive"] is False:
            print(f"✗ {pr['warnings'][0]}\n  (skip this check with --no-probe if you are sure)", file=sys.stderr)
            return 2
        if spec.hypothesis is not None:
            print("checking the hypothesis ablation switch on the baseline …", flush=True)
            ab = PR.ablation_check(spec, launcher=launcher, out_dir=out / "ablation", mode=calib_modes[0], log=print)
            (out / "ablation.json").write_text(json.dumps(ab, indent=2, default=str))
            if ab["errors"]:
                print(f"✗ {ab['errors'][0]}", file=sys.stderr)
                return 2
            for n in ab["notes"]:
                print(f"  ! {n}")
    analyze_s = 0.0
    for tool in spec.analyze if not args.no_analyze else []:
        r = run_tool(spec, tool, launcher=launcher, out_dir=out / "analyze" / tool.name)
        print(f"  analyze tool {tool.name}: {r['status']} {r.get('duration_s', 0):.0f}s", flush=True)
        analyze_s += r.get("duration_s", 0.0) or 0.0
    gpus = None if args.gpus is None else ([] if args.gpus in ("", "none") else [int(g) for g in args.gpus.split(",")])
    past = R.past_iterations(Path(args.runs_root), spec.bench_dir.name)
    plan = R.make_plan(spec, hw=hw, calibration=cal, hours=args.hours, budget_usd=args.budget_usd, gpus=gpus,
                       past_costs=[c for c, _ in past], past_seconds=[t for _, t in past], analyze_s=analyze_s,
                       goal=args.goal or "", constraints=list(args.constraint or []), target=args.target)
    if "full" not in spec.evaluate:
        plan["markdown"] += ("\n## Confirmation\n- the benchmark has a single eval mode: new bests are not re-measured "
                             "unless you set `run: {confirm_mode: " + spec.default_mode + ", confirm_repeats: 2}` in "
                             "resources.yaml\n")
    from . import prices
    pdata = prices.load()
    slot = plan["resources"]["slots"][0]
    e = prices.estimate_runs(pdata, runs=1, llm_usd_per_run=args.budget_usd, hours_per_run=args.hours,
                             slot_share=prices.slot_share(slot, pdata))
    plan["markdown"] += ("\n## Cost\n" + (
        f"- Claude: up to ${e['llm_usd']:.2f}; machine: ≈ ${e['compute_usd']:.2f} at most "
        f"(${e['compute_rate_usd_h']:.2f}/h × {e['slot_share']:.0%} of the machine × {args.hours:g} h)\n"
        if e["compute_usd"] is not None else
        "- machine cost unknown: run `marble prices discover` and answer its questions\n"))
    (out / "resources.yaml").write_text(yaml.safe_dump(plan["resources"], sort_keys=False))
    (out / "resource_plan.md").write_text(plan["markdown"])
    (out / "hardware.json").write_text(json.dumps(hw, indent=2))
    print(plan["markdown"])
    print(f"wrote {out / 'resources.yaml'} and {out / 'resource_plan.md'}")
    return 0


def cmd_run_report(args) -> int:
    from . import report as rep

    p = rep.write_report(Path(args.run), stop=None)
    print(p.read_text() if not args.quiet else str(p))
    return 0


def cmd_run_control(args) -> int:
    from . import report as rep

    action = "stop" if args.stop else "pause" if args.pause else "run" if args.resume else None
    data = rep.write_control(Path(args.run), action=action, note=args.note, clear_notes=args.clear_notes)
    print(json.dumps(data, indent=2))
    return 0


def cmd_run_resume(args) -> int:
    from . import report as rep
    from .search import Controller

    if rep.read_control(Path(args.run)).get("action") in ("stop", "pause"):
        rep.write_control(Path(args.run), action="run")

    from .runstate import RunState

    st = RunState(Path(args.run))
    cfg = st.load_config()
    for attr, val in (("budget_usd", args.budget_usd), ("max_iterations", args.max_iters), ("wall_hours", args.hours),
                      ("max_no_improve", args.max_no_improve)):
        if val is not None:
            setattr(cfg, attr, val)
    ctl = Controller(Path(args.run), _launcher(args), cfg)
    best = ctl.run()
    print(f"\nbest: node #{best.id} {ctl.spec.score.key}={best.score if best.score is None else format(best.score, '.6g')}; report: {Path(args.run) / 'report.md'}")
    return 0


def _slot_args(args) -> list[str]:
    if getattr(args, "resources", None):
        return ["--resources", str(Path(args.resources).resolve())]
    a = []
    if args.gpus is not None:
        a += ["--gpus", args.gpus]
    a += ["--cpu-slots", str(args.cpu_slots)]
    if args.cpus_per_slot:
        a += ["--cpus-per-slot", str(args.cpus_per_slot)]
    if args.pin:
        a += ["--pin"]
    return a


def _supervise(run_dir: Path, args) -> int:
    from .supervisor import supervise

    return supervise(run_dir, _slot_args(args), max_restarts=args.max_restarts,
                     heartbeat_stale_s=args.heartbeat_stale_s, progress_stale_s=args.progress_stale_s)


def cmd_run_supervise(args) -> int:
    return _supervise(Path(args.run), args)


def cmd_campaign_start(args) -> int:
    from . import campaign
    from .launcher import detect_gpus
    from .spec import load_spec as _ls

    spec = _ls(args.benchmark)
    validate_spec(spec)
    needs_gpu = spec.mode(None).resources.gpu > 0
    if needs_gpu:
        gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else detect_gpus()
        if len(gpus) < args.trees:
            raise SpecError(f"{args.trees} trees need {args.trees} GPUs; available: {gpus}")
        ncpu = os.cpu_count() or 1
        slots = [{"name": f"gpu{g}", "launcher": "local", "gpus": [g], "cpus": max(1, ncpu // args.trees), "cpu_ids": []}
                 for g in gpus[:args.trees]]
    else:
        avail = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
        per = args.cpus_per_tree or max(1, len(avail) // args.trees)
        if per * args.trees > len(avail):
            raise SpecError(f"{args.trees} trees x {per} CPUs > {len(avail)} available")
        slots = [{"name": f"cpu{k}", "launcher": "local", "gpus": [], "cpus": per, "cpu_ids": avail[k * per:(k + 1) * per]}
                 for k in range(args.trees)]
    from .runstate import RunConfig
    base = RunConfig(benchmark=str(Path(args.benchmark).resolve()), budget_usd=args.budget_usd, wall_hours=args.hours,
                     max_iterations=args.max_iters, goal=args.goal or "", constraints=list(args.constraint or []),
                     target=args.target, lesson_sharing=args.sharing, inspector=args.inspector)
    out = Path(args.out)
    campaign.create(Path(args.benchmark), out, trees=args.trees, base=base, slots=slots)
    meta = campaign.start(out)
    print(f"✓ campaign {out}: {args.trees} trees on {', '.join(s['name'] for s in slots)}; "
          f"${base.budget_usd / args.trees:.2f} per tree; sharing={args.sharing}; supervisors {list(meta['pids'].values())}")
    if args.wait:
        campaign.wait(out)
        print(campaign.report(out))
    return 0


def cmd_campaign_status(args) -> int:
    from . import campaign
    print(json.dumps(campaign.status(Path(args.campaign)), indent=2, default=str))
    return 0


def cmd_campaign_stop(args) -> int:
    from . import campaign
    campaign.stop(Path(args.campaign))
    print("stop requested for all trees (after their current iteration)")
    return 0


def cmd_campaign_report(args) -> int:
    from . import campaign
    for d in campaign.tree_dirs(Path(args.campaign)):
        if (d / "tree.sqlite").exists():
            from . import report as rep
            rep.write_report(d)
    print(campaign.report(Path(args.campaign)))
    return 0


def cmd_experiment_run(args) -> int:
    from . import experiment
    p = experiment.plan(Path(args.experiment))
    print(f"{p['runs']} runs (benchmark x variant x seed), at most ${p['max_cost_usd']} "
          f"(${p['per_run_budget_usd']} and {p['per_run_hours']} h per run)")
    from . import prices
    print("  cost: " + prices.estimate_text(prices.experiment_estimate(experiment.load(Path(args.experiment)))))
    if args.dry_run:
        for c in p["cells"]:
            print("  ", c["id"])
        return 0
    experiment.run(Path(args.experiment), Path(args.out))
    print(experiment.report(Path(args.out)))
    return 0


def cmd_experiment_report(args) -> int:
    from . import experiment
    print(experiment.report(Path(args.out)))
    return 0


def cmd_research_ablate(args) -> int:
    from . import ablate
    res = ablate.ablate(Path(args.run), _launcher(args), granularity=args.granularity, repeats=args.repeats,
                        mode=args.mode, out=Path(args.out) if args.out else None)
    print()
    print(ablate.report_md(res))
    return 0


def _research(args):
    from .research import Research
    return Research(Path(args.dir))


def cmd_research_new(args) -> int:
    from .research import Research
    Research.new(Path(args.dir), args.question, scope=args.scope or "", budget_usd=args.budget_usd)
    print(f"research question created in {args.dir}; next: write a plan.yaml and `marble research register`")
    return 0


def cmd_research_register(args) -> int:
    r = _research(args).register(Path(args.plan), post_hoc=args.post_hoc, prereg_ref=args.prereg_ref, note=args.note or "")
    print(f"registered {r['id']}: {r['prereg']}; plan sha256 {r['plan_sha'][:12]}")
    if r["cost_estimate"] is not None:
        print(f"  cost estimate: up to ${r['cost_estimate']:.0f}")
    if r["mde"]:
        print(f"  power: {r['mde']}")
    return 0


def cmd_research_run(args) -> int:
    return _research(args).run(args.experiment)


def cmd_research_analyze(args) -> int:
    for f in _research(args).analyze(args.experiment):
        e = f["estimate"]
        eff = "" if not e else f"  diff {e['diff']:+.3f} (x{e['factor']:.2f}, se {e['se']:.3f})"
        print(f"{f['claim']}: {f['verdict'].upper():12} {f['why']}{eff}\n    {f['text']}")
    return 0


def cmd_research_report(args) -> int:
    print(_research(args).report())
    return 0


def cmd_research_status(args) -> int:
    st = _research(args).status()
    print(f"question: {st['question']}")
    for e in st["experiments"]:
        print(f"  experiment {e['id']}: {e['prereg']}, {e['status']}")
    for c in st["claims"]:
        print(f"  {c['id']} [{c['status']}] {c['text']}")
    return 0


def cmd_research_deviate(args) -> int:
    _research(args).deviate(args.experiment, args.text)
    return 0


def cmd_research_from_run(args) -> int:
    from . import paired
    run = Path(args.run)
    rdir = Path(args.dir) if args.dir else Path("research") / run.resolve().name
    rec = paired.propose(run, rdir, seeds=args.seeds, alpha=args.alpha)
    n = rec["numbers"]
    print(f"proposal {rec['id']}: paired test, {n['seeds_per_arm']} seeds per arm ({n['runs']} evaluations, "
          f"≈ {n['eval_hours']:.1f} h machine time, no Claude calls), MDE {n['mde_log']:.3f} log")
    for w in rec["warnings"]:
        print(f"  ⚠ {w}")
    print(f"  details: {rdir / 'proposals' / rec['id'] / 'proposal.md'}\n"
          f"pre-register it with `marble research approve {rdir} {rec['id']}`, then `marble research run {rdir} "
          f"{rec['id']}` (only with the user's OK)")
    return 0


def cmd_research_paired_exec(args) -> int:
    from . import paired
    return paired.execute(Path(args.dir), args.experiment)


def cmd_research_scope(args) -> int:
    m = _research(args).set_scope(benchmarks=args.benchmarks.split(",") if args.benchmarks else None,
                                  budget_usd=args.budget_usd, approve_below_usd=args.approve_below_usd, scope=args.scope)
    print(json.dumps({k: m.get(k) for k in ("scope", "benchmarks", "budget_usd", "approve_below_usd")}, indent=2))
    return 0


def cmd_research_direct(args) -> int:
    from .director import Director
    d = Director(_research(args))
    out = d.propose(note=args.note or "")
    print(f"assessment: {out['assessment']}\n")
    for rec in out["proposals"]:
        n = rec["numbers"]
        print(f"proposal {rec['id']} [{rec['status']}]: {n.get('runs')} runs, up to ${n.get('cost_usd', 0):.0f}"
              + (f", MDE {n['mde']:.2f} log" if "mde" in n else ""))
        for e in rec["errors"]:
            print(f"  ✗ {e}")
        for w in rec["warnings"]:
            print(f"  ⚠ {w}")
        print(f"  details: {d.dir / rec['id'] / 'proposal.md'}")
    for x in out["needs"]:
        print(f"needs (not created): {x}")
    if out["stop"]:
        print(f"director suggests stopping: {out['stop_reason']}")
    rem = d.remaining()
    print(f"(director call ${out['cost_usd']:.2f}; remaining research budget "
          f"{'unlimited' if rem is None else f'${rem:.2f}'}; approve with `marble research approve {args.dir} <id>`)")
    return 0


def cmd_research_proposals(args) -> int:
    from .director import Director
    for rec in Director(_research(args)).proposals():
        n = rec["numbers"]
        print(f"{rec['id']:32} {rec['status']:9} {n.get('runs')} runs  ${n.get('cost_usd', 0):.0f}"
              + (f"  MDE {n['mde']:.2f}" if "mde" in n else "") + ("  ERRORS" if rec["errors"] else ""))
    return 0


def cmd_research_approve(args) -> int:
    from .director import Director
    r = _research(args)
    reg = Director(r).approve(args.proposal)
    print(f"approved and registered {reg['id']}: {reg['prereg']}; up to ${reg['cost_estimate'] or 0:.0f}")
    if args.run:
        return r.run(reg["id"])
    print(f"run with `marble research run {args.dir} {reg['id']}`")
    return 0


def cmd_research_interpret(args) -> int:
    from .director import Director
    out = Director(_research(args)).interpret(args.experiment)
    print(out["interpretation"])
    if out["unverified_numbers"]:
        print(f"⚠ numbers not found in the findings: {', '.join(out['unverified_numbers'])}")
    return 0


def cmd_prices_discover(args) -> int:
    from . import prices
    data = prices.merge_discovered(prices.load(), prices.discover(Path(args.runs_root), use_aws=not args.no_aws))
    p = prices.save(data)
    qs = prices.questions(data)
    if args.json:
        print(json.dumps({"file": str(p), "items": data["items"], "measured": data.get("measured"), "questions": qs},
                         indent=2, default=str))
        return 0
    print(prices.table(data))
    print(f"\nwrote {p}")
    for q in qs:
        print(f"? {q['key']}: {q['question']}\n    answer with: marble prices set {q['key']} <value>")
    return 0


def cmd_prices_show(args) -> int:
    from . import prices
    data = prices.load()
    print(prices.table(data))
    for q in prices.questions(data):
        print(f"? {q['key']}: {q['question']}")
    return 0


def cmd_prices_set(args) -> int:
    from . import prices
    p = prices.save(prices.set_value(prices.load(), args.key, args.value, args.note or ""))
    print(f"{args.key} = {args.value} (source: user) -> {p}")
    return 0


def cmd_patrol(args) -> int:
    from . import patrol as P
    P.RECENT_S = args.recent_hours * 3600
    roots = [Path(r) for r in (args.root or ["runs"])]
    if args.ack:
        for d in args.ack:
            print(f"acknowledged {P.ack(Path(d), args.note or '')}")
        return 0
    if args.cron is not None:
        return _patrol_cron(roots, install=args.cron == "install")
    log = lambda s: print(s, file=sys.stderr, flush=True)
    if args.watch:
        from . import progress as PG
        kinds, hb = PG.parse_wake_on(args.wake_on)
        return P.watch(roots, interval_s=args.interval, fix=args.fix, max_hours=args.max_hours,
                       out=lambda s: print(s, flush=True), wake_on=kinds, heartbeat_s=hb,
                       min_interval_s=PG._dur(args.min_interval))
    res = P.patrol(roots, fix=args.fix, log=log)
    if args.json:
        print(json.dumps(res, indent=1, default=str))
    else:
        for t in res["tasks"]:
            if t["state"] in ("done", "complete") and not args.all:
                continue
            print(f"{t['state']:18} {t['kind']:10} {Path(t['path']).name:40} {t['detail'][:120]}"
                  + (f"  -> {t['action']}" if t["action"] else "") + ("  [NEEDS HUMAN]" if t["needs_human"] else ""))
        print(P.summary_line(res))
        for e in res["errors"]:
            print(f"! {e}", file=sys.stderr)
    return P.HUMAN if res["needs_human"] else 0


def _patrol_cron(roots: list[Path], install: bool) -> int:
    """Cron entries for an outside watcher that survives closed sessions and reboots (opt-in)."""
    import shutil
    marble = shutil.which("marble") or f"{sys.executable} -m marble.cli"
    claude = shutil.which("claude")
    path = ":".join(dict.fromkeys([str(Path(sys.executable).parent)] + ([str(Path(claude).parent)] if claude else [])
                                  + ["/usr/local/bin", "/usr/bin", "/bin"]))
    rs = " ".join(f"--root {shlex.quote(str(r.resolve()))}" for r in roots)
    log = shlex.quote(str(roots[0].resolve() / "patrol.log"))
    body = f"cd {shlex.quote(os.getcwd())} && PATH={path} {marble} patrol {rs} --fix >> {log} 2>&1"
    lines = [f"*/10 * * * * {body}  # marble-patrol", f"@reboot sleep 60 && {body}  # marble-patrol"]
    print("\n".join(lines))
    if not install:
        print("\n(not installed; run `marble patrol --cron install` to add these lines to your crontab)", file=sys.stderr)
        return 0
    cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    keep = [l for l in (cur.stdout.splitlines() if cur.returncode == 0 else []) if "# marble-patrol" not in l]
    new = "\n".join(keep + lines) + "\n"
    r = subprocess.run(["crontab", "-"], input=new, text=True, capture_output=True)
    print("installed" if r.returncode == 0 else f"crontab failed: {r.stderr.strip()}", file=sys.stderr)
    return r.returncode


def cmd_job_start(args) -> int:
    from . import job
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    d = job.start(cmd, name=args.name, root=Path(args.root))
    print(f"job started: {d}\n  log: {d / 'job.log'}\n  the session that started it is woken when it ends; "
          f"watch it with `marble patrol --root {Path(args.root).resolve()} --watch --fix`")
    return 0


def cmd_job_exec(args) -> int:
    from . import job
    return job.execute(Path(args.dir))


def cmd_job_status(args) -> int:
    from . import job
    dirs = [Path(args.dir)] if args.dir else job.find_jobs(Path(args.root))
    for d in dirs:
        s = job.state(d)
        print(f"{d.name:44} {s['state']:9}" + (f" rc={s['rc']}" if "rc" in s else ""))
    return 0


def cmd_status_line(args) -> int:
    """One line for Claude Code's statusLine (no agent is woken): live MARBLE tasks, best vs baseline, spend."""
    from . import progress as PG
    from . import runlock
    from .patrol import find_runs
    roots = [Path(r) for r in (args.root or ["runs"])]
    parts = []
    for r in roots:
        if not r.exists():
            continue
        groups: dict[str, list] = {}
        for d in find_runs(r.resolve()):
            if not (runlock.holder(d, "controller") or runlock.holder(d, "supervisor")):
                continue
            try:
                f = PG.facts(d)
            except Exception:
                continue
            g = PG.name_for(d, r).split("/")[0]
            groups.setdefault(g, []).append((d, f))
        for g, items in groups.items():
            rels = [(f["rel"], PG.name_for(d, r)) for d, f in items if f["rel"] is not None]
            best = max(rels, default=(None, ""))
            spent = sum(f["spent"] for _, f in items)
            budget = sum(f["budget"] for _, f in items)
            mins = max(f["elapsed_h"] for _, f in items) * 60
            b = "" if best[0] is None else f" best {best[0] * 100:+.1f}%" + (f" ({best[1].split('/')[-1]})" if len(items) > 1 else "")
            parts.append(f"{g} {len(items)}▶{b} · ${spent:.1f}/{budget:g} · {int(mins // 60)}h{int(mins % 60):02d}m")
    print("MARBLE " + (" | ".join(parts) if parts else "idle"))
    return 0


def cmd_run_status(args) -> int:
    from .runstate import RunState

    st = RunState(Path(args.run))
    cfg = st.load_config()
    nodes = st.nodes()
    best = st.best()
    print(f"run {Path(args.run).resolve()}  benchmark {cfg.benchmark}")
    from .inspector import IncidentLog

    incs = IncidentLog(Path(args.run)).all()
    from .lessons import open_store
    pool = [l for l in open_store(Path(args.run)).all() if l["status"] not in ("rejected", "observation")]
    own = [l for l in pool if (l.get("origin_tree") or "t0") == getattr(cfg, "tree_id", "t0")]
    nl = f"{len(own)}" + (f" (shared pool {len(pool)})" if getattr(cfg, "lesson_db", None) else "")
    print(f"cost ${st.total_cost():.2f} / ${cfg.budget_usd:.2f}   nodes {len(nodes)}   lessons {nl}"
          f"   incidents {len(incs)}")
    if best:
        print(f"best: node #{best.id} score {best.score if best.score is None else format(best.score, '.6g')}")
    for n in nodes[-args.last:]:
        s = f"{n.score:.6g}" if n.score is not None else "-"
        print(f"  #{n.id:<3} parent {str(n.parent):<4} {n.kind:<8} {n.status:<10} {n.eval_status or '-':<14} "
              f"score {s:<12} {'★' if n.is_best else ('+' if n.improved else '')}  ${n.cost_usd:.2f}")
    stopped = [e for e in st.events() if e["type"] == "run_stopped"]
    if stopped:
        print(f"last stop: {stopped[-1].get('reason')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="marble", description="MARBLE: Monitored Analyze-Refine Budgeted Loop Engine")
    p.add_argument("--version", action="version", version=f"marble {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("bench", help="benchmark adapter tools").add_subparsers(dest="bench_cmd", required=True)

    def common(sp, launch=True):
        sp.add_argument("benchmark", help="path to benchmark.yaml (or its directory)")
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        if launch:
            sp.add_argument("--out", help="output directory (default: runs/<name>-<kind>-<time>)")
            sp.add_argument("--gpus", help="comma-separated GPU ids for slots, or 'none' (default: all detected)")
            sp.add_argument("--cpu-slots", type=int, default=1, help="number of CPU-only slots (default 1)")
            sp.add_argument("--cpus-per-slot", type=int, help="CPUs per slot (default: even split)")
            sp.add_argument("--pin", action="store_true", help="pin each slot to its own CPU range")

    ini = bench.add_parser("init", help="create a benchmark from an existing repo and a goal")
    ini.add_argument("repo", help="the project to improve (snapshotted as the pristine baseline)")
    ini.add_argument("--out", required=True, help="benchmark directory to create")
    ini.add_argument("--goal", required=True, help="the research goal in plain language")
    ini.add_argument("--eval-cmd", required=True, help="command run from the repo root that measures the goal; may use {out}")
    ini.add_argument("--full-cmd", help="optional slower/larger confirmation command (the 'full' mode)")
    g2 = ini.add_argument_group("score")
    g2.add_argument("--score-regex", help="regex with one group around the number, matched in the command's output")
    g2.add_argument("--score-file", help="JSON file the command writes, e.g. {out}/score.json")
    g2.add_argument("--score-key", default="score", help="metric name (and JSON key)")
    g2.add_argument("--direction", required=True, choices=["maximize", "minimize"])
    g2.add_argument("--correctness-key", help="JSON key that must be true (needs --score-file)")
    ini.add_argument("--editable", action="append", required=True, help="glob the agents may change (repeatable)")
    ini.add_argument("--protected", action="append", default=[], help="glob that must never change (repeatable)")
    ini.add_argument("--name")
    ini.add_argument("--timeout", type=float, default=600.0)
    ini.add_argument("--full-timeout", type=float)
    ini.add_argument("--repeats", type=int, default=3)
    ini.add_argument("--min-rel-improvement", type=float, default=0.02)
    ini.add_argument("--gpu", type=int, default=0, help="GPUs per evaluation")
    ini.add_argument("--cpu", type=int, default=1, help="CPUs per evaluation")
    ini.add_argument("--env", action="append", default=[], help="KEY=VALUE for the evaluation (repeatable)")
    ini.add_argument("--max-mb", type=float, default=500.0)
    ini.add_argument("--force", action="store_true")
    hy = ini.add_argument_group("hypothesis goal (docs/DESIGN-hypothesis.md)")
    hy.add_argument("--hypothesis", help="the claim to test, e.g. \"label supervision improves nDCG because of the labels\"")
    hy.add_argument("--mechanism", action="append", default=[], help="glob where the mechanism lives (repeatable)")
    hy.add_argument("--ablation-env", action="append", default=[],
                    help="KEY=VALUE that turns the mechanism off, read by protected code (repeatable)")
    hy.add_argument("--ablation-mode", help="eval mode to use for the ablated evaluation (default: the same mode)")
    hy.add_argument("--delta", type=float, help="minimum relative score the mechanism must be worth, e.g. 0.01")
    hy.add_argument("--scaffold", choices=["protected", "open"], default="protected",
                    help="protected (default): only the mechanism is editable")
    hy.add_argument("--scaffold-consent", help="required with --scaffold open: why gains unrelated to the mechanism are acceptable")
    ini.set_defaults(func=cmd_bench_init)

    v = bench.add_parser("validate", help="check benchmark.yaml against the repo")
    v.add_argument("--probe", action="store_true",
                   help="also check that the evaluation reads the editable files (runs up to 4 evaluations)")
    common(v, launch=False)
    v.add_argument("--candidate", help="also check that a candidate dir only changes editable files")
    v.set_defaults(func=cmd_validate)

    e = bench.add_parser("eval", help="evaluate the baseline or a candidate")
    common(e)
    e.add_argument("--mode", help="eval mode (default: the spec's default_mode)")
    e.add_argument("--candidate", help="directory with a modified copy of the repo")
    e.add_argument("--repeats", type=int, help="number of runs (default: noise.repeats)")
    e.add_argument("--keep-workdir", action="store_true", help="keep clean-room copies for debugging")
    e.set_defaults(func=cmd_eval)

    c = bench.add_parser("calibrate", help="measure baseline duration and score noise")
    common(c)
    c.add_argument("--mode", action="append", help="mode(s) to calibrate (repeatable; default: default_mode)")
    c.add_argument("--repeats", type=int, default=3)
    c.set_defaults(func=cmd_calibrate)

    mcp = sub.add_parser("mcp", help="run the MARBLE MCP server on stdio (used by the Claude Code plugin)")
    mcp.add_argument("--runs-root", default=os.environ.get("MARBLE_RUNS_ROOT", "runs"))
    mcp.set_defaults(func=lambda a: __import__("marble.mcp_server", fromlist=["serve"]).serve(Path(a.runs_root)))

    hk = sub.add_parser("hook", help="Claude Code hook handlers (used by the plugin)")
    hk.add_argument("name", choices=["session-start", "guard-runs", "guard", "stop-check", "subagent-stop-check",
                                     "guard-detach"])
    hk.set_defaults(func=lambda a: __import__("marble.hooks", fromlist=["main"]).main([a.name]))

    rpl = sub.add_parser("replay", help="record/replay agent behaviour for deterministic tests").add_subparsers(
        dest="replay_cmd", required=True)
    rex = rpl.add_parser("export", help="export a finished run's agent calls + code changes as a replay fixture")
    rex.add_argument("run")
    rex.add_argument("out")
    rex.set_defaults(func=lambda a: print(json.dumps(__import__("marble.replay", fromlist=["export"]).export(
        Path(a.run), Path(a.out)), indent=2)) or 0)

    cp = sub.add_parser("campaign", help="several search trees in parallel sharing one lesson pool").add_subparsers(
        dest="campaign_cmd", required=True)
    cs = cp.add_parser("start", help="create and launch a campaign")
    cs.add_argument("benchmark")
    cs.add_argument("--out", required=True)
    cs.add_argument("--trees", type=int, default=2)
    cs.add_argument("--gpus", help="GPU ids to use (one per tree); default: all detected")
    cs.add_argument("--cpus-per-tree", type=int, help="CPU benchmarks: pinned CPUs per tree")
    cs.add_argument("--budget-usd", type=float, default=20.0, help="total budget, split evenly across trees")
    cs.add_argument("--hours", type=float, default=2.0)
    cs.add_argument("--max-iters", type=int, default=20, help="per tree")
    cs.add_argument("--sharing", choices=["shared", "isolated", "debug_only"], default="shared")
    cs.add_argument("--inspector", choices=["llm", "rule", "off"], default="llm")
    cs.add_argument("--goal")
    cs.add_argument("--constraint", action="append")
    cs.add_argument("--target", type=float)
    cs.add_argument("--wait", action="store_true", help="block until all trees stop, then print the report")
    cs.set_defaults(func=cmd_campaign_start)
    for name, fn, hlp in (("status", cmd_campaign_status, "per-tree status, best overall, lesson pool"),
                          ("stop", cmd_campaign_stop, "stop all trees after their current iteration"),
                          ("report", cmd_campaign_report, "rebuild per-tree and campaign reports")):
        x = cp.add_parser(name, help=hlp)
        x.add_argument("campaign")
        x.set_defaults(func=fn)

    ex = sub.add_parser("experiment", help="ablations: (benchmark x variant x seed) run matrices").add_subparsers(
        dest="exp_cmd", required=True)
    er = ex.add_parser("run", help="run an experiment matrix in parallel on the slots")
    er.add_argument("experiment", help="experiment.yaml")
    er.add_argument("--out", required=True)
    er.add_argument("--dry-run", action="store_true", help="print the matrix and the worst-case cost, run nothing")
    er.set_defaults(func=cmd_experiment_run)
    erp = ex.add_parser("report", help="aggregate results of an experiment directory")
    erp.add_argument("out")
    erp.set_defaults(func=cmd_experiment_report)

    sl = sub.add_parser("status", help="one-line summary of live MARBLE tasks (for Claude Code's statusLine)")
    sl.add_argument("--line", action="store_true", help="one line (the only format for now)")
    sl.add_argument("--root", action="append")
    sl.set_defaults(func=cmd_status_line)

    jb = sub.add_parser("job", help="tracked long jobs: exit code + log recorded, the session is woken at the end"
                        ).add_subparsers(dest="job_cmd", required=True)
    js = jb.add_parser("start", help="start a command as a tracked job and return at once")
    js.add_argument("--name")
    js.add_argument("--root", default="runs")
    js.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <command> [args...]")
    js.set_defaults(func=cmd_job_start)
    jx = jb.add_parser("_exec")
    jx.add_argument("dir")
    jx.set_defaults(func=cmd_job_exec)
    jt = jb.add_parser("status")
    jt.add_argument("dir", nargs="?")
    jt.add_argument("--root", default="runs")
    jt.set_defaults(func=cmd_job_status)

    pt = sub.add_parser("patrol", help="watch all MARBLE tasks from outside and unblock stalls")
    pt.add_argument("--root", action="append", help="directory to watch (repeatable; default runs)")
    pt.add_argument("--fix", action="store_true", help="apply the remedies (restart, kill stalled/leftover)")
    pt.add_argument("--watch", action="store_true",
                    help="repeat; exit 0 when nothing is active, 3 when a human is needed (run it as a tracked "
                         "foreground/background job, never detached)")
    pt.add_argument("--interval", type=float, default=300)
    pt.add_argument("--max-hours", type=float)
    pt.add_argument("--wake-on", help="progress events that end the watch with exit 5 (default first,best,degrading,"
                    "stopped; also confirmed, budget, heartbeat=60m; 'none' to report only end states)")
    pt.add_argument("--min-interval", default="15m", help="least time between progress exits for non-urgent events")
    pt.add_argument("--recent-hours", type=float, default=24, help="ignore unfinished runs older than this")
    pt.add_argument("--all", action="store_true", help="also list finished tasks")
    pt.add_argument("--ack", nargs="+", metavar="DIR", help="acknowledge needs-human tasks (until new activity)")
    pt.add_argument("--cron", nargs="?", const="show", choices=["show", "install"],
                    help="print (or install, with your consent) cron entries for an outside watcher")
    pt.add_argument("--note")
    pt.add_argument("--json", action="store_true")
    pt.set_defaults(func=cmd_patrol)

    pr = sub.add_parser("prices", help="unit prices (tokens, machine hours) for cost estimates").add_subparsers(
        dest="prices_cmd", required=True)
    pd_ = pr.add_parser("discover", help="find unit prices automatically; list what must be asked")
    pd_.add_argument("--runs-root", default="runs")
    pd_.add_argument("--no-aws", action="store_true", help="do not query the AWS Pricing API")
    pd_.add_argument("--json", action="store_true")
    pd_.set_defaults(func=cmd_prices_discover)
    pr.add_parser("show").set_defaults(func=cmd_prices_show)
    ps = pr.add_parser("set", help="set a unit price / answer a question (source: user)")
    ps.add_argument("key")
    ps.add_argument("value")
    ps.add_argument("--note")
    ps.set_defaults(func=cmd_prices_set)

    rsh = sub.add_parser("research", help="research layer: analyse what runs found").add_subparsers(
        dest="research_cmd", required=True)
    ab = rsh.add_parser("ablate", help="which changes in a run's best solution matter, and how much")
    ab.add_argument("run")
    ab.add_argument("--granularity", choices=["step", "hunk"], default="step")
    ab.add_argument("--repeats", type=int, default=3)
    ab.add_argument("--mode", help="eval mode (default: the benchmark's default)")
    ab.add_argument("--out")
    ab.add_argument("--gpus", help="comma-separated GPU ids, or 'none'")
    ab.add_argument("--cpu-slots", type=int, default=1)
    ab.add_argument("--cpus-per-slot", type=int)
    ab.add_argument("--pin", action="store_true")
    ab.set_defaults(func=cmd_research_ablate)
    rn = rsh.add_parser("new", help="create a research question directory")
    rn.add_argument("dir")
    rn.add_argument("--question", required=True)
    rn.add_argument("--scope")
    rn.add_argument("--budget-usd", type=float)
    rn.set_defaults(func=cmd_research_new)
    rg = rsh.add_parser("register", help="freeze a plan (claims, comparisons, decision rules) before results exist")
    rg.add_argument("dir")
    rg.add_argument("plan")
    rg.add_argument("--post-hoc", action="store_true", help="results already exist: findings are exploratory")
    rg.add_argument("--prereg-ref", help="git commit that contained the plan before the runs started")
    rg.add_argument("--note")
    rg.set_defaults(func=cmd_research_register)
    for name, fn, hlp in (("run", cmd_research_run, "run the plan's experiment spec"),
                          ("analyze", cmd_research_analyze, "deterministic analysis -> findings with verdicts")):
        sp = rsh.add_parser(name, help=hlp)
        sp.add_argument("dir")
        sp.add_argument("experiment")
        sp.set_defaults(func=fn)
    for name, fn in (("report", cmd_research_report), ("status", cmd_research_status)):
        sp = rsh.add_parser(name)
        sp.add_argument("dir")
        sp.set_defaults(func=fn)
    fr = rsh.add_parser("from-run", help="propose the pre-registered paired test (verdict) for a hypothesis run")
    fr.add_argument("run")
    fr.add_argument("--dir", help="research directory (default research/<run name>)")
    fr.add_argument("--seeds", type=int, help="seeds per arm (default: from the run's noise and delta)")
    fr.add_argument("--alpha", type=float, default=0.05)
    fr.set_defaults(func=cmd_research_from_run)
    px = rsh.add_parser("_paired")
    px.add_argument("dir")
    px.add_argument("experiment")
    px.set_defaults(func=cmd_research_paired_exec)
    sc = rsh.add_parser("scope", help="set the benchmark allowlist, budget and approval threshold")
    sc.add_argument("dir")
    sc.add_argument("--benchmarks", help="comma-separated benchmark directories the Director may use")
    sc.add_argument("--budget-usd", type=float)
    sc.add_argument("--approve-below-usd", type=float)
    sc.add_argument("--scope")
    sc.set_defaults(func=cmd_research_scope)
    di = rsh.add_parser("direct", help="Research Director: assess and propose experiments (needs approval)")
    di.add_argument("dir")
    di.add_argument("--note", help="guidance for the Director")
    di.set_defaults(func=cmd_research_direct)
    pp = rsh.add_parser("proposals", help="list the Director's proposals")
    pp.add_argument("dir")
    pp.set_defaults(func=cmd_research_proposals)
    apv = rsh.add_parser("approve", help="approve a proposal: register (pre-register) its plan")
    apv.add_argument("dir")
    apv.add_argument("proposal")
    apv.add_argument("--run", action="store_true", help="also run the experiment now")
    apv.set_defaults(func=cmd_research_approve)
    it = rsh.add_parser("interpret", help="Director's reading of an analysed experiment (numbers are checked)")
    it.add_argument("dir")
    it.add_argument("experiment")
    it.set_defaults(func=cmd_research_interpret)
    dv = rsh.add_parser("deviate", help="record a deviation from a registered plan")
    dv.add_argument("dir")
    dv.add_argument("experiment")
    dv.add_argument("text")
    dv.set_defaults(func=cmd_research_deviate)

    run = sub.add_parser("run", help="automated research runs").add_subparsers(dest="run_cmd", required=True)

    def slots(sp):
        sp.add_argument("--gpus", help="comma-separated GPU ids for slots, or 'none' (default: all detected)")
        sp.add_argument("--cpu-slots", type=int, default=1)
        sp.add_argument("--cpus-per-slot", type=int)
        sp.add_argument("--pin", action="store_true")

    def goal_opts(sp):
        sp.add_argument("--goal", help="the research goal in plain language (shown to every agent)")
        sp.add_argument("--constraint", action="append", help="hard requirement, e.g. 'no new dependencies' (repeatable)")
        sp.add_argument("--target", type=float, help="stop when the best score reaches this value")

    def sup_opts(sp):
        sp.add_argument("--max-restarts", type=int, default=3)
        sp.add_argument("--heartbeat-stale-s", type=float, default=120.0)
        sp.add_argument("--progress-stale-s", type=float, default=3 * 3600.0)

    rs = run.add_parser("start", help="start a greedy analyze-refine run")
    rs.add_argument("benchmark")
    rs.add_argument("--out", help="run directory (default: runs/<name>-run-<time>)")
    rs.add_argument("--budget-usd", type=float, default=20.0)
    rs.add_argument("--hours", type=float, default=2.0)
    rs.add_argument("--max-iters", type=int, default=20)
    rs.add_argument("--max-no-improve", type=int, default=6)
    rs.add_argument("--repeats", type=int, help="eval repeats per candidate (default: noise.repeats)")
    rs.add_argument("--debug-attempts", type=int, default=3)
    rs.add_argument("--mode", help="eval mode for candidates (default: the spec's default_mode)")
    rs.add_argument("--no-analyze", action="store_true", help="skip the benchmark's analyze tools")
    rs.add_argument("--model", action="append", help="role=model-id override (repeatable)")
    rs.add_argument("--inspector", choices=["llm", "rule", "off"], default="llm", help="job watchdog investigations")
    rs.add_argument("--supervise", action="store_true", help="run under the supervisor (restarts on crash/hang)")
    rs.add_argument("--resources", help="resources.yaml from `marble run plan` (slots, budget, models, run settings)")
    goal_opts(rs)
    sup_opts(rs)
    slots(rs)
    rs.set_defaults(func=cmd_run_start)

    rp = run.add_parser("plan", help="probe hardware, calibrate, and propose resources.yaml + resource_plan.md")
    rp.add_argument("--no-probe", action="store_true", help="skip the evaluation sensitivity probe")
    rp.add_argument("benchmark")
    rp.add_argument("--out", help="plan directory (default: runs/<name>-plan-<time>)")
    rp.add_argument("--hours", type=float, default=2.0)
    rp.add_argument("--budget-usd", type=float, default=20.0)
    rp.add_argument("--repeats", type=int, default=2, help="baseline calibration repeats")
    rp.add_argument("--no-analyze", action="store_true", help="do not time the analyze tools")
    rp.add_argument("--runs-root", default="runs", help="earlier runs used for cost estimates")
    goal_opts(rp)
    slots(rp)
    rp.set_defaults(func=cmd_run_plan)

    rr = run.add_parser("resume", help="continue a stopped run (same config)")
    rr.add_argument("run")
    rr.add_argument("--resources", help="resources.yaml with the slots to use")
    rr.add_argument("--budget-usd", type=float, help="new total budget (default: unchanged)")
    rr.add_argument("--max-iters", type=int, help="new total iteration limit")
    rr.add_argument("--hours", type=float, help="wall-clock limit for this session")
    rr.add_argument("--max-no-improve", type=int)
    slots(rr)
    rr.set_defaults(func=cmd_run_resume)

    sv = run.add_parser("supervise", help="(re)start a run's controller and restart it on crash/hang")
    sv.add_argument("run")
    sv.add_argument("--resources", help="resources.yaml with the slots to use")
    sup_opts(sv)
    slots(sv)
    sv.set_defaults(func=cmd_run_supervise)

    rpt = run.add_parser("report", help="(re)build report.md from the run's state")
    rpt.add_argument("run")
    rpt.add_argument("--quiet", action="store_true", help="only print the path")
    rpt.set_defaults(func=cmd_run_report)

    rc = run.add_parser("control", help="stop / pause / resume a running controller, or pin a note for the planner")
    rc.add_argument("run")
    g = rc.add_mutually_exclusive_group()
    g.add_argument("--stop", action="store_true", help="stop after the current iteration")
    g.add_argument("--pause", action="store_true")
    g.add_argument("--resume", action="store_true")
    rc.add_argument("--note", help="hint added to every planner prompt")
    rc.add_argument("--clear-notes", action="store_true")
    rc.set_defaults(func=cmd_run_control)

    rt = run.add_parser("status", help="show a run's nodes and spend")
    rt.add_argument("run")
    rt.add_argument("--last", type=int, default=30)
    rt.set_defaults(func=cmd_run_status)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .research import ResearchError
    from .runlock import RunLocked
    try:
        return args.func(args)
    except ResearchError as e:   # research-layer integrity errors are user-facing messages, not crashes
        print(f"✗ {e}", file=sys.stderr)
        return 2
    except RunLocked as e:       # a second controller would corrupt the run's search
        print(f"✗ {e}", file=sys.stderr)
        return 75
    except SpecError as e:
        print(f"✗ invalid benchmark: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
