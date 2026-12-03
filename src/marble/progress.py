"""Progress reporting while runs are healthy (GitHub issue #1): the session that launched a run or campaign is woken
on intermediate progress, not only on end states, so good (or degrading) news is not silent for hours.

Events per run (each reported once; `<run>/progress_reported.json` remembers what was reported):
  first      the first *measured* candidate (proves the candidate path works, not just the baseline)  [urgent]
  best       a new best                                                                          [rate-limited]
  confirmed  a best confirmed by its confirmation evaluation (confirm_mode)                       [urgent]
  budget     crossing 50 % / 90 % of the $ or wall-clock budget                                  [rate-limited]
  degrading  the last 3 evaluated candidates all failed (failed / timeout / invalid output)       [urgent]
  stopped    a run (e.g. one campaign tree) stopped while other tasks are still active            [urgent]
  heartbeat  a digest at least every N minutes, even without news (opt-in)
Urgent events are reported at once; rate-limited ones wait until `min_interval` has passed since the last progress
report for the root (`<root>/.marble-progress.json`), and are coalesced into one digest.

Used by `marble patrol --watch --wake-on ...` (exit code 5 = progress, digest on stdout), by the supervisor for the
optional out-of-session progress wake (MARBLE_WAKE_PROGRESS=fresh at launch: a fresh background session, at most
hourly, only first/confirmed/degrading, and only while no watcher covers the run), and by `marble status --line`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

KINDS = ("first", "best", "confirmed", "budget", "degrading", "stopped", "heartbeat")
URGENT = {"first", "confirmed", "degrading", "stopped"}
DEFAULT_WAKE_ON = ("first", "best", "degrading", "stopped")
FAILED = {"failed", "timeout", "invalid_output", "cancelled"}


def _rel(direction: str, base: float | None, best: float | None) -> float | None:
    if base in (None, 0) or best is None:
        return None
    return (best - base) / abs(base) if direction == "maximize" else (base - best) / abs(base)


def facts(run_dir: Path) -> dict:
    """Current progress facts of one run, from its files (read-only)."""
    from .runstate import RunState
    run_dir = Path(run_dir)
    st = RunState(run_dir)
    cfg = st.load_config()
    nodes = st.nodes()
    ev = st.events()
    try:
        from .spec import load_spec
        spec = load_spec(cfg.benchmark)
        direction, key = spec.score.direction, spec.score.key
    except Exception:
        spec, direction, key = None, "maximize", "score"
    root = nodes[0] if nodes else None
    best = st.best()
    cands = [n for n in nodes[1:] if n.finished]
    measured = [n for n in cands if n.status == "evaluated" and n.eval_status == "ok"]
    t0 = ev[0]["t"] if ev else time.time()
    hyp = getattr(spec, "hypothesis", None)
    open_b = st.open_best()
    stopped = next((e.get("reason") for e in reversed(ev) if e.get("type") == "run_stopped"), None)
    return {"dir": str(run_dir), "direction": direction, "key": key, "baseline": root.score if root else None,
            "best": best.score if best else None, "best_node": best.id if best else None,
            "rel": _rel(direction, root.score if root else None, best.score if best else None),
            "attempted": len(cands), "measured": len(measured), "first": measured[0].id if measured else None,
            "bests": [(e["node"], e.get("score")) for e in ev if e.get("type") == "new_best" and root
                      and e.get("node") != root.id],
            "confirmed": [n.id for n in nodes[1:] if n.full_status == "ok" and n.full_score is not None],
            "spent": st.total_cost(), "budget": cfg.budget_usd, "elapsed_h": (time.time() - t0) / 3600,
            "wall_h": cfg.wall_hours, "evaluated": [(n.id, n.eval_status) for n in cands if n.eval_status],
            "stopped": stopped, "hypothesis": hyp is not None,
            "best_delta": best.attr_delta if best else None,
            "deltas": {n.id: n.attr_delta for n in nodes if n.attr_delta is not None},
            "open_rel": _rel(direction, root.score if root else None, open_b.score) if (open_b and hyp is not None
                        and (not best or open_b.id != best.id)) else None}


def events(f: dict, name: str) -> list[dict]:
    """All progress events of one run (keys are stable; already-reported ones are filtered by the caller)."""
    out = []
    pct = lambda r: "?" if r is None else f"{r * 100:+.1f}%"
    if f["first"] is not None:
        out.append({"kind": "first", "key": f"first|{f['first']}",
                    "text": f"{name}: first measured candidate (node #{f['first']}): the candidate path works"})
    for node, score in f["bests"]:
        d = f.get("deltas", {}).get(node)
        out.append({"kind": "best", "key": f"best|{node}",
                    "text": f"{name}: new best node #{node} {f['key']}={score:.6g} "
                            f"({pct(_rel(f['direction'], f['baseline'], score))} vs baseline)"
                            + (f"; the mechanism is worth {d:+.1%} in it" if d is not None else "")})
    for node in f["confirmed"]:
        out.append({"kind": "confirmed", "key": f"confirmed|{node}",
                    "text": f"{name}: best node #{node} confirmed by its confirmation evaluation"})
    for label, used, total in (("$", f["spent"], f["budget"]), ("wall-clock", f["elapsed_h"], f["wall_h"])):
        if total:
            for th in (0.5, 0.9):
                if used / total >= th:
                    out.append({"kind": "budget", "key": f"budget|{label}|{th}",
                                "text": f"{name}: {int(th * 100)}% of the {label} budget used "
                                        f"({used:.2f} of {total:g}{' h' if label != '$' else ''})"})
    ev = f["evaluated"]
    if len(ev) >= 3 and all(s in FAILED for _, s in ev[-3:]):
        out.append({"kind": "degrading", "key": f"degrading|{ev[-1][0]}",
                    "text": f"{name}: the last 3 evaluated candidates failed ({', '.join(s for _, s in ev[-3:])})"})
    if f["stopped"]:
        out.append({"kind": "stopped", "key": f"stopped|{f['stopped'][:80]}", "text": f"{name}: stopped: {f['stopped']}"})
    return out


def line(f: dict, name: str) -> str:
    pct = "" if f["rel"] is None else f" best {f['rel'] * 100:+.1f}%"
    if f.get("hypothesis"):
        pct = (" goal best: none attributed yet" if f["best_delta"] is None else
               f" goal best {f['rel'] * 100:+.1f}% (mechanism {f['best_delta'] * 100:+.1f}%)") + (
            f"; open board {f['open_rel'] * 100:+.1f}% (does not count)" if f.get("open_rel") is not None else "")
    return (f"{name}:{pct} ({f['measured']}/{f['attempted']} measured) · ${f['spent']:.2f}/{f['budget']:g} · "
            f"{f['elapsed_h'] * 60:.0f} min" + (" · stopped" if f["stopped"] else ""))


def _reported(run_dir: Path) -> set[str]:
    p = Path(run_dir) / "progress_reported.json"
    try:
        return set(json.loads(p.read_text()))
    except (OSError, json.JSONDecodeError):
        return set()


def mark(run_dir: Path, keys: list[str]) -> None:
    p = Path(run_dir) / "progress_reported.json"
    p.write_text(json.dumps(sorted(_reported(run_dir) | set(keys))))


def _root_state(root: Path) -> dict:
    p = Path(root) / ".marble-progress.json"
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def collect(runs: list[tuple[Path, str]], *, kinds: set[str], min_interval_s: float, heartbeat_s: float | None,
            root: Path, any_active_other: bool = True) -> tuple[list[dict], str]:
    """Pending progress events to report now (after rate limiting) and the digest text ('' if nothing to report).
    `runs`: (run dir, display name). Does not mark anything: call commit() after the digest was delivered."""
    now = time.time()
    last = float(_root_state(root).get("last", 0))
    pending, lines = [], []
    for d, name in runs:
        try:
            f = facts(d)
        except Exception:
            continue
        lines.append(line(f, name))
        done = _reported(d)
        for e in events(f, name):
            if e["kind"] not in kinds or e["key"] in done:
                continue
            if e["kind"] == "stopped" and not any_active_other:
                continue                    # the end of everything is reported by the normal exit 0
            pending.append({**e, "dir": str(d)})
    urgent = [e for e in pending if e["kind"] in URGENT]
    due = now - last >= min_interval_s
    report = pending if (urgent or due) else []
    if not report and heartbeat_s and "heartbeat" in kinds and now - last >= heartbeat_s and lines:
        report = [{"kind": "heartbeat", "key": f"heartbeat|{int(now)}", "text": "heartbeat (no news)", "dir": ""}]
    if not report:
        return [], ""
    only_hb = all(e["kind"] == "heartbeat" for e in report)
    digest = ("MARBLE progress (heartbeat, no news):\n" if only_hb else "MARBLE progress:\n") + "\n".join(f"- {e['text']}" for e in report if e["kind"] != "heartbeat") + (
        "\n" if any(e["kind"] != "heartbeat" for e in report) else "") + "Status:\n" + "\n".join(f"  {l}" for l in lines)
    return report, digest


def commit(report: list[dict], root: Path) -> None:
    by: dict[str, list[str]] = {}
    for e in report:
        if e.get("dir"):
            by.setdefault(e["dir"], []).append(e["key"])
    for d, keys in by.items():
        mark(Path(d), keys)
    p = Path(root) / ".marble-progress.json"
    p.write_text(json.dumps({"last": time.time()}))


def name_for(run_dir: Path, root: Path) -> str:
    try:
        rel = Path(run_dir).resolve().relative_to(Path(root).resolve())
        parts = [x for x in rel.parts if x not in ("trees", "runs")]
        return "/".join(parts) or Path(run_dir).name
    except ValueError:
        return Path(run_dir).name


def parse_wake_on(spec: str | None) -> tuple[set[str], float | None]:
    """'first,best,heartbeat=60m' -> ({'first','best','heartbeat'}, 3600). 'none' -> (set(), None)."""
    if spec is None:
        return set(DEFAULT_WAKE_ON), None
    kinds, hb = set(), None
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        if part == "none":
            return set(), None
        if part.startswith("heartbeat"):
            kinds.add("heartbeat")
            val = part.split("=", 1)[1] if "=" in part else "60m"
            hb = _dur(val)
        elif part in KINDS:
            kinds.add(part)
        else:
            raise ValueError(f"unknown --wake-on event {part!r} (choose from {', '.join(KINDS)})")
    return kinds, hb


def _dur(s: str) -> float:
    s = s.strip()
    mult = {"s": 1, "m": 60, "h": 3600}.get(s[-1:], None)
    return float(s[:-1]) * mult if mult else float(s)


# --------------------------------------------------------------------------- out-of-session progress (supervisor)

OOS_KINDS = {"first", "confirmed", "degrading"}
OOS_MIN_INTERVAL_S = 3600


def maybe_wake_out_of_session(run_dir: Path) -> dict | None:
    """Optional (MARBLE_WAKE_PROGRESS=fresh recorded at launch): wake a FRESH background session on first /
    confirmed / degrading, at most hourly per owner, and only while no watcher covers the run (the watcher would
    already report it)."""
    from . import wake
    from .patrol import live_watchers
    run_dir = Path(run_dir).resolve()
    where = wake.owner(run_dir)
    try:
        rec = json.loads((where / "session.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if rec.get("progress") != "fresh":
        return None
    roots = [r for w in live_watchers() for r in w.get("roots", [])]
    if any((str(run_dir) + "/").startswith(r.rstrip("/") + "/") for r in roots):
        return None
    st = _root_state(where)
    if time.time() - float(st.get("oos_last", 0)) < OOS_MIN_INTERVAL_S:
        return None
    f = facts(run_dir)
    name = name_for(run_dir, where.parent)
    done = _reported(run_dir)
    new = [e for e in events(f, name) if e["kind"] in OOS_KINDS and f"oos|{e['key']}" not in done]
    if not new:
        return None
    detail = "\n".join(e["text"] for e in new) + "\n" + line(f, name)
    r = wake.notify(run_dir, "progress", detail, key=f"progress|{run_dir}|{'|'.join(e['key'] for e in new)}",
                    mode="fresh", inline_retries=False)
    mark(run_dir, [f"oos|{e['key']}" for e in new])
    (where / ".marble-progress.json").write_text(json.dumps({**st, "oos_last": time.time()}))
    return r
