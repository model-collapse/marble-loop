"""Research layer R2 (docs/DESIGN-research.md): questions -> claims -> pre-registered experiments -> evidence
-> findings, with deterministic statistics (marble.stats). No LLM calls.

Layout of a research directory:
  research.json                 question, scope, budget, created
  research.sqlite               claims, experiments, evidence, findings, deviations
  experiments/<id>/plan.yaml    the frozen plan (sha256 recorded at registration; analysis refuses if it changed)
  report.md                     written by `report`

plan.yaml:
  id: exploit-confirm
  question_part: "which default policy at ~20 iterations"      # optional
  experiment: experiments/ablation-exploit.yaml                 # marble experiment spec (for `run`), optional
  sources:                                                      # experiment result directories to analyse
    - {dir: runs/ablation-exploit}
    - {dir: runs/ablation-long, prefix: "long.", historical: true}   # prefix renames its variants
  claims:
    - id: C1
      text: "exploit is not worse than greedy by more than 0.3 log after 10 candidates"
      compare: {a: exploit, b: long.greedy, at: 10}             # at: end | 5 | 10 | 25
      rule: {type: threshold, fail_below: -0.3}                 # | superiority | noninferiority (see stats)
  alpha: 0.05
  pilot: [{dir: runs/ablation-long}]                            # optional: rows used for the power estimate
  seeds_per_cell: 4                                             # for the power estimate

Integrity rules:
- `register` refuses a plan whose sources already contain results, unless it is marked --post-hoc or a
  --prereg-ref git commit proves the plan was committed before the first run of every source started.
- `analyze` refuses if plan.yaml no longer matches its registered hash (changes = deviations, recorded).
- Verdicts are supported / refuted / inconclusive; Holm correction over the superiority claims of a plan.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from . import stats

SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (id TEXT PRIMARY KEY, text TEXT, status TEXT DEFAULT 'open', created REAL);
CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, plan_sha TEXT, registered REAL, prereg TEXT,
  prereg_ref TEXT, status TEXT, cost_estimate REAL, mde TEXT);
CREATE TABLE IF NOT EXISTS evidence (experiment TEXT, claim TEXT, estimate TEXT, created REAL);
CREATE TABLE IF NOT EXISTS findings (experiment TEXT, claim TEXT, verdict TEXT, explanation TEXT, diff REAL,
  ci_lo REAL, ci_hi REAL, p REAL, p_adj REAL, created REAL, PRIMARY KEY (experiment, claim));
CREATE TABLE IF NOT EXISTS deviations (experiment TEXT, text TEXT, created REAL);
CREATE TABLE IF NOT EXISTS notes (experiment TEXT, role TEXT, text TEXT, unverified TEXT, extra TEXT, created REAL);
"""


class ResearchError(Exception):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Research:
    def __init__(self, d: Path):
        self.dir = Path(d).resolve()
        if not (self.dir / "research.json").exists():
            raise ResearchError(f"{self.dir} is not a research directory (run `marble research new`)")
        self.meta = json.loads((self.dir / "research.json").read_text())
        self.db = sqlite3.connect(self.dir / "research.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ------------------------------------------------------------------ creation
    @staticmethod
    def new(d: Path, question: str, scope: str = "", budget_usd: float | None = None) -> "Research":
        d = Path(d)
        if (d / "research.json").exists():
            raise ResearchError(f"{d} already contains a research question")
        d.mkdir(parents=True, exist_ok=True)
        (d / "research.json").write_text(json.dumps({"question": question, "scope": scope, "budget_usd": budget_usd,
                                                     "created": time.time()}, indent=2))
        return Research(d)

    def set_scope(self, *, benchmarks: list[str] | None = None, budget_usd: float | None = None,
                  approve_below_usd: float | None = None, scope: str | None = None) -> dict:
        if benchmarks is not None:
            self.meta["benchmarks"] = benchmarks
        if budget_usd is not None:
            self.meta["budget_usd"] = budget_usd
        if approve_below_usd is not None:
            self.meta["approve_below_usd"] = approve_below_usd
        if scope is not None:
            self.meta["scope"] = scope
        (self.dir / "research.json").write_text(json.dumps(self.meta, indent=2))
        return self.meta

    def add_note(self, eid: str, role: str, text: str, unverified: list[str] | None = None,
                 extra: dict | None = None) -> None:
        self.db.execute("INSERT INTO notes VALUES (?,?,?,?,?,?)", (eid, role, text, json.dumps(unverified or []),
                                                                    json.dumps(extra or {}), time.time()))
        self.db.commit()

    # ------------------------------------------------------------------ helpers
    def _resolve(self, p: str) -> Path:
        q = Path(p)
        if q.is_absolute():
            return q
        for base in (self.meta.get("root") and Path(self.meta["root"]), Path.cwd(), self.dir):
            if base and (base / q).exists():
                return (base / q).resolve()
        return (Path.cwd() / q).resolve()

    def plan_path(self, eid: str) -> Path:
        return self.dir / "experiments" / eid / "plan.yaml"

    def load_plan(self, eid: str) -> dict:
        return yaml.safe_load(self.plan_path(eid).read_text())

    @staticmethod
    def _first_run_start(src: Path) -> float | None:
        """Earliest event time of any run in an experiment result directory (None = no results)."""
        ts = []
        for ev in sorted((src / "runs").glob("*/events.jsonl")) if (src / "runs").exists() else []:
            with open(ev) as f:
                line = f.readline()
            if line.strip():
                ts.append(json.loads(line)["t"])
        if not ts and (src / "results.json").exists():
            ts.append((src / "results.json").stat().st_mtime)
        return min(ts) if ts else None

    @staticmethod
    def _commit_time(ref: str, path_hint: Path | None = None) -> float:
        cwd = path_hint if path_hint and path_hint.exists() else Path.cwd()
        p = subprocess.run(["git", "show", "-s", "--format=%ct", ref], cwd=cwd, capture_output=True, text=True)
        if p.returncode != 0:
            raise ResearchError(f"--prereg-ref {ref}: not a git commit ({p.stderr.strip()[:200]})")
        return float(p.stdout.strip())

    # ------------------------------------------------------------------ register
    def register(self, plan_file: Path, *, post_hoc: bool = False, prereg_ref: str | None = None,
                 note: str = "") -> dict:
        plan = yaml.safe_load(Path(plan_file).read_text())
        eid = plan.get("id")
        if not eid or not plan.get("claims"):
            raise ResearchError("plan needs an id and at least one claim")
        for c in plan["claims"]:
            if not {"id", "text", "compare", "rule"} <= set(c):
                raise ResearchError(f"claim {c.get('id')}: needs id, text, compare, rule")
            if c["rule"].get("type") not in ("superiority", "noninferiority", "threshold"):
                raise ResearchError(f"claim {c['id']}: unknown rule type {c['rule'].get('type')!r}")
        if self.db.execute("SELECT 1 FROM experiments WHERE id=?", (eid,)).fetchone():
            raise ResearchError(f"experiment {eid} is already registered (plans are immutable; register a new id)")
        # historical controls necessarily exist (and are known) before the plan; only new runs must come later
        new_src = [s for s in plan.get("sources", []) if not s.get("historical")]
        hist = [s["dir"] for s in plan.get("sources", []) if s.get("historical")]
        starts = {s["dir"]: self._first_run_start(self._resolve(s["dir"])) for s in new_src}
        seen = {d: t for d, t in starts.items() if t is not None}
        if post_hoc:
            prereg = "post-hoc"
        elif prereg_ref:
            ct = self._commit_time(prereg_ref, Path(plan_file).resolve().parent)
            late = {d: t for d, t in seen.items() if t < ct}
            if late:
                raise ResearchError(f"--prereg-ref {prereg_ref} is from {time.ctime(ct)}, after runs in "
                                    f"{sorted(late)} started; register as --post-hoc")
            prereg = "pre-registered (git)"
        else:
            if seen:
                raise ResearchError(f"sources already contain results ({sorted(seen)}): this would not be a "
                                    "pre-registration. Use --post-hoc, or --prereg-ref <commit> if the plan was "
                                    "committed before the runs started.")
            prereg = "pre-registered"
        if prereg != "post-hoc" and hist:
            prereg += "; historical controls known in advance"
        # power estimate before spending
        mde_txt, cost = None, None
        if plan.get("pilot") and plan["claims"]:
            prow = self.rows(plan["pilot"])
            c0 = plan["claims"][0]["compare"]
            vs = tuple(sorted({r["variant"] for r in prow}))[:2]
            se = stats.projected_se(prow, vs, int(plan.get("seeds_per_cell", 4)), at=c0.get("at", "end"))
            if se:
                mde_txt = f"MDE ≈ {stats.mde(se, plan.get('alpha', 0.05)):.3f} log (80% power), projected SE {se:.3f}"
        if plan.get("experiment"):
            spec = yaml.safe_load(self._resolve(plan["experiment"]).read_text())
            n = len(spec["benchmarks"]) * len(spec["variants"]) * len(spec.get("seeds", [0]))
            cost = n * float((spec.get("per_run") or {}).get("budget_usd", 0) or 0)
        dest = self.plan_path(eid)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(plan_file, dest)
        now = time.time()
        self.db.execute("INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?)",
                        (eid, _sha(dest), now, prereg, prereg_ref, "registered", cost, mde_txt))
        for c in plan["claims"]:
            self.db.execute("INSERT OR IGNORE INTO claims (id, text, created) VALUES (?,?,?)", (c["id"], c["text"], now))
        if note:
            self.db.execute("INSERT INTO deviations VALUES (?,?,?)", (eid, f"registration note: {note}", now))
        self.db.commit()
        return {"id": eid, "prereg": prereg, "cost_estimate": cost, "mde": mde_txt, "plan_sha": _sha(dest)}

    # ------------------------------------------------------------------ data
    def rows(self, sources: list[dict]) -> list[dict]:
        out = []
        for s in sources:
            d = self._resolve(s["dir"])
            f = d / "results.json"
            if f.exists():
                rs = json.loads(f.read_text())["rows"]
            else:
                from .experiment import results
                rs = results(d)["rows"]
            for r in rs:
                r = dict(r)
                r["variant"] = s.get("prefix", "") + r["variant"]
                r["_source"] = s["dir"]
                out.append(r)
        return out

    def run(self, eid: str) -> int:
        plan = self.load_plan(eid)
        self._check_frozen(eid)
        if plan.get("kind") == "paired_eval":             # the verdict of a hypothesis run (marble.paired)
            out = Path(plan["sources"][0]["dir"])
            if (out / "results.json").exists():
                raise ResearchError(f"{out} already has results")
            from . import job
            d = job.start([sys.executable, "-m", "marble.cli", "research", "_paired", str(self.dir), eid],
                          name=eid, root=out.parent)
            self.db.execute("UPDATE experiments SET status='running' WHERE id=?", (eid,))
            self.db.commit()
            print(f"started the paired test as a tracked job: {d} (results in {out}); the session is woken when it "
                  f"ends; then `marble research analyze {self.dir} {eid}`")
            return 0
        if not plan.get("experiment") or len(plan.get("sources", [])) < 1:
            raise ResearchError("plan has no experiment spec / output source to run")
        out = self._resolve(plan["sources"][0]["dir"])
        if self._first_run_start(out) is not None:
            raise ResearchError(f"{out} already has results")
        cmd = [sys.executable, "-m", "marble.cli", "experiment", "run", str(self._resolve(plan["experiment"])),
               "--out", str(out)]
        # Launched in its own session and NOT waited for (review 2026-12-01: a blocking call inside a Claude Code
        # Bash call was moved to the background or killed, leaving the status 'running' forever). The driver records
        # the session to wake at the end; `marble patrol` watches it; the status is derived from its directory.
        out.mkdir(parents=True, exist_ok=True)
        with open(out.parent / f"{out.name}.driver.out", "ab") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        self.db.execute("UPDATE experiments SET status='running' WHERE id=?", (eid,))
        self.db.commit()
        print(f"started experiment driver pid {p.pid} for {eid} (output {out}); watch it with "
              f"`marble patrol --root {out.parent} --watch --fix`")
        return 0

    def _reconcile(self) -> None:
        """Derive the status of launched experiments from their output directories."""
        from . import runlock
        for e in self.db.execute("SELECT id FROM experiments WHERE status='running'").fetchall():
            try:
                out = self._resolve(self.load_plan(e["id"])["sources"][0]["dir"])
            except (OSError, KeyError, IndexError):
                continue
            res = out / "results.json"
            partial = res.exists() and json.loads(res.read_text()).get("partial")
            if res.exists() and not partial and not runlock.holder(out, "driver"):
                self.db.execute("UPDATE experiments SET status='ran' WHERE id=?", (e["id"],))
            elif not runlock.holder(out, "driver") and (out / "driver.json").exists():
                self.db.execute("UPDATE experiments SET status='driver stopped' WHERE id=?", (e["id"],))
        self.db.commit()

    def _check_frozen(self, eid: str) -> None:
        row = self.db.execute("SELECT plan_sha FROM experiments WHERE id=?", (eid,)).fetchone()
        if row is None:
            raise ResearchError(f"experiment {eid} is not registered")
        if _sha(self.plan_path(eid)) != row["plan_sha"]:
            raise ResearchError(f"plan of {eid} changed after registration; revert it and record the change with "
                                "`marble research deviate` (or register a new experiment)")

    def deviate(self, eid: str, text: str) -> None:
        self.db.execute("INSERT INTO deviations VALUES (?,?,?)", (eid, text, time.time()))
        self.db.commit()

    # ------------------------------------------------------------------ analyze
    def analyze(self, eid: str) -> list[dict]:
        self._check_frozen(eid)
        plan = self.load_plan(eid)
        alpha = float(plan.get("alpha", 0.05))
        rows = self.rows(plan["sources"])
        # freeze the evidence: the rows this analysis used, with their hash (run directories are not versioned)
        data = self.plan_path(eid).parent / "data.json"
        data.write_text(json.dumps(rows, indent=1, default=str))
        self.db.execute("INSERT INTO deviations VALUES (?,?,?)",
                        (eid, f"analysis data snapshot {data.name} sha256 {_sha(data)[:16]} ({len(rows)} runs)", time.time()))
        ests = {}
        for c in plan["claims"]:
            cmp_ = c["compare"]
            ests[c["id"]] = stats.compare(rows, cmp_["a"], cmp_["b"], at=cmp_.get("at", "end"),
                                          stratum=cmp_.get("stratum", "benchmark"), alpha=alpha)
        sup = {c["id"]: (ests[c["id"]] or {}).get("p") for c in plan["claims"] if c["rule"]["type"] == "superiority"}
        p_adj = stats.holm(sup)
        now, out = time.time(), []
        for c in plan["claims"]:
            e = ests[c["id"]]
            v, why = stats.verdict(c["rule"], e, p_adj.get(c["id"]))
            self.db.execute("INSERT INTO evidence VALUES (?,?,?,?)", (eid, c["id"], json.dumps(e), now))
            self.db.execute("INSERT OR REPLACE INTO findings VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (eid, c["id"], v, why, e and e["diff"], e and e["ci"] and e["ci"][0],
                             e and e["ci"] and e["ci"][1], e and e["p"], p_adj.get(c["id"]), now))
            out.append({"claim": c["id"], "text": c["text"], "verdict": v, "why": why, "estimate": e})
        self._update_claims()
        self.db.execute("UPDATE experiments SET status='analyzed' WHERE id=?", (eid,))
        self.db.commit()
        return out

    def _update_claims(self) -> None:
        """A claim's status is the verdict of its most recent pre-registered finding (post-hoc findings only
        set it while no pre-registered evidence exists)."""
        for (cid,) in self.db.execute("SELECT id FROM claims").fetchall():
            fs = self.db.execute("SELECT f.verdict, e.prereg FROM findings f JOIN experiments e ON e.id=f.experiment "
                                 "WHERE f.claim=? ORDER BY f.created", (cid,)).fetchall()
            pre = [f["verdict"] for f in fs if f["prereg"] != "post-hoc"]
            status = pre[-1] if pre else (f"{fs[-1]['verdict']} (post-hoc)" if fs else "open")
            self.db.execute("UPDATE claims SET status=? WHERE id=?", (status, cid))

    # ------------------------------------------------------------------ report
    def status(self) -> dict:
        self._reconcile()
        ex = [dict(r) for r in self.db.execute("SELECT id, prereg, status, cost_estimate, mde FROM experiments ORDER BY registered")]
        cl = [dict(r) for r in self.db.execute("SELECT id, text, status FROM claims ORDER BY created, id")]
        return {"question": self.meta["question"], "experiments": ex, "claims": cl}

    def report(self) -> str:
        st = self.status()
        g = lambda x, f="{:+.3f}": "-" if x is None else f.format(x)
        L = [f"# Research: {st['question']}", "", f"- directory: `{self.dir}`",
             f"- scope: {self.meta.get('scope') or '-'}", "", "## Claims", "",
             "| claim | text | status |", "|---|---|---|"]
        L += [f"| {c['id']} | {c['text']} | **{c['status']}** |" for c in st["claims"]]
        L += ["", "## Findings", "", "| experiment | registration | claim | verdict | effect (log) | 95% CI | p (Holm-adjusted for superiority claims) | why |",
              "|---|---|---|---|---|---|---|---|"]
        for f in self.db.execute("SELECT f.*, e.prereg FROM findings f JOIN experiments e ON e.id=f.experiment "
                                 "ORDER BY e.registered, f.claim"):
            ci = "-" if f["ci_lo"] is None else f"[{f['ci_lo']:+.3f}, {f['ci_hi']:+.3f}]"
            p = g(f["p_adj"] if f["p_adj"] is not None else f["p"], "{:.3g}")
            L.append(f"| {f['experiment']} | {f['prereg']} | {f['claim']} | {f['verdict']} | {g(f['diff'])} | {ci} | {p} | "
                     f"{(f['explanation'] or '').replace('|', '/')} |")
        L += ["", "## Experiments", "", "| id | registration | status | cost estimate | power |", "|---|---|---|---|---|"]
        for e in st["experiments"]:
            L.append(f"| {e['id']} | {e['prereg']} | {e['status']} | {g(e['cost_estimate'], '${:.0f}')} | {e['mde'] or '-'} |")
        devs = self.db.execute("SELECT * FROM deviations ORDER BY created").fetchall()
        if devs:
            L += ["", "## Deviations and notes", ""] + [f"- {d['experiment']}: {d['text']}" for d in devs]
        notes = self.db.execute("SELECT * FROM notes ORDER BY created").fetchall()
        if notes:
            L += ["", "## Interpretations (LLM; the Findings table is authoritative)", ""]
            for n in notes:
                bad = json.loads(n["unverified"] or "[]")
                L.append(f"- **{n['experiment']}** ({n['role']}): {n['text']}"
                         + (f" ⚠ numbers not found in the findings: {', '.join(bad)}" if bad else ""))
        hist = set()
        for e in st["experiments"]:
            for s in self.load_plan(e["id"]).get("sources", []):
                if s.get("historical"):
                    hist.add(f"{e['id']}: {s['dir']}")
        L += ["", "## Limitations", ""]
        if hist:
            L.append("- historical controls (run on another day; model drift is an unmeasured confounder): "
                     + "; ".join(sorted(hist)))
        L.append("- verdicts are three-valued; *inconclusive* means the data cannot decide, not that effects are equal")
        L.append("- post-hoc findings were registered after their results existed and are exploratory")
        text = "\n".join(L) + "\n"
        (self.dir / "report.md").write_text(text)
        return text
