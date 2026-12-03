"""Research layer R3: the Research Director (docs/DESIGN-research.md §4, §8).

The Director is the only LLM in the research layer. It proposes; deterministic code decides what is allowed:
  propose   read the question, claims, findings, corrections and the scope -> new claims + experiment proposals
            (claims with comparisons and pre-registered decision rules, design, smallest effect of interest)
  validate  (no LLM) benchmarks within the scope allowlist, only known RunConfig fields, comparisons refer to
            variants that exist, cost computed from the design and checked against the remaining budget, power
            computed from earlier runs: minimum detectable effect vs. the smallest effect of interest, and the
            number of seeds that would be needed
  approve   (human) registers the plan before any results exist (a pre-registration), optionally runs it
  interpret after `analyze`: a short reading of the findings; numbers it cites that are not in the findings
            are flagged (the deterministic findings are authoritative)
Decisions (DESIGN-research §11): every experiment needs explicit approval by default (approve_below_usd = 0);
the Director may not create benchmarks, only say what a question would need.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml

from . import stats
from .research import Research, ResearchError
from .runstate import RunConfig

FORBIDDEN_FIELDS = {"benchmark", "campaign_dir", "lesson_db", "tree_id", "goal", "constraints", "target"}
RULES = ("superiority", "noninferiority", "threshold")

DIRECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "assessment": {"type": "string", "description": "what is known so far and what is not, citing claim ids"},
        "new_claims": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "text": {"type": "string", "description": "falsifiable statement"}},
            "required": ["id", "text"]}},
        "proposals": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {
            "id": {"type": "string", "description": "short kebab-case id"},
            "rationale": {"type": "string", "description": "value of information: which claim it decides and why "
                                                          "this experiment rather than another"},
            "smallest_effect_of_interest": {"type": "number", "description": "log-scale effect that would change a "
                                                                             "decision (e.g. 0.3 = 1.35x)"},
            "benchmarks": {"type": "array", "items": {"type": "string"}},
            "seeds": {"type": "integer", "minimum": 1},
            "per_run": {"type": "object", "description": "RunConfig fields for every run (budget_usd, max_iterations, ...)"},
            "variants": {"type": "object", "description": "variant name -> RunConfig overrides"},
            "controls": {"type": "array", "items": {"type": "object", "properties": {
                "experiment": {"type": "string"}}, "required": ["experiment"]},
                "description": "earlier experiments reused as historical controls; their variants are referred "
                               "to as '<experiment>.<variant>'"},
            "claims": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "text": {"type": "string"},
                "compare": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                                                             "at": {"type": ["string", "integer"]}},
                            "required": ["a", "b"]},
                "rule": {"type": "object", "properties": {"type": {"type": "string", "enum": list(RULES)},
                                                          "direction": {"type": "string"}, "margin": {"type": "number"},
                                                          "fail_below": {"type": "number"}}, "required": ["type"]}},
                "required": ["id", "text", "compare", "rule"]}},
            "pilot_experiments": {"type": "array", "items": {"type": "string"},
                                  "description": "earlier experiments whose run-to-run spread predicts this one"}},
            "required": ["id", "rationale", "smallest_effect_of_interest", "benchmarks", "seeds", "per_run",
                         "variants", "claims"]}},
        "needs": {"type": "array", "items": {"type": "string"},
                  "description": "things the question needs that you may not create (e.g. a new benchmark)"},
        "stop": {"type": "boolean", "description": "true if no experiment is worth its cost now"},
        "stop_reason": {"type": "string"},
    },
    "required": ["assessment", "proposals", "stop"],
}

INTERPRET_SCHEMA = {
    "type": "object",
    "properties": {
        "interpretation": {"type": "string", "description": "3-6 sentences; do not introduce numbers that are not "
                                                            "in the findings"},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "next_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["interpretation"],
}

SYSTEM = """You are the Research Director of MARBLE, an automated code-optimisation system. You design and read
experiments; you never run them yourself and never change numbers. A human approves every experiment before
money is spent, and deterministic code computes all statistics. Be economical: each run costs real money, and an
underpowered experiment that ends 'inconclusive' wastes it. Prefer the smallest experiment that can decide a
claim, reuse earlier runs as controls when they are comparable (say why), and say so when nothing is worth
running. Verdicts are supported / refuted / inconclusive."""


def runconfig_doc() -> str:
    """RunConfig fields with defaults and the inline comments from the source (the variant vocabulary)."""
    src = Path(__file__).with_name("runstate.py").read_text()
    m = re.search(r"class RunConfig:(.*?)\n    def ", src, re.S)
    out = []
    for line in (m.group(1) if m else "").splitlines():
        mm = re.match(r"\s{4}(\w+):\s*([^=]+?)\s*=\s*(.+?)(?:\s+#\s*(.*))?$", line)
        if mm and mm.group(1) not in FORBIDDEN_FIELDS and "default_factory" not in mm.group(3):
            out.append(f"- {mm.group(1)} = {mm.group(3).strip()}" + (f"  # {mm.group(4)}" if mm.group(4) else ""))
    return "\n".join(out)


def _bench_doc(paths: list[str], r: Research) -> str:
    out = []
    for p in paths:
        d = r._resolve(p)
        try:
            raw = yaml.safe_load((d / "benchmark.yaml").read_text())
            desc = " ".join(str(raw.get("description", "")).split())[:200]
            out.append(f"- {p}: {raw.get('name', d.name)} ({raw['score']['key']}, {raw['score']['direction']}) {desc}")
        except Exception:
            out.append(f"- {p}")
    return "\n".join(out) or "(no benchmarks in scope: set them with `marble research scope`)"


class Director:
    def __init__(self, research: Research, agent_fn=None, model: str = "us.anthropic.claude-opus-5-5",
                 budget_per_call: float = 1.5):
        self.r = research
        self.model, self.budget_per_call = model, budget_per_call
        if agent_fn is None:
            from .search import _agent_fn
            agent_fn = _agent_fn()
        self.agent_fn = agent_fn
        self.dir = self.r.dir / "proposals"

    # ------------------------------------------------------------------ budget
    def spent(self) -> float:
        """Spend of this research question: actual cost of experiments registered under it (post-hoc
        re-analyses of earlier work do not count); the estimate while an experiment has not been analysed."""
        from . import prices as P
        pdata = P.load()
        total = 0.0
        for e in self.r.db.execute("SELECT id, prereg, status, cost_estimate FROM experiments"):
            if e["prereg"] == "post-hoc":
                continue
            data = self.r.plan_path(e["id"]).parent / "data.json"
            plan = self.r.load_plan(e["id"])
            new = {s["dir"] for s in plan.get("sources", []) if not s.get("historical")}
            if data.exists():
                total += sum(x.get("cost_usd") or 0 for x in json.loads(data.read_text()) if x.get("_source") in new)
            else:
                total += e["cost_estimate"] or 0
            if P.counts(pdata):                    # the user counts machine time toward budgets
                for d in new:
                    c = P.actual_compute_usd(self.r._resolve(d), pdata)
                    total += c or 0
        return total

    def remaining(self) -> float | None:
        b = self.r.meta.get("budget_usd")
        return None if b is None else b - self.spent()

    # ------------------------------------------------------------------ context
    def context(self) -> str:
        r = self.r
        rep = r.report()
        exps = []
        for e in r.status()["experiments"]:
            plan = r.load_plan(e["id"])
            spec = {}
            if plan.get("experiment"):
                try:
                    spec = yaml.safe_load(r._resolve(plan["experiment"]).read_text())
                except OSError:
                    pass
            exps.append(f"- {e['id']} ({e['prereg']}): benchmarks {[Path(b).name for b in spec.get('benchmarks', [])]}, "
                        f"variants {spec.get('variants')}, seeds {spec.get('seeds')}, per_run {spec.get('per_run')}")
        rem = self.remaining()
        scope = r.meta.get("benchmarks") or []
        return "\n".join([
            f"# Research question\n{r.meta['question']}\n\nScope: {r.meta.get('scope') or '-'}",
            f"Budget: {r.meta.get('budget_usd')} USD total, remaining "
            f"{'unlimited' if rem is None else f'{rem:.2f}'} USD. Every experiment needs human approval.",
            "\n# Current state (deterministic report)\n" + rep,
            "\n# Earlier experiments (usable as historical controls / pilots by id)\n" + "\n".join(exps),
            "\n# Benchmarks you may use (scope allowlist; you may not create benchmarks)\n" + _bench_doc(scope, r),
            "\n# Run configuration fields (variant overrides and per_run settings)\n" + runconfig_doc(),
            "\n# Statistics (computed by the system, not by you)\n"
            "Metric: log improvement over the baseline per run (direction-aware); comparisons are stratified by "
            "benchmark; 95% CIs; Holm over superiority claims of one experiment. You give a smallest effect of "
            "interest per proposal; the system computes the minimum detectable effect (80% power) from the "
            "pilot experiments' run-to-run spread and the seeds needed. With 4 seeds per cell earlier designs "
            "had an MDE of about 0.77 log (2.2x). Rules: superiority {direction}, noninferiority {margin}, "
            "threshold {fail_below} (point estimate).",
        ])

    # ------------------------------------------------------------------ propose
    def propose(self, note: str = "") -> dict:
        prompt = self.context() + ("\n\n# Note from the human\n" + note if note else "") + (
            "\n\n# Task\nAssess what is known, then propose at most 3 experiments (or stop). Each proposal must "
            "decide at least one claim, use only benchmarks from the allowlist and only the run configuration "
            "fields listed, and state its smallest effect of interest. Variant names in comparisons are the "
            "proposal's own variants, or '<experiment>.<variant>' for controls. Name needs you cannot meet.")
        from .agents import AgentCall
        call = AgentCall(role="director", model=self.model, prompt=prompt, system=SYSTEM, cwd=self.r.dir, tools=[],
                         schema=DIRECTOR_SCHEMA, max_budget_usd=self.budget_per_call, timeout_s=900)
        res = self.agent_fn(call, self.r.dir / "logs")
        if not res.ok:
            raise ResearchError(f"director failed: {res.error}")
        out = res.output
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"round-{stamp}.json").write_text(json.dumps({"output": out, "cost_usd": res.cost_usd}, indent=2))
        now = time.time()
        for c in out.get("new_claims", []) or []:
            self.r.db.execute("INSERT OR IGNORE INTO claims (id, text, created) VALUES (?,?,?)", (c["id"], c["text"], now))
        self.r.db.commit()
        checked = [self.materialise(p) for p in out.get("proposals", []) or []]
        return {"assessment": out.get("assessment"), "proposals": checked, "needs": out.get("needs") or [],
                "stop": out.get("stop"), "stop_reason": out.get("stop_reason"), "cost_usd": res.cost_usd}

    # ------------------------------------------------------------------ validate (deterministic)
    def validate(self, p: dict) -> tuple[list[str], list[str], dict]:
        """-> (errors, warnings, derived numbers). Errors block approval."""
        errs, warns, num = [], [], {}
        for sec in [p.get("per_run") or {}] + [o or {} for o in (p.get("variants") or {}).values()]:
            if "hours" in sec:                      # same friendly alias as marble experiment
                sec["wall_hours"] = sec.pop("hours")
        names = {f.name for f in fields(RunConfig)}
        scope = {str(self.r._resolve(b)) for b in (self.r.meta.get("benchmarks") or [])}
        for b in p.get("benchmarks", []):
            if str(self.r._resolve(b)) not in scope:
                errs.append(f"benchmark {b} is not in the scope allowlist")
        if not p.get("benchmarks"):
            errs.append("no benchmarks")
        for k in (p.get("per_run") or {}):
            if k not in names or k in FORBIDDEN_FIELDS:
                errs.append(f"per_run.{k} is not an allowed run configuration field")
        for v, over in (p.get("variants") or {}).items():
            for k in (over or {}):
                if k not in names or k in FORBIDDEN_FIELDS:
                    errs.append(f"variant {v}: {k} is not an allowed run configuration field")
        known = set(p.get("variants") or {})
        registered = {e["id"] for e in self.r.status()["experiments"]}
        for c in p.get("controls", []) or []:
            if c["experiment"] not in registered:
                errs.append(f"control experiment {c['experiment']} is not registered in this research")
                continue
            data = self.r.plan_path(c["experiment"]).parent / "data.json"
            if data.exists():
                known |= {f"{c['experiment']}.{x['variant'].split('.', 1)[-1]}" for x in json.loads(data.read_text())}
        for c in p.get("claims", []):
            for side in ("a", "b"):
                v = c["compare"].get(side)
                if v not in known:
                    errs.append(f"claim {c['id']}: variant {v!r} is neither a proposed variant nor a control")
            if c["rule"].get("type") not in RULES:
                errs.append(f"claim {c['id']}: unknown rule {c['rule'].get('type')}")
        n_runs = len(p.get("benchmarks", [])) * len(p.get("variants") or {}) * int(p.get("seeds", 0))
        per = float((p.get("per_run") or {}).get("budget_usd", RunConfig(benchmark="").budget_usd))
        num["runs"], num["cost_usd"] = n_runs, n_runs * per
        from . import prices as P
        est = P.experiment_estimate({"benchmarks": [str(self.r._resolve(b)) for b in p.get("benchmarks", [])],
                                     "per_run": p.get("per_run") or {}, "variants": p.get("variants") or {},
                                     "seeds": list(range(int(p.get("seeds", 1)))), "slots": self._slots() or []})
        num["compute_usd"], num["total_usd"], num["cost_text"] = est["compute_usd"], est["total_usd"], P.estimate_text(est)
        if est["compute_usd"] is None:
            warns.append("compute cost unknown: run `marble prices discover` and answer its questions")
        rem = self.remaining()
        charge = num["cost_usd"]
        if P.counts(P.load()) and est["total_usd"] is not None:
            charge = est["total_usd"]              # machine time counts toward the budget (user setting)
        num["budget_charge_usd"] = charge
        if rem is not None and charge > rem + 1e-9:
            errs.append(f"cost ${charge:.0f} exceeds the remaining budget ${rem:.0f}")
        # the rationale must not contradict the computed cost
        text = p.get("rationale") or ""
        for m in re.finditer(r"\$\s?(\d+(?:\.\d+)?)", text):
            v = float(m.group(1))
            after = text[m.end():m.end() + 16].lower()
            if abs(v - per) < 1e-9 or re.search(r"per run|/run|each|a run|per cell", after):
                continue                                     # a per-run amount, not the total
            if abs(v - num["cost_usd"]) > 0.1 * max(num["cost_usd"], 1) and (rem is None or abs(v - rem) > 1):
                warns.append(f"rationale mentions ${v:g}, but the computed cost is ${num['cost_usd']:.0f}; "
                             "the computed numbers are authoritative")
                break
        # controls must have run on the same code, or the comparison measures every change in between
        for c in p.get("controls", []) or []:
            if c["experiment"] in registered:
                w = code_drift(self.r._resolve(self.r.load_plan(c["experiment"])["sources"][0]["dir"]))
                if w:
                    warns.append(f"control {c['experiment']}: {w}")
        # power from the pilots' run-to-run spread
        pilot_rows = []
        for eid in p.get("pilot_experiments", []) or []:
            data = self.r.plan_path(eid).parent / "data.json" if eid in registered else None
            if data and data.exists():
                pilot_rows += json.loads(data.read_text())
            else:
                warns.append(f"pilot {eid}: no analysed data")
        soi = float(p.get("smallest_effect_of_interest") or 0)
        if pilot_rows:
            var = sorted({x["variant"] for x in pilot_rows})
            se = _pooled_se(pilot_rows, var, int(p.get("seeds", 1)), len(p.get("benchmarks", [])) or 1)
            if se:
                num["projected_se"], num["mde"] = se, stats.mde(se)
                if soi and num["mde"] > soi:
                    need = next((n for n in range(int(p["seeds"]), 101)
                                 if stats.mde(_pooled_se(pilot_rows, var, n, len(p["benchmarks"]))) <= soi), None)
                    num["seeds_needed"] = need
                    warns.append(f"underpowered: MDE {num['mde']:.2f} log > smallest effect of interest {soi:.2f}"
                                 + (f"; needs ~{need} seeds per cell (≈ ${need * len(p['benchmarks']) * len(p['variants']) * per:.0f})"
                                    if need else "; > 100 seeds per cell needed"))
        else:
            warns.append("no pilot data: power unknown")
        return errs, warns, num

    def materialise(self, p: dict) -> dict:
        """Write proposal.json / experiment.yaml / plan.yaml / proposal.md for a proposal."""
        pid = re.sub(r"[^a-z0-9-]+", "-", p["id"].lower()).strip("-") or "proposal"
        d = self.dir / pid
        if d.exists():
            pid = f"{pid}-{time.strftime('%H%M%S')}"
            d = self.dir / pid
        d.mkdir(parents=True)
        errs, warns, num = self.validate(p)
        out_dir = f"runs/research/{self.r.dir.name}-{pid}"
        spec = {"name": f"{self.r.dir.name}-{pid}", "benchmarks": [str(self.r._resolve(b)) for b in p["benchmarks"]],
                "seeds": list(range(int(p["seeds"]))), "per_run": p.get("per_run") or {}, "variants": p.get("variants") or {}}
        slots = self._slots()
        if slots:
            spec["slots"] = slots
        (d / "experiment.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        sources = [{"dir": out_dir}] + [
            {"dir": self.r.load_plan(c["experiment"])["sources"][0]["dir"], "prefix": f"{c['experiment']}.",
             "historical": True} for c in p.get("controls", []) or [] if c["experiment"] in
            {e["id"] for e in self.r.status()["experiments"]}]
        plan = {"id": pid, "experiment": str((d / "experiment.yaml").resolve()), "sources": sources,
                "claims": p["claims"], "alpha": 0.05,
                "pilot": [{"dir": self.r.load_plan(e)["sources"][0]["dir"]} for e in p.get("pilot_experiments", []) or []
                          if e in {x["id"] for x in self.r.status()["experiments"]}],
                "seeds_per_cell": int(p["seeds"])}
        # control variants keep their stored (prefixed) names; map '<exp>.<variant>' onto the prefixed rows
        (d / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
        rec = {"id": pid, "proposal": p, "errors": errs, "warnings": warns, "numbers": num, "status":
               "invalid" if errs else "proposed", "created": time.time()}
        (d / "proposal.json").write_text(json.dumps(rec, indent=2))
        (d / "proposal.md").write_text(proposal_md(rec))
        return rec

    def _slots(self) -> list | None:
        for e in reversed(self.r.status()["experiments"]):
            plan = self.r.load_plan(e["id"])
            try:
                spec = yaml.safe_load(self.r._resolve(plan["experiment"]).read_text())
            except (KeyError, OSError, TypeError):
                continue
            if spec.get("slots"):
                return spec["slots"]
        return None

    # ------------------------------------------------------------------ approve / interpret
    def proposals(self) -> list[dict]:
        if not self.dir.exists():
            return []
        return [json.loads(f.read_text()) for f in sorted(self.dir.glob("*/proposal.json"))]

    def approve(self, pid: str) -> dict:
        f = self.dir / pid / "proposal.json"
        if not f.exists():
            raise ResearchError(f"no proposal {pid}")
        rec = json.loads(f.read_text())
        if rec["status"] != "proposed":
            raise ResearchError(f"proposal {pid} is {rec['status']}: " + "; ".join(rec["errors"]) if rec["errors"]
                                else f"proposal {pid} is {rec['status']}")
        if rec.get("kind") == "paired_eval":                   # written by `research from-run`, not the Director
            errs, warns = [], list(rec.get("warnings") or [])
        else:
            errs, warns, num = self.validate(rec["proposal"])  # re-check: budget may have changed
        if errs:
            raise ResearchError("; ".join(errs))
        reg = self.r.register(self.dir / pid / "plan.yaml",
                              note=f"proposed by the Director; approved {time.ctime()}; " + "; ".join(warns))
        rec["status"], rec["approved"] = "approved", time.time()
        f.write_text(json.dumps(rec, indent=2))
        return reg

    def interpret(self, eid: str) -> dict:
        rows = self.r.db.execute("SELECT * FROM findings WHERE experiment=?", (eid,)).fetchall()
        if not rows:
            raise ResearchError(f"{eid} has no findings yet (run `marble research analyze`)")
        findings = "\n".join(f"- {x['claim']}: {x['verdict']} ({x['explanation']}); diff {x['diff']}, CI "
                             f"[{x['ci_lo']}, {x['ci_hi']}], p {x['p']}, p_adj {x['p_adj']}" for x in rows)
        prompt = (self.context() + f"\n\n# Findings of {eid} (authoritative)\n{findings}\n\n# Task\nInterpret these "
                  "findings for the question in 3-6 sentences, list limitations and the next questions. Do not "
                  "introduce numbers that are not in the findings.")
        from .agents import AgentCall
        call = AgentCall(role="director", model=self.model, prompt=prompt, system=SYSTEM, cwd=self.r.dir, tools=[],
                         schema=INTERPRET_SCHEMA, max_budget_usd=self.budget_per_call, timeout_s=600)
        res = self.agent_fn(call, self.r.dir / "logs")
        if not res.ok:
            raise ResearchError(f"director failed: {res.error}")
        text = res.output.get("interpretation", "")
        unverified = unverified_numbers(text, findings + "\n" + self.r.report())
        self.r.add_note(eid, "director", text, unverified=unverified,
                        extra={"limitations": res.output.get("limitations"), "next": res.output.get("next_questions")})
        return {**res.output, "unverified_numbers": unverified, "cost_usd": res.cost_usd}


def code_drift(src_dir: Path) -> str | None:
    """None if the experiment in src_dir ran on the current code; else a description of what changed since."""
    import subprocess
    root = Path(__file__).resolve().parents[2]
    g = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
    cv = Path(src_dir) / "code_version.json"
    if cv.exists():
        commit = json.loads(cv.read_text()).get("commit")
        how = "recorded"
    else:
        t = Research._first_run_start(Path(src_dir))
        if t is None:
            return None
        commit = g("rev-list", "-1", f"--before={int(t)}", "HEAD")
        how = "inferred from its start time"
    if not commit:
        return "code version unknown"
    changed = g("log", "--format=%h %s", f"{commit}..HEAD", "--", "src", "benchmarks").splitlines()
    if not changed:
        return None
    return (f"ran on code {commit[:7]} ({how}); {len(changed)} commit(s) since touch src/ or benchmarks/ "
            f"({'; '.join(changed[:4])}{' …' if len(changed) > 4 else ''}): the comparison measures all of them, "
            "not only the proposed variant")


def _pooled_se(rows: list[dict], variants: list[str], n: int, k: int) -> float | None:
    by: dict[tuple, list[float]] = {}
    for x in rows:
        if x.get("improvement") is not None and x["variant"] in variants:
            by.setdefault((x["benchmark"], x["variant"]), []).append(float(x["improvement"]))
    ss, df = 0.0, 0
    for xs in by.values():
        if len(xs) > 1:
            m = sum(xs) / len(xs)
            ss += sum((v - m) ** 2 for v in xs)
            df += len(xs) - 1
    if not df:
        return None
    sd = math.sqrt(ss / df)
    return math.sqrt(k * 2 * sd ** 2 / n) / k


_NUM = re.compile(r"(?<![\d.])[-+]?\d+(?:\.\d+)?")


def unverified_numbers(text: str, source: str) -> list[str]:
    """Numbers in `text` that do not occur in `source` (to 2 significant decimals); ids like C1 are ignored."""
    have = set()
    for m in _NUM.finditer(source):
        try:
            v = float(m.group())
        except ValueError:
            continue
        have |= {round(v, 2), round(abs(v), 2), round(v, 1), round(abs(v), 1), round(v), round(abs(v))}
    bad = []
    for m in _NUM.finditer(text):
        v = float(m.group())
        if abs(v) < 10 and float(v).is_integer():   # small counts ("3 seeds", "2 benchmarks") are not checked
            continue
        if not ({round(v, 2), round(abs(v), 2), round(v, 1), round(abs(v), 1)} & have):
            bad.append(m.group())
    return bad


def proposal_md(rec: dict) -> str:
    p, num = rec["proposal"], rec["numbers"]
    L = [f"# Proposal {rec['id']} [{rec['status']}]", "", f"**Rationale.** {p.get('rationale')}", "",
         f"- design: {len(p.get('benchmarks', []))} benchmark(s) × {len(p.get('variants') or {})} variant(s) × "
         f"{p.get('seeds')} seed(s) = {num.get('runs')} runs; per run {p.get('per_run')}",
         f"- variants: {p.get('variants')}",
         f"- controls: {[c['experiment'] for c in p.get('controls', []) or []] or '-'}",
         f"- **cost: up to ${num.get('budget_charge_usd', num.get('cost_usd', 0)):.0f}** charged to the research budget"
         + (f"; {num['cost_text']}" if num.get("cost_text") else ""),
         f"- smallest effect of interest: {p.get('smallest_effect_of_interest')} log; "
         + (f"MDE (80% power) {num['mde']:.2f} log" if "mde" in num else "MDE unknown"), "", "## Claims", ""]
    for c in p.get("claims", []):
        L.append(f"- {c['id']}: {c['text']} — compare {c['compare']}, rule {c['rule']}")
    if rec["errors"]:
        L += ["", "## Errors (block approval)", ""] + [f"- {e}" for e in rec["errors"]]
    if rec["warnings"]:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in rec["warnings"]]
    return "\n".join(L) + "\n"
