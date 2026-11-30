"""Unit prices: what one token, one machine hour and one iteration cost here (initialization phase).

`marble prices discover` finds what can be found without asking anyone and lists the rest as questions;
the Claude Code skill shows the table and asks the user for the unknowns (`marble prices set`).

Discovered automatically:
  llm.<model>.<kind>          USD per million tokens (input, output, cache_read, cache_write), fitted exactly
                              from Claude Code's own per-call accounting (modelUsage.costUSD in the agent logs);
                              the logs also say the provider and the cost basis ("list" = before discounts)
  compute.instance            cloud instance (AWS/GCP metadata endpoint), with CPUs / GPUs from the probe
  compute.machine_usd_per_hour  on-demand list price (AWS Pricing API, if the credentials allow it)
  measured.<benchmark>        median $ per iteration and hours per run from earlier runs
Asked from the user when unknown (never guessed):
  llm.discount_pct, compute.discount_pct (negotiated rates, savings plans, credits), compute.counts_toward_budget
  (an owned / already-paid machine costs nothing extra), compute.machine_usd_per_hour if not discoverable.
File: ./.marble/prices.yaml (or $MARBLE_PRICES). Values set by the user are never overwritten by discovery.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1
KINDS = ("input", "output", "cache_read", "cache_write")
_USAGE_KEYS = {"input": "inputTokens", "output": "outputTokens", "cache_read": "cacheReadInputTokens",
               "cache_write": "cacheCreationInputTokens"}


def path() -> Path:
    return Path(os.environ.get("MARBLE_PRICES") or Path.cwd() / ".marble" / "prices.yaml")


def load(p: Path | None = None) -> dict:
    p = p or path()
    if p.exists():
        return yaml.safe_load(p.read_text()) or {}
    return {"schema_version": SCHEMA_VERSION, "currency": "USD", "items": {}}


def save(data: dict, p: Path | None = None) -> Path:
    p = p or path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return p


def item(value, unit: str, source: str, note: str = "") -> dict:
    return {"value": value, "unit": unit, "source": source, "note": note, "as_of": time.strftime("%Y-%m-%d")}


# --------------------------------------------------------------------------- LLM prices from Claude Code logs


def _solve(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting (tiny dense systems; no numpy dependency)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_llm_prices(records: list[dict]) -> dict[str, dict]:
    """records: {"model", "tokens": {kind: n}, "cost"} -> per model USD/Mtok per kind (least squares over the
    kinds that occur), with the number of calls and the largest relative residual (≈0 = exact formula)."""
    by: dict[str, list[dict]] = {}
    for r in records:
        by.setdefault(r["model"], []).append(r)
    out = {}
    for model, rs in by.items():
        kinds = [k for k in KINDS if any(r["tokens"].get(k) for r in rs)]
        if not kinds or len(rs) < len(kinds):
            continue
        x = [[r["tokens"].get(k, 0) / 1e6 for k in kinds] for r in rs]
        y = [r["cost"] for r in rs]
        ata = [[sum(row[i] * row[j] for row in x) for j in range(len(kinds))] for i in range(len(kinds))]
        aty = [sum(row[i] * yy for row, yy in zip(x, y)) for i in range(len(kinds))]
        sol = _solve(ata, aty)
        if sol is None:
            continue
        resid = max((abs(sum(p * v for p, v in zip(sol, row)) - yy) / max(yy, 1e-9) for row, yy in zip(x, y)
                     if yy > 1e-4), default=0.0)
        out[model] = {"per_mtok": {k: round(p, 6) for k, p in zip(kinds, sol)}, "calls": len(rs),
                      "max_rel_residual": resid, "provider": rs[0].get("provider"), "cost_basis": rs[0].get("basis")}
    return out


def llm_records(roots: list[Path], limit: int = 5000) -> list[dict]:
    recs = []
    for root in roots:
        for f in Path(root).rglob("agents/*.json"):
            if len(recs) >= limit:
                return recs
            try:
                d = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            for model, u in (d.get("modelUsage") or {}).items():
                if not isinstance(u, dict) or u.get("costUSD") is None:
                    continue
                recs.append({"model": u.get("canonicalModel") or model,
                             "tokens": {k: int(u.get(v) or 0) for k, v in _USAGE_KEYS.items()},
                             "cost": float(u["costUSD"]), "provider": u.get("provider"), "basis": u.get("costBasis")})
    return recs


# --------------------------------------------------------------------------- machine


def _http(url: str, headers: dict | None = None, method: str = "GET", timeout: float = 1.0) -> str | None:
    try:
        req = urllib.request.Request(url, headers=headers or {}, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()
    except Exception:
        return None


def cloud_instance() -> dict | None:
    """AWS (IMDSv2) or GCP metadata; None on other machines."""
    tok = _http("http://169.254.169.254/latest/api/token", {"X-aws-ec2-metadata-token-ttl-seconds": "60"}, "PUT")
    if tok:
        g = lambda k: _http(f"http://169.254.169.254/latest/meta-data/{k}", {"X-aws-ec2-metadata-token": tok})
        it = g("instance-type")
        if it:
            return {"cloud": "aws", "instance_type": it, "region": g("placement/region"),
                    "lifecycle": g("instance-life-cycle") or "unknown"}
    mt = _http("http://metadata.google.internal/computeMetadata/v1/instance/machine-type", {"Metadata-Flavor": "Google"})
    if mt:
        zone = _http("http://metadata.google.internal/computeMetadata/v1/instance/zone", {"Metadata-Flavor": "Google"})
        return {"cloud": "gcp", "instance_type": mt.rsplit("/", 1)[-1], "region": (zone or "").rsplit("/", 1)[-1],
                "lifecycle": "unknown"}
    return None


def aws_on_demand_price(instance_type: str, region: str) -> float | None:
    """On-demand Linux list price via the AWS Pricing API (needs pricing:GetProducts)."""
    if not shutil.which("aws"):
        return None
    flt = [f"Type=TERM_MATCH,Field={k},Value={v}" for k, v in (
        ("instanceType", instance_type), ("regionCode", region), ("operatingSystem", "Linux"), ("tenancy", "Shared"),
        ("preInstalledSw", "NA"), ("capacitystatus", "Used"))]
    try:
        p = subprocess.run(["aws", "pricing", "get-products", "--region", "us-east-1", "--service-code", "AmazonEC2",
                            "--filters", *flt, "--max-results", "5", "--output", "json"],
                           capture_output=True, text=True, timeout=30)
        for raw in json.loads(p.stdout).get("PriceList", []):
            prod = json.loads(raw)
            for term in prod["terms"].get("OnDemand", {}).values():
                for dim in term["priceDimensions"].values():
                    usd = float(dim["pricePerUnit"].get("USD", 0))
                    if usd > 0 and dim.get("unit") == "Hrs":
                        return usd
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- measured from earlier runs


def measured_runs(runs_root: Path) -> dict[str, dict]:
    """benchmark -> median $ per iteration, median hours per run, number of runs (all run dirs below root)."""
    acc: dict[str, dict[str, list]] = {}
    for cfg_path in Path(runs_root).rglob("config.json"):
        ev = cfg_path.parent / "events.jsonl"
        if not ev.exists() or "nodes" in cfg_path.parts:
            continue
        try:
            bench = Path(json.loads(cfg_path.read_text()).get("benchmark", "")).name
            lines = [json.loads(l) for l in ev.read_text().splitlines() if l.strip()]
        except (OSError, json.JSONDecodeError):
            continue
        if not bench or len(lines) < 2:
            continue
        usd = sum(e.get("usd", 0.0) for e in lines if e["type"] == "cost")
        iters = len({e["node"] for e in lines if e["type"] == "verdict"})
        a = acc.setdefault(bench, {"usd_per_iter": [], "hours": []})
        if iters:
            a["usd_per_iter"].append(usd / iters)
        a["hours"].append((lines[-1]["t"] - lines[0]["t"]) / 3600)
    return {b: {"usd_per_iteration": statistics.median(a["usd_per_iter"]) if a["usd_per_iter"] else None,
                "hours_per_run": statistics.median(a["hours"]), "runs": len(a["hours"])} for b, a in acc.items()}


# --------------------------------------------------------------------------- discovery + questions


def discover(runs_root: Path = Path("runs"), use_aws: bool = True, hw: dict | None = None) -> dict:
    """Everything findable without asking. Returns {"items": {...}, "measured": {...}}."""
    items: dict[str, dict] = {}
    fits = fit_llm_prices(llm_records([runs_root]))
    for model, f in fits.items():
        for k, v in f["per_mtok"].items():
            items[f"llm.{model}.{k}"] = item(v, "USD/Mtok", "measured",
                                             f"fitted from {f['calls']} Claude Code calls (max residual "
                                             f"{f['max_rel_residual']:.1e}); provider {f['provider']}, cost basis "
                                             f"{f['cost_basis']}")
    if fits:
        prov = sorted({f["provider"] for f in fits.values() if f["provider"]})
        basis = sorted({f["cost_basis"] for f in fits.values() if f["cost_basis"]})
        items["llm.provider"] = item(",".join(prov) or "unknown", "", "discovered", f"cost basis: {','.join(basis)}")
    if hw is None:
        from .resources import probe
        hw = probe()
    gpus = hw.get("gpus") or []
    items["compute.cpus"] = item(hw.get("cpus"), "vCPU", "discovered")
    items["compute.gpus"] = item(len(gpus), "GPU", "discovered", ", ".join(sorted({g["name"] for g in gpus})))
    inst = cloud_instance()
    if inst:
        items["compute.instance"] = item(f"{inst['instance_type']} ({inst['cloud']} {inst['region']}, "
                                         f"{inst['lifecycle']})", "", "discovered")
        if use_aws and inst["cloud"] == "aws" and inst["lifecycle"] != "spot":
            usd = aws_on_demand_price(inst["instance_type"], inst["region"])
            if usd:
                items["compute.machine_usd_per_hour"] = item(usd, "USD/h", "discovered",
                                                             "AWS Pricing API, on-demand Linux list price")
    return {"items": items, "measured": measured_runs(runs_root)}


QUESTIONS = {
    "llm.discount_pct": "Do you pay the list price for Claude tokens? Enter your discount in % (0 = list price; "
                        "the logs report cost basis '{basis}').",
    "compute.machine_usd_per_hour": "What does this machine cost per hour (USD)? Enter 0 if it is owned or already "
                                    "paid for and running anyway.",
    "compute.discount_pct": "Is the machine price discounted (savings plan, reserved instance, credits)? Discount "
                            "in % (0 = list price {price}).",
    "compute.counts_toward_budget": "Should machine time count toward MARBLE budgets (yes/no)? Choose 'no' if the "
                                    "machine runs anyway and only the extra Claude spend matters.",
}


def questions(data: dict) -> list[dict]:
    """Unknown unit prices the user has to provide (keys missing from the file)."""
    it = data.get("items", {})
    out = []
    basis = (it.get("llm.provider") or {}).get("note", "").replace("cost basis: ", "") or "unknown"
    price = (it.get("compute.machine_usd_per_hour") or {}).get("value")
    for key, q in QUESTIONS.items():
        if key in it:
            continue
        if key == "compute.discount_pct" and price in (None, 0):
            continue
        out.append({"key": key, "question": q.format(basis=basis, price=f"${price}/h" if price else "?")})
    return out


def merge_discovered(data: dict, found: dict) -> dict:
    """Discovered values refresh earlier discoveries but never overwrite what the user set."""
    items = data.setdefault("items", {})
    for k, v in found["items"].items():
        if items.get(k, {}).get("source") == "user":
            continue
        items[k] = v
    data["measured"] = found.get("measured", {})
    data.setdefault("schema_version", SCHEMA_VERSION)
    data.setdefault("currency", "USD")
    return data


def set_value(data: dict, key: str, value: str, note: str = "") -> dict:
    v: Any = value
    if value.lower() in ("yes", "true", "no", "false"):
        v = value.lower() in ("yes", "true")
    else:
        try:
            v = float(value)
        except ValueError:
            pass
    units = {"llm.discount_pct": "%", "compute.discount_pct": "%", "compute.machine_usd_per_hour": "USD/h"}
    data.setdefault("items", {})[key] = item(v, units.get(key, ""), "user", note)
    return data


# --------------------------------------------------------------------------- estimates


def _v(data: dict, key: str, default=None):
    return (data.get("items", {}).get(key) or {}).get("value", default)


def compute_rate(data: dict) -> float | None:
    """Effective machine USD/h to charge, or None if unknown; 0 if compute does not count."""
    if _v(data, "compute.counts_toward_budget") is False:
        return 0.0
    rate = _v(data, "compute.machine_usd_per_hour")
    if rate is None:
        return None
    return float(rate) * (1 - float(_v(data, "compute.discount_pct", 0) or 0) / 100)


def llm_factor(data: dict) -> float:
    return 1 - float(_v(data, "llm.discount_pct", 0) or 0) / 100


def estimate_runs(data: dict, *, runs: int, llm_usd_per_run: float, hours_per_run: float, slot_share: float) -> dict:
    """Cost of `runs` runs: LLM (cap per run × discount) + compute (hours × machine rate × share of the machine)."""
    rate = compute_rate(data)
    llm = runs * llm_usd_per_run * llm_factor(data)
    comp = None if rate is None else runs * hours_per_run * rate * slot_share
    return {"llm_usd": llm, "compute_usd": comp, "total_usd": None if comp is None else llm + comp,
            "compute_rate_usd_h": rate, "hours_per_run": hours_per_run, "slot_share": slot_share,
            "unknown": [] if rate is not None else ["compute.machine_usd_per_hour or compute.counts_toward_budget"]}


def slot_share(slot: dict, data: dict) -> float:
    """Share of the machine one eval slot occupies (GPU slots by GPUs, CPU slots by CPUs)."""
    g = _v(data, "compute.gpus") or 0
    c = _v(data, "compute.cpus") or 0
    if slot.get("gpus") and g:
        return min(1.0, len(slot["gpus"]) / g)
    if c:
        return min(1.0, float(slot.get("cpus") or 1) / c)
    return 1.0


def table(data: dict) -> str:
    rows = ["| item | value | unit | source | note |", "|---|---|---|---|---|"]
    for k, v in sorted(data.get("items", {}).items()):
        rows.append(f"| {k} | {v.get('value')} | {v.get('unit', '')} | {v.get('source')} | {v.get('note', '')} |")
    m = data.get("measured") or {}
    if m:
        rows += ["", "| benchmark (measured) | $ / iteration | hours / run | runs |", "|---|---|---|---|"]
        for b, x in sorted(m.items()):
            u = x["usd_per_iteration"]
            rows.append(f"| {b} | {'-' if u is None else f'{u:.3f}'} | {x['hours_per_run']:.2f} | {x['runs']} |")
    return "\n".join(rows)


def experiment_estimate(exp: dict, data: dict | None = None) -> dict:
    """Cost of an experiment spec (marble experiment yaml as a dict): LLM at the per-run cap, compute from the
    measured hours per run of each benchmark (capped by wall_hours) × the slot's share of the machine."""
    data = load() if data is None else data
    per = exp.get("per_run") or {}
    cap_h = float(per.get("wall_hours", per.get("hours", 2.0)) or 2.0)
    llm_cap = float(per.get("budget_usd", 20.0) or 20.0)
    n_cells = len(exp.get("variants") or {}) * len(exp.get("seeds") or [0])
    slots = exp.get("slots") or []
    meas = data.get("measured") or {}
    tot = {"llm_usd": 0.0, "compute_usd": 0.0, "runs": 0, "unknown": [], "hours_basis": []}
    for b in exp.get("benchmarks", []):
        name = Path(b).name
        m = meas.get(name) or {}
        h = min(cap_h, m["hours_per_run"]) if m.get("hours_per_run") else cap_h
        tot["hours_basis"].append(f"{name}: {h:.2f} h/run ({'measured, ' + str(m['runs']) + ' runs' if m else 'cap'})")
        try:
            from .spec import load_spec
            needs_gpu = load_spec(b).mode(None).resources.gpu > 0
        except Exception:
            needs_gpu = False
        slot = (next((s for s in slots if bool(s.get("gpus")) == needs_gpu), slots[0]) if slots
                else {"cpus": 1, "gpus": [0] if needs_gpu else []})
        e = estimate_runs(data, runs=n_cells, llm_usd_per_run=llm_cap, hours_per_run=h, slot_share=slot_share(slot, data))
        tot["llm_usd"] += e["llm_usd"]
        tot["runs"] += n_cells
        if e["compute_usd"] is None:
            tot["compute_usd"] = None
            tot["unknown"] = e["unknown"]
        elif tot["compute_usd"] is not None:
            tot["compute_usd"] += e["compute_usd"]
    tot["total_usd"] = None if tot["compute_usd"] is None else tot["llm_usd"] + tot["compute_usd"]
    tot["rate_usd_h"] = compute_rate(data)
    return tot


def estimate_text(e: dict) -> str:
    if e["compute_usd"] is None:
        return (f"LLM up to ${e['llm_usd']:.0f}; compute cost unknown (run `marble prices discover` and answer "
                f"its questions)")
    return (f"LLM up to ${e['llm_usd']:.0f} + compute ≈ ${e['compute_usd']:.1f} "
            f"(${e['rate_usd_h']:.2f}/h × slot share × hours) = ≈ ${e['total_usd']:.0f}")


def counts(data: dict) -> bool:
    return _v(data, "compute.counts_toward_budget") is True


def actual_compute_usd(out_dir: Path, data: dict | None = None) -> float | None:
    """Machine cost of an experiment that ran: per run (last - first event) hours × rate × its slot's share."""
    data = load() if data is None else data
    rate = compute_rate(data)
    runs = Path(out_dir) / "runs"
    if rate is None or not runs.exists():
        return None
    total = 0.0
    for ev in runs.glob("*/events.jsonl"):
        lines = [l for l in ev.read_text().splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        hours = (json.loads(lines[-1])["t"] - json.loads(lines[0])["t"]) / 3600
        res = ev.parent.parent / f"{ev.parent.name}.resources.yaml"
        slot = ((yaml.safe_load(res.read_text()) or {}).get("slots") or [{}])[0] if res.exists() else {}
        total += hours * rate * slot_share(slot, data)
    return total
