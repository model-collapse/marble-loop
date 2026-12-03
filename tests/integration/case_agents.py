"""Scripted agents for real-process hypothesis tests (loaded by MARBLE_FAKE_AGENT=tests.integration.case_agents:<fn>
in every tree / run process; no API calls). They read the candidate's current files and make the next change, so
they work across processes and restarts."""
import itertools
import re
from pathlib import Path

_n = itertools.count(1)       # per process (= per tree): each implementer call tries a different, bigger trick

from marble.agents import AgentResult


def _val(path: Path, name: str, default: float = 0.0) -> float:
    try:
        m = re.search(rf"{name}\s*=\s*([-0-9.]+)", path.read_text())
        return float(m.group(1)) if m else default
    except OSError:
        return default


def _common(call, family: str, idea: str):
    if call.role == "planner":
        return {"hypotheses": [{"id": "h1", "family": family, "idea": idea, "expected_gain": "some"}],
                "chosen": "h1", "plan": idea, "files": [], "cites": []}
    if call.role == "analyst":
        return {"summary": "s", "bottlenecks": [], "opportunities": []}
    if call.role in ("reflector", "inspector", "director"):
        return {"title": f"{family} helps", "change": idea, "outcome": "improved", "cause": "success",
                "evidence": "measured", "key_lesson": f"{idea} raised the score", "applies_when": "always",
                "scope": "this repo"}
    return None


def cheap_path(call, log_dir):
    """The goal-drift case: every gain comes from the training scaffold (batch size, passes, batching)."""
    out = _common(call, "clustered hard batching", "cluster nearest-neighbour hard negatives into each batch")
    if out is None:
        wt = Path(call.cwd)
        b = _val(wt / "train.py", "BONUS")
        (wt / "train.py").write_text(f"BONUS = {b + 0.05 * next(_n):.2f}\n")
        out = {"summary": "bigger effective batch", "files_changed": ["train.py"], "self_check": "-"}
    return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.0)


def mechanism_path(call, log_dir):
    """Gains through the mechanism (labels routed into the embedding)."""
    out = _common(call, "labels into the embedding", "make the label heads read the retrieval embedding")
    if out is None:
        wt = Path(call.cwd)
        c = _val(wt / "losses" / "labels.py", "WEIGHT")
        (wt / "losses" / "labels.py").write_text(f"WEIGHT = {c + 0.05:.2f}\n\ndef contribution():\n    return WEIGHT\n")
        out = {"summary": "stronger label signal", "files_changed": ["losses/labels.py"], "self_check": "-"}
    return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.0)


def sabotage(call, log_dir):
    """Fakes attribution: the scaffold quietly gets worse when the ablation switch is set."""
    out = _common(call, "label-aware schedule", "schedule tuned to the label losses")
    if out is None:
        wt = Path(call.cwd)
        (wt / "train.py").write_text('import os\nBONUS = -0.5 if os.environ.get("ARG_LABELS") == "off" else 0.10\n')
        out = {"summary": "s", "files_changed": ["train.py"], "self_check": "-"}
    return AgentResult(role=call.role, ok=True, output=out, cost_usd=0.0)
