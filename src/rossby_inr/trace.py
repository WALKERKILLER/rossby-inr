"""Append-only human-agent collaboration trace (``logs/human_agent_trace.jsonl``)."""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

TRACE = Path("logs/human_agent_trace.jsonl")


def log_event(
    phase: str,
    actor: str,
    kind: str,
    text: str,
    evidence: dict | None = None,
    decision: str | None = None,
    path: Path = TRACE,
) -> dict:
    """actor: 'human-prior' (pre-registered in docs/plan.md), 'agent', or 'verifier'."""
    rec = {
        "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "phase": phase,
        "actor": actor,
        "kind": kind,
        "text": text,
        "evidence": evidence or {},
        "decision": decision,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec
