"""Append-only experiment record. Failed trials stay in; every env step is counted."""

from __future__ import annotations

import csv
import fcntl
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
LEDGER = RESULTS / "trials.jsonl"
SUMMARY = RESULTS / "summary.csv"
KINDS = {"eval", "search"}
CHANGES = {"baseline", "structural", "scalar", "simplify", "recheck"}
COLUMNS = ["trial", "timestamp", "kind", "change", "policy", "split", "episodes", "mean", "std",
           "min", "max", "falls", "speed", "env_steps", "cumulative_env_steps", "verdict", "note"]


def read(path: Path = LEDGER) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append(entry: dict, path: Path = LEDGER, search_splits=("dev",)) -> dict:
    if entry["kind"] not in KINDS or entry["change"] not in CHANGES:
        raise ValueError(f"bad kind/change: {entry['kind']}/{entry['change']}")
    if entry["kind"] == "search" and entry["split"] not in search_splits:
        raise ValueError(f"search may only use {search_splits} seeds")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # searches may finish at the same time
        entry = _stamp(entry, read(path))
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def _stamp(entry: dict, old: list[dict]) -> dict:
    return {
        "trial": len(old),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **entry,
        "cumulative_env_steps": (old[-1]["cumulative_env_steps"] if old else 0) + entry["env_steps"],
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("gymnasium", "mujoco", "numpy")}},
    }


def write_summary(path: Path = LEDGER, out: Path = SUMMARY, columns: list[str] = COLUMNS) -> None:
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(read(path))
