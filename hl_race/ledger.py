"""The racing experiments' own ledger; format and the rule on search seeds come from hl_walker.ledger."""

from __future__ import annotations

from hl_walker import ledger as base

LEDGER = base.RESULTS / "race" / "trials.jsonl"
SUMMARY = base.RESULTS / "race" / "summary.csv"
COLUMNS = ["trial", "timestamp", "kind", "change", "policy", "level", "split", "episodes", "success",
           "time_mean", "time_std", "time_min", "time_max", "gates_mean", "env_steps",
           "cumulative_env_steps", "verdict", "note"]


def read():
    return base.read(LEDGER)


def append(entry: dict) -> dict:
    entry = base.append(entry, LEDGER, ("dev", "train"))
    base.write_summary(LEDGER, SUMMARY, COLUMNS)
    return entry
