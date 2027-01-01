"""Score a policy in the official Gymnasium env on a fixed seed split and record it.

python -m hl_humanoid.evaluate POLICY [--split dev|holdout|audit] [--note ...]
"""

from __future__ import annotations

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from hl_walker import ledger

from .envs import SPLITS, Episode, rollout
from .policies import POLICIES, load_config, make_policy

RESULTS = Path(__file__).resolve().parents[1] / "results" / "humanoid"
LEDGER, SUMMARY = RESULTS / "trials.jsonl", RESULTS / "summary.csv"


def record(entry: dict) -> None:
    ledger.append(entry, LEDGER)
    ledger.write_summary(LEDGER, SUMMARY)


def _run(job) -> Episode:
    name, params, seed = job
    return rollout(make_policy(name, params), seed)


def evaluate(name: str, split: str = "dev", params: dict | None = None, limit: int | None = None) -> list[Episode]:
    with get_context("spawn").Pool(4) as pool:
        return pool.map(_run, [(name, params, s) for s in list(SPLITS[split])[:limit]], chunksize=1)


def stats(eps: list[Episode]) -> dict:
    s = np.array([e.score for e in eps])
    return {"episodes": len(eps), "mean": round(float(s.mean()), 2), "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2), "max": round(float(s.max()), 2), "falls": sum(e.fell for e in eps),
            "speed": round(float(np.mean([e.speed for e in eps])), 3), "env_steps": sum(e.steps for e in eps)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--episodes", type=int, help="only the first N seeds of the split")
    ap.add_argument("--change", default="recheck")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    eps = evaluate(a.policy, a.split, limit=a.episodes)
    s = stats(eps)
    print(a.policy, a.split, s)
    if not a.no_log:
        record({"kind": "eval", "change": a.change, "policy": a.policy, "split": a.split, **s,
                "params": load_config(a.policy), "scores": [round(e.score, 2) for e in eps],
                "verdict": "", "note": a.note})


if __name__ == "__main__":
    main()
