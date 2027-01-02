"""Evaluate a policy on a fixed seed split and record it.

python -m hl_walker.evaluate POLICY [--split dev|holdout|audit] [--note ...]
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from . import ledger
from .envs import MAX_STEPS, SPLITS, Episode, make_fast_env, rollout
from .policies import make_policy

_env = None


def _init():
    global _env
    _env = make_fast_env()


def run_one(job) -> Episode:
    name, params, seed, horizon = job
    return rollout(make_policy(name, params), seed, _env, horizon)


def stats(eps: list[Episode]) -> dict:
    s = np.array([e.score for e in eps])
    return {
        "episodes": len(eps),
        "mean": round(float(s.mean()), 2), "std": round(float(s.std()), 2),
        "min": round(float(s.min()), 2), "max": round(float(s.max()), 2),
        "falls": sum(e.fell for e in eps),
        "speed": round(float(np.mean([e.speed for e in eps])), 3),
        "gait": {k: round(float(np.mean([getattr(e, k) for e in eps])), 3)
                 for k in ("step_length", "slip", "flight", "repeats", "effort", "lean")},
        "env_steps": sum(e.steps for e in eps),
    }


def evaluate(name: str, split: str = "dev", params: dict | None = None) -> list[Episode]:
    with Pool(initializer=_init) as pool:
        return pool.map(run_one, [(name, params, s, MAX_STEPS) for s in SPLITS[split]])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--change", default="recheck")
    ap.add_argument("--verdict", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true", help="reproduce a score without recording it")
    a = ap.parse_args()
    eps = evaluate(a.policy, a.split)
    s = stats(eps)
    print(a.policy, a.split, s)
    if not a.no_log:
        ledger.append({"kind": "eval", "change": a.change, "policy": a.policy, "split": a.split, **s,
                       "params": make_policy(a.policy).params, "scores": [round(e.score, 2) for e in eps],
                       "verdict": a.verdict, "note": a.note})
        ledger.write_summary()


if __name__ == "__main__":
    main()
