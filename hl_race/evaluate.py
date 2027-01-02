"""Evaluate a plan on a fixed seed split and record it.

python -m hl_race.evaluate PLAN [--level 2] [--split dev|holdout|audit] [--without MECHANISM]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import ledger
from .envs import MAX_STEPS, SPLITS, Batch
from .policy import ALL
from .pool import fly

PLANS = Path(__file__).parent / "plans"


def load(name: str) -> dict:
    return json.loads((PLANS / f"{name}.json").read_text())


def save(name: str, knots, params: dict, features=ALL, **extra) -> None:
    body = {"features": list(features), "params": {k: round(float(v), 5) for k, v in params.items()},
            "knots": np.round(knots, 4).tolist(), **extra}
    (PLANS / f"{name}.json").write_text(json.dumps(body, indent=1) + "\n")


def stats(b: Batch) -> dict:
    t = b.time[b.finished]
    f = lambda fn: round(float(fn(t)), 4) if len(t) else None
    return {"episodes": len(b.time), "success": round(float(b.finished.mean()), 4),
            "time_mean": f(np.mean), "time_std": f(np.std), "time_min": f(np.min), "time_max": f(np.max),
            "gates_mean": round(float(b.gates.mean()), 3),
            "died_after_gate": np.bincount(b.gates[~b.finished], minlength=5).tolist(),
            "env_steps": int(b.steps.sum())}


def evaluate(plan: dict, level: int, split: str, without=(), noise_seed=0) -> Batch:
    seeds = list(SPLITS[split])
    features = [f for f in plan.get("features", ALL) if f not in without]
    return fly(np.repeat([plan["knots"]], len(seeds), 0), plan["params"], features, level, seeds, noise_seed, MAX_STEPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--without", nargs="*", default=[], choices=ALL)
    ap.add_argument("--change", default="recheck")
    ap.add_argument("--verdict", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    b = evaluate(load(a.plan), a.level, a.split, a.without)
    s = stats(b)
    name = a.plan + "".join(f"-{f}" for f in a.without)
    print(name, f"level{a.level}", a.split, s)
    if not a.no_log:
        ledger.append({"kind": "eval", "change": a.change, "policy": name, "level": a.level,
                       "split": a.split, **s, "verdict": a.verdict, "note": a.note})


if __name__ == "__main__":
    main()
