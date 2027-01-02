"""Level 3: the track is new every time, so plan it when the run starts.

Same policy, same tracker gains as the tuned level 2 plan; only the knots come from
`plan.optimise` on the track as announced in the first observation. The model is a point mass, so
this uses no simulator steps. It takes several seconds, before take-off.

python -m hl_race.online PLAN [--split dev] [--pace 1.3]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from . import ledger
from .envs import MAX_STEPS, SPLITS
from .evaluate import load, stats
from .plan import LIMITS, guess, optimise, track_from_obs
from .pool import fly, run
from .policy import DEFAULTS

ONLINE = LIMITS | dict(fmax=14.5, rate=6.5, spin=60.0, pole=0.22, gate=0.15, look=0.28)


def solve(track, limits=ONLINE, starts=4, gens=250, seed=0):
    """Several short searches from rough guesses, then polish the best one."""
    rng, best = np.random.default_rng(seed), (None, np.inf)
    for i in range(starts):
        k = guess(track, 1.5)
        k[:, 4:6] += 0.3 * rng.standard_normal((len(k), 2))
        k[:, 6:] += 3.0 * rng.standard_normal((len(k), 3))
        k, c = optimise(track, k, gens, 40, 1.5, seed + i, limits)
        if c < best[1]:
            best = k, c
    for sigma in (0.5, 0.3):
        best = optimise(track, best[0], gens, 40, sigma, seed, limits)
    return best


def track_of(level, seed):
    """What the first observation of this scenario announces (nominal poses only)."""
    from .envs import _scenario, _single
    s = _scenario(level, seed)
    env = _single(level)
    return {"start": s["pos"][0, 0].astype(float), "gates_pos": s["nominal_gates_pos"][0].astype(float),
            "gates_quat": s["nominal_gates_quat"][0].astype(float),
            "obstacles_pos": s["nominal_obstacles_pos"][0].astype(float),
            "sequence": np.asarray(env.data.gate_sequence), "direction": np.asarray(env.data.gate_sequence_direction).astype(float)}


def _job(a):
    level, seed, limits = a
    t = time.time()
    k, c = solve(track_of(level, seed), limits, seed=seed)
    return k, c, time.time() - t


def plans(level, seeds, limits=ONLINE):
    out = run(_job, [(level, s, limits) for s in seeds])
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", help="tuned plan whose tracker gains are used")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--pace", type=float, default=1.2)
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    base, seeds = load(a.plan), list(SPLITS[a.split])
    knots, c, sec = plans(a.level, seeds)
    b = fly(knots, DEFAULTS | base["params"] | {"pace": a.pace}, base["features"], a.level, seeds, 0, MAX_STEPS)
    s = stats(b)
    print(f"online({a.plan})", f"level{a.level}", a.split, s)
    print("plan cost median", np.median(c).round(2), "planning time", sec.mean().round(1), "s")
    if not a.no_log:
        ledger.append({"kind": "eval", "change": "recheck", "policy": f"online({a.plan})", "level": a.level,
                       "split": a.split, **s, "settings": vars(a), "planning_s": round(float(sec.mean()), 1),
                       "verdict": "", "note": a.note})


if __name__ == "__main__":
    main()
