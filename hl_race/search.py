"""Tune knots and gains together in the simulator with CMA-ES. Dev or train seeds only.

python -m hl_race.search PLAN --save NAME [--gens 100] [--fail 6]

An episode is worth its race time (plus a small cost for crossing gates off centre), or --fail plus
0.8 per missing gate if it crashed. --speed sets the trade between speed and reliability. Each
generation draws fresh seeds and fresh process noise shared by all candidates; finalists are
compared on every seed of the split.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from hl_walker.search import CMAES

from .pool import fly as pool_fly

from . import ledger
from .envs import SPLITS
from .evaluate import load, save, stats
from .plan import HIGH, LOW, SCALE
from .policy import DEFAULTS, SPACE

HORIZON = 300  # steps; a run this slow has lost anyway


MARGIN = 0.12  # cost of crossing one gate 0.1 m off centre; makes near misses count, not only hits


def value(b, fail, speed=1.0):
    off = (np.nan_to_num(b.offset) ** 2).sum((1, 2)) / 0.01
    return (np.where(b.finished, 5 + speed * (np.nan_to_num(b.time) - 5), fail + 0.8 * (b.offset.shape[1] - b.gates))
            + MARGIN * off)


def search(plan, level, gens, pop, seeds_per, sigma, fail, speed=1.0, seed=0, budget=None, verbose=True, split="train"):
    k0 = np.array(plan["knots"])
    p0 = np.array([(DEFAULTS | plan["params"])[n] for n in SPACE])
    ps, pl, ph = (np.array([SPACE[n][i] for n in SPACE]) for i in (1, 2, 3))
    nk, rng = k0.size, np.random.default_rng(seed)

    def decode(x):
        x = np.atleast_2d(x)
        k = np.clip(k0 + 0.5 * x[:, :nk].reshape(-1, *k0.shape) * SCALE, LOW, HIGH)
        return k, np.clip(p0 + x[:, nk:] * ps, pl, ph)

    def fly(k, p, seeds, noise):
        m = len(seeds)
        b = pool_fly(np.repeat(k, m, 0), {n: np.repeat(p[:, i], m) for i, n in enumerate(SPACE)},
                     plan["features"], level, np.tile(seeds, len(k)), noise, HORIZON)
        return b, value(b, fail, speed).reshape(len(k), m).mean(1)

    es = CMAES(nk + len(SPACE), pop, sigma, rng)
    steps, curve, hall, t0 = 0, [], [], time.time()
    for g in range(gens):
        seeds = rng.choice(list(SPLITS[split]), seeds_per, replace=False)
        xs = es.ask()
        b, v = fly(*decode(xs), seeds, int(rng.integers(1 << 30)))
        es.tell(xs, -v)
        steps += int(b.steps.sum())
        hall.append((v.min(), xs[v.argmin()]))
        curve.append([steps, round(float(v.min()), 3), round(float(np.median(v)), 3), round(float(b.finished.mean()), 3)])
        if verbose and (g % 10 == 0 or g == gens - 1):
            print(f"g{g} {time.time()-t0:.0f}s steps={steps/1e6:.2f}M best={v.min():.3f} med={np.median(v):.3f} "
                  f"success={b.finished.mean():.2f} sigma={es.sigma:.3f}", flush=True)
        if budget and time.time() - t0 > budget:
            break
    # finalists: start, CMA mean, late generation winners; same seeds and noise for all
    late = [x for _, x in sorted(hall[-25:], key=lambda t: t[0])[:6]]
    k, p = decode(np.stack([np.zeros(nk + len(SPACE)), es.mean, *late]))
    every = list(SPLITS[split])
    runs = [fly(k, p, every, s) for s in ((11, 12) if len(every) < 200 else (11,))]
    steps += sum(int(b.steps.sum()) for b, _ in runs)
    total = sum(v for _, v in runs) / len(runs)
    i = int(total.argmin())
    again, v = fly(k[i:i + 1], p[i:i + 1], every * max(1, 256 // len(every)), 13)  # fresh noise, so the pick is not flattered
    return k[i], dict(zip(SPACE, p[i])), float(v[0]), again, steps, curve, i


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("--save", required=True)
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--split", choices=("dev", "train"), default="train")
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--seeds-per", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--fail", type=float, default=6.0)
    ap.add_argument("--speed", type=float, default=1.0, help="weight of a second of race time")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--change", default="scalar")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    plan = load(a.plan)
    k, p, v, b, steps, curve, pick = search(plan, a.level, a.gens, a.pop, a.seeds_per, a.sigma, a.fail,
                                            a.speed, a.rng, a.minutes and a.minutes * 60, split=a.split)
    s = stats(b) | {"env_steps": steps + int(b.steps.sum())}
    save(a.save, k, p, plan["features"])
    print(a.save, "value", round(v, 4), "pick", pick, s)
    ledger.append({"kind": "search", "change": a.change, "policy": a.save, "level": a.level, "split": a.split,
                   **s, "objective": round(v, 4), "settings": vars(a), "curve": curve,
                   "params": {n: round(float(x), 5) for n, x in p.items()}, "knots": np.round(k, 4).tolist(),
                   "verdict": "start kept" if pick == 0 else "", "note": a.note})


if __name__ == "__main__":
    main()
