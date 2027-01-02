"""Scalar tuning with CMA-ES. Dev seeds only; structure is changed by editing code.

python -m hl_walker.search POLICY [--init CONFIG] [--gens N] [--goal return|walk]

Each generation draws a fresh subset of dev seeds (shared by all candidates), and the
final pick is made on all 20 dev seeds, so one lucky reset cannot win.

Physics is ~75% of the run time, so the saving is in not simulating losers: every candidate
runs one seed, and only the better half (all CMA-ES looks at) runs the remaining ones.
--horizon shortens episodes during the search; the final pick always uses full episodes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from . import ledger
from .envs import MAX_STEPS, SPLITS
from .evaluate import _init, run_one, stats
from .policies import POLICIES
from .policies.registry import CONFIG_DIR, load_config

WALK_SPEED = 1.3  # m/s
STEP_LENGTH = 0.6  # m, a person's step at that speed


def objective(eps, goal: str, horizon: int = MAX_STEPS) -> float:
    if goal == "walk":
        # survive at walking speed, with real steps: reach past the other foot, plant without
        # sliding, always keep a foot down, alternate feet, stay upright, do not shake
        vals = [e.steps / horizon * (1 + 4 * math.exp(-((e.speed - WALK_SPEED) / 0.5) ** 2)
                                     + 4 * min(max(e.step_length / STEP_LENGTH, 0), 1) - 2 * e.slip
                                     - 3 * e.flight - 3 * e.repeats - 2 * e.effort - 2 * e.lean) for e in eps]
    else:
        vals = [e.score for e in eps]
    return float(np.mean(vals) - 0.2 * np.std(vals))


class CMAES:
    """Standard (mu/mu_w, lambda)-CMA-ES in coordinates scaled by the per-parameter sigma."""

    def __init__(self, n, pop, sigma, rng):
        self.n, self.pop, self.sigma, self.rng = n, pop, sigma, rng
        mu = pop // 2
        w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w**2).sum()
        m = self.mueff
        self.cc = (4 + m / n) / (n + 4 + 2 * m / n)
        self.cs = (m + 2) / (n + m + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + m)
        self.cmu = min(1 - self.c1, 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.damps = 1 + 2 * max(0, math.sqrt((m - 1) / (n + 1)) - 1) + self.cs
        self.chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean, self.C = np.zeros(n), np.eye(n)
        self.pc, self.ps, self.g = np.zeros(n), np.zeros(n), 0

    def ask(self):
        d, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d, 1e-14))
        return self.mean + self.sigma * (self.rng.standard_normal((self.pop, self.n)) * self.D) @ self.B.T

    def tell(self, xs, scores):
        self.g += 1
        best = xs[np.argsort(-np.asarray(scores))[: len(self.w)]]
        y = (best - self.mean) / self.sigma
        yw = self.w @ y
        self.mean = self.mean + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (
            self.B @ ((self.B.T @ yw) / self.D))
        norm = np.linalg.norm(self.ps)
        h = norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.g)) < (1.4 + 2 / (self.n + 1)) * self.chi
        self.pc = (1 - self.cc) * self.pc + h * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * np.outer(self.pc, self.pc)
                  + self.cmu * (y.T * self.w) @ y)
        self.sigma *= math.exp(min(1, (self.cs / self.damps) * (norm / self.chi - 1)))


def search(name, init, gens, pop, seeds_per, goal, sigma, seed, horizon=MAX_STEPS, workers=None, verbose=True):
    space = POLICIES[name.split("@")[0]].SPACE
    keys = list(space)
    x0 = np.array([init.get(k, space[k][0]) for k in keys])
    sd, lo, hi = (np.array([space[k][i] for k in keys]) for i in (1, 2, 3))
    decode = lambda x: dict(zip(keys, np.clip(x0 + sd * x, lo, hi).round(5).tolist()))
    rng = np.random.default_rng(seed)
    es = CMAES(len(keys), pop, sigma, rng)
    steps, episodes, curve, pool_best = 0, 0, [], [(-math.inf, init)]

    with Pool(workers, initializer=_init) as pool:
        def run(cands, seeds, hor):
            nonlocal steps, episodes
            eps = pool.map(run_one, [(name, c, s, hor) for c in cands for s in seeds], chunksize=2)
            steps += sum(e.steps for e in eps)
            episodes += len(eps)
            k = len(seeds)
            return [eps[i * k:(i + 1) * k] for i in range(len(cands))]

        def race(cands, seeds):
            first = run(cands, seeds[:1], horizon)
            vals = np.array([objective(e, goal, horizon) for e in first])
            order = np.argsort(-vals)
            keep, drop = order[: pop // 2], order[pop // 2:]
            rest = run([cands[i] for i in keep], seeds[1:], horizon)
            for i, e in zip(keep, rest):
                vals[i] = objective(first[i] + e, goal, horizon)
            vals[drop] = np.minimum(vals[drop], vals[keep].min() - 1e-6)  # never outrank a survivor
            return vals

        for g in range(gens):
            seeds = rng.choice(list(SPLITS["dev"]), seeds_per, replace=False).tolist()
            xs = es.ask()
            vals = race([decode(x) for x in xs], seeds)
            es.tell(xs, vals)
            pool_best.append((max(vals), decode(xs[int(np.argmax(vals))])))
            curve.append([steps, round(float(max(vals)), 2)])
            if verbose and (g % 20 == 0 or g == gens - 1):
                print(f"g{g} steps={steps/1e6:.2f}M best={max(vals):.1f} med={np.median(vals):.1f} sig={es.sigma:.3f}", flush=True)
        # final selection on every dev seed: init, CMA mean, top generation winners
        finalists = [init or decode(np.zeros(len(keys))), decode(es.mean)]
        finalists += [c for _, c in sorted(pool_best, key=lambda t: -t[0])[:12]]
        full = run(finalists, list(SPLITS["dev"]), MAX_STEPS)
    value, eps, params = max(((objective(e, goal), e, c) for e, c in zip(full, finalists)), key=lambda t: t[0])
    return params, value, eps, steps, episodes, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--init", help="config to start from, or 'defaults' (default: the policy's own)")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="override starting parameters")
    ap.add_argument("--save", help="config name to write if it beats the current one")
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--seeds-per", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=MAX_STEPS)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--goal", choices=["return", "walk"], default="return")
    ap.add_argument("--workers", type=int, help="processes (default: all cores)")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--change", default="scalar")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    save = a.save or a.policy
    space = POLICIES[a.policy.split("@")[0]].SPACE
    init = {} if a.init == "defaults" else {
        k: v for k, v in load_config(a.init or a.policy).items() if k in space}
    t = time.time()
    init |= dict((k, float(v)) for k, v in (kv.split("=") for kv in a.set))
    params, value, eps, steps, episodes, curve = search(
        a.policy, init, a.gens, a.pop, a.seeds_per, a.goal, a.sigma, a.rng, a.horizon, a.workers)

    path = CONFIG_DIR / f"{save}.json"
    old = [r["objective"] for r in ledger.read()
           if r["kind"] == "search" and r["policy"] == save and r["verdict"] == "adopted"]
    adopted = not path.exists() or not old or value > old[-1]
    if adopted:
        path.write_text(json.dumps(params, indent=1) + "\n")
    s = stats(eps) | {"env_steps": steps}
    print(save, "adopted" if adopted else "rejected", round(value, 2), s, f"{time.time() - t:.0f}s")
    ledger.append({"kind": "search", "change": a.change, "policy": save, "split": "dev", **s,
                   "search_episodes": episodes, "objective": value, "goal": a.goal,
                   "params": params, "curve": curve, "settings": vars(a),
                   "verdict": "adopted" if adopted else "rejected", "note": a.note})
    ledger.write_summary()


if __name__ == "__main__":
    main()
