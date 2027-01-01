"""CMA-ES over the named scalars of a policy. Dev seeds only; structure changes by editing code.

python -m hl_humanoid.search POLICY [--init CONFIG] [--minutes M] [--physics euler|rk4]

Candidates run in the batched simulator. Finalists are then scored in the official env on all
20 dev seeds, and a config is only replaced if it beats the current one there.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from hl_walker.search import CMAES

from .envs import SPLITS
from .evaluate import evaluate, record, stats
from .policies import CONFIG_DIR, POLICIES, load_config
from .sim import BatchSim, simulate, start_states


def robust(scores) -> float:
    return float(np.mean(scores) - 0.2 * np.std(scores))


def search(name, init, minutes, pop, seeds_per, sigma, rng_seed, horizon, physics, threads=4):
    cls = POLICIES[name.split("@")[0]]
    keys = list(cls.SPACE)
    x0 = np.array([init.get(k, cls.SPACE[k][0]) for k in keys])
    sd, lo, hi = (np.array([cls.SPACE[k][i] for k in keys]) for i in (1, 2, 3))
    decode = lambda x: dict(zip(keys, np.clip(x0 + sd * x, lo, hi).round(5).tolist()))
    rng = np.random.default_rng(rng_seed)
    es = CMAES(len(keys), pop, sigma, rng)
    sim, dev = BatchSim(threads, physics), start_states(SPLITS["dev"])
    curve, tops, t0, g = [], [], time.time(), 0
    while time.time() - t0 < 60 * minutes:
        xs = es.ask()
        cands = [decode(x) for x in xs]
        pick = rng.choice(len(dev), seeds_per, replace=False)
        policy = cls([c for c in cands for _ in pick])
        score, steps, dist = simulate(policy, np.tile(dev[pick], (pop, 1)), sim, horizon)
        vals = np.array([robust(s) for s in score.reshape(pop, -1)])
        es.tell(xs, vals)
        b = int(np.argmax(vals))
        tops.append((vals[b], cands[b]))
        curve.append([sim.env_steps, round(float(vals[b]), 1)])
        if g % 20 == 0:
            print(f"g{g} {time.time() - t0:.0f}s {sim.env_steps / 1e6:.2f}M best={vals[b]:.0f} med={np.median(vals):.0f} "
                  f"len={steps.mean():.0f} v={np.sum(dist) / steps.sum() / 0.015:.2f} sig={es.sigma:.2f}", flush=True)
        g += 1
    # recent winners + the CMA mean, re-ranked on all dev seeds
    recent = sorted(tops[-max(20, g // 4):], key=lambda t: -t[0])[:11]
    final = [decode(es.mean)] + [c for _, c in recent]
    exact = BatchSim(threads, "rk4")
    score, *_ = simulate(cls([c for c in final for _ in dev]), np.tile(dev, (len(final), 1)), exact)
    order = np.argsort([-robust(s) for s in score.reshape(len(final), -1)])
    return [final[i] for i in order[:3]], sim.env_steps + exact.env_steps, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--init", help="config to start from, or 'defaults' (default: the policy's own)")
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--seeds-per", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--physics", choices=["rk4", "euler"], default="euler")
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--change", default="scalar")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    space = POLICIES[a.policy.split("@")[0]].SPACE
    init = {} if a.init == "defaults" else {k: v for k, v in load_config(a.init or a.policy).items() if k in space}
    top, steps, curve = search(a.policy, init, a.minutes, a.pop, a.seeds_per, a.sigma, a.rng,
                               a.horizon, a.physics, a.threads)
    runs = [(c, evaluate(a.policy, "dev", c)) for c in top]
    path = CONFIG_DIR / f"{a.policy}.json"
    old = evaluate(a.policy, "dev", load_config(a.policy)) if path.exists() else []
    steps += sum(e.steps for _, eps in runs for e in eps) + sum(e.steps for e in old)
    params, eps = max(runs, key=lambda r: robust([e.score for e in r[1]]))
    value = robust([e.score for e in eps])
    adopted = not old or value > robust([e.score for e in old])
    if adopted:
        path.write_text(json.dumps(params, indent=1) + "\n")
    s = stats(eps) | {"env_steps": steps}
    verdict = "adopted" if adopted else "rejected"
    print(a.policy, verdict, s, flush=True)
    record({"kind": "search", "change": a.change, "policy": a.policy, "split": "dev", **s, "objective": value,
            "params": params, "curve": curve[:: max(1, len(curve) // 50)], "settings": vars(a),
            "verdict": verdict, "note": a.note})


if __name__ == "__main__":
    main()
