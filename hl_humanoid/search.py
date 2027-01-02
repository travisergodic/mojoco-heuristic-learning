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
from .sim import DT, BatchSim, random_worlds, simulate, start_states


def disturb(rng, states, kick, noise, horizon, every=150):
    """Extra reset noise and a random shove every ~2 s, shared by all candidates of a generation."""
    states = states.copy()
    states[:, 3:8] += rng.uniform(-noise, noise, (len(states), 5))  # torso height and tilt, as Gym's reset does
    states[:, 4:8] /= np.linalg.norm(states[:, 4:8], axis=1, keepdims=True)
    states[:, 8:25] += rng.uniform(-noise, noise, (len(states), 17))
    states[:, 25:48] += rng.uniform(-noise, noise, (len(states), 23))
    kicks = {}
    for t in range(every, horizon, every):
        ang = rng.uniform(0, 2 * np.pi, len(states))
        size = kick * rng.uniform(0.3, 1.0, len(states))
        kicks[t + int(rng.integers(-40, 40))] = np.stack([size * np.cos(ang), size * np.sin(ang)], 1)
    return states, kicks


def shaped(steps, dist, forward, speed):
    """Search reward minus official return: speed is worth `forward` times as much, and nothing
    above the target speed if one is given (so overspeeding is never worth a risk)."""
    v = dist / steps / DT
    return 1.25 * steps * (forward * (np.minimum(v, speed) if speed else v) - v)


def ready(steps, dist, vals, horizon, floor) -> bool:
    """Make it harder only once the better half both survives and still runs faster than `floor`."""
    best = np.argsort(-vals)[: len(vals) // 2]
    steps, dist = steps.reshape(len(vals), -1)[best], dist.reshape(len(vals), -1)[best]
    return steps.mean() > 0.85 * horizon and dist.sum() / steps.sum() / DT > floor


def robust(scores) -> float:
    return float(np.mean(scores) - 0.2 * np.std(scores))


def search(name, init, minutes, pop, seeds_per, sigma, rng_seed, horizon, physics, threads=4,
           forward=1.0, kick=0.0, noise=0.0, assist=0.0, speed=0.0, world=0.0, start_hard=1.0, only_new=False, floor=0.0):
    cls = POLICIES[name.split("@")[0]]
    keys = [k for k in cls.SPACE if not (only_new and k in cls.__base__.SPACE)]
    frozen = {k: v for k, v in init.items() if k not in keys}
    x0 = np.array([init.get(k, cls.SPACE[k][0]) for k in keys])
    sd, lo, hi = (np.array([cls.SPACE[k][i] for k in keys]) for i in (1, 2, 3))
    decode = lambda x: frozen | dict(zip(keys, np.clip(x0 + sd * x, lo, hi).round(5).tolist()))
    rng = np.random.default_rng(rng_seed)
    es = CMAES(len(keys), pop, sigma, rng)
    sim, dev = BatchSim(threads, physics), start_states(SPLITS["dev"])
    curve, tops, t0, g = [], [], time.time(), 0
    gain, hard = assist, start_hard  # hard: difficulty from 0 to 1, scales shoves, reset noise and worlds
    while time.time() - t0 < 60 * minutes:
        xs = es.ask()
        cands = [decode(x) for x in xs]
        pick = rng.choice(len(dev), seeds_per, replace=False)
        policy = cls([c for c in cands for _ in pick])
        start, kicks = disturb(rng, dev[pick], hard * kick, hard * noise, horizon) if kick or noise else (dev[pick], {})
        score, steps, dist = simulate(policy, np.tile(start, (pop, 1)), sim, horizon,
                                      {t: np.tile(k, (pop, 1)) for t, k in kicks.items()}, (gain, speed),
                                      random_worlds(rng, seeds_per, hard * world, physics) * pop if world else None)
        score += shaped(steps, dist, forward, speed)
        vals = np.array([robust(s) for s in score.reshape(pop, -1)])
        es.tell(xs, vals)
        b = int(np.argmax(vals))
        tops.append((vals[b], cands[b]))
        curve.append([sim.env_steps, round(float(vals[b]), 1)])
        # the harness fades only while the better half of the generation still survives
        if gain and np.median(steps) > 0.8 * horizon:
            gain = gain * 0.93 if gain > 0.01 else 0.0
            tops.clear()  # older scores were easier to get
        elif not gain and hard < 1 and ready(steps, dist, vals, horizon, floor):
            hard = min(1.0, hard + 0.02)
            tops.clear()
        if g % 20 == 0:
            print(f"g{g} a={gain:.3f} hard={hard:.2f} {time.time() - t0:.0f}s {sim.env_steps / 1e6:.2f}M best={vals[b]:.0f} med={np.median(vals):.0f} "
                  f"len={steps.mean():.0f} v={np.sum(dist) / steps.sum() / 0.015:.2f} sig={es.sigma:.2f}", flush=True)
        g += 1
    # recent winners + the CMA mean, re-ranked on all dev seeds
    recent = sorted(tops[-max(20, g // 4):], key=lambda t: -t[0])[:11]
    print(f"difficulty reached {hard:.2f}", flush=True)
    final = [decode(es.mean)] + [c for _, c in recent]
    exact = BatchSim(threads, "rk4")
    if kick or world:
        dev = np.tile(dev, (3, 1))  # three different disturbances per dev seed
    start, kicks = disturb(np.random.default_rng(99), dev, kick, noise, 1000) if kick or noise else (dev, {})
    score, steps, dist = simulate(cls([c for c in final for _ in dev]), np.tile(start, (len(final), 1)), exact, 1000,
                                  {t: np.tile(k, (len(final), 1)) for t, k in kicks.items()},
                                  worlds=random_worlds(np.random.default_rng(99), len(dev), world, "rk4") * len(final)
                                  if world else None)
    print("finalists: falls", (steps < 1000).reshape(len(final), -1).sum(1), "speed",
          (dist / steps / DT).reshape(len(final), -1).mean(1).round(2), flush=True)
    score += shaped(steps, dist, forward, speed)
    order = np.argsort([-robust(s) for s in score.reshape(len(final), -1)])
    return [final[i] for i in order[:3]], sim.env_steps + exact.env_steps, curve, hard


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
    ap.add_argument("--forward", type=float, default=1.0, help="weight of forward speed while searching")
    ap.add_argument("--kick", type=float, default=0.0, help="random shoves of up to this many m/s")
    ap.add_argument("--noise", type=float, default=0.0, help="extra reset noise")
    ap.add_argument("--assist", type=float, default=0.0, help="initial strength of the virtual harness")
    ap.add_argument("--world", type=float, default=0.0, help="size of random friction/mass/motor/slope changes")
    ap.add_argument("--only-new", action="store_true", help="tune only what this class adds to its parent")
    ap.add_argument("--hard", type=float, default=1.0, help="initial difficulty; rises to 1 as the gait survives")
    ap.add_argument("--floor", type=float, default=0.0, help="difficulty only rises while average speed exceeds this")
    ap.add_argument("--speed", type=float, default=0.0, help="target speed for the harness and the speed bonus")
    ap.add_argument("--save", help="store as this variant, e.g. harmonic@fast")
    ap.add_argument("--change", default="scalar")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    space = POLICIES[a.policy.split("@")[0]].SPACE
    init = {} if a.init == "defaults" else {k: v for k, v in load_config(a.init or a.policy).items() if k in space}
    top, steps, curve, hard = search(a.policy, init, a.minutes, a.pop, a.seeds_per, a.sigma, a.rng,
                               a.horizon, a.physics, a.threads, a.forward, a.kick, a.noise, a.assist, a.speed, a.world, a.hard, a.only_new, a.floor)
    if a.kick or a.world:
        top = top[:1]  # ranked under disturbance; the undisturbed score must not overrule that
    runs = [(c, evaluate(a.policy, "dev", c)) for c in top]
    a.policy = a.save or a.policy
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
            "params": params, "curve": curve[:: max(1, len(curve) // 50)], "settings": vars(a), "final_difficulty": round(hard, 2),
            "verdict": verdict, "note": a.note})


if __name__ == "__main__":
    main()
