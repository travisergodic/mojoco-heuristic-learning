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
from .sim import DT, BatchSim, random_worlds, simulate, start_states, warm_up


class SepCMAES(CMAES):
    """CMA-ES with a diagonal covariance: learns step sizes (n+2)/3 times faster, which is what matters
    with ~200 parameters and a few hundred generations."""

    def __init__(self, n, pop, sigma, rng):
        super().__init__(n, pop, sigma, rng)
        boost = (n + 2) / 3
        self.c1, self.cmu = self.c1 * boost, self.cmu * boost
        if (total := self.c1 + self.cmu) > 0.9:
            self.c1, self.cmu = 0.9 * self.c1 / total, 0.9 * self.cmu / total
        self.C = np.ones(n)

    def ask(self):
        self.D, self.B = np.sqrt(np.maximum(self.C, 1e-14)), _Identity()
        return self.mean + self.sigma * self.rng.standard_normal((self.pop, self.n)) * self.D

    def tell(self, xs, scores):
        old, mean, sigma = self.C, self.mean, self.sigma
        self.C = np.zeros((self.n, self.n))  # the parent updates mean, paths and step size
        super().tell(xs, scores)
        y = (xs[np.argsort(-np.asarray(scores))[: len(self.w)]] - mean) / sigma
        self.C = (1 - self.c1 - self.cmu) * old + self.c1 * self.pc**2 + self.cmu * (self.w @ y**2)


class _Identity:
    T = property(lambda self: self)

    def __matmul__(self, x):
        return x


def disturb(rng, states, kick, noise, horizon, every=150, clean=0):
    """Extra reset noise and a random shove every ~2 s, shared by all candidates of a generation.
    The first `clean` rows are left exactly as they were."""
    original, states = states, states.copy()
    states[:, 3:8] += rng.uniform(-noise, noise, (len(states), 5))  # torso height and tilt, as Gym's reset does
    states[:, 4:8] /= np.linalg.norm(states[:, 4:8], axis=1, keepdims=True)
    states[:, 8:25] += rng.uniform(-noise, noise, (len(states), 17))
    states[:, 25:48] += rng.uniform(-noise, noise, (len(states), 23))
    states[:clean] = original[:clean]
    kicks = {}
    for t in range(every, horizon, every):
        ang = rng.uniform(0, 2 * np.pi, len(states))
        size = kick * rng.uniform(0.3, 1.0, len(states)) * (np.arange(len(states)) >= clean)
        kicks[t + int(rng.integers(-40, 40))] = np.stack([size * np.cos(ang), size * np.sin(ang)], 1)
    return states, kicks


def calm_worlds(rng, count, size, physics, clean):
    """random_worlds with the first `clean` models unmodified."""
    w = random_worlds(rng, count, size, physics)
    return [w[0]] * clean + w[clean:]


def shaped(steps, dist, forward, speed):
    """Search reward minus official return: speed is worth `forward` times as much, and nothing
    above the target speed if one is given (so overspeeding is never worth a risk)."""
    v = dist / steps / DT
    return 1.25 * steps * (forward * (np.minimum(v, speed) if speed else v) - v)


def ready(steps, dist, vals, horizon, floor, clean=0) -> bool:
    """Make it harder only once the better half both survives and still runs faster than `floor`
    (on the undisturbed rows, if there are any)."""
    best = np.argsort(-vals)[: len(vals) // 2]
    steps, dist = steps.reshape(len(vals), -1)[best], dist.reshape(len(vals), -1)[best]
    alive = steps.mean() > 0.85 * horizon
    if clean:
        steps, dist = steps[:, :clean], dist[:, :clean]
    return alive and dist.sum() / steps.sum() / DT > floor


def robust(scores) -> float:
    return float(np.mean(scores) - 0.2 * np.std(scores))


def search(name, init, minutes, pop, seeds_per, sigma, rng_seed, horizon, physics, threads=4,
           forward=1.0, kick=0.0, noise=0.0, assist=0.0, speed=0.0, world=0.0, start_hard=1.0, only_new=False, floor=0.0, clean=0, pin=(), look=0.0, rolling=None,
           sep=False, patience=0.0, checkpoint=None, drift=(), step_max=0.0, step_goal=0.0, also=(), waist_max=0.0, waist_goal=0.0):
    cls = POLICIES[name.split("@")[0]]
    init = init | dict(pin)
    keys = [k for k in cls.SPACE if k not in dict(pin) and (k in also or not (only_new and k in cls.__base__.SPACE))]
    frozen = {k: v for k, v in init.items() if k not in keys}
    x0 = np.array([init.get(k, cls.SPACE[k][0]) for k in keys])
    sd, lo, hi = (np.array([cls.SPACE[k][i] for k in keys]) for i in (1, 2, 3))
    decode = lambda x: frozen | dict(zip(keys, np.clip(x0 + sd * x, lo, hi).round(5).tolist()))
    rng = np.random.default_rng(rng_seed)
    es = (SepCMAES if sep else CMAES)(len(keys), pop, sigma, rng)
    sim, dev = BatchSim(threads, physics), start_states(SPLITS["dev"])
    curve, tops, t0, g = [], [], time.time(), 0
    gain, hard = assist, start_hard  # hard: difficulty from 0 to 1, scales shoves, reset noise and worlds
    saved = best_at = time.time()
    mean_falls = 0.0  # share of the current mean's own long runs that ended in a fall, since the last print
    falling = 0.0  # the same share, smoothed over about ten generations; a drift waits while it is high
    trend, best_trend = None, -np.inf  # smoothed median score, for the plateau test
    while time.time() - t0 < 60 * minutes:
        xs = es.ask()
        if step_max:
            better = np.argsort(-vals)[: pop // 2] if g else []
            length = (sim.step_sum.reshape(pop, -1)[better].sum() / max(1, sim.step_count.reshape(pop, -1)[better].sum())
                      if g else np.inf)  # what the better half really does
        if step_goal and g % 5 == 4 and length < step_max + 0.01 and ready(steps, dist, vals, horizon, floor):
            step_max = max(step_goal, step_max - 0.01)
        if waist_max:
            better = np.argsort(-vals)[: pop // 2] if g else []
            bend = (sim.bend_sum.reshape(pop, -1)[better].sum() / steps.reshape(pop, -1)[better].sum()) if g else np.inf
        if waist_goal and g % 5 == 4 and bend < waist_max + 0.02 and ready(steps, dist, vals, horizon, floor):
            waist_max = max(waist_goal, waist_max - 0.01)
        if drift and g % 5 == 4 and falling < 0.1 and ready(steps, dist, vals, horizon, floor):  # last generation coped: move on
            for k, by in drift:
                frozen[k] = round(frozen[k] + by, 5)
        cands = [decode(x) for x in xs]
        pick = rng.choice(len(dev), seeds_per, replace=False)
        base, warm = dev[pick], None
        if rolling:  # every candidate takes over the same mid-run states, reached by the current mean
            got = warm_up(cls([decode(es.mean)] * seeds_per), base, sim, rng.integers(rolling[0], rolling[1], seeds_per))
            if got:
                take = np.arange(seeds_per) % len(got[0])
                base, lift = got[0][take], lambda a: np.concatenate([a[take]] * pop)
                warm = lift(got[1]), {k: lift(v) for k, v in got[2].items()}
                mean_falls += got[3].mean()
                falling += 0.1 * (got[3].mean() - falling)
        policy = cls([c for c in cands for _ in pick])
        start, kicks = disturb(rng, base, hard * kick, 0.0 if warm else hard * noise, horizon, clean=clean,
                                every=min(150, horizon // 2)) if kick or noise else (base, {})
        score, steps, dist = simulate(policy, np.tile(start, (pop, 1)), sim, horizon,
                                      {t: np.tile(k, (pop, 1)) for t, k in kicks.items()}, (gain, speed),
                                      calm_worlds(rng, seeds_per, hard * world, physics, clean) * pop if world else None, look, warm, step_max, waist_max)
        fw = np.tile(np.where(np.arange(seeds_per) < clean, forward, 1.0), pop) if clean else forward
        score += shaped(steps, dist, fw, speed)
        vals = np.array([robust(s) for s in score.reshape(pop, -1)])
        es.tell(xs, vals)
        b = int(np.argmax(vals))
        tops.append((vals[b], cands[b]))
        curve.append([sim.env_steps, round(float(vals[b]), 1)])
        # the harness fades only while the better half of the generation still survives
        if gain and np.median(steps) > 0.8 * horizon and ready(steps, dist, vals, 0, floor):
            gain = gain * 0.93 if gain > 0.01 else 0.0
            tops.clear()  # older scores were easier to get
        elif not gain and hard < 1 and ready(steps, dist, vals, horizon, floor, clean):
            hard, best_trend = min(1.0, hard + 0.02), -np.inf
            tops.clear()
        if g % 20 == 0:
            calm = (dist / steps / DT).reshape(pop, -1)[:, :clean].mean() if clean else 0
            print(f"g{g} a={gain:.3f} calm={calm:.2f} hard={hard:.2f} {time.time() - t0:.0f}s {sim.env_steps / 1e6:.2f}M best={vals[b]:.0f} med={np.median(vals):.0f} "
                  f"len={steps.mean():.0f} v={np.sum(dist) / steps.sum() / 0.015:.2f} sig={es.sigma:.2f}"
                  + (f" meanfall={mean_falls / min(20, g + 1):.0%}" if rolling else ""), flush=True)
            if step_max:
                print(f"    step limit {step_max:.2f} m, real {length:.2f} m", flush=True)
            if waist_max:
                print(f"    waist limit {waist_max:.2f} rad, real {bend:.2f} rad", flush=True)
            if drift:
                print("   ", {k: frozen[k] for k, _ in drift}, flush=True)
            mean_falls = 0.0
        g += 1
        trend = float(np.median(vals)) if trend is None else 0.95 * trend + 0.05 * float(np.median(vals))
        if trend > best_trend + 0.002 * abs(best_trend) or gain or not np.isfinite(best_trend):
            best_trend, best_at = trend, time.time()
        if checkpoint and time.time() - saved > 180:
            checkpoint.write_text(json.dumps(decode(es.mean), indent=1))
            saved = time.time()
        if patience and time.time() - best_at > 60 * patience:
            print(f"no progress for {patience} min, stopping", flush=True)
            break
    # recent winners + the CMA mean, re-ranked on all dev seeds
    recent = sorted(tops[-max(20, g // 4):], key=lambda t: -t[0])[:11]
    print(f"difficulty reached {hard:.2f}", flush=True)
    final = [decode(es.mean)] + [c for _, c in recent]
    exact = BatchSim(threads, "rk4")
    if kick or world:
        quiet = len(dev) if clean else 0
        dev = np.tile(dev, (4 if clean else 3, 1))  # three different disturbances per dev seed
    else:
        quiet = 0
    start, kicks = disturb(np.random.default_rng(99), dev, kick, noise, 1000, clean=quiet) if kick or noise else (dev, {})
    score, steps, dist = simulate(cls([c for c in final for _ in dev]), np.tile(start, (len(final), 1)), exact, 1000,
                                  {t: np.tile(k, (len(final), 1)) for t, k in kicks.items()},
                                  worlds=calm_worlds(np.random.default_rng(99), len(dev), world, "rk4", quiet) * len(final)
                                  if world else None, look=look)
    if quiet:
        forward = np.tile(np.where(np.arange(len(dev)) < quiet, forward, 1.0), len(final))
        print("finalists undisturbed speed", (dist / steps / DT).reshape(len(final), -1)[:, :quiet].mean(1).round(2), flush=True)
    print("finalists: falls", (steps < 1000).reshape(len(final), -1).sum(1), "speed",
          (dist / steps / DT).reshape(len(final), -1).mean(1).round(2), flush=True)
    if rolling:  # the averaged parameters have repeatedly been steadier than any single lucky candidate
        return final[:1], sim.env_steps + exact.env_steps, curve, hard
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
    ap.add_argument("--also", nargs="*", default=[], help="with --only-new: tune these inherited parameters too")
    ap.add_argument("--hard", type=float, default=1.0, help="initial difficulty; rises to 1 as the gait survives")
    ap.add_argument("--floor", type=float, default=0.0, help="the harness only fades and difficulty only rises while average speed exceeds this")
    ap.add_argument("--speed", type=float, default=0.0, help="target speed for the harness and the speed bonus")
    ap.add_argument("--clean", type=int, default=0, help="this many seeds per generation run undisturbed; only they earn "
                    "the speed bonus, the disturbed ones just have to survive")
    ap.add_argument("--pin", nargs="*", default=[], metavar="NAME=VALUE", help="hold these parameters fixed while tuning the rest")
    ap.add_argument("--look", type=float, default=0.0, help="weight of the posture cost (see sim.posture_cost)")
    ap.add_argument("--rolling", type=int, nargs=2, metavar=("FROM", "TO"), help="candidates take over the current mean's "
                    "run somewhere in this range of steps, so a short --horizon is enough")
    ap.add_argument("--drift", nargs="*", default=[], metavar="NAME=STEP", help="push a pinned parameter by STEP every few "
                    "generations, as long as most segments survive and stay above --floor")
    ap.add_argument("--step", type=float, nargs=2, default=(0.0, 0.0), metavar=("FROM", "TO"), help="longest step in metres "
                    "before it costs score; tightened by 1 cm at a time, only once the real steps are that short")
    ap.add_argument("--waist", type=float, nargs=2, default=(0.0, 0.0), metavar=("FROM", "TO"), help="largest average forward "
                    "bend of the waist in radians, tightened in the same way as --step")
    ap.add_argument("--sep", action="store_true", help="diagonal covariance, for many parameters")
    ap.add_argument("--patience", type=float, default=0.0, help="stop after this many minutes without progress")
    ap.add_argument("--save", help="store as this variant, e.g. harmonic@fast")
    ap.add_argument("--change", default="scalar")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    space = POLICIES[a.policy.split("@")[0]].SPACE
    init = {} if a.init == "defaults" else {k: v for k, v in load_config(a.init or a.policy).items() if k in space}
    top, steps, curve, hard = search(a.policy, init, a.minutes, a.pop, a.seeds_per, a.sigma, a.rng,
                               a.horizon, a.physics, a.threads, a.forward, a.kick, a.noise, a.assist, a.speed, a.world, a.hard, a.only_new, a.floor, a.clean,
                                     [(k, float(v)) for k, v in (p.split("=") for p in a.pin)], a.look, a.rolling, a.sep, a.patience,
                                     CONFIG_DIR / f"{a.save or a.policy}.part.json",
                                     [(k, float(v)) for k, v in (d.split("=") for d in a.drift)], *a.step, a.also, *a.waist)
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
