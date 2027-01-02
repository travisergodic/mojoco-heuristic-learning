"""Would it survive in front of an audience? Same policy, unfriendly conditions, official env.

python -m hl_humanoid.stress POLICY [--split dev|holdout|audit] [--episodes 20] [--only push_side ...]

A fall is a fall: nothing is retried or dropped. Use dev while developing; holdout/audit are for the
final report only.
"""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import get_context

import gymnasium as gym
import numpy as np

from .envs import ENV_ID, SPLITS, rollout
from .evaluate import RESULTS, stats
from .policies import make_policy
from .sim import DT, vary

PUSH_EVERY = 200  # steps = 3 s

# name -> settings; an empty dict is the unmodified benchmark env
SCENARIOS = {
    "nominal": {},
    "long_60s": {"steps": 4000},
    "reset_noise_x5": {"reset_noise": 0.05},
    "push_front_0.5": {"push": (0.5, 0.0)},
    "push_back_0.5": {"push": (-0.5, 0.0)},
    "push_side_0.5": {"push": (0.0, 0.5)},
    "push_any_1.0": {"push_random": 1.0},
    "friction_x0.6": {"friction": 0.6},
    "friction_x1.5": {"friction": 1.5},
    "torso_mass_+15%": {"torso_mass": 1.15},
    "motors_-10%": {"gear": 0.9},
    "slope_up_2deg": {"slope": 2.0},
    "slope_down_2deg": {"slope": -2.0},
    "sensor_noise": {"obs_noise": 0.02},
    "all_mild": {"reset_noise": 0.03, "push_random": 0.5, "friction": 0.8, "torso_mass": 1.07, "gear": 0.95,
                 "slope": -1.0, "obs_noise": 0.01},
}
# Beyond what the search trained on, to find where the safe range ends. Run with --limits.
LIMITS = {
    "long_5min": {"steps": 20000},
    "push_any_1.5": {"push_random": 1.5},
    "push_any_2.0": {"push_random": 2.0},
    "friction_x0.4": {"friction": 0.4},
    "friction_x2.5": {"friction": 2.5},
    "torso_mass_+30%": {"torso_mass": 1.3},
    "motors_-20%": {"gear": 0.8},
    "slope_up_5deg": {"slope": 5.0},
    "slope_down_5deg": {"slope": -5.0},
    "sensor_noise_x2": {"obs_noise": 0.04},
}
ALL = SCENARIOS | LIMITS


def make(cfg: dict, **kwargs) -> gym.Env:
    steps = cfg.get("steps", 1000)
    env = gym.make(ENV_ID, max_episode_steps=steps, reset_noise_scale=cfg.get("reset_noise", 0.01), **kwargs)
    vary(env.unwrapped.model, **{k: cfg[k] for k in ("friction", "torso_mass", "gear", "slope") if k in cfg})
    return env


class NoisySensors:
    def __init__(self, policy, scale, seed):
        self.policy, self.scale, self.seed = policy, scale, seed

    def reset(self):
        self.policy.reset()
        self.rng = np.random.default_rng(self.seed)

    def act(self, qpos, qvel, touch):
        n = self.rng.normal
        qpos = qpos + n(0, self.scale, qpos.shape)
        return self.policy.act(qpos, qvel + n(0, 5 * self.scale, qvel.shape), touch)


class NoisyNetwork(NoisySensors):
    def act_obs(self, obs, env):
        obs, n = obs.copy(), self.rng.normal
        obs[:22] += n(0, self.scale, 22)
        obs[22:45] += n(0, 5 * self.scale, 23)
        return self.policy.act_obs(obs, env)


def pusher(cfg: dict, seed: int):
    """Changes the whole body's velocity at once every 3 s; None if the scenario has no shoves."""
    rng = np.random.default_rng(seed)

    def on_step(step, obs, action, info, env):
        if step % PUSH_EVERY:
            return
        if "push" in cfg:
            kick = np.array(cfg["push"]) * ([1, 1] if rng.random() < 0.5 or cfg["push"][1] == 0 else [1, -1])
        else:
            ang = rng.uniform(0, 2 * np.pi)
            kick = cfg["push_random"] * np.array([np.cos(ang), np.sin(ang)])
        env.unwrapped.data.qvel[:2] += kick

    return on_step if "push" in cfg or "push_random" in cfg else None


def run(job):
    policy_name, scenario, seed = job
    cfg = ALL[scenario]
    env, policy = make(cfg), make_policy(policy_name)
    if "obs_noise" in cfg:
        policy = (NoisyNetwork if hasattr(policy, "act_obs") else NoisySensors)(policy, cfg["obs_noise"], seed)
    ep = rollout(policy, seed, env, cfg.get("steps", 1000), pusher(cfg, seed))
    env.close()
    return ep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--only", nargs="*", choices=ALL)
    ap.add_argument("--limits", action="store_true")
    ap.add_argument("--save", action="store_true", help="write results/humanoid/stress_*.csv")
    a = ap.parse_args()
    names, seeds = a.only or list(LIMITS if a.limits else SCENARIOS), list(SPLITS[a.split])[: a.episodes]
    with get_context("spawn").Pool(4) as pool:
        eps = pool.map(run, [(a.policy, n, s) for n in names for s in seeds], chunksize=2)
    rows = []
    for i, n in enumerate(names):
        part = eps[i * len(seeds):(i + 1) * len(seeds)]
        s = stats(part)
        rows.append({"scenario": n, "settings": json.dumps(ALL[n]), "episodes": len(part),
                     "falls": s["falls"], "speed": s["speed"], "mean": s["mean"], "min": s["min"],
                     "median_seconds": round(float(np.median([e.steps for e in part])) * DT, 1)})
        print(f"{n:16s} falls {s['falls']:3d}/{len(part)}  {s['speed']:.2f} m/s  mean {s['mean']:.0f}  min {s['min']:.0f}")
    print("total falls", sum(r["falls"] for r in rows), "/", len(eps))
    if a.save:
        out = RESULTS / f"{'limits' if a.limits else 'stress'}_{a.policy.replace(':', '_')}_{a.split}.csv"
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
