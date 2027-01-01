"""Look at a gait instead of its score: cadence, contacts, saturation, and how it falls.

python -m hl_humanoid.diagnose POLICY [--seed 0]
"""

from __future__ import annotations

import argparse

import numpy as np

from .envs import rollout, split_obs
from .policies import make_policy
from .sim import DT

NAMES = "abdY abdZ abdX RhipX RhipZ RhipY Rknee LhipX LhipZ LhipY Lknee Rsh1 Rsh2 Relb Lsh1 Lsh2 Lelb".split()


def trace(name, seed):
    rows, acts = [], []

    def on_step(step, obs, action, info, env):
        qpos, qvel, touch = (a[0] for a in split_obs(obs))
        w, x, y, z = qpos[3:7]
        rows.append([qpos[2], np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                     np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)), np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                     qvel[0], qvel[1], info["y_position"], *(touch > 0)])
        acts.append(np.abs(action) > 0.39)

    return rollout(make_policy(name), seed, on_step=on_step), np.array(rows), np.array(acts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ep, r, act = trace(a.policy, a.seed)
    print(ep)
    down = r[:, 7:] > 0
    strikes = (down[1:] & ~down[:-1]).sum(0) / (len(r) * DT)
    print("contact R/L", down.mean(0).round(2), "flight", (~down.any(1)).mean().round(2), "strikes/s", strikes.round(2))
    print("saturated", {n: v for n, v in zip(NAMES, act.mean(0).round(2).tolist()) if v > 0.1})
    print("   step  [z roll pitch yaw vx vy y]")
    for i in list(range(0, len(r), max(1, len(r) // 12))) + list(range(max(0, len(r) - 40), len(r), 5)):
        print(f"   {i:4d} ", r[i, :7].round(2).tolist())


if __name__ == "__main__":
    main()
