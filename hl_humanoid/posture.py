"""Does it look like a person running? Measured in the official env, with fixed limits.

python -m hl_humanoid.posture POLICY [--split compare] [--episodes 20]

Every quantity is a stride-scale property of the body, in degrees or metres:
    heading     |angle between the chest and the running direction|, one-second average
    lean, tilt  |forward/backward| and |sideways| torso angle
    waist       |twist or bend between chest and pelvis|, largest of the three joints
    hand_up     height of the higher hand above the shoulders (negative = below)
    hand_out    sideways distance of the wider hand from the body's midline
    lopsided    |left minus right| difference of mean leg angles (a skip or gallop is lopsided)
A policy passes if the 90th percentile of every quantity, after the first 2 s, is within LIMITS.
"""

from __future__ import annotations

import argparse
from multiprocessing import get_context

import numpy as np

from .envs import SPLITS, rollout, split_obs
from .policies import make_policy
from .stress import make

LIMITS = {"heading": 20.0, "lean": 20.0, "tilt": 12.0, "waist": 35.0, "hand_up": 0.0, "hand_out": 0.50, "lopsided": 15.0}
LEFT, RIGHT = slice(14, 18), slice(10, 14)  # qpos of the leg joints


def hands_in_torso(data) -> np.ndarray:
    """(2, 3): right and left hand in the torso frame (x forward, y left, z up)."""
    rot = data.body("torso").xmat.reshape(3, 3)
    return np.array([rot.T @ (data.geom(f"{s}_hand").xpos - data.body("torso").xpos) for s in ("right", "left")])


def angles(q):
    """roll, pitch, yaw of the torso for rows of qpos."""
    w, x, y, z = q[:, 3:7].T
    return (np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def measure(job) -> dict:
    name, seed = job
    Q, V, H = [], [], []

    def on_step(step, obs, action, info, env):
        q, v, _ = split_obs(obs)
        Q.append(q[0]), V.append(v[0, :2]), H.append(hands_in_torso(env.unwrapped.data))

    env = make({})
    ep = rollout(make_policy(name), seed, env, 1000, on_step)
    env.close()
    if ep.steps < 300:
        return {}
    q, v, h = (np.array(a)[133:] for a in (Q, V, H))
    roll, pitch, yaw = angles(q)
    smooth = lambda a: np.convolve(a, np.ones(66) / 66, "valid")
    off = smooth(np.unwrap(yaw)) - np.arctan2(smooth(v[:, 1]), smooth(v[:, 0]))
    p90 = lambda a: float(np.percentile(a, 90))
    return {"heading": p90(np.degrees(np.abs(off))), "lean": p90(np.degrees(np.abs(pitch))),
            "tilt": p90(np.degrees(np.abs(roll))), "waist": p90(np.degrees(np.abs(q[:, 7:10])).max(1)),
            "hand_up": p90(h[:, :, 2].max(1) - 0.06), "hand_out": p90(np.abs(h[:, :, 1]).max(1)),
            "lopsided": float(np.degrees(np.abs((q[:, LEFT] - q[:, RIGHT] * [1, 1, 1, 1]).mean(0))).max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--split", choices=SPLITS, default="compare")
    ap.add_argument("--episodes", type=int, default=12)
    a = ap.parse_args()
    seeds = list(SPLITS[a.split])[: a.episodes]
    with get_context("spawn").Pool(4) as pool:
        for name in a.policies:
            rows = [r for r in pool.map(measure, [(name, s) for s in seeds]) if r]
            if len(rows) < len(seeds):
                print(f"{name:16s} {len(seeds) - len(rows)}/{len(seeds)} episodes fell before 4.5 s and are not measured")
            if not rows:
                continue
            worst = {k: max(r[k] for r in rows) for k in LIMITS}
            bad = [k for k in LIMITS if worst[k] > LIMITS[k]]
            print(f"{name:16s}", "PASS" if not bad else "FAIL " + ",".join(bad), {k: round(v, 2) for k, v in worst.items()})


if __name__ == "__main__":
    main()
