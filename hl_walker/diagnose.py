"""Look at a gait instead of its score: who is on the ground, what saturates, how it falls.

python -m hl_walker.diagnose POLICY [--seed 0] [--video out.mp4]
"""

from __future__ import annotations

import argparse

import numpy as np

from .envs import DT, make_env, rollout
from .policies import make_policy
from .policies.base import foot_heights


def trace(name: str, seed: int = 0, video: str | None = None):
    env = make_env()
    if video:
        import mujoco
        data = env.unwrapped.data
        renderer = mujoco.Renderer(env.unwrapped.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 4.0, 90, -8
    obs_log, act_log, frames = [], [], []

    def on_step(step, obs, action, info):
        obs_log.append(obs.copy())
        act_log.append(action.copy())
        if video and step % 4 == 0:  # 125 Hz control -> ~31 fps
            cam.lookat[:] = data.qpos[0], 0, 0.9
            renderer.update_scene(data, cam)
            frames.append(renderer.render())

    ep = rollout(make_policy(name), seed, env, on_step=on_step)
    env.close()
    if video:
        import imageio_ffmpeg
        w = imageio_ffmpeg.write_frames(video, (640, 480), fps=31.25, quality=6, macro_block_size=8)
        w.send(None)
        for f in frames:
            w.send(np.ascontiguousarray(f))
        w.close()
    return ep, np.array(obs_log), np.array(act_log)


def gait(obs: np.ndarray, act: np.ndarray) -> dict:
    """Gait numbers after the first second."""
    obs, act = obs[125:], act[125:]
    if len(obs) < 125:
        return {"note": "fell within two seconds"}
    down = np.array([[min(foot_heights(o[0], o[1], *o[i:i + 3])) < 0.01 for i in (2, 5)] for o in obs])
    strikes = [np.flatnonzero(down[1:, k] & ~down[:-1, k]) for k in (0, 1)]
    order = [k for _, k in sorted((t, k) for k in (0, 1) for t in strikes[k])]
    alternate = np.mean(np.diff(order) != 0) if len(order) > 1 else 0.0
    names = "hipR kneeR ankR hipL kneeL ankL".split()
    return {
        "speed": round(float(obs[:, 8].mean()), 2), "speed_std": round(float(obs[:, 8].std()), 2),
        "flight": round(float((~down.any(1)).mean()), 2), "double_support": round(float(down.all(1).mean()), 2),
        "contact_R_L": down.mean(0).round(2).tolist(),
        "strikes_per_s_R_L": [round(len(s) / (len(obs) * DT), 2) for s in strikes],
        "alternation": round(float(alternate), 2),
        "pitch_mean_std": [round(float(obs[:, 1].mean()), 2), round(float(obs[:, 1].std()), 2)],
        "height_mean_std": [round(float(obs[:, 0].mean()), 2), round(float(obs[:, 0].std()), 2)],
        "saturated": dict(zip(names, (np.abs(act) > 0.99).mean(0).round(2).tolist())),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video")
    a = ap.parse_args()
    ep, obs, act = trace(a.policy, a.seed, a.video)
    print(ep)
    for k, v in gait(obs, act).items():
        print(f"  {k}: {v}")
    if ep.fell:
        print("  last steps [z pitch vx vz pitch_rate]:")
        for o in obs[-40::8]:
            print("   ", o[[0, 1, 8, 9, 10]].round(2).tolist())


if __name__ == "__main__":
    main()
