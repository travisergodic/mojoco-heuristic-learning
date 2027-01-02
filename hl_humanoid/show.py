"""Record a demo from the official env: python -m hl_humanoid.show POLICY out.mp4 [--scenario push_any_1.0]

Each scenario is one uninterrupted episode, so a fall would be visible in the video.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from .envs import rollout
from .policies import make_policy
from .sim import DT
from .stress import ALL, NoisySensors, make, pusher

W, H, EVERY = 960, 544, 2  # every 2nd step = 33 fps, real time


def frames(policy_name, scenario, seed, steps):
    cfg = ALL[scenario] | {"steps": steps}
    env = make(cfg)
    model, data = env.unwrapped.model, env.unwrapped.data
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    # the floor is physically infinite but drawn only 20 m wide; draw it 10x larger, same tile size
    model.geom_size[0, :2] *= 10
    model.mat_texrepeat[model.geom_matid[0]] *= 10
    renderer, cam = mujoco.Renderer(model, H, W), mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.4, -10, 110
    policy, push, out = make_policy(policy_name), pusher(cfg, seed), []
    if "obs_noise" in cfg:
        policy = NoisySensors(policy, cfg["obs_noise"], seed)

    def on_step(step, obs, action, info, env_):
        if push:
            push(step, obs, action, info, env_)
        if step % EVERY == 0:
            cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.9]
            renderer.update_scene(data, cam)
            out.append(renderer.render())

    ep = rollout(policy, seed, env, steps, on_step)
    renderer.close()
    env.close()
    return ep, out


def main():
    import imageio_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("policy")
    ap.add_argument("out")
    ap.add_argument("--scenario", nargs="+", choices=ALL, default=["nominal"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    a = ap.parse_args()
    w = imageio_ffmpeg.write_frames(a.out, (W, H), fps=1 / (EVERY * DT), quality=6, macro_block_size=16)
    w.send(None)
    for sc in a.scenario:
        ep, fr = frames(a.policy, sc, a.seed, a.steps)
        print(sc, ep)
        for f in fr:
            w.send(np.ascontiguousarray(f))
    w.close()


if __name__ == "__main__":
    main()
