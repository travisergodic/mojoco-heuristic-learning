"""Record one race as an mp4 at half speed. Needs MUJOCO_GL=egl (or osmesa) without a display."""

from __future__ import annotations

from collections import deque

import imageio_ffmpeg
import numpy as np
from crazyflow.sim.visualize import draw_line

from .envs import FREQ, _vector, rollout
from .policy import RacePolicy

CAMERA = dict(distance=4.3, azimuth=90, elevation=-42, lookat=[-0.1, -0.1, 0.5])


def record(plan, level, seed, path, size=(1280, 720), tail=60):
    policy = RacePolicy(plan["knots"], plan["params"], 1, plan["features"])
    env = _vector(level, 1)
    out = imageio_ffmpeg.write_frames(str(path), size, fps=FREQ // 2, codec="libx264", quality=7)
    out.send(None)
    trail = deque(maxlen=tail)

    def frame(i, obs, action, alive):
        if obs["pos"][0, 2] > -0.5:
            trail.append(obs["pos"][0].copy())
        if not env.data.sim_data.core.mjx_synced:
            env.data, env.sim.mjx_data = env._render_sync(env.data, env.sim.mjx_data)
        if len(trail) > 2:
            draw_line(env.sim, np.array(trail), rgba=np.array([0.95, 0.35, 0.1, 1.0]))
        img = env.sim.render("rgb_array", cam_config=CAMERA, width=size[0], height=size[1])
        out.send(np.ascontiguousarray(img))

    b = rollout(policy, level, [seed], 0, 600, frame)
    out.close()
    print(path, f"level{level} seed {seed}:", f"{b.time[0]:.2f} s" if b.finished[0] else f"crashed after {b.gates[0]} gates")
