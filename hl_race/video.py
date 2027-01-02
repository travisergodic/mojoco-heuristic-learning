"""Record races as an mp4 at half speed. Needs MUJOCO_GL=egl (or osmesa) without a display."""

from __future__ import annotations

from collections import deque

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from crazyflow.sim.visualize import draw_line

from .envs import FREQ, _vector, rollout
from .policy import RacePolicy

CAMERA = dict(distance=4.7, azimuth=-18, elevation=-42, lookat=[0.0, 0.0, 0.65])
FOV = np.radians(45)   # MuJoCo's default vertical field of view


def to_pixel(p, size):
    """World point -> pixel for the fixed camera above."""
    az, el = np.radians(CAMERA["azimuth"]), np.radians(CAMERA["elevation"])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0])
    d = np.asarray(p) - (np.array(CAMERA["lookat"]) - CAMERA["distance"] * fwd)
    scale = size[1] / 2 / np.tan(FOV / 2) / (d @ fwd)
    return size[0] / 2 + scale * (d @ right), size[1] / 2 - scale * (d @ np.cross(right, fwd))


def annotate(img, gates, n, t, order, done, seed):
    """Gate numbers (next one orange, by order of passing), clock and progress."""
    im = Image.fromarray(img)
    draw, font, big = ImageDraw.Draw(im), ImageFont.load_default(22), ImageFont.load_default(30)
    size = im.size
    for g, pos in enumerate(gates):
        x, y = to_pixel(pos + [0, 0, 0.52], size)
        now = n < len(order) and order[n] == g
        draw.ellipse([x - 17, y - 17, x + 17, y + 17], fill="#f47230" if now else "#ffffff")
        draw.text((x, y), str(g + 1), fill="#ffffff" if now else "#191919", font=font, anchor="mm")
    draw.rectangle([0, 0, size[0], 54], fill="#191919")
    draw.text((20, 27), f"{t:.2f} s", fill="white", font=big, anchor="lm")
    for i, g in enumerate(order):
        x = 190 + 120 * i
        draw.text((x, 27), f"gate {g + 1}", fill="#45c46b" if i < n else "#f47230" if i == n else "#9c9c9c",
                  font=font, anchor="lm")
    draw.text((size[0] - 20, size[1] - 20), f"track seed {seed}", fill="white", font=font, anchor="rm")
    if done:
        draw.text((size[0] - 20, 27), done, fill="white", font=big, anchor="rm")
    return np.asarray(im)


def record(plan, level, seeds, path, size=(1280, 720), tail=60):
    """The given seeds one after another, whatever happens in them."""
    out = imageio_ffmpeg.write_frames(str(path), size, fps=FREQ // 2, codec="libx264", quality=7)
    out.send(None)
    env = _vector(level, 1)
    for seed in seeds:
        policy = RacePolicy(plan["knots"], plan["params"], 1, plan["features"])
        trail, last = deque(maxlen=tail), [None]

        def frame(i, obs, action, alive):
            if obs["pos"][0, 2] > -0.5:  # a crashed drone is moved below the floor
                trail.append(obs["pos"][0].copy())
            if not env.data.sim_data.core.mjx_synced:
                env.data, env.sim.mjx_data = env._render_sync(env.data, env.sim.mjx_data)
            if len(trail) > 2:
                draw_line(env.sim, np.array(trail), rgba=np.array([0.95, 0.35, 0.1, 1.0]))
            img = env.sim.render("rgb_array", cam_config=CAMERA, width=size[0], height=size[1])
            order, n = obs["gate_sequence"][0].astype(int), int(obs["n_gates_passed"][0])
            done = "FINISHED" if n >= len(order) else f"CRASHED after {n}" if obs["pos"][0, 2] < -0.5 else ""
            last[0] = annotate(img, np.asarray(env.data.gates_pos)[0], n, (i + 1) / FREQ, order, done, seed).copy(order="C")
            out.send(last[0])

        b = rollout(policy, level, [seed], 0, 600, frame)
        for _ in range(30):  # hold the result
            out.send(last[0])
        print(f"level{level} seed {seed}:", f"{b.time[0]:.2f} s" if b.finished[0] else f"crashed after {b.gates[0]} gates")
    out.close()
