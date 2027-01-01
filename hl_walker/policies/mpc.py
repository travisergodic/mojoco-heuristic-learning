"""Residual MPC: keep the clock gait as a reflex, plan small corrections to it online.

Follows the Ant recipe in Learning Beyond Gradients. Each step samples residual torque
sequences, rolls gait + residual forward in a private MuJoCo model, applies only the first
residual and warm-starts from the rest. This policy therefore uses a model of the robot;
its state comes from the public observation, never from the live simulator.
"""

from __future__ import annotations

from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from .base import Policy
from .cpg import CPGWarpFB

XML = Path(gymnasium.__file__).parent / "envs/mujoco/assets/walker2d_v5.xml"


class MPC(Policy):
    name = "mpc"
    SPACE = {
        "horizon": (20, 0, 1, 100), "candidates": (32, 0, 1, 500), "block": (4, 0, 1, 20),
        "sigma": (0.25, 0, 0, 1), "limit": (0.6, 0, 0, 2), "decay": (0.9, 0, 0, 1),
        "w_speed": (8.0, 0, 0, 50), "w_pitch": (6.0, 0, 0, 100), "w_rate": (0.1, 0, 0, 10),
        "w_z": (40.0, 0, 0, 500),
        "pitch_ref": (-0.49, 0, -1, 1), "z_ref": (1.01, 0, 0.8, 1.4),
    }

    def __init__(self, params=None):
        from .registry import load_config

        self.gait = CPGWarpFB(load_config("cpg_warpfb"))
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        super().__init__(params)

    def reset(self):
        self.gait.reset()
        self.rng = np.random.default_rng(0)
        p = self.params
        self.h, self.n, self.block = int(p["horizon"]), int(p["candidates"]), int(p["block"])
        self.plan = np.zeros((self.h, 6))
        self.prev_q = None

    def state(self, obs):
        q = np.concatenate([[0.0], obs[:8]])
        v = np.array(obs[8:17])
        if self.prev_q is not None:  # the observation clips velocities at +-10
            est = (q - self.prev_q) / 0.008
            hit = np.abs(v) >= 10.0
            hit[0] = False
            v[hit] = np.sign(v[hit]) * np.maximum(10.0, np.abs(est[hit]))
        self.prev_q = q
        return q, v

    def score(self, q, v, memory, residual):
        d, p = self.data, self.params
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.qvel[:] = q, v
        self.gait.phase, self.gait.down = memory[0], list(memory[1])
        total = 0.0
        for r in residual:
            obs = np.concatenate([d.qpos[1:], np.clip(d.qvel, -10, 10)])
            u = np.clip(np.asarray(self.gait.act(obs)) + r, -1, 1)
            x = d.qpos[0]
            d.ctrl[:] = u
            mujoco.mj_step(self.model, d, 4)
            total += (d.qpos[0] - x) / 0.008 + 1.0 - 1e-3 * float(u @ u)
            if not (0.8 < d.qpos[1] < 2.0 and abs(d.qpos[2]) < 1.0):
                return total - 500.0
        # value of the state we hand over to the gait
        return (total + p["w_speed"] * d.qvel[0] - p["w_pitch"] * (d.qpos[2] - p["pitch_ref"]) ** 2
                - p["w_rate"] * d.qvel[2] ** 2 - p["w_z"] * (d.qpos[1] - p["z_ref"]) ** 2)

    def act(self, obs):
        p = self.params
        obs = np.asarray(obs, dtype=np.float64)
        q, v = self.state(obs)
        memory = (self.gait.phase, list(self.gait.down))
        best, best_score = self.plan, self.score(q, v, memory, self.plan)
        knots = -(-self.h // self.block)
        for k in range(self.n - 1):
            if k == 0:
                cand = np.zeros_like(self.plan)  # the plain gait is always an option
            else:
                noise = self.rng.normal(0, p["sigma"], (knots, 6)).repeat(self.block, 0)[: self.h]
                cand = np.clip(best + noise, -p["limit"], p["limit"])
            s = self.score(q, v, memory, cand)
            if s > best_score:
                best, best_score = cand, s
        self.gait.phase, self.gait.down = memory[0], list(memory[1])
        u = np.clip(np.asarray(self.gait.act(obs)) + best[0], -1, 1)
        self.plan = np.vstack([p["decay"] * best[1:], np.zeros((1, 6))])
        return u
