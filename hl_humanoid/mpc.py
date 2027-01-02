"""Residual MPC: the gait stays the reflex, a short look-ahead corrects it.

Every env step: rebuild the simulator state from the public observation, try CANDIDATES small
residual action sequences on top of the closed-loop gait, blend them by predicted return (MPPI),
execute only the first residual, and keep the shifted plan as the next warm start.
The planner needs a MuJoCo model of the robot; that is a model-based policy, not a learned one.
"""

from __future__ import annotations

import numpy as np

from .policies import LIMIT, Gait
from .sim import DT, BatchSim, healthy, reward

DEFAULTS = dict(horizon=20, tail=0, knots=4, candidates=64, sigma=0.06, clip=0.25, temp=0.1, decay=0.95,
                tilt_cost=2.0, yaw_cost=0.5, side_cost=0.2, fall_cost=50.0, terminal_v=10.0, euler=1)


class ResidualMPC:
    def __init__(self, gait_cls: type[Gait], params: dict, config: dict | None = None, nthread: int = 0):
        if unknown := set(config or {}) - set(DEFAULTS):
            raise ValueError(f"unknown planner settings {sorted(unknown)}")
        self.c = DEFAULTS | (config or {})
        n = self.c["candidates"]
        self.gait, self.model_gait = gait_cls([params]), gait_cls([params] * n)
        self.sim = BatchSim(nthread, "euler" if self.c["euler"] else "rk4")
        # linear interpolation from knots to the horizon
        x = np.linspace(0, self.c["knots"] - 1, self.c["horizon"])
        self.B = np.maximum(0, 1 - np.abs(x[:, None] - np.arange(self.c["knots"])))
        self.pinv = np.linalg.pinv(self.B)
        self.reset()

    def reset(self):
        self.gait.reset()
        self.plan = np.zeros((self.c["knots"], 17))
        self.rng = np.random.default_rng(0)

    def act(self, qpos, qvel, touch):
        c, n = self.c, self.c["candidates"]
        noise = self.rng.normal(0, c["sigma"], (n, c["knots"], 17))
        noise[0] = 0.0                # the warm start itself
        noise[1] = -self.plan         # the plain gait
        knots = np.clip(self.plan + noise, -c["clip"], c["clip"])
        value = self.score(qpos, qvel, touch, np.einsum("hk,nka->nha", self.B, knots))
        adv = (value - value.max()) / max(c["temp"] * value.std(), 1e-6)
        w = np.exp(adv)
        plan = np.tensordot(w / w.sum(), knots, 1)
        action = np.clip(self.gait.act(qpos, qvel, touch)[0] + (self.B @ plan)[0], -LIMIT, LIMIT)
        seq = self.B @ plan
        self.plan = c["decay"] * self.pinv @ np.r_[seq[1:], seq[-1:]]
        return action[None]

    def score(self, qpos, qvel, touch, residual):
        """Predicted return of each residual sequence, with the gait reacting inside the rollout."""
        c, n = self.c, len(residual)
        g = self.model_gait
        g.reset()
        g.phase, g.down = np.repeat(self.gait.phase, n), np.repeat(self.gait.down, n, 0)
        for k in ("age", "avg", "avg_z", "danger"):
            setattr(g, k, np.repeat(getattr(self.gait, k), n, 0))
        state = np.repeat(np.c_[[0.0], qpos, qvel], n, 0)
        load, com = np.repeat(touch, n, 0), np.repeat(self.sim.com(state[:1]), n, 0)
        com0, total, ok = com, np.zeros(n), np.ones(n, bool)
        for h in range(c["horizon"] + c["tail"]):  # the tail is the plain gait: can it recover from here?
            action = g.act(state[:, 1:25], state[:, 25:], load)
            if h < c["horizon"]:
                action = np.clip(action + residual[:, h], -LIMIT, LIMIT)
            state, load, com1 = self.sim.step(state, action)
            ok &= healthy(state)
            w, x, y, z = state[:, 4:8].T
            up = 1 - 2 * (x * x + y * y)
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            total += np.where(ok, reward(com, com1, action, load), -c["fall_cost"])
            total -= c["tilt_cost"] * (1 - up) + c["yaw_cost"] * yaw**2 + c["side_cost"] * state[:, 26] ** 2
            com = com1
        mean_v = (com - com0)[:, 0] / (DT * (c["horizon"] + c["tail"]))
        return total + c["terminal_v"] * np.where(ok, mean_v, 0.0)
