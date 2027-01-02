"""The official environment, fixed seed splits, and the only function that produces scores."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .sim import DT

ENV_ID, MAX_STEPS = "Humanoid-v5", 1000
SPLITS = {"dev": range(0, 20), "compare": range(100, 300), "holdout": range(1000, 1050), "audit": range(2000, 2100),
          "final": range(4000, 4100)}  
# search: dev only; compare: choosing between finished policies; holdout, audit, final: reports only
_CFRC = 348 - 78  # cfrc_ext[1:] is the last block of the observation
_FEET = [_CFRC + 6 * (b - 1) for b in (6, 9)]


@dataclass
class Episode:
    seed: int
    score: float
    steps: int
    distance: float
    fell: bool

    @property
    def speed(self) -> float:
        return self.distance / (self.steps * DT)


def split_obs(obs: np.ndarray):
    """(qpos, qvel, touch) from the public observation; x and y are hidden and set to 0."""
    touch = [np.linalg.norm(obs[i:i + 6]) for i in _FEET]
    return np.r_[0.0, 0.0, obs[:22]][None], obs[22:45][None], np.array([touch])


def rollout(policy, seed: int, env=None, max_steps: int = MAX_STEPS, on_step=None) -> Episode:
    own = env is None
    env = gym.make(ENV_ID) if own else env
    obs, info = env.reset(seed=seed)
    policy.reset()
    x0, score, terminated = float(info["x_position"]), 0.0, False
    for step in range(1, max_steps + 1):
        action = policy.act_obs(obs, env) if hasattr(policy, "act_obs") else policy.act(*split_obs(obs))[0]
        obs, r, terminated, truncated, info = env.step(action.astype(np.float32))
        score += float(r)
        if on_step:
            on_step(step, obs, action, info, env)
        if terminated or truncated:
            break
    if own:
        env.close()
    return Episode(seed, score, step, float(info["x_position"]) - x0, bool(terminated))
