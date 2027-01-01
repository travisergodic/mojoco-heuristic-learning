"""Environment facts, fixed seed splits and the one rollout function everything uses."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

ENV_ID = "Walker2d-v5"
MAX_STEPS = 1000
DT = 0.008

# Search may only touch "dev". The other splits are for reporting.
SPLITS = {
    "dev": range(0, 20),
    "holdout": range(1000, 1050),
    "audit": range(2000, 2100),
}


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

    def as_dict(self) -> dict:
        return asdict(self)


def make_env(**kwargs) -> gym.Env:
    return gym.make(ENV_ID, **kwargs)


def make_fast_env() -> gym.Env:
    """The same environment without Gymnasium's checking wrappers (rollout() counts steps itself)."""
    return make_env().unwrapped


def rollout(policy, seed: int, env: gym.Env | None = None, max_steps: int = MAX_STEPS,
            on_step=None) -> Episode:
    """Run one episode. The policy only ever sees the public observation."""
    own = env is None
    env = make_env() if own else env
    try:
        obs, info = env.reset(seed=seed)
        policy.reset()
        start_x = info["x_position"]
        score, step, terminated = 0.0, 0, False
        for step in range(1, max_steps + 1):
            action = np.asarray(policy.act(obs), dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            score += float(reward)
            if on_step is not None:
                on_step(step, obs, action, info)
            if terminated or truncated:
                break
        return Episode(seed, score, step, float(info["x_position"] - start_x), bool(terminated))
    finally:
        if own:
            env.close()
