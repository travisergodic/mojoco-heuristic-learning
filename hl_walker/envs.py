"""Environment facts, fixed seed splits and the one rollout function everything uses."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np

from .policies.base import foot_heights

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
    flight: float = 0.0   # fraction of steps with no foot down
    repeats: float = 0.0  # fraction of foot strikes made by the same foot as the last one
    effort: float = 0.0   # mean squared action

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
        air, effort, strikes, was_down = 0, 0.0, [], [True, True]
        for step in range(1, max_steps + 1):
            action = np.asarray(policy.act(obs), dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            score += float(reward)
            effort += float(action @ action) / 6
            down = [min(foot_heights(obs[0], obs[1], *obs[i:i + 3])) < 0.01 for i in (2, 5)]
            air += not any(down)
            strikes += [k for k in (0, 1) if down[k] and not was_down[k]]
            was_down = down
            if on_step is not None:
                on_step(step, obs, action, info)
            if terminated or truncated:
                break
        return Episode(seed, score, step, float(info["x_position"] - start_x), bool(terminated),
                       air / step, sum(a == b for a, b in zip(strikes, strikes[1:])) / max(len(strikes), 1),
                       effort / step)
    finally:
        if own:
            env.close()
