from __future__ import annotations

import numpy as np

from .base import Policy


class Zero(Policy):
    name = "zero"

    def act(self, obs):
        return [0.0] * 6


class Random(Policy):
    name = "random"

    def reset(self):
        self.rng = np.random.default_rng(0)

    def act(self, obs):
        return self.rng.uniform(-1, 1, 6)
