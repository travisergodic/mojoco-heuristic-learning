"""The policy as an lsy_drone_racing controller.

Copy or link this file into lsy_drone_racing/control/ and set `env.control_mode = "state"`. The plan
name comes from the environment variable HL_RACE_PLAN.
"""

from __future__ import annotations

import os

import numpy as np
from lsy_drone_racing.control import Controller

from hl_race.evaluate import load
from hl_race.policy import ALL, RacePolicy


class HeuristicRaceController(Controller):
    def __init__(self, obs, info, config):
        super().__init__(obs, info, config)
        assert config.env.freq == 50 and config.env.control_mode == "state"
        plan = load(os.environ.get("HL_RACE_PLAN", "race6"))
        self.policy = RacePolicy(plan["knots"], plan["params"], 1, plan.get("features", ALL))
        self.policy.reset(self._batch(obs))
        self.policy.act(self._batch(obs))  # compiles the re-planner before the clock starts
        self.policy.reset(self._batch(obs))

    @staticmethod
    def _batch(obs):
        return {k: np.asarray(v)[None] for k, v in obs.items()}

    def compute_control(self, obs, info=None):
        return self.policy.act(self._batch(obs))[0].astype(np.float32)

    def step_callback(self, action, obs, reward, terminated, truncated, info):
        return False  # the base class returns True, which ends the episode after one step
