"""Policy interface, observation layout and shared control helpers.

Walker2d-v5 observation (17):
    0 torso z, 1 torso pitch (+ = leaning forward),
    2:5 right thigh/knee/ankle, 5:8 left thigh/knee/ankle,
    8 vx, 9 vz, 10 pitch rate, 11:17 joint velocities (same order as 2:8).
Joint signs: thigh + swings the leg forward (limit: -150..0 deg, so the hip cannot
flex past the torso line), knee - folds the shin back, ankle + lifts the toe.
"""

from __future__ import annotations

import math


class Policy:
    """A policy is code plus a flat dict of named, bounded scalars.

    SPACE maps name -> (default, search sigma, low, high).
    """

    name = "base"
    SPACE: dict[str, tuple[float, float, float, float]] = {}

    def __init__(self, params: dict[str, float] | None = None):
        unknown = set(params or {}) - set(self.SPACE)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}")
        self.params = {k: v[0] for k, v in self.SPACE.items()} | dict(params or {})
        self.reset()

    def reset(self) -> None:
        pass

    def act(self, obs) -> list[float]:
        raise NotImplementedError


def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def foot_heights(z: float, pitch: float, thigh: float, knee: float, ankle: float):
    """(heel, toe) height above ground from joint angles alone.

    Contact is not in the observation, so the policy reconstructs it.
    """
    a = thigh - pitch  # world angle of the thigh, + = forward
    b = a + knee
    c = b + ankle
    ankle_z = z - 0.2 * math.cos(pitch) - 0.45 * math.cos(a) - 0.5 * math.cos(b)
    toe_z = ankle_z + 0.2 * math.sin(c)
    return ankle_z - 0.06, toe_z - 0.06


def foot_x(pitch: float, thigh: float, knee: float, ankle: float):
    """(heel, toe) forward position relative to the torso centre."""
    a = thigh - pitch
    b = a + knee
    heel = -0.2 * math.sin(pitch) + 0.45 * math.sin(a) + 0.5 * math.sin(b)
    return heel, heel + 0.2 * math.cos(b + ankle)
