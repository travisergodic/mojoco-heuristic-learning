"""Track facts and the small amount of maths shared by planner and policy (all batched numpy)."""

from __future__ import annotations

import numpy as np

G = 9.81
MASS = 0.0434                     # nominal, kg
THRUST = (0.0855, 0.8)            # collective limits, N
POLE_R = 0.015
GATE_IN, GATE_OUT = 0.20, 0.36    # half-widths of the collision frame
DRONE_R = 0.07                    # half-width of the drone's collision box (0.099 on the diagonal)


def rotmat(q):
    """xyzw quaternion(s) -> rotation matrix (columns are the body axes in the world)."""
    x, y, z, w = np.moveaxis(np.asarray(q), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quintic(s0, s1, T):
    """Coefficients c[..., 6, 3] of the quintic joining two (pos, vel, acc) states [..., 3, 3]."""
    T = np.asarray(T)[..., None]
    p0, v0, a0 = s0[..., 0, :], s0[..., 1, :], s0[..., 2, :]
    dp = s1[..., 0, :] - (p0 + v0 * T + a0 * T * T / 2)
    dv = (s1[..., 1, :] - (v0 + a0 * T)) * T
    da = (s1[..., 2, :] - a0) * T * T
    return np.stack([p0, v0, a0 / 2,
                     (10 * dp - 4 * dv + da / 2) / T**3,
                     (-15 * dp + 7 * dv - da) / T**4,
                     (6 * dp - 3 * dv + da / 2) / T**5], -2)


def poly(c, t, order=3):
    """(pos, vel, acc[, jerk]) stacked on axis -2 of polynomials c[..., 6, 3] at time(s) t."""
    t = np.asarray(t)[..., None]
    c0, c1, c2, c3, c4, c5 = (c[..., i, :] for i in range(6))
    out = [c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5)))),
           c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5))),
           2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))]
    if order > 3:
        out.append(6 * c3 + t * (24 * c4 + t * 60 * c5))
    return np.stack(out, -2)
