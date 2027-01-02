"""A plan is one knot per gate pass, written in that gate's own frame, so it moves with the gate.

knot = [dt, y, z, vx, vy, vz, ax, ay, az]
  dt      seconds from the previous knot (the first one starts at the take-off position)
  y, z    where to cross the gate plane, relative to the gate centre
  v, a    velocity and acceleration at the crossing, in the gate's yaw frame

Between knots the path is the quintic that joins the two states. `optimise` looks for a fast knot
table with a point-mass model only (no simulator steps) using CMA-ES.
"""

from __future__ import annotations

import numpy as np

from hl_walker.search import CMAES

from .geometry import G, GATE_IN, GATE_OUT, POLE_R, poly, quintic, rotmat

NKNOT = 9
LOW = np.array([0.25, -0.1, -0.1, 0.3, -2, -2, -16, -16, -12])
HIGH = np.array([2.0, 0.1, 0.1, 5.0, 2, 2, 16, 16, 9])
SCALE = np.array([0.08, 0.02, 0.02, 0.3, 0.3, 0.3, 2, 2, 2])
# Limits of the point-mass model. The tuned values live with the plan that used them.
LIMITS = dict(fmax=15.5, fmin=3.0, rate=8.0, spin=90.0, pole=0.17, gate=0.13, zmin=0.12, xy=2.8, slant=0.3, look=0.27)


def gate_yaw_frames(quat):
    """Rotation about z only: a tilted gate should not tilt the planned velocity."""
    x = rotmat(quat)[..., :, 0]
    n = np.hypot(x[..., 0], x[..., 1])
    c, s, o, l = x[..., 0] / n, x[..., 1] / n, np.zeros_like(n), np.ones_like(n)
    return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, l], -1)], -2)


def knot_states(knots, gates_pos, gates_quat, sequence, direction):
    """World (pos, vel, acc) of every knot: [..., K, 3, 3]. Gate arrays are per pass already."""
    pos, quat = (np.take_along_axis(a, sequence[..., None], -2) for a in (gates_pos, gates_quat))
    rot, tilt = gate_yaw_frames(quat), rotmat(quat)
    d = direction[..., None]
    off = np.concatenate([np.zeros_like(knots[..., :1]), knots[..., 1:3]], -1)
    p = pos + np.einsum("...ij,...j->...i", tilt, off)
    flip = np.concatenate([d, np.ones_like(d), np.ones_like(d)], -1)
    v = np.einsum("...ij,...j->...i", rot, knots[..., 3:6] * flip)
    a = np.einsum("...ij,...j->...i", rot, knots[..., 6:9] * flip)
    return np.stack([p, v, a], -2)


def sample(states, start, dt, m=24):
    """Sample all segments: returns (pos, vel, acc, jerk) [..., K, m, 4, 3]."""
    first = np.zeros(states.shape[:-3] + (1, 3, 3))
    first[..., 0, 0, :] = start
    prev = np.concatenate([first, states[..., :-1, :, :]], -3)
    c = quintic(prev, states, dt)
    t = dt[..., None] * (np.arange(m) + 0.5) / m
    return poly(c[..., None, :, :], t, 4)


def cost(knots, track, limits=LIMITS, parts=False):
    """Race time plus penalties for what the drone cannot do or would hit. knots [P, K, 9]."""
    P = len(knots)
    tile = lambda a: np.broadcast_to(a, (P,) + a.shape)
    st = knot_states(knots, tile(track["gates_pos"]), tile(track["gates_quat"]),
                     tile(track["sequence"]), tile(track["direction"]))
    dt = knots[..., 0]
    s = sample(st, track["start"], dt)
    p, v, a, j = (s[..., i, :] for i in range(4))
    w = dt[..., None] / s.shape[-3]
    f = a + np.array([0, 0, G])
    fn = np.linalg.norm(f, axis=-1)
    omega = np.cross(f, j) / (fn**2)[..., None]
    rate = np.linalg.norm(omega, axis=-1)
    flat = omega.reshape(omega.shape[:-3] + (-1, 3))
    gap = np.broadcast_to(w, fn.shape).reshape(flat.shape[:-1])
    gap = (gap[..., 1:] + gap[..., :-1]) / 2
    spin = np.linalg.norm(np.diff(flat, axis=-2), axis=-1) / gap
    over = lambda x: np.maximum(x, 0)
    integ = lambda x: (x * w).sum((-1, -2))
    out = {"time": dt.sum(-1),
           "thrust": 0.6 * integ(over(fn - limits["fmax"]) ** 2 + 4 * over(limits["fmin"] - f[..., 2]) ** 2),
           "rate": 0.15 * integ(over(rate - limits["rate"]) ** 2),
           "spin": 1e-3 * (over(spin - limits["spin"]) ** 2 * gap).sum(-1),
           "bounds": 400 * integ(over(limits["zmin"] - p[..., 2]) ** 2 * (v[..., 2] < 0)
                                 + over(np.abs(p[..., :2]) - limits["xy"]).sum(-1) ** 2)}
    # A gate that sits dx nearer than believed is crossed dx * v_side / v_forward off centre.
    out["slant"] = limits["slant"] * ((knots[..., 4] ** 2 + knots[..., 5] ** 2)
                                      / np.maximum(knots[..., 3], 0.5) ** 2).sum(-1)
    # A gate's true pose shows up 0.7 m away. Below about 0.2 s the rotors cannot react to it.
    seen = np.linalg.norm(p[..., None, :2] - track["gates_pos"][:, :2], axis=-1)
    seen = (w[..., None] / (1 + np.exp(np.clip((seen - 0.7) / 0.03, -40, 40)))).sum(-2).cumsum(-2)
    seen = np.take_along_axis(seen, np.broadcast_to(track["sequence"][None, :, None], (P, len(track["sequence"]), 1)), -1)
    out["look"] = 60 * (over(limits["look"] - seen[..., 0]) ** 2).sum(-1)
    d = np.linalg.norm(p[..., None, :2] - track["obstacles_pos"][:, :2], axis=-1) - POLE_R
    d = np.where(p[..., None, 2] > track["obstacles_pos"][:, 2] + 0.1, 9, d)
    out["poles"] = 3000 * integ((over(limits["pole"] - d) ** 2).sum(-1))
    loc = np.einsum("...gi,gij->...gj", p[..., None, :] - track["gates_pos"], rotmat(track["gates_quat"]))
    x, y, z = np.moveaxis(np.abs(loc), -1, 0)
    ring = over(np.abs(np.maximum(y, z) - (GATE_IN + GATE_OUT) / 2) - (GATE_OUT - GATE_IN) / 2)
    near = np.hypot(ring, x)
    stand = np.where(loc[..., 2] < -GATE_IN, np.hypot(over(x - 0.05), over(y - 0.05)), 9)
    out["gates"] = 3000 * integ((over(limits["gate"] - np.minimum(near, stand)) ** 2).sum(-1))
    return out if parts else sum(out.values())


def track_from_obs(obs, w=0):
    return {"start": obs["pos"][w].astype(float), "gates_pos": obs["gates_pos"][w].astype(float),
            "gates_quat": obs["gates_quat"][w].astype(float),
            "obstacles_pos": obs["obstacles_pos"][w].astype(float),
            "sequence": obs["gate_sequence"][w].astype(int),
            "direction": obs["gate_sequence_direction"][w].astype(float)}


def guess(track, speed=2.0, slack=1.5):
    """Straight through every gate at constant speed."""
    at = track["gates_pos"][track["sequence"]]
    dist = np.linalg.norm(np.diff(np.vstack([track["start"], at]), axis=0), axis=1)
    k = np.zeros((len(at), NKNOT))
    k[:, 0], k[:, 3] = slack * dist / speed + 0.3, speed
    return k


def optimise(track, init, gens=400, pop=64, sigma=1.0, seed=0, limits=LIMITS):
    shape = init.shape
    dec = lambda x: np.clip(init + x.reshape(-1, *shape) * SCALE, LOW, HIGH)
    es = CMAES(init.size, pop, sigma, np.random.default_rng(seed))
    best, best_c = init, float(cost(init[None], track, limits)[0])
    for _ in range(gens):
        xs = es.ask()
        k = dec(xs)
        # staying inside the box costs a little, or the search drifts along the clip
        c = cost(k, track, limits) + 0.02 * (((init + xs.reshape(k.shape) * SCALE - k) / SCALE) ** 2).sum((1, 2))
        es.tell(xs, -c)
        i = int(np.argmin(c))
        if c[i] < best_c:
            best, best_c = k[i], float(c[i])
    return best, best_c
