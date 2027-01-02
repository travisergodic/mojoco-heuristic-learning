"""Re-plan the next knots in flight, when a gate or pole turns out to be somewhere else.

A small sampling search (cross-entropy, point-mass model, no gradients) over the next three knots.
It pays for hitting things, for thrust and body rates the drone does not have, for time, and for
leaving the tuned plan, so a track that needs no change is flown as tuned.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .geometry import G, GATE_IN, GATE_OUT, POLE_R
from .plan import HIGH, LOW, SCALE

AHEAD = 3        # knots that may change
POINTS = 12      # samples per leg
BASIS = np.array([(i + 0.5) / POINTS for i in range(POINTS)], np.float32)


def _quintic(s0, s1, T):
    p0, v0, a0 = s0
    dp = s1[0] - (p0 + v0 * T + a0 * T * T / 2)
    dv = (s1[1] - (v0 + a0 * T)) * T
    da = (s1[2] - a0) * T * T
    return (p0, v0, a0 / 2, (10 * dp - 4 * dv + da / 2) / T**3, (-15 * dp + 7 * dv - da) / T**4,
            (6 * dp - 3 * dv + da / 2) / T**5)


def _leg_cost(s0, s1, T, gates, rots, poles, lim):
    """Penalties along one leg. s0, s1 = [3, 3] states, T its duration."""
    c0, c1, c2, c3, c4, c5 = _quintic(s0, s1, T)
    t = (BASIS * T)[:, None]
    p = c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    a = 2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
    j = 6 * c3 + t * (24 * c4 + t * 60 * c5)
    f = a + jnp.array([0, 0, G])
    fn2 = (f**2).sum(-1)
    fn = jnp.sqrt(fn2)
    rate = jnp.sqrt((jnp.cross(f, j) ** 2).sum(-1)) / fn2
    over = lambda x: jnp.maximum(x, 0)
    out = 0.6 * (over(fn - lim["fmax"]) ** 2 + 4 * over(3.0 - f[:, 2]) ** 2) + 0.15 * over(rate - lim["rate"]) ** 2
    out += 400 * (over(0.12 - p[:, 2]) ** 2 * (t[:, 0] > 0.3) + over(jnp.abs(p[:, :2]) - 2.8).sum(-1) ** 2)
    d = jnp.sqrt(((p[:, None, :2] - poles[:, :2]) ** 2).sum(-1)) - POLE_R
    d = jnp.where(p[:, None, 2] > poles[:, 2] + 0.1, 9, d)
    out += 3000 * (over(lim["pole"] - d) ** 2).sum(-1)
    loc = jnp.einsum("mgi,gij->mgj", p[:, None] - gates, rots)
    x, y, z = jnp.abs(loc[..., 0]), jnp.abs(loc[..., 1]), jnp.abs(loc[..., 2])
    ring = over(jnp.abs(jnp.maximum(y, z) - (GATE_IN + GATE_OUT) / 2) - (GATE_OUT - GATE_IN) / 2)
    stand = jnp.where(loc[..., 2] < -GATE_IN, jnp.sqrt(over(x - 0.05) ** 2 + over(y - 0.05) ** 2), 9)
    out += 3000 * (over(lim["gate"] - jnp.minimum(jnp.sqrt(ring**2 + x**2), stand)) ** 2).sum(-1)
    return out.sum() * T / POINTS


def _total(knots, w):
    """knots [AHEAD + 1, 9]: what this choice costs in world w (the last knot is fixed)."""
    off = jnp.concatenate([jnp.zeros((AHEAD + 1, 1)), knots[:, 1:3]], -1)
    flip = jnp.stack([w["dir"], jnp.ones_like(w["dir"]), jnp.ones_like(w["dir"])], -1)
    p = w["at"] + jnp.einsum("kij,kj->ki", w["tilt"], off)
    v = jnp.einsum("kij,kj->ki", w["yaw"], knots[:, 3:6] * flip)
    a = jnp.einsum("kij,kj->ki", w["yaw"], knots[:, 6:9] * flip)
    st = jnp.concatenate([w["ref"][None], jnp.stack([p, v, a], 1)])
    legs = jax.vmap(_leg_cost, (0, 0, 0, None, None, None, None))(
        st[:-1], st[1:], knots[:, 0], w["gates"], w["rots"], w["poles"], w["lim"])
    away = (((knots - w["prior"]) / SCALE) ** 2).sum(-1)
    # A gate shows its true pose 0.7 m away. Keep time to react to one that was not seen yet.
    late = jnp.maximum(w["lim"]["look"] - 0.7 / jnp.maximum(knots[:, 3], 0.3), 0)
    legs += w["unseen"] * 60 * late**2
    return (w["use"] * (legs + w["lim"]["reg"] * away + w["lim"]["time"] * knots[:, 0])).sum()


@partial(jax.jit, static_argnames=("iters", "pop"))
def refine(knots, world, seed, iters=4, pop=48, elite=8):
    """One step of the search for a batch of worlds. Never returns something worse than it got."""
    key = jax.random.key(seed)

    def one(k0, w):
        cost = jax.vmap(_total, (0, None))

        def step(carry, z):
            mean, sd, best, best_c = carry
            x = mean + sd * z * SCALE * w["free"]
            lo = jnp.where(w["first"][:, None] & (jnp.arange(9) == 0), 0.06, LOW)
            x = jnp.clip(x, lo, jnp.maximum(HIGH, k0))
            x = x.at[0].set(mean)
            c = cost(x, w)
            order = jnp.argsort(c)[:elite]
            e = x[order]
            better = c[order[0]] < best_c
            best, best_c = jnp.where(better, e[0], best), jnp.where(better, c[order[0]], best_c)
            new_sd = jnp.clip(jnp.sqrt((((e - e.mean(0)) / SCALE) ** 2).mean(0)), 0.03, 2)
            return (e.mean(0), 0.5 * sd + 0.5 * new_sd, best, best_c), None

        zs = jax.random.normal(key, (iters, pop, AHEAD + 1, 9))  # same draws for every world
        (mean, sd, best, c), _ = jax.lax.scan(step, (k0, w["sd"], k0, cost(k0[None], w)[0]), zs)
        return best, sd, c

    return jax.vmap(one)(knots, world)
