"""The racing policy: a closed-form reference that follows the gates, plus a tracker.

Every step, for every world:
  1. look up the knots at the currently known gate poses
  2. re-join the reference to the next knot with one quintic (a gate that turns out to be somewhere
     else simply moves the end point, the reference itself never jumps)
  3. bend the reference around poles
  4. acceleration feed-forward + PD -> tilt and thrust, with an estimate of thrust per mass

Uses the public observation only. All worlds are independent, so n=1 is the official controller and
n=512 is a search population; `params` and `knots` may differ per world.
"""

from __future__ import annotations

import numpy as np

from .geometry import G, MASS, THRUST, poly, quintic, rotmat
from .plan import gate_yaw_frames, knot_states
from .refine import AHEAD, refine

DT = 0.02
SEARCH_STEPS = 6                   # control steps of re-planning after a surprise
ONBOARD_MASS = 0.0393              # the firmware controller's own (wrong) mass
ONBOARD_THRUST = 132000 * 0.8 / 65535  # its thrust -> PWM -> thrust rescaling
# name: (default, search sigma, low, high)
SPACE = {
    "kp": (12.0, 3.0, 2.0, 80.0),        # 1/s^2, horizontal
    "kd": (6.0, 1.0, 1.0, 14.0),         # 1/s
    "kpz": (16.0, 4.0, 2.0, 50.0),
    "kdz": (7.0, 1.5, 1.0, 16.0),
    "lead": (0.05, 0.015, 0.0, 0.16),    # s, acceleration preview: the tilt lags its command
    "lead_z": (0.04, 0.015, 0.0, 0.16),  # s, same for the vertical axis (motors only)
    "drag": (0.5, 0.15, 0.0, 1.5),       # 1/s
    "freeze": (0.08, 0.03, 0.03, 0.3),   # s before a gate when its knot is no longer updated
    "pole_r": (0.17, 0.02, 0.0, 0.35),   # m, least distance between path and pole centre
    "pole_w": (0.3, 0.05, 0.1, 0.6),     # m, length over which a detour fades in and out
    "pole_t": (0.06, 0.02, 0.02, 0.3),   # s, how fast a detour is adopted
    "adapt": (1.5, 0.5, 0.0, 8.0),       # 1/s, thrust-per-mass estimator
    "katt": (6.0, 1.5, 0.0, 20.0),       # 1/s, extra attitude gain sent as a body-rate command
    "spin": (0.8, 0.2, 0.0, 1.5),        # share of the planned turn rate that is fed forward
    "hold": (0.12, 0.03, 0.0, 0.3),      # s on the ground while the rotors spin up
    "lift": (14.0, 1.0, 10.5, 18.0),     # m/s^2, thrust while still on the ground
    "tilt": (1.15, 0.05, 0.7, 1.45),     # rad, largest commanded tilt
    "clock": (1.5, 0.5, 0.0, 6.0),       # 1/m, how much the reference slows per metre of lag
    "heavy": (0.5, 0.2, 0.0, 2.0),       # how much a low thrust-per-mass estimate slows the reference
    "r_pole": (0.12, 0.015, 0.08, 0.2),   # m, clearance from a pole's surface when re-planning
    "r_gate": (0.11, 0.01, 0.07, 0.16),   # m, clearance from a gate's frame
    "r_fmax": (16.5, 0.6, 13.0, 19.0),    # m/s^2, thrust it may plan with
    "r_rate": (8.0, 1.0, 5.0, 14.0),      # rad/s
    "r_time": (1.0, 0.3, 0.1, 5.0),       # price of a second
    "r_reg": (0.02, 0.007, 0.002, 0.2),   # price of leaving the tuned knots
    "r_look": (0.0, 0.02, 0.0, 0.5),      # s, reaction time to keep for such a gate
    "pace": (1.0, 0.04, 0.8, 1.5),       # stretches the plan in time
}
ALL = ("replan", "poles", "adapt", "rates", "liftoff", "clock", "frames", "scale", "refine")
DEFAULTS = {k: v[0] for k, v in SPACE.items()}


class RacePolicy:
    """`features` switches mechanisms off for ablations.

    replan: knots follow the revealed gate poses     poles: bend the reference around poles
    adapt: thrust-per-mass estimator                 rates: command body rates, not only attitude
    liftoff: go straight up first                    clock: reference waits for a drone that lags
    frames: detours also around gate posts          scale: a heavy drone's slower clock also scales v, a
    refine: re-plan the next three knots when a gate or pole turns out to be elsewhere
    """

    def __init__(self, knots, params=None, n=1, features=ALL):
        self.n, self.features = n, frozenset(features)
        self.knots = np.broadcast_to(np.asarray(knots, float), (n,) + np.shape(knots)[-2:]).copy()
        p = DEFAULTS | (params or {})
        self.p = {k: np.broadcast_to(np.asarray(p[k], float), (n,)).copy() for k in SPACE}
        s = self.p["pace"][:, None]  # time scaling keeps the path, slows everything along it
        self.knots[..., 0] *= s
        self.knots[..., 3:6] /= s[..., None]
        self.knots[..., 6:9] /= s[..., None] ** 2

    def reset(self, obs):
        n, w = self.n, np.arange(self.n)
        self.k = np.zeros(n, int)
        self.left = self.knots[w, 0, 0].copy()
        self.ref = np.zeros((n, 3, 3))
        self.ref[:, 0] = obs["pos"]
        self.states = self._states(obs)
        self.lag = np.zeros(n)
        self.detour = np.zeros(self._things(obs)[0].shape)
        self.gain = np.ones(n)           # true specific thrust / commanded specific thrust
        self.cmd = np.zeros(n)           # commanded specific thrust after the motor lag
        self.last_v = None
        self.wait = self.p["hold"].copy()
        self.ticks, self.flying = 0, np.zeros(n, bool)
        self.base, self.into = self.knots.copy(), np.zeros(n)   # tuned plan; reference time into this leg
        self.known, self.todo = None, np.zeros(n, int)          # last track seen; search steps still to do
        self.ticks_r = 0
        self.sd = np.zeros((n, AHEAD + 1, 9), np.float32)

    def _states(self, obs):
        st = knot_states(self.knots, obs["gates_pos"], obs["gates_quat"],
                         obs["gate_sequence"].astype(int), obs["gate_sequence_direction"].astype(float))
        # one extra knot: keep flying straight after the last gate
        end = st[:, -1].copy()
        end[:, 0] += 0.5 * end[:, 1]
        end[:, 2] = 0
        return np.concatenate([st, end[:, None]], 1)

    def act(self, obs):
        w, K = np.arange(self.n), self.knots.shape[1]
        if "refine" in self.features:
            self._refine(obs)
        if "replan" in self.features:
            new = self._states(obs)
            open_ = np.arange(K + 1)[None] > self.k[:, None]
            open_[w, self.k] = self.left > self.p["freeze"]
            self.states = np.where(open_[..., None, None], new, self.states)
        dts = np.concatenate([self.knots[..., 0], np.full((self.n, 1), 0.5)], 1)
        k, nxt = self.k, np.minimum(self.k + 1, K)
        target = self.states[w, k]
        c0 = quintic(self.ref, target, np.maximum(self.left, 1e-3))
        c1 = quintic(target, self.states[w, nxt], dts[w, nxt])

        def at(t):
            t = np.broadcast_to(t, (self.n,))
            s = np.where((t <= self.left)[:, None, None], poly(c0, t), poly(c1, t - self.left))
            return s

        if "poles" in self.features:
            self._plan_detours(c0, c1, dts[w, nxt], obs)
        now = self._bend(at, DT, obs)
        pre, pre_z = self._bend(at, self.p["lead"], obs), self._bend(at, self.p["lead_z"], obs)
        h = 0.02
        self._jerk = (self._bend(at, self.p["lead"] + h, obs)[:, 2] - pre[:, 2]) / h
        # advance the (unbent) reference; its clock only starts after the rotors have spun up
        go = np.clip(DT - self.wait, 0, DT)
        if "clock" in self.features:
            weak = np.minimum(self.gain - 1, 0) * self.p["heavy"]
            rate = np.clip(1 - self.p["clock"] * self.lag + weak, 0.5, 1.1)
            go = go * rate
            if "scale" in self.features:
                # only for weight: scaling by the lag term as well feeds the lag back into itself
                r = (1 + weak)[:, None]
                now = np.stack([now[:, 0], now[:, 1] * r, now[:, 2] * r * r], 1)
                pre, pre_z = (np.stack([q[:, 0], q[:, 1] * r, q[:, 2] * r * r], 1) for q in (pre, pre_z))
                self._jerk = self._jerk * r**3
        self.wait = np.maximum(self.wait - DT, 0)
        if "liftoff" in self.features:  # a heavy drone leaves the ground later
            self.ticks += 1
            grounded = (self.k == 0) & (obs["pos"][:, 2] < 0.015) & (self.ticks < 25) & (self.wait <= 0)
            self.wait = np.where(grounded & ~self.flying, 1e-3, self.wait)
            self.flying |= self.wait <= 0
        self.ref = at(go)
        self.left = self.left - go
        self.into = self.into + go
        over = self.left <= 1e-9
        self.k = np.where(over, nxt, k)
        self.left = np.where(over, self.left + dts[w, nxt], self.left)
        self.into = np.where(over, 0, self.into)
        return self._track(now, pre, pre_z, obs)

    def _refine(self, obs):
        """Spend a few search steps on the next knots after every surprise (see refine.py)."""
        n, K = self.n, self.knots.shape[1]
        track = np.concatenate([obs["gates_pos"].reshape(n, -1), obs["gates_quat"].reshape(n, -1),
                                obs["obstacles_pos"].reshape(n, -1)], 1)
        new = np.ones(n, bool) if self.known is None else np.abs(track - self.known).max(1) > 1e-3
        self.known = track
        self.todo = np.where(new, SEARCH_STEPS, self.todo)
        self.sd[new] = 0.6
        self.ticks_r = self.ticks_r + 1
        busy = np.flatnonzero((self.todo > 0) & (self.k < K))
        if not len(busy):
            return
        self.todo[busy] -= 1
        m = 1 << int(np.ceil(np.log2(len(busy))))   # few distinct batch sizes, so little is recompiled
        b = np.concatenate([busy, np.full(m - len(busy), busy[0])])
        at = self.k[b, None] + np.arange(AHEAD + 1)
        use, i = at < K, np.minimum(at, K - 1)
        row = b[:, None]
        knots, prior = self.knots[row, i], self.base[row, i]
        knots[:, 0, 0] = self.left[b]
        prior[:, 0, 0] = np.maximum(prior[:, 0, 0] - self.into[b], 0.06)
        free = use & (np.arange(AHEAD + 1) < AHEAD)
        free[:, 0] &= self.left[b] > self.p["freeze"][b]
        gate = obs["gate_sequence"][row, i].astype(int)
        rots, quat = rotmat(obs["gates_quat"][b]), obs["gates_quat"][row, gate]
        world = {"at": obs["gates_pos"][row, gate], "tilt": rotmat(quat), "yaw": gate_yaw_frames(quat),
                 "dir": obs["gate_sequence_direction"][row, i], "ref": self.ref[b], "prior": prior,
                 "gates": obs["gates_pos"][b], "rots": rots, "poles": obs["obstacles_pos"][b],
                 "unseen": ~obs["gates_visited"][row, gate].astype(bool), "use": use, "free": free[..., None], "sd": self.sd[b],
                 "first": np.broadcast_to(np.arange(AHEAD + 1) == 0, use.shape),
                 "lim": {"pole": self.p["r_pole"][b], "gate": self.p["r_gate"][b],
                         "fmax": self.p["r_fmax"][b] * self.gain[b], "rate": self.p["r_rate"][b],
                         "time": self.p["r_time"][b], "reg": self.p["r_reg"][b],
                         "look": self.p["r_look"][b]}}
        world = {k: v if k == "lim" else v.astype(np.float32) for k, v in world.items()}
        world["lim"] = {k: v.astype(np.float32) for k, v in world["lim"].items()}
        best, sd, _ = refine(knots.astype(np.float32), world | {"first": world["first"] > 0}, self.ticks_r)
        best, q = np.asarray(best, float), len(busy)
        self.sd[busy] = np.asarray(sd)[:q]
        for j in range(AHEAD):
            w = busy[free[:q, j]]
            self.knots[w, self.k[w] + j] = best[:q][free[:q, j], j]
        w = busy[free[:q, 0]]
        self.left[w] = self.knots[w, self.k[w], 0]

    def _things(self, obs):
        """Upright things to keep clear of: (xy, extra radius, lowest z, highest z) per world."""
        poles = obs["obstacles_pos"]
        xy, r = poles[..., :2], np.zeros(poles.shape[:2])
        low, high = r - 1, poles[..., 2] + 0.1
        if "frames" in self.features:  # both side posts and the stand of every gate
            g, rot = obs["gates_pos"], rotmat(obs["gates_quat"])
            side = 0.28 * rot[..., :2, 1]
            one = np.ones(g.shape[:2])
            xy = np.concatenate([xy, g[..., :2] + side, g[..., :2] - side, g[..., :2]], 1)
            r = np.concatenate([r, 0.065 * one, 0.065 * one, 0.035 * one], 1)
            z = g[..., 2]
            low = np.concatenate([low, z - 0.4, z - 0.4, one - 2], 1)
            high = np.concatenate([high, z + 0.4, z + 0.4, z - 0.34], 1)
        return xy, r, low, high

    def _plan_detours(self, c0, c1, dt1, obs):
        """How far each thing must push the path sideways, from the closest approach still ahead."""
        m = 12
        u = (np.arange(m) + 0.5) / m
        pts = np.concatenate([poly(c0[:, None], u * self.left[:, None])[:, :, 0],
                              poly(c1[:, None], u * dt1[:, None])[:, :, 0]], 1)
        self.xy, r, low, high = self._things(obs)
        d = pts[:, None, :, :2] - self.xy[:, :, None]   # world, thing, sample
        z = pts[:, None, :, 2]
        dist = np.linalg.norm(d, axis=-1) + 9 * ((z < low[..., None]) | (z > high[..., None]))
        i = dist.argmin(-1)[..., None]
        near = np.take_along_axis(dist, i, -1)
        away = np.take_along_axis(d, i[..., None], 2)[:, :, 0] / np.maximum(near, 1e-3)
        want = np.maximum(self.p["pole_r"][:, None, None] + r[..., None] - near, 0) * away
        # something already behind us keeps its detour until it has faded with distance
        ahead = i > 0
        step = np.clip(DT / self.p["pole_t"], 0, 1)[:, None, None]
        self.detour += ahead * step * (want - self.detour)

    def _bend(self, at, t, obs, h=0.03):
        """Reference at t with the detours applied; v and a by finite differences."""
        s = at(t)
        if "poles" not in self.features or not (np.abs(self.detour) > 1e-4).any():
            return s
        size = self.p["pole_w"][:, None]

        def push(p):
            x = ((p[:, None, :2] - self.xy) ** 2).sum(-1) / size**2
            return (np.maximum(1 - x / 6, 0) ** 3)[..., None] * self.detour   # smooth, compact

        a, b, c = (push(at(t + k)[:, 0]).sum(1) for k in (-h, 0, h))
        s = s.copy()
        s[:, 0, :2] += b
        s[:, 1, :2] += (c - a) / (2 * h)
        s[:, 2, :2] += np.clip((a - 2 * b + c) / h**2, -12, 12)
        return s

    def _track(self, now, pre, pre_z, obs):
        p, rot = self.p, rotmat(obs["quat"])
        pos, vel, zb = obs["pos"].astype(float), obs["vel"].astype(float), rot[..., 2]
        if self.last_v is not None and "adapt" in self.features:
            # specific force along the body axis, measured against what was commanded
            meas = (((vel - self.last_v) / DT + [0, 0, G] + p["drag"][:, None] * vel) * zb).sum(-1)
            ok = (self.cmd > 4) & (pos[:, 2] > 0.05)
            err = np.clip(meas - self.gain * self.cmd, -3, 3) / np.maximum(self.cmd, 4)
            self.gain = np.clip(self.gain + ok * p["adapt"] * DT * err, 0.8, 1.25)
        self.last_v = vel

        e, de = now[:, 0] - pos, now[:, 1] - vel
        speed = np.linalg.norm(now[:, 1], axis=-1)
        self.lag = np.where(speed > 0.5, (e * now[:, 1]).sum(-1) / np.maximum(speed, 0.5), 0)
        kp = np.stack([p["kp"], p["kp"], p["kpz"]], -1)
        # nothing to correct while it still sits on the ground
        e = np.where((self.wait > 0)[:, None], [0, 0, 0.25], e)
        kd = np.stack([p["kd"], p["kd"], p["kdz"]], -1)
        acc = np.concatenate([pre[:, 2, :2], pre_z[:, 2, 2:]], -1)
        f = acc + kp * e + kd * de + p["drag"][:, None] * now[:, 1] + [0, 0, G]
        if "liftoff" in self.features:
            f = np.where((self.wait > 0)[:, None], np.stack([0 * p["lift"], 0 * p["lift"], p["lift"]], -1), f)
        fmax = THRUST[1] / MASS * self.gain
        f[:, 2] = np.clip(f[:, 2], 2.0, fmax * 0.98)
        # not enough thrust: keep the vertical part, give up horizontal
        room = np.sqrt(np.maximum(fmax**2 - f[:, 2] ** 2, 0.5))
        hor = np.linalg.norm(f[:, :2], axis=-1)
        room = np.minimum(room, f[:, 2] * np.tan(p["tilt"]))
        f[:, :2] *= np.minimum(1, room / np.maximum(hor, 1e-6))[:, None]

        z = f / np.linalg.norm(f, axis=-1, keepdims=True)
        y = np.cross(z, [1.0, 0, 0])  # the nose keeps pointing along x
        y /= np.linalg.norm(y, axis=-1, keepdims=True)
        want = np.stack([np.cross(y, z), y, z], -1)
        spec = np.clip((f * zb).sum(-1), 2.0, fmax) / self.gain
        thrust = np.clip(spec * MASS, *THRUST)
        self.cmd += (thrust / MASS - self.cmd) * 0.5

        rates = np.zeros((self.n, 3))
        if "rates" in self.features:
            d = np.einsum("nji,njk->nik", rot, want)  # desired attitude seen from the body
            err = np.stack([d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]], -1) / 2
            # turn rate of the planned thrust direction
            f0 = pre[:, 2] + [0, 0, G]
            spin = np.cross(f0, self._jerk) / (f0**2).sum(-1, keepdims=True)
            # yaw is left alone: it has little authority and steals thrust when it saturates
            rates = p["katt"][:, None] * err * [1, 1, 0]
            rates += p["spin"][:, None] * np.einsum("nji,nj->ni", rot, spin) * [1, 1, 0]
            rates = np.clip(rates, -9, 9)
        # The on-board controller turns a full-state command into thrust direction, thrust along the
        # body axis and body rates. Sending the current pos/vel switches its own position loop off.
        scale = thrust / np.maximum((z * zb).sum(-1), 0.2) / (ONBOARD_MASS * ONBOARD_THRUST)
        acc_cmd = z * scale[:, None] - [0, 0, G]
        quat = np.tile([0.0, 0, 0, 1], (self.n, 1))
        return np.concatenate([pos, vel, acc_cmd, quat, rates], -1)
