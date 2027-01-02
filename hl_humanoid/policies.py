"""Clock-driven humanoid gaits: named joint targets + PD, mirrored left/right.

Only public observation content is used: joint angles/velocities, torso pose/velocity, and whether
each foot carries load. Everything is batched (row = one episode) so that search, evaluation and
the planner all run this same code.

A parameter "hip_y.sin1" is the weight of term "sin1" in the hip_y target. Terms per leg:
    bias, sin1, cos1 ... cos3      the gait, at that leg's own phase
    pitch, wpitch, vx              fore-aft feedback
    roll, wroll, vy, yaw, wyaw     sideways feedback, sign-flipped for the left leg
    st_*                           the same feedback, only while that foot carries load
    avg_*                          feedback on stride-averaged values (slow regulation)
    fast*, lean*, low*             brake reflex: only above a speed / lean or below a height limit
    gear_*                         when to blend from the slow starting gait into the fast one
    care_*                         early signs of trouble that lower the top gear for a while
    la_*                           launch: extra pose and feedback that fade out in the first 0.9 s
    ph_*                           feedback whose strength varies over the stride
    sin1_vx, cos1_pitch, ...       stride shape adapted to stride-averaged speed / lean
Joint signs: hip_y - swings the leg forward, knee - bends, hip_x - moves the leg outwards.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
TAU, LIMIT, DT = 2 * math.pi, 0.4, 0.015

GAIT = ["bias", "sin1", "cos1"]
HARM2 = ["sin2", "cos2"]
SAG = ["pitch", "wpitch", "vx"]
LAT = ["roll", "wroll", "vy", "yaw", "wyaw"]
AVG_SAG, AVG_LAT = ["avg_pitch", "avg_vx"], ["avg_roll", "avg_vy", "avg_yaw"]
SHAPE = ["sin1_vx", "cos1_vx", "sin1_pitch", "cos1_pitch"]
TERMS = GAIT + HARM2 + SAG + LAT + ["st_" + k for k in SAG + LAT] + ["st_bias"] + AVG_SAG + AVG_LAT + SHAPE
LA_SAG, LA_LAT = ["la_bias", "la_pitch", "la_wpitch", "la_vx"], ["la_roll", "la_wroll", "la_vy"]
HARM3 = ["sin3", "cos3"]
DANGER = ["fast", "lean", "low"]  # one-sided: zero unless a threshold is crossed
BRAKE = [f"{d}{w}" for d in DANGER for w in ("", "_sin1", "_cos1")]
PH_SAG, PH_LAT = ([f"ph_{k}_{w}" for k in g for w in ("sin", "cos")] for g in (SAG, LAT))
TERMS += LA_SAG + LA_LAT + HARM3 + BRAKE + PH_SAG + PH_LAT
LAUNCH_STEPS = 60
T = {k: i for i, k in enumerate(TERMS)}
LEG = ["hip_x", "hip_z", "hip_y", "knee"]
ARM = ["sh1", "sh2", "elbow"]
TRUNK = ["abd_y", "abd_z", "abd_x"]
JOINTS = LEG + ARM + TRUNK
J = {k: i for i, k in enumerate(JOINTS)}

# qpos index (qvel index is one less) and action index
QPOS = {"R": [10, 11, 12, 13, 18, 19, 20], "L": [14, 15, 16, 17, 21, 22, 23]}
ACT = {"R": [3, 4, 5, 6, 11, 12, 13], "L": [7, 8, 9, 10, 14, 15, 16]}
MIRROR = np.array([1, 1, 1, 1, -1, -1, 1.0])  # left-side sign of LEG + ARM
QT, AT = [8, 7, 9], [0, 1, 2]
TRUNK_FLIP = np.array([1, -1, -1.0])  # abd_z and abd_x change sign under mirroring

# feedback sizes differ by unit: rad, rad/s, m/s
FB_SIGMA = {"pitch": 0.15, "wpitch": 0.03, "vx": 0.04, "roll": 0.15, "wroll": 0.03, "vy": 0.06,
            "yaw": 0.1, "wyaw": 0.03, "bias": 0.05}
AVG_RATE, V_REF = 0.05, 2.5  # EMA over ~20 steps (most of a stride); speed the averages are centred on


def _fb(joints, terms):
    return {f"{j}.{t}": (0.0, FB_SIGMA[t.removeprefix("st_").split("_")[-1]], -4.0, 4.0) for j in joints for t in terms}


def _wave(joints, terms, sigma=0.08):
    return {f"{j}.{t}": (0.0, sigma, -2.0, 2.0) for j in joints for t in terms}


def load_config(name: str) -> dict:
    path = CONFIG_DIR / f"{name.replace(':', '_')}.json"
    if not path.exists() and "@" in name:
        raise FileNotFoundError(f"no config {path.name}; refusing to fall back to default parameters")
    return json.loads(path.read_text()) if path.exists() else {}


class Gait:
    """Batched policy. `params` is a list of dicts, one per row."""

    name, SPACE = "base", {}

    def __init__(self, params: list[dict]):
        full = [{k: v[0] for k, v in self.SPACE.items()} | p for p in params]
        for p in params:
            if unknown := set(p) - set(self.SPACE):
                raise ValueError(f"{self.name}: unknown params {sorted(unknown)}")
        n = len(full)
        get = lambda k, default=0.0: np.array([p.get(k, default) for p in full], float)
        self._W = np.zeros((n, len(JOINTS), len(TERMS)))
        for k in full[0]:
            if "." in k and not k.startswith("low/"):
                j, t = k.split(".")
                self._W[:, J[j], T[t]] = get(k)
        self._kp = np.stack([get("kp_" + j) for j in JOINTS], 1)
        self._kd = np.stack([get("kd_" + j) for j in JOINTS], 1)
        self._s = {k: get(k) for k in ("freq", "phase0", "td_phase", "k_td", "k_freq", "lead_roll", "lead_wroll", "lead_vy",
                                        "fast_freq", "lean_freq", "low_freq")}
        self._s |= {"v_max": get("v_max", 4.2), "lean_max": get("lean_max", 0.0), "z_min": get("z_min", 1.22)}
        self._s["duty"] = get("duty", 0.5)
        self._s["waist_cap"] = get("waist_cap", 9.0)
        self.reset()

    def reset(self):
        self.W, self.kp, self.kd = self._W, self._kp, self._kd
        self.s = dict(self._s)
        self.phase = self.s["phase0"].copy()
        self.down = np.ones((len(self.W), 2), bool)
        self.age = np.zeros(len(self.W))
        self.danger = np.zeros((len(self.W), 3))
        self.avg_z = np.full(len(self.W), 1.3)
        self.avg = np.zeros((len(self.W), 5))  # pitch, vx, roll, vy, yaw

    def keep(self, mask):
        """Drop finished rows."""
        self.W, self.kp, self.kd = self.W[mask], self.kp[mask], self.kd[mask]
        self.s = {k: v[mask] for k, v in self.s.items()}
        for k in ("phase", "down", "avg", "avg_z", "danger", "age"):
            setattr(self, k, getattr(self, k)[mask])

    def terms(self, qpos, qvel, load):
        w, x, y, z = qpos[:, 3:7].T
        sag = [np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)), qvel[:, 4], qvel[:, 0]]
        lat = [np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), qvel[:, 3], qvel[:, 1],
               np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), qvel[:, 5]]
        sag, lat = np.stack(sag, 1), np.stack(lat, 1)
        # first step only: if the body already tips to one side, start on the other foot
        lead = self.s["lead_roll"] * lat[:, 0] + self.s["lead_wroll"] * lat[:, 1] + self.s["lead_vy"] * lat[:, 2]
        self.phase = self.phase + math.pi * ((self.age == 0) & (lead > 0))
        fade = np.maximum(0.0, 1 - self.age / LAUNCH_STEPS)[:, None]
        self.age = self.age + 1
        now = np.stack([sag[:, 0], sag[:, 2], lat[:, 0], lat[:, 2], lat[:, 3]], 1)
        self.avg = self.avg + AVG_RATE * (now - self.avg)
        self.avg_z = self.avg_z + AVG_RATE * (qpos[:, 2] - self.avg_z)
        self.danger = np.maximum(0.0, np.stack([self.avg[:, 1] - self.s["v_max"], 4 * (self.avg[:, 0] - self.s["lean_max"]),
                                                8 * (self.s["z_min"] - self.avg_z)], 1))  # scaled to ~1 near a fall
        slow_sag, slow_lat = self.avg[:, :2] - [0.0, V_REF], self.avg[:, 2:]
        one, out = np.ones((len(qpos), 1)), []
        for leg, side in ((0, 1.0), (1, -1.0)):
            ph = self.leg_phase(leg)
            wave = np.stack([np.sin(ph), np.cos(ph), np.sin(2 * ph), np.cos(2 * ph)], 1)
            fb = np.concatenate([sag, side * lat], 1)
            st = load[:, leg:leg + 1]
            shape = [wave[:, :2] * slow_sag[:, 1:2], wave[:, :2] * slow_sag[:, :1]]
            out.append(np.concatenate([one, wave, fb, st * fb, st, slow_sag, side * slow_lat, *shape,
                                       fade, fade * sag, fade * side * lat[:, :3],
                                       np.sin(3 * ph)[:, None], np.cos(3 * ph)[:, None],
                                       *(self.danger[:, i:i + 1] * np.concatenate([one, wave[:, :2]], 1)
                                         for i in range(3)),
                                       *((fb[:, i:i + 1] - (V_REF if i == 2 else 0.0)) * wave[:, :2]
                                         for i in range(fb.shape[1]))], 1))
        return out

    def waist_cap(self):
        return self.s["waist_cap"]

    def leg_phase(self, leg):
        x = ((self.phase + leg * math.pi) % TAU) / TAU
        d = self.s["duty"]
        return TAU * np.where(x < d, 0.5 * x / d, 0.5 + 0.5 * (x - d) / (1 - d))

    def act(self, qpos, qvel, touch):
        load = (touch > 0).astype(float)
        fr, fl = self.terms(qpos, qvel, load)
        tr, tl = (np.einsum("njt,nt->nj", self.W, f) for f in (fr, fl))
        action = np.empty((len(qpos), 17))
        for side, target, sign in (("R", tr, 1.0), ("L", tl, MIRROR)):
            q = QPOS[side]
            action[:, ACT[side]] = (self.kp[:, :7] * (sign * target[:, :7] - qpos[:, q])
                                    - self.kd[:, :7] * qvel[:, np.array(q) - 1])
        trunk = 0.5 * (tr[:, 7:] + TRUNK_FLIP * tl[:, 7:])
        trunk[:, 0] = np.minimum(trunk[:, 0], self.waist_cap())  # forward bend; its end stop is at 0.52
        action[:, AT] = self.kp[:, 7:] * (trunk - qpos[:, QT]) - self.kd[:, 7:] * qvel[:, np.array(QT) - 1]
        self.advance(qvel, load > 0)
        return np.clip(action, -LIMIT, LIMIT)

    def advance(self, qvel, down):
        s = self.s
        self.phase = self.phase + TAU * DT * (
            s["freq"] + s["k_freq"] * qvel[:, 0] + self.danger[:, 0] * s["fast_freq"]
            + self.danger[:, 1] * s["lean_freq"] + self.danger[:, 2] * s["low_freq"])
        for leg in (0, 1):
            hit = down[:, leg] & ~self.down[:, leg]
            err = (s["td_phase"] - self.phase - leg * math.pi + math.pi) % TAU - math.pi
            self.phase = self.phase + hit * s["k_td"] * err
        self.phase, self.down = self.phase % TAU, down


class Zero(Gait):
    name = "zero"


_PD = {f"kp_{j}": (v, 0.25 * v, 0.02, 6.0) for j, v in dict(
    hip_x=1.5, hip_z=1.0, hip_y=1.2, knee=1.0, sh1=1.0, sh2=1.0, elbow=1.0, abd_y=2.0, abd_z=1.5, abd_x=2.0).items()}
_PD |= {f"kd_{j}": (0.05, 0.02, 0.0, 1.0) for j in JOINTS}


class CPG(Gait):
    """Left/right anti-phase targets + PD; blind to balance."""

    name = "cpg"
    SPACE = ({"freq": (1.6, 0.2, 0.5, 5.0), "phase0": (0.0, 0.4, -7, 7)} | _PD
             | _wave(LEG + ARM + ["abd_y"], GAIT) | _wave(["abd_z", "abd_x"], ["sin1", "cos1"])
             | {"hip_y.bias": (-0.3, 0.1, -2, 2), "knee.bias": (-0.6, 0.1, -2.5, 0.5),
                "hip_y.sin1": (-0.3, 0.1, -2, 2), "knee.cos1": (-0.3, 0.1, -2, 2)})


class Balance(CPG):
    """+ torso attitude and velocity steer the hips, knees and trunk."""

    name = "balance"
    SPACE = (CPG.SPACE | _fb(["hip_y", "knee", "abd_y"], SAG) | _fb(["hip_x", "hip_z", "abd_x", "abd_z"], LAT))


class Contact(Balance):
    """+ touchdown resets the clock, and loaded legs get their own feedback gains."""

    name = "contact"
    SPACE = (Balance.SPACE | {"td_phase": (1.6, 0.4, -7, 7), "k_td": (0.0, 0.1, 0.0, 1.0)}
             | _fb(["hip_y", "knee"], ["st_" + k for k in SAG] + ["st_bias"])
             | _fb(["hip_x", "hip_z"], ["st_" + k for k in LAT]))


class Harmonic(Contact):
    """+ second harmonic, stance duty and speed-dependent cadence."""

    name = "harmonic"
    SPACE = (Contact.SPACE | _wave(["hip_y", "knee", "hip_x", "abd_y"], HARM2, 0.05)
             | {"duty": (0.5, 0.05, 0.2, 0.8), "k_freq": (0.0, 0.04, -0.5, 0.5)})


class Stride(Harmonic):
    """+ stride-averaged speed, lean and heading regulation, and a stride shape that adapts to them."""

    name = "stride"
    SPACE = (Harmonic.SPACE | _fb(["hip_y", "knee", "abd_y"], AVG_SAG + SHAPE)
             | _fb(["hip_x", "hip_z", "abd_x", "abd_z"], AVG_LAT))


class Launch(Stride):
    """+ choice of the first foot and a launch pose that fades out; the running gait is untouched."""

    name = "launch"
    SPACE = (Stride.SPACE | _fb(["hip_y", "knee", "abd_y"], LA_SAG) | _fb(["hip_x", "abd_x"], LA_LAT)
             | {"hip_x.la_bias": (0.0, 0.05, -4, 4),
                "lead_roll": (0.0, 1.0, -9, 9), "lead_wroll": (0.0, 1.0, -9, 9), "lead_vy": (0.0, 1.0, -9, 9)})


class Sprint(Stride):
    """+ third harmonic: sharper leg swing for fast running."""

    name = "sprint"
    SPACE = Stride.SPACE | _wave(["hip_y", "knee", "hip_x", "abd_y"], HARM3, 0.05)


class Brake(Stride):
    """+ a one-sided reflex against the one way this gait falls: too fast, then leaning, then sinking."""

    name = "brake"
    SPACE = (Stride.SPACE | _wave(["hip_y", "knee", "abd_y"], BRAKE, 0.1)
             | {"v_max": (4.2, 0.1, 2.0, 7.0), "lean_max": (0.0, 0.03, -0.3, 0.5), "z_min": (1.22, 0.015, 1.0, 1.35)}
             | {f"{d}_freq": (0.0, 0.1, -2.0, 2.0) for d in DANGER})


class Gears(Brake):
    """+ two gears: start in a proven slower gait, blend into the fast one, shift back down in danger.

    The low gear is the frozen config LOW_GEAR; the parameters here are the high gear and the shift.
    `gear` is 0 in low and 1 in high; every gain, target and clock constant is interpolated by it.
    """

    name, LOW_GEAR = "gears", "stride@final3"
    SPACE = (Brake.SPACE | {"gear_wait": (0.5, 0.15, 0.0, 5.0), "gear_up": (1.0, 0.2, 0.1, 10.0),
                            "gear_down": (2.0, 0.5, 0.0, 30.0), "gear_min": (0.0, 0.1, 0.0, 1.0),
                            "gear_v": (1.5, 0.2, 0.0, 4.0)})

    def low_gear(self) -> Gait:
        return Stride([load_config(self.LOW_GEAR)])  # one row, shared by all

    def reset(self):
        super().reset()
        low, n = self.low_gear(), len(self._W)
        self.low = {k: np.broadcast_to(getattr(low, "_" + k), getattr(self, "_" + k).shape).copy() for k in ("W", "kp", "kd")}
        self.high = {k: getattr(self, "_" + k) for k in ("W", "kp", "kd")}
        self.clock = ("freq", "td_phase", "k_td", "k_freq", "duty")
        self.low |= {k: np.broadcast_to(low._s[k], n).copy() for k in self.clock}
        self.high |= {k: self._s[k] for k in self.clock}
        for k in ("wait", "up", "down", "min", "v"):
            self.s["gear_" + k] = self._shift[k]
        self.phase = np.broadcast_to(low._s["phase0"], n).copy()
        self.gear = np.zeros(n)
        self.blend()

    def __init__(self, params):
        self._shift = {k: np.array([p.get("gear_" + k, self.SPACE["gear_" + k][0]) for p in params], float)
                       for k in ("wait", "up", "down", "min", "v")}
        super().__init__(params)

    def keep(self, mask):
        super().keep(mask)
        self.gear = self.gear[mask]
        self.low, self.high = ({k: v[mask] for k, v in d.items()} for d in (self.low, self.high))

    def blend(self):
        mix = lambda k: self.low[k] + self.gear.reshape(-1, *[1] * (self.low[k].ndim - 1)) * (self.high[k] - self.low[k])
        self.W, self.kp, self.kd = mix("W"), mix("kp"), mix("kd")
        self.s |= {k: mix(k) for k in self.clock}

    def advance(self, qvel, down):
        super().advance(qvel, down)
        s = self.s
        ready = (self.age * DT > s["gear_wait"]) & ((self.avg[:, 1] > s["gear_v"]) | (self.gear > 0))
        rate = ready * s["gear_up"] - s["gear_down"] * self.danger[:, 1:].sum(1)  # leaning or sinking
        floor = np.minimum(self.gear, s["gear_min"])  # a downshift stops at gear_min
        self.gear = np.clip(self.gear + DT * rate, floor, 1.0)
        self.blend()


class Cautious(Gears):
    """+ caution: a shove, a persistent forward lean or an overspeed lowers the top gear for a few seconds.

    Shifting down at full speed is itself safe, so it is done on early signs, before balance is at risk.
    """

    name = "cautious"
    SPACE = (Gears.SPACE | {"care_jump": (0.0, 1.0, 0.0, 20.0), "jump_min": (0.35, 0.05, 0.1, 2.0),
                            "care_lean": (0.0, 0.5, 0.0, 20.0), "care_fast": (0.0, 0.5, 0.0, 20.0),
                            "care_low": (0.0, 0.5, 0.0, 20.0), "care_tau": (4.0, 0.7, 0.3, 30.0),
                            "care_drop": (2.0, 0.4, 0.1, 10.0), "care_age": (3.0, 0.3, 0.0, 8.0)})
    KEYS = ("care_jump", "jump_min", "care_lean", "care_fast", "care_low", "care_tau", "care_drop", "care_age")

    def __init__(self, params):
        self._care = {k: np.array([p.get(k, self.SPACE[k][0]) for p in params], float) for k in self.KEYS}
        super().__init__(params)

    def reset(self):
        super().reset()
        self.s |= self._care
        self.care, self.v_last = np.zeros(len(self._W)), None

    def keep(self, mask):
        super().keep(mask)
        self.care = self.care[mask]
        self.v_last = None if self.v_last is None else self.v_last[mask]

    def advance(self, qvel, down):
        s, before = self.s, self.gear
        v = qvel[:, :2].copy()
        jump = np.zeros(len(v)) if self.v_last is None else np.hypot(*(v - self.v_last).T)
        self.v_last = v
        alarm = (self.danger * np.stack([s["care_fast"], s["care_lean"], s["care_low"]], 1)).sum(1)
        alarm = DT * alarm * (self.age * DT > s["care_age"])  # leaning is normal while accelerating
        alarm = alarm + s["care_jump"] * np.maximum(0.0, jump - s["jump_min"]) * (self.age * DT > 1.0)
        self.care = np.clip(self.care * (1 - DT / s["care_tau"]) + alarm, 0.0, 1.0)
        super().advance(qvel, down)
        top = np.maximum(1 - self.care, before - DT * s["care_drop"])
        if (self.gear > top).any():
            self.gear = np.minimum(self.gear, top)
            self.blend()


class Runner(Cautious):
    """The same two gears and caution, on top of a low gear with a normal posture (arms bent, hands close)."""

    name, LOW_GEAR = "runner", "stride@natural"
    SPACE = (Cautious.SPACE | {"kp_elbow": (1.0, 0.2, 0.02, 6.0), "sh1.bias": (0.3, 0.1, -2, 2),
                               "sh2.bias": (-0.6, 0.1, -2, 2), "elbow.bias": (0.36, 0.1, -2, 2)})


def _phased(joints, group):
    return {f"{j}.ph_{k}_{w}": (0.0, FB_SIGMA[k], -4.0, 4.0) for j in joints for k in group for w in ("sin", "cos")}


class Phased(Runner):
    """+ balance feedback that varies over the stride (stance, push-off and swing need different corrections),
    and a richer stride shape: third harmonic for the legs, second for the trunk and hip rotation."""

    name = "phased"
    SPACE = (Runner.SPACE | _phased(["hip_y", "knee", "abd_y"], SAG) | _phased(["hip_x", "hip_z", "abd_x", "abd_z"], LAT)
             | _wave(["hip_y", "knee", "hip_x"], HARM3, 0.05) | _wave(["hip_z", "abd_x", "abd_z"], HARM2, 0.05))


_LOW = load_config(Phased.LOW_GEAR)


class Dash(Phased):
    """+ a starting gear of its own (parameters "low/..."), so that acceleration can be tuned too."""

    name = "dash"
    SPACE = Phased.SPACE | {"waist_cap": (9.0, 0.05, -0.5, 9.0)} | {f"low/{k}": (float(np.clip(_LOW.get(k, v[0]), v[2], v[3])), *v[1:]) for k, v in Stride.SPACE.items()}

    def __init__(self, params):
        self._low = [{k: p.get(f"low/{k}", self.SPACE[f"low/{k}"][0]) for k in Stride.SPACE} for p in params]
        super().__init__(params)

    def low_gear(self):
        return Stride(self._low)

    def waist_cap(self):  # below 0.9 it comes in with the running gear
        cap = self.s["waist_cap"]
        return np.where(cap < 0.9, 0.9 + self.gear * (cap - 0.9), cap)


POLICIES = {c.name: c for c in (Zero, CPG, Balance, Contact, Harmonic, Stride, Launch, Sprint, Brake, Gears, Cautious, Runner, Phased, Dash)}


def make_policy(name: str, params: dict | None = None):
    """One-row policy. "gait@variant" is another config of that gait; "mpc:gait" adds the planner,
    whose settings come from configs/mpc_gait.json."""
    if name.startswith("mpc:"):
        from .mpc import ResidualMPC
        gait = name.removeprefix("mpc:")
        return ResidualMPC(POLICIES[gait.split("@")[0]], load_config(gait),
                           load_config(name) if params is None else params)
    if name.startswith("nn:"):
        from .reference import Network
        return Network(name.removeprefix("nn:"))
    return POLICIES[name.split("@")[0]]([load_config(name) if params is None else params])
