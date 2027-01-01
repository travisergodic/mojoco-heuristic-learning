"""Clock-driven gaits: a phase oscillator produces joint targets, PD tracks them.

Each version adds one mechanism:
    cpg          anti-phase sinusoid targets + PD
    cpg_balance  + torso pitch / speed feedback on the hips
    cpg_reset    + the clock is pulled towards observed touchdown
Siblings of cpg_reset, compared from the same start:
    cpg_split    + extra hip feedback while that leg is on the ground
    cpg_warp     + stance duty and speed-dependent cadence
    cpg_legfb    + torso feedback on knees and ankles
On top of cpg_warp:
    cpg_h3       + third harmonic on every joint
    cpg_warpfb   + the split and legfb feedback terms
    cpg_launch   + initial phase and a launch mode that fades out as speed builds up
"""

from __future__ import annotations

import math

from .base import Policy, clip, foot_heights

TAU = 2.0 * math.pi


class CPG(Policy):
    name = "cpg"
    SPACE = {
        "freq": (1.6, 0.3, 0.5, 5.0),
        "hip_bias": (-0.3, 0.1, -1.5, 0.5), "hip_amp": (0.35, 0.1, 0.0, 1.5),
        "knee_bias": (-0.5, 0.1, -2.0, 0.3), "knee_amp": (0.4, 0.1, 0.0, 1.5), "knee_ph": (1.6, 0.4, -7, 7),
        "ank_bias": (0.0, 0.1, -2.0, 2.0), "ank_amp": (0.2, 0.1, 0.0, 1.0), "ank_ph": (0.0, 0.4, -7, 7),
        "hip2": (0.0, 0.05, -0.8, 0.8), "hip2_ph": (0.0, 0.4, -7, 7),
        "knee2": (0.0, 0.05, -0.8, 0.8), "knee2_ph": (0.0, 0.4, -7, 7),
        "ank2": (0.0, 0.05, -0.8, 0.8), "ank2_ph": (0.0, 0.4, -7, 7),
        "kp_hip": (3.0, 0.5, 0.2, 12), "kp_knee": (3.0, 0.5, 0.2, 12), "kp_ank": (2.0, 0.5, 0.1, 12),
        "kd_hip": (0.15, 0.04, 0, 1), "kd_knee": (0.15, 0.04, 0, 1), "kd_ank": (0.08, 0.03, 0, 1),
    }

    def reset(self):
        self.phase = 0.0

    def advance(self, obs) -> None:
        self.phase = (self.phase + TAU * self.params["freq"] * 0.008) % TAU

    def leg_feedback(self, obs, leg: int) -> tuple[float, float, float]:
        """Offsets added to this leg's hip, knee and ankle targets."""
        return 0.0, 0.0, 0.0

    def leg_phase(self, leg: int) -> float:
        return self.phase + leg * math.pi

    def act(self, obs):
        p = self.params
        obs = [float(v) for v in obs]
        out = []
        for leg in (0, 1):
            ph = self.leg_phase(leg)
            i = 2 + 3 * leg
            fh, fk, fa = self.leg_feedback(obs, leg)
            hip = p["hip_bias"] + p["hip_amp"] * math.sin(ph) + p["hip2"] * math.sin(2 * ph + p["hip2_ph"]) + fh
            knee = p["knee_bias"] + p["knee_amp"] * math.sin(ph + p["knee_ph"]) + p["knee2"] * math.sin(2 * ph + p["knee2_ph"]) + fk
            ank = p["ank_bias"] + p["ank_amp"] * math.sin(ph + p["ank_ph"]) + p["ank2"] * math.sin(2 * ph + p["ank2_ph"]) + fa
            out += [
                clip(p["kp_hip"] * (hip - obs[i]) - p["kd_hip"] * obs[i + 9]),
                clip(p["kp_knee"] * (knee - obs[i + 1]) - p["kd_knee"] * obs[i + 10]),
                clip(p["kp_ank"] * (ank - obs[i + 2]) - p["kd_ank"] * obs[i + 11]),
            ]
        self.advance(obs)
        return out


class CPGBalance(CPG):
    name = "cpg_balance"
    SPACE = CPG.SPACE | {
        "pitch_ref": (0.0, 0.05, -1, 1), "k_pitch": (0.5, 0.2, -4, 4), "k_rate": (0.05, 0.04, -1, 1),
        "v_ref": (2.0, 0.4, -1, 10), "k_v": (0.0, 0.03, -0.6, 0.6),
    }

    def leg_feedback(self, obs, leg):
        p = self.params
        return (p["k_pitch"] * (obs[1] - p["pitch_ref"]) + p["k_rate"] * obs[10]
                + p["k_v"] * (obs[8] - p["v_ref"])), 0.0, 0.0


class CPGReset(CPGBalance):
    name = "cpg_reset"
    SPACE = CPGBalance.SPACE | {"td_phase": (1.6, 0.4, -7, 7), "k_td": (0.2, 0.1, 0, 1)}

    def reset(self):
        super().reset()
        self.down = [True, True]

    def advance(self, obs):
        super().advance(obs)
        p = self.params
        for leg in (0, 1):
            i = 2 + 3 * leg
            down = min(foot_heights(obs[0], obs[1], *obs[i:i + 3])) < 0.01
            if down and not self.down[leg]:
                err = (p["td_phase"] - (self.phase + leg * math.pi) + math.pi) % TAU - math.pi
                self.phase = (self.phase + p["k_td"] * err) % TAU
            self.down[leg] = down


class CPGSplit(CPGReset):
    name = "cpg_split"
    SPACE = CPGReset.SPACE | {
        "st_pitch": (0.0, 0.3, -6, 6), "st_rate": (0.0, 0.05, -1, 1), "st_v": (0.0, 0.05, -1, 1),
        "st_ff": (0.0, 0.1, -2, 2),
    }

    def leg_feedback(self, obs, leg):
        p = self.params
        hip, knee, ank = super().leg_feedback(obs, leg)
        i = 2 + 3 * leg
        if min(foot_heights(obs[0], obs[1], *obs[i:i + 3])) < 0.01:
            hip += (p["st_ff"] + p["st_pitch"] * (obs[1] - p["pitch_ref"]) + p["st_rate"] * obs[10]
                    + p["st_v"] * (obs[8] - p["v_ref"]))
        return hip, knee, ank


class CPGWarp(CPGReset):
    name = "cpg_warp"
    SPACE = CPGReset.SPACE | {"duty": (0.5, 0.05, 0.2, 0.8), "k_freq": (0.0, 0.05, -0.5, 0.5)}

    def leg_phase(self, leg):
        x = ((self.phase + leg * math.pi) % TAU) / TAU
        d = self.params["duty"]
        return TAU * (0.5 * x / d if x < d else 0.5 + 0.5 * (x - d) / (1 - d))

    def advance(self, obs):
        super().advance(obs)
        p = self.params
        self.phase = (self.phase + TAU * 0.008 * p["k_freq"] * (obs[8] - p["v_ref"])) % TAU


class CPGLegFB(CPGReset):
    name = "cpg_legfb"
    SPACE = CPGReset.SPACE | {
        "kn_pitch": (0.0, 0.2, -4, 4), "kn_rate": (0.0, 0.04, -1, 1), "kn_v": (0.0, 0.04, -1, 1),
        "an_pitch": (0.0, 0.2, -4, 4), "an_rate": (0.0, 0.04, -1, 1), "an_v": (0.0, 0.04, -1, 1),
    }

    def leg_feedback(self, obs, leg):
        p = self.params
        hip, knee, ank = super().leg_feedback(obs, leg)
        e, r, v = obs[1] - p["pitch_ref"], obs[10], obs[8] - p["v_ref"]
        return (hip, knee + p["kn_pitch"] * e + p["kn_rate"] * r + p["kn_v"] * v,
                ank + p["an_pitch"] * e + p["an_rate"] * r + p["an_v"] * v)


class CPGH3(CPGWarp):
    name = "cpg_h3"
    SPACE = CPGWarp.SPACE | {
        "hip3": (0.0, 0.05, -0.6, 0.6), "hip3_ph": (0.0, 0.4, -7, 7),
        "knee3": (0.0, 0.05, -0.6, 0.6), "knee3_ph": (0.0, 0.4, -7, 7),
        "ank3": (0.0, 0.05, -0.6, 0.6), "ank3_ph": (0.0, 0.4, -7, 7),
    }

    def leg_feedback(self, obs, leg):
        p, ph = self.params, 3 * self.leg_phase(leg)
        fb = super().leg_feedback(obs, leg)
        return tuple(f + p[j + "3"] * math.sin(ph + p[j + "3_ph"]) for f, j in zip(fb, ("hip", "knee", "ank")))


class CPGWarpFB(CPGWarp, CPGSplit, CPGLegFB):
    name = "cpg_warpfb"
    SPACE = CPGLegFB.SPACE | CPGSplit.SPACE | CPGWarp.SPACE


class CPGLaunch(CPGWarpFB):
    name = "cpg_launch"
    SPACE = CPGWarpFB.SPACE | {
        "phase0": (0.0, 0.3, -7, 7), "v_launch": (3.0, 0.4, 0.5, 8),
        "la_hip": (0.0, 0.1, -1.5, 1.5), "la_knee": (0.0, 0.1, -1.5, 1.5), "la_ank": (0.0, 0.1, -1.5, 1.5),
        "la_freq": (0.0, 0.2, -3, 3),
    }

    def reset(self):
        super().reset()
        self.phase = self.params["phase0"] % TAU
        self.launch = 1.0

    def leg_feedback(self, obs, leg):
        p, w = self.params, self.launch
        fh, fk, fa = super().leg_feedback(obs, leg)
        return fh + w * p["la_hip"], fk + w * p["la_knee"], fa + w * p["la_ank"]

    def advance(self, obs):
        super().advance(obs)
        self.phase = (self.phase + TAU * 0.008 * self.params["la_freq"] * self.launch) % TAU
        # one-way: a stumble later in the run must not re-trigger the launch
        self.launch = min(self.launch, clip(1.0 - obs[8] / self.params["v_launch"], 0.0, 1.0))
