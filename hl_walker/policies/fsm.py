"""Event-driven gait (in the spirit of SIMBICON): no clock decides who supports the body.

One leg is stance, the other swing. Roles swap when the swing foot is seen to land.
  swing leg   world-frame thigh target chosen from speed (foot placement), knee folds
              early in the swing and extends for landing
  stance leg  hip torque holds the torso pitch, knee and ankle push off late in stance
"""

from __future__ import annotations

from .base import Policy, clip, foot_heights


class FSM(Policy):
    name = "fsm"
    SPACE = {
        # timing (seconds since the last swap)
        "t_fold": (0.12, 0.03, 0.01, 0.5), "t_min": (0.10, 0.03, 0.02, 0.5), "t_push": (0.12, 0.03, 0.0, 0.5),
        "t_max": (0.45, 0.05, 0.1, 1.0),
        # torso
        "pitch_ref": (-0.1, 0.08, -1, 1), "kp_torso": (3.0, 0.7, 0, 15), "kd_torso": (0.3, 0.1, 0, 2),
        "st_ff": (-0.2, 0.15, -2, 2),
        # foot placement: thigh angle in the world, + = forward
        "sw_hip": (0.45, 0.1, -0.5, 1.5), "sw_hip_v": (0.03, 0.03, -0.4, 0.4), "sw_hip_land": (0.35, 0.1, -0.5, 1.5),
        "v_ref": (2.0, 0.3, 0, 10),
        # joint targets
        "knee_fold": (-1.1, 0.15, -2.4, 0), "knee_land": (-0.25, 0.1, -1.5, 0.3),
        "knee_st": (-0.25, 0.1, -1.5, 0.3), "knee_push": (-0.05, 0.1, -1.5, 0.5),
        "ank_sw": (0.1, 0.1, -0.8, 0.8), "ank_st": (0.0, 0.1, -0.8, 0.8), "ank_push": (-0.4, 0.15, -1.2, 0.8),
        "kp_hip": (4.0, 0.7, 0.2, 15), "kp_knee": (4.0, 0.7, 0.2, 15), "kp_ank": (3.0, 0.6, 0.1, 15),
        "kd_hip": (0.2, 0.05, 0, 1), "kd_knee": (0.15, 0.04, 0, 1), "kd_ank": (0.08, 0.03, 0, 1),
    }

    def reset(self):
        self.swing, self.t = 0, 0.0

    def act(self, obs):
        p = self.params
        obs = [float(v) for v in obs]
        z, pitch, v, rate = obs[0], obs[1], obs[8], obs[10]
        i = 2 + 3 * self.swing
        landed = min(foot_heights(z, pitch, *obs[i:i + 3])) < 0.01
        if (landed and self.t > p["t_min"]) or self.t > p["t_max"]:
            self.swing, self.t = 1 - self.swing, 0.0
            i = 2 + 3 * self.swing
        j = 7 - i  # stance leg block (2 <-> 5)

        fold, push = self.t < p["t_fold"], self.t > p["t_push"]
        hip_world = (p["sw_hip"] if fold else p["sw_hip_land"]) + p["sw_hip_v"] * (v - p["v_ref"])
        sw = (hip_world + pitch, p["knee_fold"] if fold else p["knee_land"], p["ank_sw"])
        st_knee, st_ank = (p["knee_push"], p["ank_push"]) if push else (p["knee_st"], p["ank_st"])

        u = [0.0] * 6
        for block, (hip, knee, ank) in ((i, sw), (j, (None, st_knee, st_ank))):
            k = block - 2
            if hip is None:
                # hip extension torque (-) on the planted leg rotates the torso backwards
                u[k] = clip(p["st_ff"] - p["kp_torso"] * (pitch - p["pitch_ref"]) - p["kd_torso"] * rate)
            else:
                u[k] = clip(p["kp_hip"] * (hip - obs[block]) - p["kd_hip"] * obs[block + 9])
            u[k + 1] = clip(p["kp_knee"] * (knee - obs[block + 1]) - p["kd_knee"] * obs[block + 10])
            u[k + 2] = clip(p["kp_ank"] * (ank - obs[block + 2]) - p["kd_ank"] * obs[block + 11])
        self.t += 0.008
        return u
