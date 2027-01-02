"""Where and why runs fail, and how fast each leg is. Nothing is recorded.

python -m hl_race.diagnose PLAN [--level 2] [--split dev] [--video out.mp4 --seed 0 1 2]
"""

from __future__ import annotations

import argparse

import numpy as np

from .envs import SPLITS, rollout, scenarios
from .evaluate import load
from .geometry import rotmat
from .policy import RacePolicy


def cause(pos, sc, w):
    """Nearest thing to the last position, with its clearance to the drone centre."""
    poles = np.linalg.norm(sc["obstacles_pos"][w, :, :2] - pos[:2], axis=1)
    loc = np.einsum("gi,gij->gj", pos - sc["gates_pos"][w], rotmat(sc["gates_quat"][w]))
    x, y, z = np.abs(loc).T
    ring = np.hypot(np.maximum(np.abs(np.maximum(y, z) - 0.28) - 0.08, 0), x)
    stand = np.where(loc[:, 2] < -0.3, np.hypot(np.maximum(x - 0.05, 0), np.maximum(y - 0.05, 0)), 9)
    options = {f"pole{i+1}": d for i, d in enumerate(poles)} if pos[2] < 1.65 else {}
    options |= {f"gate{i+1}": d for i, d in enumerate(ring)} | {f"stand{i+1}": d for i, d in enumerate(stand)}
    options["floor"] = pos[2]
    name = min(options, key=options.get)
    return (name, options[name]) if options[name] < 0.25 else ("other", options[name])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--split", choices=SPLITS, default="dev")
    ap.add_argument("--video")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    plan = load(a.plan)
    if a.video:
        from .video import record
        return record(plan, a.level, a.seed, a.video)
    seeds = list(SPLITS[a.split])
    n, K = len(seeds), len(plan["knots"])
    pol = RacePolicy(plan["knots"], plan["params"], n, plan["features"])
    at, err, gain, last = np.full((n, K), np.nan), np.zeros(n), np.ones(n), np.zeros(n, int)

    def watch(i, obs, action, alive):
        g = obs["n_gates_passed"]
        for w in np.flatnonzero(alive & (g > last)):
            at[w, last[w]] = (i + 1) * 0.02
            last[w] = g[w]
        gain[alive] = pol.gain[alive]
        ok = alive & (obs["pos"][:, 2] > -0.5)  # a crashed drone is moved below the floor
        err[ok] = np.linalg.norm(pol.ref[ok, 0] - obs["pos"][ok], axis=1)

    b = rollout(pol, a.level, seeds, 3, 600, watch)
    sc = scenarios(a.level, seeds)
    print(f"success {b.finished.mean():.2f}  time {np.nanmean(b.time):.3f}")
    print("gate times", np.nanmean(at, 0).round(2))
    print("crossing offset y/z: mean", np.nanmean(b.offset, 0).round(3).tolist())
    print("                      std", np.nanstd(b.offset, 0).round(3).tolist())
    mass = sc["mass"].ravel() if "mass" in sc else np.full(n, 0.0434)
    print("mass, finished vs failed:", mass[b.finished].mean().round(4), mass[~b.finished].mean().round(4))
    tally = {}
    for w in np.flatnonzero(~b.finished):
        c, d = cause(b.end_pos[w], sc, w)
        tally.setdefault((int(b.gates[w]), c), []).append((seeds[w], round(float(mass[w]), 4), round(float(err[w]), 2)))
    for (g, c), v in sorted(tally.items(), key=lambda t: -len(t[1])):
        print(f"after gate pass {g}, hit {c}: {len(v)}   (seed, mass, error) {v[:5]}")


if __name__ == "__main__":
    main()
