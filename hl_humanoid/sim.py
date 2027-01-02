"""Batched Humanoid-v5 physics, shared by parameter search and by the online planner.

Same XML, same RK4 integrator and frame skip as Gymnasium; only three sensors are added, so a
step matches the official env to ~1e-6 (see tests); contact chaos then amplifies that. Official scores never come from here:
the contact cost is approximated, so hl_humanoid.envs re-scores everything in Gymnasium.
"""

from __future__ import annotations

import copy
from functools import lru_cache

import gymnasium as gym
import mujoco
import numpy as np
from mujoco import rollout as mjr

FRAME_SKIP, DT = 5, 0.015
NQ, NV, NU = 24, 23, 17
INTEGRATORS = {"rk4": mujoco.mjtIntegrator.mjINT_RK4, "euler": mujoco.mjtIntegrator.mjINT_EULER}


@lru_cache
def build_model(integrator: str = "rk4") -> mujoco.MjModel:
    env = gym.make("Humanoid-v5")
    spec = mujoco.MjSpec.from_file(env.unwrapped.fullpath)
    env.close()
    com = spec.add_sensor()
    com.name, com.type = "com", mujoco.mjtSensor.mjSENS_SUBTREECOM
    com.objtype, com.objname = mujoco.mjtObj.mjOBJ_BODY, "torso"
    for side in ("right", "left"):
        geom = next(g for g in spec.geoms if g.name == f"{side}_foot")
        site = spec.body(f"{side}_foot").add_site()
        site.name, site.pos = f"{side}_touch", geom.pos
        site.type, site.size = mujoco.mjtGeom.mjGEOM_SPHERE, [0.09, 0, 0]
        touch = spec.add_sensor()
        touch.name, touch.type = f"{side}_touch", mujoco.mjtSensor.mjSENS_TOUCH
        touch.objtype, touch.objname = mujoco.mjtObj.mjOBJ_SITE, f"{side}_touch"
    for side in ("right", "left"):  # hands in the torso frame, for the posture cost
        hand = spec.add_sensor()
        hand.name, hand.type = f"{side}_hand_pos", mujoco.mjtSensor.mjSENS_FRAMEPOS
        hand.objtype, hand.objname = mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand"
        hand.reftype, hand.refname = mujoco.mjtObj.mjOBJ_BODY, "torso"
    model = spec.compile()
    model.opt.integrator = INTEGRATORS[integrator]
    return model


def vary(model: mujoco.MjModel, friction=1.0, torso_mass=1.0, gear=1.0, slope=0.0) -> mujoco.MjModel:
    """Change the world in place. Slope in degrees, + = uphill (tilted gravity = tilted ground)."""
    model.geom_friction[:, 0] *= friction
    model.body_mass[1] *= torso_mass
    model.body_inertia[1] *= torso_mass
    model.actuator_gear[:, 0] *= gear
    a = np.radians(slope)
    model.opt.gravity[:] = 9.81 * np.array([-np.sin(a), 0, -np.cos(a)])
    return model


def random_worlds(rng, count: int, size: float, integrator: str) -> list[mujoco.MjModel]:
    """The unmodified model first, then random ones; size=1 covers the stress-test range with some margin."""
    out = [build_model(integrator)]
    for u in rng.uniform(-size, size, (count - 1, 4)):
        out.append(vary(copy.copy(out[0]), friction=1.9 ** u[0], torso_mass=1 + 0.15 * u[1],
                        gear=1 + 0.1 * u[2], slope=2 * u[3]))
    return out


def start_states(seeds) -> np.ndarray:
    """The exact [time, qpos, qvel] that Gymnasium's reset(seed) produces."""
    env = gym.make("Humanoid-v5")
    rows = []
    for s in seeds:
        env.reset(seed=int(s))
        d = env.unwrapped.data
        rows.append(np.r_[0.0, d.qpos, d.qvel])
    env.close()
    return np.array(rows)


class BatchSim:
    def __init__(self, nthread: int = 4, integrator: str = "rk4"):
        self.model = build_model(integrator)
        self.nthread = nthread
        self.datas = [mujoco.MjData(self.model) for _ in range(max(nthread, 1))]
        self.pool = mjr.Rollout(nthread=nthread)
        self.env_steps = 0  # every simulated env step is counted

    def step(self, state: np.ndarray, action: np.ndarray, force: np.ndarray | None = None,
             models: list | None = None):
        """One env step for every row. Returns (state, touch[R, L], com).

        force (n, 6) acts on the root: world-frame force, body-frame torque."""
        n, spec = len(state), mujoco.mjtState.mjSTATE_CTRL.value
        if force is not None:
            action = np.concatenate([action, force, np.zeros((n, NV - 6))], 1)
            spec |= mujoco.mjtState.mjSTATE_QFRC_APPLIED.value
        control = np.broadcast_to(action[:, None], (n, FRAME_SKIP, action.shape[1]))
        s, sensor = self.pool.rollout(models or self.model, self.datas, np.ascontiguousarray(state),
                                      control_spec=spec,
                                      control=np.ascontiguousarray(control), nstep=FRAME_SKIP)
        self.env_steps += n
        self.hands = sensor[:, -1, 5:11].reshape(n, 2, 3).copy()
        return s[:, -1].copy(), sensor[:, -1, 3:5].copy(), sensor[:, -1, :3].copy()

    def com(self, state: np.ndarray) -> np.ndarray:
        out, d = np.empty((len(state), 3)), self.datas[0]
        for i, row in enumerate(state):
            d.qpos[:] = row[1:1 + NQ]
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            out[i] = d.subtree_com[1]
        return out

    def close(self):
        self.pool.close()


def reward(com0, com1, action, touch) -> np.ndarray:
    """Official reward, with the (small) contact cost estimated from the foot forces."""
    vx = (com1[:, 0] - com0[:, 0]) / DT
    contact = np.minimum(5e-7 * 1.45 * (touch**2).sum(1), 10.0)
    return 1.25 * vx + 5.0 - 0.1 * (action**2).sum(1) - contact


def healthy(state: np.ndarray) -> np.ndarray:
    return (state[:, 3] > 1.0) & (state[:, 3] < 2.0)


def push(state: np.ndarray, kick: np.ndarray) -> None:
    """Instant horizontal velocity change of the whole body (m/s), i.e. a shove."""
    state[:, 25:27] += kick


def harness(state: np.ndarray, gain: float, speed: float) -> np.ndarray:
    """Training aid only: a virtual harness that keeps the torso upright, heading along x, at `speed`.

    The search fades `gain` from 1 to 0; every reported score is without it."""
    w, x, y, z = state[:, 4:8].T
    vel = state[:, 25:31]
    f = np.empty((len(state), 6))
    f[:, 0] = 250 * (speed - vel[:, 0])
    f[:, 1] = -250 * vel[:, 1] - 100 * state[:, 2]
    f[:, 2] = 0.0  # never carries weight: the legs must
    f[:, 3] = -600 * 2 * (w * x + y * z) - 40 * vel[:, 3]
    f[:, 4] = -600 * 2 * (w * y - z * x) - 40 * vel[:, 4]
    f[:, 5] = -200 * 2 * (w * z + x * y) - 20 * vel[:, 5]
    return gain * np.clip(f, -400, 400)


def posture_cost(state: np.ndarray, hands: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Training only: how far the body is outside a normal running posture (0 inside it).

    The margins are tighter than the acceptance limits in hl_humanoid.posture."""
    w, x, y, z = state[:, 4:8].T
    pitch, roll = np.abs(2 * (w * y - z * x)), np.abs(2 * (w * x + y * z))
    over = lambda value, limit: np.maximum(0.0, value - limit)
    return (3 * over(np.abs(heading), 0.15) + 3 * over(pitch, 0.25) + 3 * over(roll, 0.15)
            + 3 * over(np.abs(state[:, 8:11]).max(1), 0.50)
            + 5 * over(np.abs(hands[:, :, 1]).max(1), 0.40) + 5 * over(hands[:, :, 2].max(1), 0.0))


WAIST = 9  # column of abdomen_y (forward bend) in a state row: time, then qpos
MEMORY = ("phase", "down", "age", "avg", "avg_z", "danger", "gear", "care", "v_last")  # a policy's running state


def warm_up(policy, states, sim, times, every: int = 30, before_fall: int = 150):
    """Mid-run starting points: row i is snapshotted at step times[i], or, if it falls before that,
    about `before_fall` steps ahead of its fall, so that short segments practise what goes wrong.
    Returns (states, touch, memory, fell)."""
    n, times = len(states), np.asarray(times) // every * every
    idx, state, touch = np.arange(n), states.copy(), np.zeros((n, 2))
    fell_at = np.full(n, -1)
    policy.reset()
    memory = lambda i: {k: getattr(policy, k)[i].copy() for k in MEMORY if getattr(policy, k, None) is not None}
    history: list[dict] = [{} for _ in range(n)]
    for t in range(int(times.max()) + 1):
        if t % every == 0 and t:
            for i, row in enumerate(idx):
                history[row][t] = (state[i].copy(), touch[i].copy(), memory(i))
        state, touch, _ = sim.step(state, policy.act(state[:, 1:1 + NQ], state[:, 1 + NQ:], touch))
        alive = healthy(state) & (times[idx] >= t)
        if not alive.all():
            fell_at[idx[~healthy(state)]] = t
            idx, state, touch = idx[alive], state[alive], touch[alive]
            policy.keep(alive)
            if not len(idx):
                break
    picks = []
    for i in range(n):
        want = times[i] if fell_at[i] < 0 else max(every, fell_at[i] - before_fall)
        if history[i]:
            picks.append(history[i][min(history[i], key=lambda t: abs(t - want))])
    if not picks:
        return None
    return (np.stack([p[0] for p in picks]), np.stack([p[1] for p in picks]),
            {k: np.stack([p[2][k] for p in picks]) for k in picks[0][2]}, fell_at >= 0)


def simulate(policy, states: np.ndarray, sim: BatchSim, horizon: int = 1000, kicks: dict | None = None,
             assist: tuple[float, float] = (0.0, 0.0), worlds: list | None = None,
             look: float = 0.0, warm: tuple | None = None, step_max: float = 0.0, waist_max: float = 0.0):
    """Run one episode per row; policy row i controls state row i. Returns (score, steps, distance).

    look > 0 subtracts that much posture cost from the score (training only).
    step_max > 0 makes every step longer than that many metres cost score (training only): quick feet,
    not long strides. It is measured between touchdowns, so no clock parameter can get around it.
    waist_max > 0 does the same for the forward bend of the waist, averaged over about a stride: a waist
    that leans on its end stop can neither swing with the legs nor catch the body.
    warm = (touch, memory) lets the policy take over in mid-run; distance then counts from there.
    worlds optionally gives every row its own model.
    kicks maps a step number to an (n, 2) array of shoves applied just before that step."""
    n = len(states)
    score, steps, dist = np.zeros(n), np.zeros(n, int), np.zeros(n)
    idx, state, touch = np.arange(n), states.copy(), np.zeros((n, 2))
    com = sim.com(state)
    policy.reset()
    heading, x0 = np.zeros(n), np.zeros(n)  # heading: one-second average of yaw
    if warm:
        touch, x0 = warm[0].copy(), states[:, 1].copy()
        for k, v in warm[1].items():
            setattr(policy, k, v.copy())
        if hasattr(policy, "blend"):
            policy.blend()
        heading = policy.avg[:, 4].copy()
    sim.step_sum, sim.step_count = np.zeros(n), np.zeros(n)  # total length and number of steps per row
    last_x, last_t = np.full(n, np.nan), np.zeros(n, int)  # where and when a foot last touched down
    bend, sim.bend_sum = state[:, WAIST].copy(), np.zeros(n)
    for t in range(1, horizon + 1):
        if kicks and t in kicks:
            push(state, kicks[t][idx])
        action = policy.act(state[:, 1:1 + NQ], state[:, 1 + NQ:], touch)
        pull = harness(state, *assist) if assist[0] else None
        if pull is not None:
            score[idx] -= 0.02 * np.maximum(0.0, pull[:, 0])  # being towed is not running
        before = touch > 0
        state, touch, com1 = sim.step(state, action, pull,
                                     [worlds[i] for i in idx] if worlds else None)
        score[idx] += reward(com, com1, action, touch)
        if step_max:
            hit = ((touch > 0) & ~before).any(1) & (t - last_t[idx] > 6)  # ignore a foot chattering on the ground
            rows = idx[hit]
            length = state[hit, 1] - last_x[rows]
            sim.step_sum[rows] += np.nan_to_num(length)
            sim.step_count[rows] += np.isfinite(length)
            score[rows] -= 500 * np.maximum(0.0, np.nan_to_num(length - step_max))
            last_x[rows], last_t[rows] = state[hit, 1], t
        if waist_max:
            bend[idx] += 0.05 * (state[:, WAIST] - bend[idx])
            sim.bend_sum[idx] += bend[idx]
            score[idx] -= 20 * np.maximum(0.0, bend[idx] - waist_max)
        if look:
            w, x, y, z = state[:, 4:8].T
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            heading[idx] += 0.015 * (yaw - heading[idx])
            score[idx] -= look * posture_cost(state, sim.hands, heading[idx])
        steps[idx], dist[idx], com = t, state[:, 1] - x0[idx], com1
        alive = healthy(state)
        if not alive.all():
            idx, state, touch, com = idx[alive], state[alive], touch[alive], com[alive]
            policy.keep(alive)
            if not len(idx):
                break
    return score, steps, dist
