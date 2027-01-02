"""Scenarios, fixed seed splits and the one batched rollout everything uses.

A scenario is exactly what the official single-drone env produces for `reset(seed=s)`: track, mass,
inertia and start pose. Many scenarios are stacked into one vector env, so a whole split runs at
once. Process noise comes from the vector env, so it differs from a single-env run of that seed;
`official.py` checks the final policy in the unmodified single env.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
from lsy_drone_racing.envs.race_core import _reset_env_data
from lsy_drone_racing.envs.race_core import obs as build_obs
from lsy_drone_racing.utils import load_config

from .geometry import rotmat

LEVELS = Path(__file__).parent / "levels"  # unmodified copies of the upstream config files
CACHE = Path.home() / ".cache" / "hl_race"
FREQ = 50
MAX_STEPS = 1500
# Search may only touch "dev" and "train"; "train" was added after 64 dev seeds turned out to overfit.
SPLITS = {"dev": range(0, 64), "train": range(3000, 3512), "holdout": range(1000, 1200), "audit": range(2000, 2200),
          "audit2": range(4000, 4400)}  # "audit" was spent on race3 and safe3
# Everything the official reset randomises, as paths into EnvData.
FIELDS = ("gates_pos", "gates_quat", "obstacles_pos", "nominal_gates_pos", "nominal_gates_quat",
          "nominal_obstacles_pos")
STATES, PARAMS = ("pos", "quat"), ("mass", "J", "J_inv")


@lru_cache
def level_config(level: int):
    return load_config(LEVELS / f"level{level}.toml")


def env_kwargs(level: int) -> dict:
    c = level_config(level)
    return dict(freq=FREQ, sim_config=c.sim, sensor_range=c.env.sensor_range,
                control_mode="state", track=c.env.track,
                disturbances=c.env.get("disturbances"), randomizations=c.env.get("randomizations"))


@lru_cache
def _single(level: int):
    return gymnasium.make("DroneRacing-v0", seed=0, **env_kwargs(level)).unwrapped


@lru_cache(maxsize=4096)
def _scenario(level: int, seed: int) -> dict[str, np.ndarray]:
    path = CACHE / f"level{level}-{seed}.npz"
    if path.exists():
        with np.load(path) as f:
            return dict(f)
    env = _single(level)
    env.reset(seed=seed)
    d = env.data
    out = ({f: np.asarray(getattr(d, f)) for f in FIELDS}
           | {f: np.asarray(getattr(d.sim_data.states, f)) for f in STATES}
           # level 0 does not randomise these, and then they have no world axis
           | {f: np.asarray(getattr(d.sim_data.params, f)) for f in PARAMS
              if "randomizations" in level_config(level).env})
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, **out)
    tmp.replace(path)  # several processes may write the same one
    return out


def scenarios(level: int, seeds) -> dict[str, np.ndarray]:
    each = [_scenario(level, int(s)) for s in seeds]
    return {k: np.concatenate([e[k] for e in each]) for k in each[0]}


@lru_cache(maxsize=4)
def _vector(level: int, n: int):
    env = gymnasium.make_vec("DroneRacing-v0", num_envs=n, seed=0, **env_kwargs(level)).unwrapped
    env.settings = env.settings.replace(autoreset=False)
    env._step = env.build_step_fn()
    return env


@dataclass
class Batch:
    """Result of one rollout; every field has one entry per world."""
    finished: np.ndarray
    time: np.ndarray    # s, as the official script counts it (nan if not finished)
    gates: np.ndarray
    steps: np.ndarray   # env steps until the drone finished, crashed or ran out of time
    end_pos: np.ndarray
    offset: np.ndarray  # (worlds, gate passes, 2) where the gate plane was crossed, gate frame


def rollout(policy, level: int, seeds, noise_seed: int = 0, max_steps: int = MAX_STEPS,
            on_step=None) -> Batch:
    """Fly policy.n worlds; world i gets scenario seeds[i % len(seeds)]. Public observation only."""
    n, k = policy.n, len(seeds)
    sc = scenarios(level, seeds)
    env = _vector(level, n)
    idx = np.arange(n) % k
    env.reset(seed=noise_seed)
    put = lambda f: jnp.asarray(sc[f][idx])
    sim = env.data.sim_data
    sim = sim.replace(states=sim.states.replace(**{f: put(f) for f in STATES}),
                      params=sim.params.replace(**{f: put(f) for f in PARAMS if f in sc}))
    env.data = _reset_env_data(env.data.replace(sim_data=sim, **{f: put(f) for f in FIELDS}))
    hold = np.zeros((n, 16), np.float32)
    hold[:, 12] = 1
    obs = {key: np.asarray(v)[:, 0] for key, v in build_obs(env.data).items()}
    policy.reset(obs)
    total = obs["gate_sequence"].shape[1]
    alive = np.ones(n, bool)
    steps, done_at = np.zeros(n, int), np.full(n, np.nan)
    end_pos = obs["pos"].copy()
    offset = np.full((n, total, 2), np.nan)
    gates = obs["n_gates_passed"].copy()
    for i in range(max_steps):
        action = np.where(alive[:, None], policy.act(obs), hold).astype(np.float32)
        prev = obs
        raw = env.step(action)
        obs = {key: np.asarray(v) for key, v in raw[0].items()}
        dead = np.asarray(raw[2])
        passed = alive & (obs["n_gates_passed"] > prev["n_gates_passed"])
        for w in np.flatnonzero(passed):
            g = prev["n_gates_passed"][w]
            offset[w, g] = _crossing(prev, obs, w, obs["gate_sequence"][w, g])
        steps += alive
        gates = np.where(alive, obs["n_gates_passed"], gates)
        end_pos = np.where((alive & ~dead)[:, None], obs["pos"], end_pos)
        fin = alive & (gates >= total)
        done_at[fin] = (i + 1) / FREQ
        if on_step is not None:
            on_step(i, obs, action, alive)
        alive &= ~dead & ~fin
        if not alive.any():
            break
    return Batch(~np.isnan(done_at), done_at, gates, steps, end_pos, offset)


def _crossing(a, b, w, gate):
    rot = rotmat(b["gates_quat"][w, gate])
    la, lb = ((o["pos"][w] - b["gates_pos"][w, gate]) @ rot for o in (a, b))
    s = -la[0] / (lb[0] - la[0])
    return (la + s * (lb - la))[1:]


jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "hl_race_jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
