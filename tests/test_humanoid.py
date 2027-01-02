import json

import gymnasium as gym
import numpy as np
import pytest

from hl_humanoid.envs import SPLITS, rollout, split_obs
from hl_humanoid.mpc import ResidualMPC
from hl_humanoid.policies import CONFIG_DIR, POLICIES, Brake, Harmonic, Sprint, Stride, load_config, make_policy
from hl_humanoid.sim import BatchSim, simulate, start_states

NAMES = sorted(POLICIES)


def random_params(cls, rng):
    return {k: float(np.clip(v[0] + v[1] * rng.normal(), v[2], v[3])) for k, v in cls.SPACE.items()}


def test_batched_physics_matches_gymnasium():
    env, sim = gym.make("Humanoid-v5"), BatchSim(1)
    rng, state = np.random.default_rng(0), start_states([0])
    env.reset(seed=0)
    for _ in range(25):
        a = rng.uniform(-0.4, 0.4, 17).astype(np.float32)
        obs, *_ = env.step(a)
        state, touch, _ = sim.step(state, a[None].astype(float))
        d = env.unwrapped.data
        assert np.allclose(state[0, 1:], np.r_[d.qpos, d.qvel], atol=1e-6)
        assert ((touch > 0) == (split_obs(obs)[2] > 0)).all()


def test_batched_scores_match_official_scores():
    p = random_params(Harmonic, np.random.default_rng(1))
    score, steps, dist = simulate(Harmonic([p] * 3), start_states(range(3)), BatchSim(1))
    for s in range(3):
        ep = rollout(Harmonic([p]), s)
        # ~1e-6 solver noise per step is amplified by contacts, so a fall may shift by a step
        assert abs(ep.steps - steps[s]) <= 2
        assert ep.score == pytest.approx(score[s], rel=0.05)


def test_policy_is_left_right_symmetric():
    """Mirroring the body and shifting the clock half a cycle must mirror the action."""
    rng = np.random.default_rng(2)
    a, b = (Brake([random_params(Brake, np.random.default_rng(3))]) for _ in range(2))
    b.phase = b.phase + np.pi
    qpos, qvel = rng.normal(0, 0.2, (1, 24)), rng.normal(0, 0.5, (1, 23))
    qpos[0, 3:7] = np.array([1, 0.1, 0.2, -0.1]) / np.linalg.norm([1, 0.1, 0.2, -0.1])
    touch = np.array([[100.0, 0.0]])
    mq, mv = qpos.copy(), qvel.copy()
    mq[0, [1, 4, 6]] *= -1                                  # y, quat x, quat z
    mq[0, [7, 9]] *= -1
    mq[0, 10:14], mq[0, 14:18] = qpos[0, 14:18], qpos[0, 10:14]
    arm = np.array([-1, -1, 1])
    mq[0, 18:21], mq[0, 21:24] = arm * qpos[0, 21:24], arm * qpos[0, 18:21]
    mv[0, [1, 3, 5, 6, 8]] *= -1
    mv[0, 9:13], mv[0, 13:17] = qvel[0, 13:17], qvel[0, 9:13]
    mv[0, 17:20], mv[0, 20:23] = arm * qvel[0, 20:23], arm * qvel[0, 17:20]
    u, v = a.act(qpos, qvel, touch)[0], b.act(mq, mv, touch[:, ::-1])[0]
    assert np.allclose(v[[0, 1, 2]], u[[0, 1, 2]] * [1, -1, -1])
    assert np.allclose(v[3:7], u[7:11]) and np.allclose(v[7:11], u[3:7])
    assert np.allclose(v[11:14], u[14:17] * arm) and np.allclose(v[14:17], u[11:14] * arm)


@pytest.mark.parametrize("name", NAMES)
def test_actions_valid_and_reset_is_clean(name):
    policy, limit = make_policy(name), []
    first = rollout(policy, 0, max_steps=60, on_step=lambda s, o, a, *_: limit.append(np.abs(a).max()))
    assert rollout(policy, 0, max_steps=60) == first
    assert max(limit) <= 0.4


def test_planner_resets_cleanly():
    mpc = ResidualMPC(POLICIES["cpg"], load_config("cpg"), {"candidates": 8, "horizon": 6})
    assert rollout(mpc, 0, max_steps=15) == rollout(mpc, 0, max_steps=15)


def test_danger_signals_are_zero_in_normal_running_and_positive_near_a_fall():
    qpos, qvel = np.zeros((1, 24)), np.zeros((1, 23))
    qpos[0, 2:4], qvel[0, 0] = [1.28, 1.0], 3.5
    g = Brake([{}])
    for _ in range(200):
        g.act(qpos, qvel, np.zeros((1, 2)))
    assert (g.danger == 0).all()
    qpos[0, 2:7], qvel[0, 0] = [1.1, np.cos(0.15), 0, np.sin(0.15), 0], 5.0
    for _ in range(200):
        g.act(qpos, qvel, np.zeros((1, 2)))
    assert (g.danger > 0.5).all()


@pytest.mark.parametrize("parent,child", [("cpg", "balance"), ("balance", "contact"), ("contact", "harmonic"),
                                          ("harmonic", "stride"), ("stride", "launch"), ("stride", "sprint"), ("stride", "brake"), ("gears", "cautious"), ("runner", "phased"), ("phased", "dash")])
def test_new_mechanisms_default_to_off(parent, child):
    p = random_params(POLICIES[parent], np.random.default_rng(4))
    assert rollout(make_policy(child, p), 0, max_steps=200) == rollout(make_policy(parent, p), 0, max_steps=200)


def test_configs_are_within_bounds():
    for path in CONFIG_DIR.glob("*.json"):
        name = path.stem.split("@")[0]
        if name in POLICIES:
            for k, v in json.loads(path.read_text()).items():
                assert POLICIES[name].SPACE[k][2] <= v <= POLICIES[name].SPACE[k][3], (path.stem, k)


def test_splits_are_disjoint():
    seen = [s for r in SPLITS.values() for s in r]
    assert len(seen) == len(set(seen))


def test_missing_variant_is_an_error_not_the_defaults():
    with pytest.raises(FileNotFoundError):
        make_policy("stride@does_not_exist")


@pytest.mark.parametrize("policy,speed", [("launch@lead", 1.8), ("stride@final3", 2.7)])
@pytest.mark.parametrize("scenario", ["nominal", "push_any_1.0", "slope_down_2deg", "motors_-10%", "all_mild"])
def test_demo_policy_survives(policy, speed, scenario):
    from hl_humanoid.stress import run
    ep = run((policy, scenario, 0))
    assert not ep.fell and ep.speed > speed


def test_gears_start_in_low_and_only_shift_up_when_moving():
    from hl_humanoid.policies import Brake, Gears, Stride, load_config

    high = load_config("brake@v6a")
    pol = Gears([high | {"gear_wait": 0.3}])
    low = Stride([load_config(Gears.LOW_GEAR)])
    assert np.allclose(pol.W, low.W) and np.allclose(pol.phase, low.phase)
    still, run = np.zeros((1, 23)), np.zeros((1, 23))
    run[0, 0] = 4.0
    qpos = np.zeros((1, 24))
    qpos[0, 2:4] = 1.3, 1.0
    for _ in range(200):
        pol.act(qpos, still, np.zeros((1, 2)))
    assert pol.gear[0] == 0
    for _ in range(300):
        pol.act(qpos, run, np.zeros((1, 2)))
    assert pol.gear[0] == 1 and np.allclose(pol.W, Brake([high]).W)


def test_a_shove_lowers_the_top_gear_for_a_while():
    from hl_humanoid.policies import Cautious, load_config

    pol = Cautious([load_config("gears@a") | {"care_jump": 2.0}])
    qpos, run = np.zeros((1, 24)), np.zeros((1, 23))
    qpos[0, 2:4], run[0, 0] = (1.3, 1.0), 4.0
    shoved = run.copy()
    shoved[0, 1] = 0.8
    still = np.zeros((1, 2))
    for _ in range(400):
        pol.act(qpos, run, still)
    assert pol.gear[0] == 1
    for v in [shoved] + [run] * 40:
        pol.act(qpos, v, still)
    assert pol.gear[0] < 0.6
    for _ in range(3000):
        pol.act(qpos, run, still)
    assert pol.gear[0] > 0.95


def test_clean_rows_are_left_undisturbed():
    from hl_humanoid.search import calm_worlds, disturb

    base = start_states([0, 1, 2])
    st, kicks = disturb(np.random.default_rng(0), base, 1.0, 0.05, 400, clean=1)
    assert (st[0] == base[0]).all() and (st[1] != base[1]).any()
    assert all((k[0] == 0).all() and (k[1:] != 0).any() for k in kicks.values())
    w = calm_worlds(np.random.default_rng(0), 3, 1.0, "euler", 2)
    assert w[0] is w[1] and w[2] is not w[0]


def test_reference_loader_refuses_anything_but_arrays(tmp_path):
    import io
    import os
    import pickle
    import zipfile

    from hl_humanoid.reference import load_arrays

    class Evil:
        def __reduce__(self):
            return os.system, ("true",)

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("archive/data.pkl", pickle.dumps({"w": Evil()}))
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.writestr("policy.pth", inner.getvalue())
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        load_arrays(tmp_path / "m.zip")


def test_posture_cost_is_training_only_and_zero_when_upright():
    from hl_humanoid.sim import posture_cost

    st = start_states([0])
    ok, wide = np.array([[[0.2, -0.3, -0.1], [0.2, 0.3, -0.1]]]), np.array([[[0.0, -0.8, 0.3], [0.0, 0.3, -0.1]]])
    assert posture_cost(st, ok, np.zeros(1))[0] == 0
    assert posture_cost(st, wide, np.zeros(1))[0] > 1 and posture_cost(st, ok, np.array([1.2]))[0] > 1
    run = lambda look: simulate(Harmonic([{}]), st, BatchSim(1), 30, look=look)
    (a, n, d), (b, n2, d2) = run(0.0), run(1.0)
    assert n == n2 and d == d2 and b <= a


def test_taking_over_mid_run_continues_the_same_episode():
    from hl_humanoid.policies import Runner
    from hl_humanoid.sim import healthy, warm_up

    c, st = load_config("runner@1"), start_states([0, 1])
    sim = BatchSim(1)
    full = simulate(Runner([c] * 2), st, sim, 160)
    mid, touch, memory, fell = warm_up(Runner([c] * 2), st, sim, [120, 120])
    assert not fell.any()
    assert healthy(mid).all()
    score, steps, dist = simulate(Runner([c] * 2), mid, sim, 40, warm=(touch, memory))
    assert (steps == 40).all() and np.allclose(mid[:, 1] + dist, full[2], atol=2e-3)


def test_sep_cma_finds_a_badly_scaled_optimum():
    from hl_humanoid.search import SepCMAES

    n = 40
    es, scale = SepCMAES(n, 16, 0.5, np.random.default_rng(0)), np.logspace(0, 3, n)
    for _ in range(700):
        xs = es.ask()
        es.tell(xs, [-(scale * (x - 1) ** 2).sum() for x in xs])
    assert np.abs(es.mean - 1).max() < 0.05


def test_warm_up_practises_the_moments_before_a_fall():
    from hl_humanoid.policies import Runner
    from hl_humanoid.sim import warm_up

    good, bad = load_config("runner@1"), load_config("runner@1") | {"freq": 0.5}
    mid, _, memory, fell = warm_up(Runner([good, bad]), start_states([0, 0]), BatchSim(1), [600, 600])
    assert fell.tolist() == [False, True] and memory["age"][0] == 600 and memory["age"][1] < 600


def test_long_steps_cost_score_only_when_limited():
    st, run = start_states([0]), load_config("phased@pf5")
    from hl_humanoid.policies import Phased

    go = lambda limit: simulate(Phased([run]), st, BatchSim(1), 400, step_max=limit)
    free, loose, tight = go(0.0), go(5.0), go(0.8)
    assert free[0] == loose[0] and (free[1:] == tight[1:] or np.allclose(free[2], tight[2]))
    assert tight[0] < free[0] - 100


def test_bent_waist_costs_score_only_when_limited():
    from hl_humanoid.policies import Dash

    st, run = start_states([0]), load_config("dash@1")
    go = lambda limit: simulate(Dash([run]), st, BatchSim(1), 400, waist_max=limit)
    free, loose, tight = go(0.0), go(2.0), go(0.2)
    assert free[0] == loose[0] and free[2] == tight[2]  # the limit changes the score, never the motion
    assert tight[0] < free[0] - 100
