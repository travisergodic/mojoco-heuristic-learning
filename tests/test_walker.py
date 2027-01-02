import json

import mujoco
import numpy as np
import pytest

from hl_walker import ledger
from hl_walker.envs import SPLITS, Episode, make_env, make_fast_env, rollout
from hl_walker.policies import POLICIES, make_policy
from hl_walker.policies.base import foot_heights, foot_x
from hl_walker.policies.registry import CONFIG_DIR, load_config
from hl_walker.search import CMAES, WALK_SPEED, objective


def test_splits_are_disjoint():
    seen = [s for r in SPLITS.values() for s in r]
    assert len(seen) == len(set(seen))


def test_foot_heights_match_simulator():
    env = make_fast_env()
    m, d = env.model, env.data
    rng = np.random.default_rng(0)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "foot_geom")
    for _ in range(50):
        q = [rng.uniform(-0.8, 0.8), rng.uniform(-1, 0), rng.uniform(-1, 0), rng.uniform(-0.7, 0.7)]
        d.qpos[:] = [0, 1.5, *q, 0, 0, 0]
        mujoco.mj_forward(m, d)
        half = d.geom_xmat[g].reshape(3, 3)[2, 2] * m.geom_size[g, 1]
        ends = sorted([d.geom_xpos[g][2] + half, d.geom_xpos[g][2] - half])
        assert np.allclose(np.array(ends) - 0.06, sorted(foot_heights(1.5, *q)), atol=1e-9)
        half_x = d.geom_xmat[g].reshape(3, 3)[0, 2] * m.geom_size[g, 1]
        ends = sorted([d.geom_xpos[g][0] + half_x, d.geom_xpos[g][0] - half_x])
        assert np.allclose(ends, sorted(foot_x(*q)), atol=1e-9)


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_actions_valid_and_reset_is_clean(name):
    env, policy = make_env(), make_policy(name, {"candidates": 3} if name == "mpc" else None)
    first = rollout(policy, 0, env, max_steps=100)
    assert rollout(policy, 0, env, max_steps=100) == first
    obs, _ = env.reset(seed=1)
    a = np.asarray(policy.act(obs))
    assert a.shape == (6,) and np.abs(a).max() <= 1


def test_fast_env_scores_exactly_like_gym():
    for seed in (0, 1000):
        assert rollout(make_policy("cpg_reset"), seed, make_env()) == rollout(
            make_policy("cpg_reset"), seed, make_fast_env())


def test_configs_are_within_bounds():
    for path in CONFIG_DIR.glob("*.json"):
        space = POLICIES[path.stem.split("@")[0]].SPACE
        for k, v in json.loads(path.read_text()).items():
            assert space[k][2] <= v <= space[k][3], (path.stem, k)


def test_new_mechanisms_default_to_off():
    """A structural child started from its parent's parameters must behave like the parent."""
    for parent, child in [("cpg_reset", "cpg_split"), ("cpg_reset", "cpg_warp"), ("cpg_reset", "cpg_legfb"),
                          ("cpg_warp", "cpg_warpfb")]:
        p = load_config(parent)
        a = rollout(make_policy(parent, p), 0, max_steps=300).score
        b = rollout(make_policy(child, p), 0, max_steps=300).score
        assert a == pytest.approx(b, rel=1e-3), child


def test_mpc_without_candidates_is_the_plain_gait():
    a = rollout(make_policy("mpc", {"candidates": 1}), 3, max_steps=200)
    assert a == rollout(make_policy("cpg_warpfb"), 3, max_steps=200)


def test_ledger_rejects_tuning_on_holdout_and_accumulates(tmp_path):
    path = tmp_path / "t.jsonl"
    e = {"kind": "search", "change": "scalar", "split": "dev", "env_steps": 10}
    ledger.append(e, path)
    assert ledger.append(e, path)["cumulative_env_steps"] == 20
    with pytest.raises(ValueError):
        ledger.append(e | {"split": "holdout"}, path)
    assert len(ledger.read(path)) == 2


def test_walk_goal_prefers_steps_over_shuffling():
    good = dict(seed=0, score=0, steps=1000, distance=WALK_SPEED * 8, fell=False, effort=0.3)
    shuffle = Episode(**good, step_length=0.04, slip=1.0)
    stride = Episode(**good, step_length=0.5, slip=0.1)
    assert objective([stride], "walk") > objective([shuffle], "walk") + 3


def test_cmaes_optimizes_a_bent_bowl():
    es = CMAES(5, 16, 0.5, np.random.default_rng(0))
    f = lambda x: -float(((x - 1) ** 2 * np.arange(1, 6)).sum())
    for _ in range(120):
        xs = es.ask()
        es.tell(xs, [f(x) for x in xs])
    assert f(es.mean) > -1e-4
