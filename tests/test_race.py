import numpy as np
import pytest

lsy = pytest.importorskip("lsy_drone_racing", reason="racing needs lsy_drone_racing (see README)")

from hl_race import ledger  # noqa: E402
from hl_race.envs import SPLITS, rollout, scenarios  # noqa: E402
from hl_race.evaluate import PLANS, load  # noqa: E402
from hl_race.geometry import poly, quintic, rotmat  # noqa: E402
from hl_race.plan import cost, guess, knot_states, track_from_obs  # noqa: E402
from hl_race.policy import SPACE, RacePolicy  # noqa: E402

NOMINAL_Q = np.array([[0, 0, np.sin(y / 2), np.cos(y / 2)] for y in (-0.78, 2.35, 3.14, 0.0)])


def observation(n=1):
    one = {"pos": [-1.5, 0.75, 0.01], "quat": [0, 0, 0, 1.0], "vel": [0, 0, 0.0],
           "gates_pos": [[0.5, 0.25, 0.7], [1.05, 0.75, 1.2], [-1, -0.25, 0.7], [0, -0.75, 1.2]],
           "gates_quat": NOMINAL_Q, "gate_sequence": [0, 1, 2, 3, 1],
           "gate_sequence_direction": [1, 1, 1, 1, 1],
           "gates_visited": [False] * 4,
           "obstacles_pos": [[0, 0.75, 1.55], [1, 0.25, 1.55], [-1.5, -0.25, 1.55], [-0.5, -0.75, 1.55]]}
    return {k: np.repeat(np.asarray(v)[None], n, 0) for k, v in one.items()}


def test_quintic_meets_both_ends():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, 5, 3, 3))
    T = rng.uniform(0.3, 2, 5)
    c = quintic(a, b, T)
    assert np.allclose(poly(c, np.zeros(5)), a)
    assert np.allclose(poly(c, T), b)


def test_knots_move_with_their_gate():
    o = observation()
    k = np.array(load("race6")["knots"])[None]
    args = lambda o: (o["gates_pos"], o["gates_quat"], o["gate_sequence"], o["gate_sequence_direction"])
    before = knot_states(k, *args(o))
    o["gates_pos"][0, 1] += [0.1, -0.05, 0.08]
    moved = knot_states(k, *args(o))[0, :, 0] - before[0, :, 0]
    assert np.allclose(moved[[1, 4]], [0.1, -0.05, 0.08])  # gate 2 is flown twice
    assert np.allclose(moved[[0, 2, 3]], 0)


def test_point_mass_model_sees_collisions():
    track = track_from_obs(observation())
    k = guess(track)[None]
    track["obstacles_pos"][:, :2] = 9.0
    clear = cost(k, track, parts=True)["poles"][0]
    track["obstacles_pos"][0, :2] = track["gates_pos"][0, :2]  # in the opening the path goes through
    assert clear == 0 and cost(k, track, parts=True)["poles"][0] > 1


def test_worlds_do_not_influence_each_other():
    plan, o = load("race6"), observation(2)
    o["pos"][1] += [0.05, 0.02, 0]
    both = RacePolicy(plan["knots"], plan["params"], 2)
    alone = RacePolicy(plan["knots"], plan["params"], 1)
    pick = {k: v[1:] for k, v in o.items()}
    both.reset(o), alone.reset(pick)
    for _ in range(40):
        assert np.allclose(both.act(o)[1], alone.act(pick)[0])


def test_replanning_reacts_to_a_moved_pole():
    """A pole in the way: the next knots change, and the new path is cheaper than the tuned one."""
    plan, o = load("safe4"), observation()
    o["pos"] = o["pos"].astype(float)
    pol = RacePolicy(plan["knots"], plan["params"], 1, plan["features"])
    pol.reset(o)
    for _ in range(8):
        pol.act(o)
    track, before = track_from_obs(o), pol.knots.copy()
    path = (track["start"][:2] + track["gates_pos"][0, :2]) / 2
    o["obstacles_pos"][0, 0, :2] = track["obstacles_pos"][0, :2] = path
    for _ in range(8):
        pol.act(o)
    assert np.abs(pol.knots - before).max() > 0.02
    after = pol.knots.copy()
    after[:, 0, 0] = before[:, 0, 0]
    assert cost(after, track, parts=True)["poles"][0] < cost(before, track, parts=True)["poles"][0]


def test_saved_plans_are_inside_the_search_box():
    for path in PLANS.glob("*.json"):
        for name, v in load(path.stem)["params"].items():
            assert SPACE[name][2] <= v <= SPACE[name][3], (path.stem, name)


def test_splits_are_disjoint_and_search_keeps_to_dev_and_train():
    s = list(SPLITS.values())
    assert len(set().union(*s)) == sum(map(len, s))
    with pytest.raises(ValueError):
        ledger.append({"kind": "search", "change": "scalar", "split": "holdout", "env_steps": 1})


def test_scenarios_hide_the_real_gate_until_seen():
    sc = scenarios(2, [0, 1])
    assert np.abs(sc["gates_pos"] - sc["nominal_gates_pos"]).max() > 0.05
    assert rotmat(sc["gates_quat"]).shape == (2, 4, 3, 3)


def test_adopted_plan_still_races():
    """Regression: dev seeds only, loose bounds."""
    plan, seeds = load("race6"), list(range(16))
    b = rollout(RacePolicy(plan["knots"], plan["params"], 16, plan["features"]), 2, seeds, 7, 400)
    assert b.finished.mean() >= 0.7
    assert np.nanmean(b.time) < 4.6
