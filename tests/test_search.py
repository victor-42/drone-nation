import numpy as np
import pytest

from dn_core.interfaces import Goal
from dn_core.planning.candidates import FEATURE_DIM, GLOBAL_DIM, CandidateGenerator, min_view_distance
from dn_core.planning.planners import ClassicalPlanner, OraclePlanner, PlannerContext, RandomPlanner
from dn_core.planning.tsp import open_tour, tour_cost
from dn_sim.tasks.search_abstract import AbstractSearchEnv, SearchEnvConfig, run_episode
from tests.conftest import small_scene_config


def _env(**kw):
    kw.setdefault("obs_version", 1)      # this file tests the v1 candidate-token observation
    cfg = SearchEnvConfig(scene=small_scene_config(), time_budget=kw.pop("time_budget", 120.0), **kw)
    return AbstractSearchEnv(cfg)


def test_tsp_improves_over_bad_order():
    pts = np.array([[0, 0], [3, 0], [1, 0], [2, 0]], dtype=float)
    cost = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    tour = open_tour(cost, 0)
    assert tour[0] == 0 and sorted(tour) == [0, 1, 2, 3]
    assert tour_cost(cost, tour) == pytest.approx(3.0)


def test_min_view_distance():
    assert min_view_distance(-0.5, -15, 42) == 0.0
    d = min_view_distance(1.15, -15, 42, margin_deg=0)
    assert d == pytest.approx(1.15 / np.tan(np.radians(36)))


def test_observation_shapes_and_candidates_reachable():
    env = _env()
    obs = env.reset(7)
    K = env.cfg.candidates.max_candidates
    assert obs["tokens"].shape == (K, FEATURE_DIM) and obs["mask"].shape == (K,) and obs["global"].shape == (GLOBAL_DIM,)
    assert obs["mask"].sum() == len(env.candidates) >= 1
    assert np.isfinite(obs["tokens"]).all()
    free = env.wm.occ.traversable()
    for c in env.candidates:
        if c.kind != "fallback":
            assert free[c.cell] and np.isfinite(c.path_cost)
    # privileged ground truth never leaks into the observation dict
    assert set(obs) == {"tokens", "mask", "global"}


def test_step_advances_time_and_rejects_bad_index():
    env = _env()
    env.reset(7)
    t0 = env.time
    _, r, done, info = env.step(0)
    assert env.time > t0 and isinstance(r, float) and "event" in info
    with pytest.raises(IndexError):
        env.step(10_000)


def test_oracle_finds_objects_and_beats_random():
    env = _env(time_budget=150.0)
    m_oracle = run_episode(env, OraclePlanner(), 7)
    assert m_oracle["found_fraction"] >= 0.5
    assert m_oracle["false_confirms"] == 0
    m_rand = run_episode(env, RandomPlanner(), 7)
    assert m_oracle["time"] <= m_rand["time"] + 1e-6 or m_oracle["found_fraction"] >= m_rand["found_fraction"]


def test_classical_prefers_verification():
    env = _env()
    env.reset(7)
    gen = CandidateGenerator()
    # inject a confident hypothesis in front of the drone
    from dn_core.interfaces import Detection
    from dn_sim.sensors.depth import camera_rotation
    p = env.position + np.array([1.5, 0.0, -1.0])
    for k in range(3):    # a repeatedly seen, confident hypothesis (single sightings are verified only if cheap)
        env.wm.belief.update([Detection(0.1 * k, "teddy_bear", 0.9, position=p)], env.position, camera_rotation(0, -15))
    cands, _ = gen.generate(env.wm, env.position, env.yaw, np.random.default_rng(0))
    kinds = [c.kind for c in cands]
    if "verify" in kinds:
        ctx = PlannerContext(env.time, env.position, env.yaw, cands, env.wm)
        planner = ClassicalPlanner()
        planner.reset(np.random.default_rng(0))
        assert cands[planner.select(ctx)].kind == "verify"


def test_candidate_feedback_kills_dead_frontiers():
    env = _env()
    env.reset(9)
    gen = env.cand_gen
    fr = [c for c in env.candidates if c.kind == "frontier"]
    if not fr:
        pytest.skip("no frontier candidate in this layout")
    gen.feedback(fr[0], env.wm, "arrived")
    assert gen.dead_frontier is not None and gen.dead_frontier.any()


def test_oracle_goal_with_look_at():
    env = _env()
    env.reset(7)
    ctx = PlannerContext(env.time, env.position, env.yaw, env.candidates, env.wm, env.privileged())
    g = OraclePlanner().goal(ctx)
    assert g is None or (isinstance(g, Goal) and g.look_at is not None)


def test_run_baselines_cli_smoke(tmp_path, capsys):
    from tools.run_baselines import main
    out = tmp_path / "b.json"
    summary = main(["--planners", "oracle", "--episodes", "1", "--workers", "1", "--out", str(out),
                    "time_budget=40", "scene.size_x=[8, 9]", "scene.size_y=[7, 8]", "scene.max_rooms=2"])
    assert "oracle" in summary and out.exists()
    assert "T_first" in capsys.readouterr().out
