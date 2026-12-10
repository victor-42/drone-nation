"""Search v2 (ADR 0012): detector model, belief grid, priors, placement, observation replay, model, export."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints, Detection
from dn_core.search.belief_grid import BeliefGrid, BeliefGridConfig
from dn_core.search.detection_model import DetectionModel, LogisticDetectionModel
from dn_core.search.observation import OBS_KEYS, NavModelConfig, SearchV2Schema
from dn_core.search.priors import CELL_CLASSES, RuntimePrior, RuntimePriorConfig
from dn_sim.sensors.depth import camera_rotation
from dn_sim.tasks.search_abstract import AbstractSearchEnv, SearchEnvConfig, replay_onboard, run_episode
from tests.conftest import small_scene_config


def _env(**kw) -> AbstractSearchEnv:
    cfg = SearchEnvConfig(scene=small_scene_config(), time_budget=kw.pop("time_budget", 90.0), **kw)
    return AbstractSearchEnv(cfg)


def _floor_frame(cam_pos, dist_lo, dist_hi, yaw=0.0, n=400):
    """Depth returns on the floor in front of the camera between two horizontal distances."""
    rng = np.random.default_rng(0)
    d = rng.uniform(dist_lo, dist_hi, n)
    a = rng.uniform(-0.3, 0.3, n) + yaw
    pts = np.stack([cam_pos[0] + d * np.cos(a), cam_pos[1] + d * np.sin(a), np.zeros(n)], -1)
    return DepthPoints(stamp=0.0, origin=np.asarray(cam_pos, float), points=pts, hit=np.ones(n, bool))


def test_detection_model_interface_and_shape():
    m = LogisticDetectionModel()
    assert isinstance(m, DetectionModel)
    p = m.p_detect(np.array([1.0, 2.0, 4.0, 6.0]), 0.0, 1.0)
    assert np.all(np.diff(p) < 0) and p[-1] == 0.0          # falls with range, zero beyond max range
    assert m.p_detect(2.0, 1.0, 1.0) < m.p_detect(2.0, 0.0, 1.0)   # FOV edge
    assert m.p_detect(2.0, 0.0, 0.2) < m.p_detect(2.0, 0.0, 1.0)   # partly occluded
    assert float(m.p_detect(2.0, 0.0, 0.0)) == 0.0
    assert m.latency == pytest.approx(0.3)


def _axis_frame(cam_pos, rng_3d, n=200):
    """Depth returns on surfaces lying on the optical axis (pitch -15 deg) at a 3D range, small spread."""
    rng = np.random.default_rng(0)
    h = rng_3d * math.cos(math.radians(15)) + rng.uniform(-0.1, 0.1, n)
    y = rng.uniform(-0.1, 0.1, n)
    z = cam_pos[2] - rng_3d * math.sin(math.radians(15)) + np.zeros(n)
    pts = np.stack([cam_pos[0] + h, cam_pos[1] + y, z], -1)
    return DepthPoints(stamp=0.0, origin=np.asarray(cam_pos, float), points=pts, hit=np.ones(n, bool))


def test_belief_miss_close_lowers_more_than_far():
    spec = GridSpec.from_bounds(-10, -10, 10, 10, 0.2)
    cam = np.array([0.0, 0.0, 1.3])
    rot = camera_rotation(0.0, -15.0)
    near, far = BeliefGrid(spec), BeliefGrid(spec)
    near.update(_axis_frame(cam, 1.5), cam, rot, [])
    far.update(_axis_frame(cam, 4.0), cam, rot, [])
    i2, j0 = spec.world_to_cell(np.array([1.5 * math.cos(math.radians(15)), 0.0]))
    i4, _ = spec.world_to_cell(np.array([4.0 * math.cos(math.radians(15)), 0.0]))
    assert near.llr[i2, j0] < far.llr[i4, j0] < 0
    # a miss at 1.5 m lowers the belief a lot (p_d ~ 0.9), at 4 m little (p_d ~ 0.28)
    assert near.llr[i2, j0] < math.log(0.2) and far.llr[i4, j0] > math.log(0.7)


def test_belief_detection_raises_and_found_clears():
    spec = GridSpec.from_bounds(-10, -10, 10, 10, 0.2)
    cam = np.array([0.0, 0.0, 1.3])
    rot = camera_rotation(0.0, -15.0)
    bg = BeliefGrid(spec)
    target = np.array([2.0, 0.0, 0.2])
    det = Detection(0.0, "teddy_bear", 0.9, position=target)
    for _ in range(3):
        bg.update(_floor_frame(cam, 1.5, 2.5), cam, rot, [det])
    ij = tuple(spec.world_to_cell(target[:2]))
    post = bg.posterior()
    assert post[ij] > 0.5 and post[ij] > 20 * post[spec.world_to_cell(np.array([-3.0, 0.0]))[0], ij[1]]
    other = Detection(0.0, "chair", 0.9, position=np.array([2.0, 1.0, 0.2]))
    before = bg.llr.copy()
    bg.update(None, cam, rot, [other])                                # other classes are ignored
    assert np.array_equal(before, bg.llr)
    bg.mark_found([target])
    assert bg.posterior()[ij] < 1e-4


def test_belief_coverage_mode_is_binary_unseen():
    spec = GridSpec.from_bounds(-10, -10, 10, 10, 0.2)
    cam = np.array([0.0, 0.0, 1.3])
    bg = BeliefGrid(spec, BeliefGridConfig(mode="coverage"))
    bg.update(_floor_frame(cam, 1.9, 2.1), cam, camera_rotation(0.0, -15.0), [])
    pm = bg.planning_map()
    assert len(np.unique(pm)) == 2 and pm.min() == 0.0
    assert pm[spec.world_to_cell(np.array([2.0, 0.0]))[0], spec.world_to_cell(np.array([2.0, 0.0]))[1]] == 0.0


def test_runtime_prior_classes_and_ablation():
    z = np.full((20, 20), np.nan, np.float32)
    z[5:8, 5:8] = 0.6          # sofa top
    z[0:20, 12] = 2.6          # wall
    z[9:11, 5:8] = 0.0         # floor right next to the sofa
    z[15:18, 0:3] = 0.0        # open floor
    rp = RuntimePrior()
    cls = rp.classify(z, 0.2)
    names = {CELL_CLASSES[k] for k in np.unique(cls)}
    assert {"unknown", "floor", "support", "near_support", "tall"} <= names
    p = rp.prior(z, 0.2)
    assert p[6, 6] > p[9, 6] > p[16, 1] and p[0, 12] < p[16, 1]
    flat = RuntimePrior(RuntimePriorConfig(enabled=False)).prior(z, 0.2)
    assert np.allclose(flat, flat[0, 0])


def test_placement_prior_modes_and_validity():
    env = _env()
    modes = []
    for seed in (3, 4, 5):
        env.reset(seed)
        sc = env.scene
        for o in sc.objects:
            modes.append(o.placement)
            ij = sc.spec.world_to_cell(o.position[:2])
            assert sc.height[ij[0], ij[1]] <= o.position[2] - o.size / 2 + 1e-3     # not inside a solid
    assert set(modes) <= {"on_furniture", "beside_furniture", "hidden", "open_floor"}


def test_nav_model_risk():
    nav = NavModelConfig()
    assert float(nav.p_fail(0.0)) == 0.0
    assert float(nav.p_fail(nav.ref_leg_m)) == pytest.approx(nav.p_fail_ref)
    assert nav.p_fail(10.0) > nav.p_fail(3.0)


def test_v2_observation_shapes_and_onboard_replay():
    """The observation is computable from onboard messages only: replaying the recorded depth frames,
    detections and confirmations into a fresh world model + belief grid reproduces it (atol 1e-5)."""
    env = _env(record_messages=True)
    obs = env.reset(7)
    s = env.schema
    assert set(OBS_KEYS) <= set(obs)
    assert obs["map"].shape == (s.map_channels, s.map_size, s.map_size)
    assert obs["tokens"].shape == (s.max_candidates, s.token_dim) and obs["global"].shape == (s.global_dim,)
    for _ in range(3):
        obs, _, done, _ = env.step(0)
        if done:
            break
    wm, bg = replay_onboard(env)
    obs2 = env.obs_builder.build(env.candidates, wm, bg, env.position, env.yaw, env.time)
    for k in OBS_KEYS:
        np.testing.assert_allclose(obs2[k].astype(np.float64), obs[k].astype(np.float64), atol=1e-5, err_msg=k)
    assert np.isfinite(obs["map"]).all() and np.isfinite(obs["tokens"]).all()


def test_teacher_costs_and_privileged_teacher_runs():
    from dn_core.planning.planners import TeacherPlanner
    env = _env()
    env.reset(7)
    tc = env.teacher_costs()
    assert len(tc) == len(env.candidates) and np.isfinite(tc).all()
    m = run_episode(env, TeacherPlanner(), 7)
    assert m["found_fraction"] >= 0.5


def test_scorer_model_and_onnx_export(tmp_path):
    pytest.importorskip("onnxruntime")
    from dn_core.planning.planners import ScorerPlanner
    from dn_core.search.runtime import OnnxScorerRuntime
    from dn_learning.export_search import export_scorer_onnx
    from dn_learning.models import SearchV2Scorer
    torch.manual_seed(0)
    env = _env()
    obs = env.reset(7)
    model = SearchV2Scorer(env.schema, privileged_dim=8).eval()
    t = [torch.from_numpy(obs[k])[None] for k in OBS_KEYS]
    logits = model(*t)
    n = int(obs["mask"].sum())
    assert logits.shape == (1, env.schema.max_candidates) and (logits[0, n:] < -1e8).all()
    _, v = model.forward_with_value(*t, privileged=torch.zeros(1, 8))
    assert v.shape == (1,)
    path = export_scorer_onnx(model, tmp_path / "s.onnx")
    rt = OnnxScorerRuntime(path)
    np.testing.assert_allclose(rt.scores(obs)[:n], logits[0, :n].detach().numpy(), atol=1e-4)
    with pytest.raises(ValueError):
        OnnxScorerRuntime(path, schema=SearchV2Schema(planning_map_mode="coverage"))
    env.step(ScorerPlanner(rt.scores).select(_ctx(env, obs)))


def _ctx(env, obs):
    from dn_core.planning.planners import PlannerContext
    return PlannerContext(env.time, env.position, env.yaw, env.candidates, env.wm, None, search=env.bgrid, obs=obs)


def test_map_sampling_alignment():
    """Token map coordinates address the same place as the map crop (grid_sample convention)."""
    import torch.nn.functional as F
    M, res = 64, 0.4
    planes = torch.zeros(1, 1, M, M)
    fx, ly = 3.0, -2.2                                       # 3 m ahead, 2.2 m right (cell centres)
    row = int(math.floor(fx / res + M / 2))
    col = int(math.floor(ly / res + M / 2))
    planes[0, 0, row, col] = 1.0
    half = res * M / 2
    grid = torch.tensor([[[[ly / half, fx / half]]]], dtype=torch.float32)   # as SearchV2Scorer: (left, fwd) / half
    v = F.grid_sample(planes, grid, mode="bilinear", align_corners=False)
    assert float(v) > 0.9


def test_bc_loss_prefers_teacher_choice():
    from dn_learning.train_search import bc_loss, soft_targets
    tc = torch.tensor([[3.0, 1.0, 5.0, 1e6]])
    mask = torch.tensor([[True, True, True, False]])
    tgt = soft_targets(tc, mask, 1.0)
    assert int(tgt.argmax()) == 1 and float(tgt[0, 3]) < 1e-6

    class Fixed(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.l = logits

        def forward(self, *a):
            return self.l.masked_fill(~mask, -1e9)
    batch = {"map": torch.zeros(1), "tokens": None, "mask": mask, "global": None, "tcost": tc}
    good, acc_g, reg_g = bc_loss(Fixed(torch.tensor([[0.0, 5.0, 0.0, 0.0]])), batch, 1.0)
    bad, acc_b, reg_b = bc_loss(Fixed(torch.tensor([[0.0, 0.0, 5.0, 0.0]])), batch, 1.0)
    assert good < bad and acc_g == 1 and acc_b == 0 and float(reg_b) == pytest.approx(4.0)


def test_ppo_targets_semi_mdp():
    from dn_learning.train_search import PPOConfig, ppo_targets
    ep = {"action": np.array([0, 0]), "tcost": np.array([[0.0, 1.0], [0.0, 1.0]], np.float32),
          "new_found": np.array([0, 1]), "new_false": np.array([0, 0]), "all_found": np.array([False, True]),
          "dt": np.array([10.0, 5.0]), "value": np.zeros(2)}
    cfg = PPOConfig()
    adv, ret, r = ppo_targets(ep, cfg)
    assert r[1] == pytest.approx(cfg.r_found + cfg.r_all_found + cfg.r_time_per_s * 5.0)
    g = cfg.gamma_per_s ** 10.0
    assert ret[1] == pytest.approx(r[1]) and ret[0] == pytest.approx(r[0] + g * cfg.gae_lambda * r[1])
    assert adv[0] == pytest.approx(ret[0])                     # value 0 -> advantage == return


def test_run_baselines_merge_and_report(tmp_path):
    import json

    from dn_sim.scenes.indoor import seeds_for_split
    from tools.run_baselines import main
    from tools.search_v2_report import report
    seeds = seeds_for_split("test", 3)

    def row(p, s, t):
        return {"planner": p, "seed": s, "time_to_all": t, "time_to_first": 5.0, "found_fraction": 1.0,
                "false_confirms": 0, "path_length": 10.0, "done_reason": "all_found", "wall_s": 1.0}
    a, b, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "m.json"
    a.write_text(json.dumps({"rows": [row("classical", s, 100.0 + i) for i, s in enumerate(seeds)]}))
    b.write_text(json.dumps({"rows": [row("learned", s, 50.0 + i) for i, s in enumerate(seeds)]}))
    main(["--merge", str(a), str(b), "--split", "test", "--episodes", "3", "--gate", "learned", "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["gate"]["episodes"] == 3 and d["gate"]["median_reduction"][0] == pytest.approx(1 - 51 / 101)
    assert "learned - classical" in d["paired"] and "Gate" in report(str(out))


def test_search_gate_statistics():
    from dn_core.search.evaluation import paired_median_reduction, search_gate
    rng = np.random.default_rng(0)
    base = rng.uniform(100, 200, 60)
    new = base * 0.6
    pt, lo, hi = paired_median_reduction(base, new)
    assert pt == pytest.approx(0.4) and lo > 0.3
    rows_c = [{"seed": i, "time_to_all": float(b), "false_confirms": 0} for i, b in enumerate(base)]
    rows_l = [{"seed": i, "time_to_all": float(b), "false_confirms": 0} for i, b in enumerate(new)]
    assert search_gate(rows_l, rows_c, 300.0)["passed"]
    rows_l[0]["false_confirms"] = 3
    assert not search_gate(rows_l, rows_c, 300.0)["passed_false_confirms"]
