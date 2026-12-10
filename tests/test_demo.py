"""Demo stack logic (dn_demo): PX4 modes, MAVLink GCS link, depth wire format, module manager, autonomy
core in closed loop on a generated scene (kinematic vehicle, Tier-1 depth model). No ROS / Isaac / PX4."""
from __future__ import annotations

import math

import numpy as np
import pytest

from dn_core.interfaces import StateEstimate
from dn_demo import px4_modes
from dn_demo.sensing import (
    TIER1_CAMERA,
    pack_depth,
    shift_depth,
    tier1_depth_camera_config,
    tier1_range_rig,
    unpack_depth,
    unpack_depth_frames,
)
from dn_sim.sensors.depth import DepthCamera


def test_px4_mode_codes():
    for name, (main, sub) in px4_modes.MODES.items():
        cm = px4_modes.encode(main, sub)
        assert px4_modes.mode_name(cm) == name
        assert px4_modes.set_mode_params(name) == (1.0, float(main), float(sub))
    assert px4_modes.is_offboard(px4_modes.encode(6))
    assert px4_modes.mode_name(px4_modes.encode(3, 1)) == "Position"     # orbit sub-mode shown as Position
    with pytest.raises(ValueError):
        px4_modes.set_mode_params("Warp")


def test_tier1_rig_matches_training_env():
    pytest.importorskip("torch")
    from dn_core.sensor_rig import rig_config
    from dn_sim.tasks.local_nav import LocalNavConfig
    assert tier1_range_rig().sensors == LocalNavConfig().rig.selected()
    # the legacy camera copy = the env's x500_d435 ablation rig
    cam = rig_config("x500_d435").selected()[0]
    assert TIER1_CAMERA == dict(n_az=cam.n_az, n_el=cam.n_el, hfov_deg=cam.hfov_deg, vfov_deg=cam.vfov_deg,
                                mount_pitch_deg=cam.pitch_deg, max_range=cam.max_range, min_range=cam.min_range,
                                sigma_base=cam.sigma_base, sigma_z2=cam.sigma_quad, hole_prob=cam.hole_prob)


def test_depth_wire_format_roundtrip(small_scene):
    cam = DepthCamera(tier1_depth_camera_config())
    d = cam.capture(small_scene, np.array([*small_scene.start_position[:2], 1.3]), 0.3, stamp=5.0,
                    rng=np.random.default_rng(0))
    local = shift_depth(d, [1.0, 2.0, 0.07])
    back = unpack_depth(pack_depth(local), 5.0)
    assert np.allclose(back.points, local.points, atol=1e-5) and np.array_equal(back.hit, local.hit)
    assert np.allclose(back.origin, np.asarray(d.origin) - [1.0, 2.0, 0.07], atol=1e-5)


def test_rig_frame_wire_format_roundtrip(small_scene):
    rig = tier1_range_rig()
    frames = rig.capture(small_scene, np.array([*small_scene.start_position[:2], 1.3]), 0.3, stamp=5.0,
                         rng=np.random.default_rng(0))
    assert [f.sensor for f in frames] == ["front_tof", "left_vl53", "right_vl53", "back_vl53"]
    local = shift_depth(frames, [1.0, 2.0, 0.07])
    back = unpack_depth_frames(pack_depth(local), 5.0)
    assert [f.sensor for f in back] == [f.sensor for f in frames if len(f.points)]
    for a, b in zip([f for f in local if len(f.points)], back):
        assert np.allclose(a.points, b.points, atol=1e-5) and np.array_equal(a.hit, b.hit)
        assert np.allclose(a.origin, b.origin, atol=1e-5) and np.allclose(a.rotation, b.rotation, atol=1e-6)
        assert np.array_equal(a.zone, b.zone)
    merged = unpack_depth(pack_depth(local), 5.0)
    assert len(merged.points) == sum(len(f.points) for f in frames)


# ---------------------------------------------------------------------------------------- GCS link
class _FakeConn:
    """Captures what the GCS sends (decoded by a second MAVLink parser) and feeds it PX4 messages."""

    def __init__(self):
        from pymavlink.dialects.v20 import common as mav
        self.dialect = mav
        self.out = bytearray()
        self.inbox: list = []

        class _W:
            def __init__(s, buf):
                s.buf = buf

            def write(s, b):
                s.buf.extend(b)
        self.mav = mav.MAVLink(_W(self.out), srcSystem=255, srcComponent=190)
        self.px4 = mav.MAVLink(_W(bytearray()), srcSystem=1, srcComponent=1)

    def recv_match(self, blocking=False):
        return self.inbox.pop(0) if self.inbox else None

    def feed(self, msg):
        msg.pack(self.px4)              # sets header (source system/component)
        self.inbox.append(self.px4.decode(msg.get_msgbuf()))

    def sent(self):
        parser = self.dialect.MAVLink(None)
        msgs = parser.parse_buffer(bytes(self.out)) or []
        self.out.clear()
        return msgs


@pytest.fixture
def gcs():
    pytest.importorskip("pymavlink")
    from dn_demo.gcs_link import GcsLink
    t = [100.0]
    conn = _FakeConn()
    link = GcsLink(conn=conn, clock=lambda: t[0])
    return link, conn, t


def _heartbeat(conn, main, sub=0, armed=False):
    m = conn.dialect
    conn.feed(m.MAVLink_heartbeat_message(m.MAV_TYPE_QUADROTOR, m.MAV_AUTOPILOT_PX4,
                                          (128 if armed else 0) | 1, px4_modes.encode(main, sub),
                                          m.MAV_STATE_ACTIVE, 3))


def test_gcs_decodes_px4_telemetry(gcs):
    link, conn, t = gcs
    m = conn.dialect
    _heartbeat(conn, 4, 3, armed=True)
    conn.feed(m.MAVLink_local_position_ned_message(0, 1.0, 2.0, -1.3, 0.1, 0.2, -0.3))
    conn.feed(m.MAVLink_attitude_message(0, 0.1, -0.05, math.pi / 2, 0, 0, 0))   # facing east
    conn.feed(m.MAVLink_statustext_message(4, b"Preflight Fail: ekf2 missing data"))
    conn.feed(m.MAVLink_command_ack_message(m.MAV_CMD_COMPONENT_ARM_DISARM, m.MAV_RESULT_DENIED))
    link.poll()
    s = link.snapshot()
    assert s["connected"] and s["armed"] and s["mode"] == "Hold"
    assert s["position_enu"] == pytest.approx([2.0, 1.0, 1.3]) and s["velocity_enu"] == pytest.approx([0.2, 0.1, 0.3])
    assert s["yaw_enu"] == pytest.approx(0.0, abs=1e-6) and s["heading_deg"] == pytest.approx(90.0)
    assert s["status_text"][-1]["severity"] == "WARNING" and "ekf2" in s["status_text"][-1]["text"]
    assert s["acks"][-1] == {"t": s["acks"][-1]["t"], "command": "COMPONENT_ARM_DISARM", "result": "DENIED"}
    t[0] += 10.0                    # no heartbeat for 10 s -> link lost
    link.poll()
    assert not link.snapshot()["connected"]


def test_gcs_commands_and_manual_control(gcs):
    link, conn, t = gcs
    m = conn.dialect
    _heartbeat(conn, 3)
    conn.feed(m.MAVLink_global_position_int_message(0, 0, 0, 500_000, 1_300, 0, 0, 0, 0))
    link.poll()
    link.tick()
    sent = conn.sent()
    assert sent[0].get_type() == "HEARTBEAT" and sent[0].type == m.MAV_TYPE_GCS
    assert sent[1].get_type() == "MANUAL_CONTROL" and (sent[1].x, sent[1].z) == (0, 500)   # neutral sticks
    link.set_sticks(0.5, -0.25, 0.8, 2.0)         # r is clipped
    t[0] += 0.06
    link.tick()
    mc = conn.sent()[0]
    assert (mc.x, mc.y, mc.z, mc.r) == (500, -250, 800, 1000)
    t[0] += 0.6                                   # browser went quiet -> neutral, still streaming
    link.tick()
    mc = [x for x in conn.sent() if x.get_type() == "MANUAL_CONTROL"][0]
    assert (mc.x, mc.y, mc.z, mc.r) == (0, 0, 500, 0)
    link.arm()
    link.set_mode("Offboard")
    link.takeoff(1.3)
    link.disarm(force=True)
    link.set_param("MIS_TAKEOFF_ALT", 1.3)
    cmds = conn.sent()
    arm, mode, tko, disarm, param = cmds
    assert arm.command == m.MAV_CMD_COMPONENT_ARM_DISARM and arm.param1 == 1
    assert mode.command == m.MAV_CMD_DO_SET_MODE and (mode.param1, mode.param2, mode.param3) == (1, 6, 0)
    assert tko.command == m.MAV_CMD_NAV_TAKEOFF and tko.param7 == pytest.approx(500.0 - 1.3 + 1.3)
    assert disarm.param1 == 0 and disarm.param2 == 21196
    assert param.get_type() == "PARAM_SET" and param.param_id == "MIS_TAKEOFF_ALT"
    assert [e["text"] for e in link.snapshot()["events"]][-3:] == ["takeoff to 1.3 m", "force disarm",
                                                                   "param MIS_TAKEOFF_ALT = 1.3"]


# ---------------------------------------------------------------------------------------- modules
def _fake_run(tmp_path, monkeypatch, name="unit", export=True):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from dn_core.schemas import LocalNavSchema
    from dn_learning.export import export_onnx
    from dn_learning.infra import RunLogger
    from dn_learning.models import LocalNavActorCritic
    from dn_learning.train_local_nav import TrainLocalNavConfig
    from dn_sim.tasks.local_nav import PRIVILEGED_DIM
    monkeypatch.setenv("DN_RUNS_DIR", str(tmp_path))
    lg = RunLogger("local_nav", name, TrainLocalNavConfig(), tensorboard=False)
    for i in range(3):
        lg.log({"ep/success": 0.1 * i}, i)
    torch.manual_seed(0)
    sch = LocalNavSchema()
    pol = LocalNavActorCritic(sch, sch.obs_dim + PRIVILEGED_DIM, hidden=32)
    if export:
        export_onnx(pol, lg.dir / "exports" / "it000002.onnx")
    lg.set_status("running", iteration=2)
    lg.close()
    return lg.dir


def test_module_catalogue_and_policy_loading(tmp_path, monkeypatch):
    from dn_demo.modules import list_avoidance, load_avoidance
    run_dir = _fake_run(tmp_path, monkeypatch)
    ids = [m.id for m in list_avoidance()]
    assert ids[:4] == ["none", "straight_shield", "vfh", "policy:latest"]
    assert any(i.endswith("it000002.onnx") for i in ids)
    rt, path = load_avoidance("policy:latest")
    assert path == run_dir / "exports" / "it000002.onnx"
    from dn_core.schemas import LocalNavSchema
    a = rt.act(np.zeros(LocalNavSchema().obs_dim, dtype=np.float32))
    assert a.shape == (3,) and np.all(np.abs(a) <= 1)
    with pytest.raises(FileNotFoundError):
        load_avoidance("policy:does-not-exist")
    with pytest.raises(ValueError):
        load_avoidance("teleport")


def test_checkpoint_only_run_goes_through_exporter(tmp_path, monkeypatch):
    from dn_demo.modules import load_avoidance
    run_dir = _fake_run(tmp_path, monkeypatch, export=False)
    (run_dir / "ckpt" / "final.pt").write_bytes(b"x")
    called = []

    def exporter(p):
        called.append(p)
        raise RuntimeError("no torch here")
    with pytest.raises(RuntimeError, match="no torch"):
        load_avoidance("policy:latest", exporter=exporter)
    assert called == [run_dir / "ckpt" / "final.pt"]


# ---------------------------------------------------------------------------------------- closed loop
def _fly(core, scene, offset, steps, clock, dt=0.05, start=None, plan_every=10, yaw0=0.0):
    """Kinematic closed loop: PX4 tracks the velocity setpoint with a first-order lag; depth from the
    Tier-1 sensor rig at the true pose; everything the core sees is in the local frame (scene - offset)."""
    from scipy.ndimage import distance_transform_edt

    from dn_core.planning.envelope import FlightEnvelope
    rig = tier1_range_rig()
    rng = np.random.default_rng(1)
    pos = np.array(start, dtype=float)
    vel, yaw = np.zeros(3), yaw0
    occ = FlightEnvelope().blocking(scene.height)
    edt = distance_transform_edt(~occ) * scene.spec.resolution
    min_clear, traj = np.inf, []
    for k in range(steps):
        clock[0] += dt
        now = clock[0]
        q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        core.on_state(StateEstimate(stamp=now, position=pos - offset, velocity=vel, orientation=q,
                                    angular_velocity=np.zeros(3)))
        if k % 1 == 0:
            frames = rig.capture(scene, pos, yaw, stamp=now, rng=rng)
            core.on_depth(shift_depth(frames, offset))
        if k % plan_every == 0:
            core.plan(now)
        sp = core.step(now)
        if sp is not None:
            vel += (np.asarray(sp.velocity) - vel) * min(1.0, dt / 0.3)
            if sp.yaw is not None:
                yaw += float(np.clip(math.atan2(math.sin(sp.yaw - yaw), math.cos(sp.yaw - yaw)), -1.5 * dt, 1.5 * dt))
        pos = pos + vel * dt
        ij = scene.spec.clip(scene.spec.world_to_cell(pos[None, :2]))[0]
        min_clear = min(min_clear, float(edt[ij[0], ij[1]]))
        traj.append(pos.copy())
    return pos, min_clear, np.array(traj)


def test_on_detections_confirms_bear_and_objects_reports_saved_info():
    """AutonomyCore never sees a true bear position - only Detection messages (from a sim-side node
    running NoisyGTDetector.visible(), or a real detector) - and fuses them the same way `objects()`
    (the GCS "bear hypotheses" / registered-bears layer) has always reported them."""
    from dn_core.interfaces import Detection
    from dn_demo.autonomy import AutonomyCore
    core = AutonomyCore()
    pos = np.array([0.0, 0.0, 1.3])
    core.on_state(StateEstimate(stamp=0.0, position=pos, velocity=np.zeros(3),
                                orientation=np.array([1.0, 0.0, 0.0, 0.0]), angular_velocity=np.zeros(3)))
    assert core.objects() == []
    bear_pos = np.array([2.0, 0.1, 0.3])
    for k in range(6):
        core.on_detections([Detection(stamp=float(k), class_name="teddy_bear", confidence=0.9, position=bear_pos)])
    objs = core.objects()
    assert len(objs) == 1
    o = objs[0]
    assert o["class"] == "teddy_bear" and o["confirmed"] is True
    assert o["n_detections"] == 6 and o["n_close"] == 6
    assert o["closest_view_m"] == pytest.approx(2.24, abs=0.01)
    assert np.allclose(o["position"], bear_pos, atol=0.05)
    # a single sighting is tracked but not confirmed yet (needs confirm_min_detections repeats)
    once = AutonomyCore()
    once.on_state(core.state)
    once.on_detections([Detection(stamp=0.0, class_name="teddy_bear", confidence=0.9, position=bear_pos)])
    assert once.objects()[0]["confirmed"] is False
    # detections with no state yet, or an empty list, are ignored rather than raising
    fresh = AutonomyCore()
    fresh.on_detections([Detection(stamp=0.0, class_name="teddy_bear", confidence=0.9, position=bear_pos)])
    assert fresh.objects() == []
    core.on_detections([])
    assert len(core.objects()) == 1


def test_subgoal_keeps_line_of_sight_around_a_corner():
    from dn_core.grid import GridSpec
    from dn_demo.autonomy import AutonomyCore, segment_free
    spec = GridSpec((-5.0, -5.0), 0.1, (100, 100))
    free = np.ones(spec.shape, bool)
    free[50:74, 30:50] = False               # block x 0..2.4, y -2..0 (already inflated, as the planner's mask)
    core = AutonomyCore()
    core.goal = np.array([1.0, -3.0, 1.3])
    # path around the block's east side
    core.path = np.array([[-1.0, 1.0], [2.5, 1.0], [2.5, -3.0], [1.0, -3.0]])
    pos = np.array([1.5, 1.0, 1.3])
    core._plan_free = (None, None)
    far = core._current_subgoal(pos)
    assert not segment_free(free, spec, pos, far)          # 3 m look-ahead cuts the corner through the block
    core._plan_free = (free, spec)
    sub = core._current_subgoal(pos)
    assert segment_free(free, spec, pos, sub, skip=0.35)
    assert np.linalg.norm(sub[:2] - pos[:2]) >= 0.6 - 1e-6


def test_global_path_keeps_comfort_distance_where_there_is_room():
    from dn_core.grid import GridSpec
    from dn_core.planning.distance import clearance_map
    from dn_demo.autonomy import AutonomyCore
    spec = GridSpec((-5.0, -5.0), 0.1, (100, 100))
    occ = np.zeros(spec.shape, bool)
    occ[45:55, 45:55] = True                                   # 1 x 1 m table at the origin
    clr = clearance_map(occ, spec.resolution)
    core = AutonomyCore()
    free = clr >= core.env.inflation_radius
    a, b = np.array([-3.0, 0.1]), np.array([3.0, 0.1])         # straight line through the table
    plain = core._global_path(free, spec, a, b)
    comfy = core._global_path(free, spec, a, b, clearance=clr)

    def min_clr(p):
        pts = np.concatenate([np.linspace(p[k], p[k + 1], 50) for k in range(len(p) - 1)])
        ij = spec.world_to_cell(pts)
        return float(clr[ij[:, 0], ij[:, 1]].min())
    assert min_clr(plain) < core.env.inflation_radius + 0.15          # shortest path hugs the inflation
    assert min_clr(comfy) >= core.env.inflation_radius + core.cfg.path_comfort - 0.1


def test_plan_window_and_windowed_global_path():
    from dn_core.grid import GridSpec
    from dn_demo.autonomy import AutonomyConfig, AutonomyCore, plan_window
    spec = GridSpec((-20.0, -20.0), 0.1, (400, 400))
    w = plan_window(spec, (0.0, 0.0), (3.0, -1.0), 2.0)
    assert w is not None
    (i0, i1, j0, j1), sub = w
    assert (i0, j0) == (180, 170) and sub.shape == (i1 - i0, j1 - j0)
    assert np.allclose(sub.cell_to_world(np.array([0, 0])), spec.cell_to_world(np.array([i0, j0])))
    assert plan_window(spec, (-30, -30), (30, 30), 1.0) is None            # whole grid -> no window
    # a wall with a gap far outside the window: the window has no path, the full map has one
    free = np.ones(spec.shape, bool)
    free[200, :] = False                       # wall at x = 0.0..0.1 m
    free[200, 395:] = True                     # gap at y = 19.5 m
    core = AutonomyCore(AutonomyConfig(plan_margin=2.0))
    p = core._global_path(free, spec, np.array([-2.0, 0.0]), np.array([2.0, 0.0]))
    assert p is not None and p[:, 1].max() > 19.0          # detour through the far gap (full-map fallback)
    free[200, 395:] = False
    free[200, 205:208] = True                  # gap at y ~ 0.5 m, inside the window
    p = core._global_path(free, spec, np.array([-2.0, 0.0]), np.array([2.0, 0.0]))
    assert p is not None and p[:, 1].max() < 2.0


@pytest.mark.slow
def test_autonomy_goto_with_vfh_reaches_goal_without_collision(small_scene):
    from dn_core.planning.distance import DistanceField, nearest_free_cell
    from dn_core.planning.envelope import FlightEnvelope
    from dn_demo.autonomy import AutonomyCore
    clock = [0.0]
    core = AutonomyCore(clock=lambda: clock[0])
    scene = small_scene
    env = FlightEnvelope()
    free = env.free_mask(scene.height, scene.spec.resolution)
    s = nearest_free_cell(free, scene.spec.world_to_cell(scene.start_position[:2]), 10)
    f = DistanceField(free, scene.spec, s)
    far = np.where(np.isfinite(f.dist), f.dist, -1)
    ij = np.unravel_index(np.argmax(np.where(far < 6.0, far, -1)), far.shape)   # ~6 m path away
    goal_scene = scene.spec.cell_to_world(np.array([ij]))[0]
    start = np.array([*scene.spec.cell_to_world(np.array([s]))[0], 1.3])
    offset = np.array([start[0], start[1], 0.0])
    core.on_state(StateEstimate(stamp=0.0, position=start - offset, velocity=np.zeros(3),
                                orientation=np.array([1.0, 0, 0, 0]), angular_velocity=np.zeros(3)))
    assert core.command({"op": "goto", "x": goal_scene[0] - offset[0], "y": goal_scene[1] - offset[1]})["ok"]
    for _ in range(2):
        pos, min_clear, traj = _fly(core, scene, offset, 400, clock, start=start)
        start = pos
        if core.behaviour == "hold":
            break
    assert core.behaviour == "hold", core.status()["events"]
    assert np.linalg.norm(pos[:2] - goal_scene) < 0.6
    assert min_clear > 0.25, min_clear            # drone centre never inside an obstacle (+ margin)


@pytest.mark.slow
def test_autonomy_search_explores_and_switching_layers_live(small_scene):
    from dn_demo.autonomy import AutonomyCore
    clock = [0.0]
    core = AutonomyCore(clock=lambda: clock[0])
    scene = small_scene
    from dn_core.planning.distance import nearest_free_cell
    from dn_core.planning.envelope import FlightEnvelope
    free = FlightEnvelope().free_mask(scene.height, scene.spec.resolution)
    s = nearest_free_cell(free, scene.spec.world_to_cell(scene.start_position[:2]), 10)
    start = np.array([*scene.spec.cell_to_world(np.array([s]))[0], 1.3])
    offset = np.array([start[0], start[1], 0.0])
    core.on_state(StateEstimate(stamp=0.0, position=start - offset, velocity=np.zeros(3),
                                orientation=np.array([1.0, 0, 0, 0]), angular_velocity=np.zeros(3)))
    area0 = core.wm.occ.known_area()
    assert core.command({"op": "set_behaviour", "name": "search"})["ok"]
    pos, min_clear, _ = _fly(core, scene, offset, 500, clock, start=start)
    assert core.command({"op": "set_avoidance", "id": "straight_shield", "background": False})["ok"]
    assert core.avoidance_id == "straight_shield" and core.avoidance_error is None
    pos, min_clear2, _ = _fly(core, scene, offset, 300, clock, start=pos, yaw0=core.state.yaw)
    ev = [e["text"] for e in core.status()["events"]]
    assert any("viewpoint" in e and "reached" in e for e in ev), ev
    assert core.wm.occ.known_area() > area0 + 10.0
    assert min(min_clear, min_clear2) > 0.2
    bad = core.command({"op": "set_avoidance", "id": "policy:nope", "background": False})
    assert bad["ok"] and core.avoidance_id == "straight_shield" and "nope" in core.avoidance_error
    g = core.map_grid()
    assert g["data"].shape == tuple(g["shape"]) and (g["data"] == 100).any() and (g["data"] == 0).any()


# ---------------------------------------------------------------------------------------- executive standby
def test_executive_standby_pilot_engages_and_takes_back():
    from dn_core.interfaces import Frame, VelocitySetpoint
    from dn_ros.executive import MissionExecutive, Mode
    ex = MissionExecutive()
    pos = np.array([0.0, 0.0, 1.2])
    kw = dict(est_stamp=0.0, position=pos, yaw=0.5, armed=True)

    def tick(t, nav, sp=None):
        kw["est_stamp"] = t
        return ex.tick(t, nav_state=nav, autonomy_sp=sp, **kw)
    assert not tick(0.0, "other").stream                         # idle: nothing offered
    ex.engage(0.0)
    c = tick(0.1, "other")
    assert ex.mode == Mode.STANDBY and c.stream and not (c.request_offboard or c.request_arm)
    assert np.allclose(c.velocity, 0) and c.yaw == 0.5
    sp = VelocitySetpoint(stamp=0.2, velocity=np.array([0.5, 0, 0]), frame=Frame.WORLD, yaw=1.0)
    tick(0.2, "offboard", sp)                                      # pilot switches to offboard in flight
    assert ex.mode == Mode.MISSION
    c = tick(0.25, "offboard", VelocitySetpoint(stamp=0.25, velocity=np.array([0.5, 0, 0]), frame=Frame.WORLD))
    assert c.stream and c.velocity[0] == 0.5
    c = tick(0.3, "other")                                         # pilot switches to Position: hand-over
    assert ex.mode == Mode.STANDBY and np.allclose(c.velocity, 0) and not c.request_offboard
    kw["est_stamp"] = None
    assert not ex.tick(1.0, est_stamp=None, position=pos, yaw=0.5, armed=True, nav_state="other").stream
    ex.disengage(1.1)
    assert ex.mode == Mode.IDLE and not tick(1.2, "other").stream
    ex.engage(1.3)
    kw["armed"], kw["position"] = True, np.array([0.0, 0.0, 0.05])
    tick(1.4, "offboard")                                          # armed on the ground -> autonomy take-off
    assert ex.mode == Mode.TAKEOFF


# ---------------------------------------------------------------------------------------- web server
def test_web_api_without_ros_or_sim(tmp_path, monkeypatch, gcs):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from dn_demo.session import write_session
    from dn_demo.web.server import DemoContext, create_app
    _fake_run(tmp_path, monkeypatch)
    link, conn, t = gcs
    _heartbeat(conn, 3)
    link.poll()
    write_session({"session": "s1", "seed": 3, "split": "train", "ready": True, "spawn": [1.0, 2.0, 0.06]})
    client = TestClient(create_app(DemoContext(gcs=link)))
    assert "DroneNation" in client.get("/").text
    st = client.get("/api/state").json()
    assert st["gcs"]["mode"] == "Position" and st["session"]["seed"] == 3 and st["autonomy"] == {"available": False}
    assert client.post("/api/gcs/mode", json={"mode": "Offboard"}).json()["ok"]
    assert client.post("/api/gcs/mode", json={"mode": "Warp"}).status_code == 400
    assert client.post("/api/gcs/arm").json()["ok"]
    sent = [m for m in conn.sent() if m.get_type() == "COMMAND_LONG"]
    assert [(m.command, m.param2) for m in sent] == [(176, 6.0), (400, 0.0)]
    assert client.post("/api/autonomy", json={"op": "goto"}).status_code == 503       # no ROS here
    sc = client.get("/api/scene").json()
    assert sc["seed"] == 3 and sc["walls"] and sc["session"]["spawn"] == [1.0, 2.0, 0.06]
    runs = client.get("/api/runs").json()
    assert runs[0]["name"] == "unit" and runs[0]["exports"] == ["it000002.onnx"]
    d = client.get(f"/api/runs/local_nav/{runs[0]['id']}").json()
    assert d["metric_keys"] == ["ep/success"] and len(d["series"]["ep/success"]) == 3
    assert client.get("/api/runs/local_nav/../../etc").status_code == 404
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["gcs"]["connected"]
        ws.send_json({"type": "sticks", "x": 0.3, "y": 0, "z": 0.6, "r": 0})
        ws.receive_json()
    assert link.current_sticks()[0] == pytest.approx(0.3)


def test_supervisor_starts_stops_process_groups(tmp_path):
    import sys

    from dn_demo.supervisor import ProcSpec, Supervisor
    sup = Supervisor(tmp_path)
    # parent that spawns a child in the same group and ignores SIGINT -> escalation to SIGTERM
    code = "import signal,subprocess,sys,time; signal.signal(signal.SIGINT, signal.SIG_IGN); " \
           "subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); print('up', flush=True); time.sleep(60)"
    sup.start(ProcSpec("p", [sys.executable, "-c", code], stop_timeout=0.5))
    import time
    for _ in range(50):
        if "up" in sup.tail("p"):
            break
        time.sleep(0.1)
    assert sup.running("p") and "up" in sup.tail("p")
    sup.stop("p")
    assert not sup.running("p") and sup.status()["p"]["returncode"] is not None


def test_choose_scene_and_progress_downsample():
    import random

    from dn_demo.progress import downsample
    from dn_demo.session import choose_scene
    from dn_sim.scenes.indoor import split_of_seed
    assert choose_scene(7) == (7, split_of_seed(7))
    s, sp = choose_scene(None, "test", random.Random(1))
    assert sp == "test" and split_of_seed(s) == "test"
    rows = [{"step": i} for i in range(1000)]
    d = downsample(rows, 100)
    assert len(d) <= 101 and d[0]["step"] == 0 and d[-1]["step"] == 999


def test_policy_latest_follows_new_runs(tmp_path, monkeypatch):
    import time as _time

    from dn_demo.autonomy import AutonomyCore
    first = _fake_run(tmp_path, monkeypatch, name="first")
    core = AutonomyCore()
    core.refresh_modules()
    assert core.set_avoidance("policy:latest", background=False)["ok"]
    assert core.avoidance_path.startswith(str(first))
    _time.sleep(1.1)                                     # run ids / created stamps have 1 s resolution
    second = _fake_run(tmp_path, monkeypatch, name="second")
    mods = core.refresh_modules()                        # what the node does every 10 s
    assert any(m["run"] == second.name for m in mods)
    for _ in range(100):                                 # reload happens in a background thread
        if core.avoidance_path and core.avoidance_path.startswith(str(second)):
            break
        _time.sleep(0.05)
    assert core.avoidance_path.startswith(str(second)), core.status()["events"]
    assert any("newer policy" in e["text"] for e in core.events)
