"""Isaac Sim side of the demo: a generated indoor scene + the AOS 7 EVO (default; --vehicle x500|iris) flown by PX4 SITL (Pegasus),
rendered in the Isaac GUI. Nothing else runs in this process's main loop: it steps the world continuously
(PX4 is lock-stepped to it), streams the ground-truth pose over UDP (for the simulated depth sensor and
the web map) and steers the viewport camera on request.

    $ISAACSIM_PYTHON -m dn_demo.sim_app --seed 3            # usually started by dn_demo.launch
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import time

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--split", default=None)
parser.add_argument("--vehicle", choices=["aos7", "x500", "iris"], default="aos7")
parser.add_argument("--instance", type=int, default=0, help="PX4 SITL instance (Pegasus vehicle_id)")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--camera", choices=["follow", "top", "free"], default="follow")
parser.add_argument("--rtf", type=float, default=1.0,
                    help="max real-time factor (1 = never faster than real time, like hardware; 0 = unlimited)")
parser.add_argument("--render-hz", type=float, default=30.0,
                    help="viewport frames per SIMULATED second; physics (250 Hz) and PX4 lock-step run in between")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402

from dn_core.planning.envelope import FlightEnvelope  # noqa: E402
from dn_demo.session import GT_PORTS, SIM_CMD_PORT, gt_packet, write_session  # noqa: E402
from dn_sim.scenes.indoor import IndoorSceneGenerator  # noqa: E402
from dn_sim.tasks.local_nav import LocalNavConfig  # noqa: E402
from dn_sim.tier2.pegasus_world import make_world, vehicle_state  # noqa: E402

STOP = {"flag": False}
BODY_HALF_HEIGHT = LocalNavConfig().body_half_height
CRASH_FALL_S = 2.5          # keep rendering the destroyed airframe fall/tumble this long before ending the session


def make_collision_check(scene):
    """Tier-1 collision rule (ground truth height map, same as tools/tier2_local_nav_worker.py): hits
    anything within the robot radius that is higher than the body bottom."""
    env = FlightEnvelope()
    res = scene.spec.resolution
    rc = int(math.ceil(env.robot_radius / res))
    offs = np.array([(i, j) for i in range(-rc, rc + 1) for j in range(-rc, rc + 1)
                     if (i * res) ** 2 + (j * res) ** 2 <= env.robot_radius ** 2])

    def collides(p) -> bool:
        ij = scene.spec.world_to_cell(np.asarray(p[:2])[None])[0]
        cells = scene.spec.clip(ij[None] + offs)
        return bool(scene.height[cells[:, 0], cells[:, 1]].max() > p[2] - BODY_HALF_HEIGHT)

    return collides


def _stop(*_):
    STOP["flag"] = True


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)


class ViewCam:
    def __init__(self, scene, mode: str):
        self.mode = mode
        x0, y0, x1, y1 = scene.spec.extent
        self.center = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
        self.size = max(x1 - x0, y1 - y0)
        self.eye = None
        self.scene = scene
        self.ceiling = float(scene.ceiling)
        try:
            from isaacsim.core.utils.viewports import set_camera_view
            self._set = set_camera_view
        except ImportError:                     # older module layout
            self._set = None

    def _boom(self, pos, back, max_len: float = 3.2) -> float:
        """Longest camera boom (behind and above the drone) that stays in free space of the height field."""
        sc = self.scene
        d = 0.3
        while d < max_len:
            q = pos - d * back + np.array([0.0, 0.0, 0.5 * d])
            ij = sc.spec.world_to_cell(q[None, :2])[0]
            if not sc.spec.in_bounds(ij) or sc.height[ij[0], ij[1]] > q[2] - 0.15 or q[2] > self.ceiling - 0.1:
                break
            d += 0.05
        return max(0.6, d - 0.3)

    def update(self, pos, yaw):
        if self._set is None or self.mode == "free":
            return
        if self.mode == "top":
            eye = self.center + np.array([0.0, -0.35 * self.size, 1.25 * self.size])
            target = self.center
        else:                                   # chase camera, smoothed, boom shortened by walls
            back = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            boom = self._boom(np.asarray(pos, dtype=float), back)
            eye = np.asarray(pos) - boom * back + np.array([0.0, 0.0, 0.5 * boom])
            eye[2] = min(eye[2], self.ceiling - 0.15)
            target = np.asarray(pos) + 1.5 * back
        self.eye = eye if self.eye is None or self.mode == "top" else 0.9 * self.eye + 0.1 * eye
        try:
            self._set(eye=self.eye.tolist(), target=np.asarray(target).tolist())
        except Exception as err:  # noqa: BLE001
            print(f"[sim_app] camera view failed: {err!r}", flush=True)
            self._set = None


def main():
    scene = IndoorSceneGenerator().generate(args.seed, args.split)
    session = f"{scene.seed}-{scene.split}-{int(time.time())}"
    info = {"session": session, "seed": scene.seed, "split": scene.split, "vehicle": args.vehicle,
            "pid": os.getpid(), "started": time.time(), "ready": False}
    write_session(info)
    world, vehicle = make_world(scene, args.vehicle, vehicle_id=args.instance)
    world.reset()
    dt = world.get_physics_dt()
    collides = make_collision_check(scene)
    crash_t = None
    cam = ViewCam(scene, args.camera)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cmd.bind(("127.0.0.1", SIM_CMD_PORT))
    cmd.setblocking(False)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    print(f"[sim_app] scene seed={scene.seed} split={scene.split} physics_dt={dt} session={session} "
          f"render_hz={args.render_hz}", flush=True)
    step, last_gt, last_cam, wall0 = 0, -1.0, -1.0, time.time()
    last_log, last_log_t = wall0, 0.0
    # A render step advances the app by rendering_dt (Pegasus: 1/60 s, physics sub-stepped); physics-only
    # steps advance physics_dt. Rendering every frame halves the real-time factor on a shared GPU.
    render_dt = 1 / 60
    extra = max(0, round((1.0 / args.render_hz - render_dt) / dt)) if args.render_hz > 0 else 0
    k = 0
    pace_wall, pace_sim = time.time(), 0.0         # real-time pacing anchor
    while app.is_running() and not STOP["flag"]:
        render = not args.headless and k % (extra + 1) == 0
        world.step(render=render)
        k += 1
        step += 1
        t = float(world.current_time)                # simulation time (PX4 is lock-stepped to it)
        if args.rtf > 0:
            ahead = (t - pace_sim) / args.rtf - (time.time() - pace_wall)
            if ahead > 0.002:
                time.sleep(ahead)
            elif ahead < -0.5:                        # running slower than real time: do not sprint later
                pace_wall, pace_sim = time.time(), t
        if time.time() - last_log >= 30.0:
            w = time.time()
            print(f"[sim_app] sim t={t:.1f} s, steps={step}, real-time factor {(t - last_log_t) / (w - last_log):.2f}",
                  flush=True)
            last_log, last_log_t = w, t
        st = vehicle_state(vehicle, t)
        if crash_t is None and info["ready"] and st.position[2] > 0.4 and collides(st.position):
            crash_t = t
            if hasattr(vehicle, "crashed"):
                vehicle.crashed = True       # cut rotor thrust: the airframe is destroyed, not bounced off
            info.update(crashed=True, crash_pos=[float(v) for v in st.position])
            write_session(info)
            print(f"[sim_app] crash: hit the scene at {info['crash_pos']} (t={t:.1f} s) - ending the session",
                  flush=True)
        elif crash_t is not None and t - crash_t > CRASH_FALL_S:
            STOP["flag"] = True
        if not info["ready"] and t >= 3.0:          # resting on the floor: this is the PX4 local origin
            info.update(ready=True, spawn=[float(v) for v in st.position], start_yaw=float(st.yaw),
                        ready_wall=time.time())
            write_session(info)
            print(f"[sim_app] ready: spawn={info['spawn']} after {time.time() - wall0:.1f} s wall", flush=True)
        if t - last_gt >= 1 / 30:
            last_gt = t
            pkt = gt_packet(t, st.position, st.orientation, st.velocity, session)
            for port in GT_PORTS:
                out.sendto(pkt, ("127.0.0.1", port))
        if t - last_cam >= 1 / 30:
            last_cam = t
            cam.update(st.position, st.yaw)
        try:
            msg = json.loads(cmd.recv(1024))
            if msg.get("camera") in ("follow", "top", "free"):
                cam.mode, cam.eye = msg["camera"], None
                print(f"[sim_app] camera -> {cam.mode}", flush=True)
        except (BlockingIOError, ValueError):
            pass
    print(f"[sim_app] stopping after {step} steps ({world.current_time:.1f} s sim, {time.time() - wall0:.1f} s wall)",
          flush=True)
    timeline.stop()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
