"""GPU-free simulator backend of the demo: PX4 SITL v1.14 with its built-in SIH physics (sihsim_quadx)
instead of Isaac Sim + Pegasus. Same contract as dn_demo.sim_app: writes the session file once the vehicle
rests on the ground and streams ground truth (scene frame, ENU/FLU) to the GT ports, so the simulated
depth node, the autonomy nodes, the web dashboard and the desktop GCS work unchanged.

Limits (documented in docs/GCS.md): no rendering, no collisions with the generated scene (SIH only knows
the ground plane), quadrotor dynamics of PX4's SIH model, not the X500. Use it for GCS/link/autonomy-UI
work when the GPU is busy or unavailable; flight-physics questions need the Isaac backend.

    python -m dn_demo.sih_app --seed 3 --instance 2        # usually: dn_demo.launch --sim sih --instance 2
"""
from __future__ import annotations

import argparse
import math
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dn_demo.session import GT_PORTS, demo_dir, gt_packet, write_session

# NED <-> ENU (swap x/y, negate z) and FRD <-> FLU (negate y/z); both are their own inverse
NED_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FRD_FLU = np.diag([1.0, -1.0, -1.0])
EARTH_R = 6378137.0


def ned_to_enu_state(q_ned_wxyz, v_ned) -> tuple[np.ndarray, np.ndarray]:
    """PX4 attitude (body FRD in NED, quaternion w,x,y,z) and NED velocity -> (quat w,x,y,z of body FLU in
    ENU, ENU velocity)."""
    w, x, y, z = q_ned_wxyz
    r = NED_ENU @ Rotation.from_quat([x, y, z, w]).as_matrix() @ FRD_FLU
    qx, qy, qz, qw = Rotation.from_matrix(r).as_quat()
    return np.array([qw, qx, qy, qz]), NED_ENU @ np.asarray(v_ned, dtype=float)


def geo_to_local_enu(lat, lon, alt, lat0, lon0, alt0) -> np.ndarray:
    """Flat-earth offset (m, ENU) of (lat, lon, alt) from the home point; fine for a few hundred metres."""
    north = math.radians(lat - lat0) * EARTH_R
    east = math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0))
    return np.array([east, north, alt - alt0])


SIH_POST_PARAMS = {
    # Height from SIH's exact downward range sensor. Measured on the PC (PX4 v1.14.3 SIH): with the default
    # baro height EKF2 reported a 1.2 m climb while the true climb was 0.75 m and some take-offs never
    # left the ground; GPS height jumped +-0.5 m. Range height flew the scripted checks best.
    "EKF2_HGT_REF": 2,
    "EKF2_RNG_CTRL": 2,
    # SIH corrupts its IMU with large white noise (simulator_sih/sih.cpp: accel std 0.5/1.7/1.4 m/s^2, gyro
    # 0.14/0.07/0.03 rad/s) while EKF2's defaults assume 0.35 m/s^2 / 0.015 rad/s, and its GPS velocity is
    # good (std <= 0.16 m/s, sensor_gps_sim). Matching the EKF noise model cut the horizontal position jitter
    # at rest from 0.12/0.23 m to 0.05/0.04 m std (N/E) and the velocity jitter from 0.14/0.32 to 0.06/0.12 m/s.
    "EKF2_ACC_NOISE": 1.0,
    "EKF2_GYR_NOISE": 0.1,
    "EKF2_GPS_V_NOISE": 0.1,
}
SIH_EV_PARAMS = {
    # EXPERIMENTAL (--ev): EKF2 on external vision odometry (SIH ground truth sent as MAVLink ODOMETRY,
    # like VIO/mocap). Not working yet: PX4 refuses to arm ("vertical velocity unstable").
    "EKF2_EV_CTRL": 11,
    "EKF2_HGT_REF": 3,
    "EKF2_GPS_CTRL": 0,
    "EKF2_BARO_CTRL": 0,
    "EKF2_RNG_CTRL": 0,
    "EKF2_MAG_TYPE": 5,
    "EKF2_EV_DELAY": 0,
    "COM_ARM_WO_GPS": 1,
}
EV_NOISE_M = 0.01             # white noise added to the vision position (m)


def ev_odometry_fields(m, home, rng) -> dict:
    """MAVLink ODOMETRY (LOCAL_NED pose + velocity) from a HIL_STATE_QUATERNION message, relative to home."""
    lat, lon, alt = m.lat * 1e-7, m.lon * 1e-7, m.alt * 1e-3
    p = geo_to_local_enu(lat, lon, alt, *home)
    n = rng.normal(0.0, EV_NOISE_M, 3)
    # upper-triangular 6x6 covariances, diagonal at 0, 6, 11, 15, 18, 20 (zeros would read as "exact")
    pose_cov = [0.0] * 21
    vel_cov = [0.0] * 21
    for i, var in zip((0, 6, 11, 15, 18, 20), (1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3)):
        pose_cov[i] = var
    for i, var in zip((0, 6, 11, 15, 18, 20), (1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2)):
        vel_cov[i] = var
    return dict(time_usec=int(m.time_usec), frame_id=1, child_frame_id=1,       # MAV_FRAME_LOCAL_NED
                x=float(p[1] + n[0]), y=float(p[0] + n[1]), z=float(-p[2] + n[2]),
                q=[float(v) for v in m.attitude_quaternion],
                vx=m.vx * 0.01, vy=m.vy * 0.01, vz=m.vz * 0.01,
                rollspeed=float(m.rollspeed), pitchspeed=float(m.pitchspeed), yawspeed=float(m.yawspeed),
                pose_covariance=pose_cov, velocity_covariance=vel_cov, reset_counter=0,
                estimator_type=3, quality=100)                                    # MAV_ESTIMATOR_TYPE_VIO


def px4_command(instance: int, workdir: Path, ev: bool = False) -> tuple[list[str], dict]:
    import shutil

    root = Path(os.environ.get("PX4_ROOT", Path.home() / "dn_stack" / "PX4-Autopilot"))
    build = root / "build" / "px4_sitl_default"
    etc = workdir / "px4_etc"                     # private copy (700 kB) with our airframe .post hook
    if not etc.exists() and (build / "etc").is_dir():
        shutil.copytree(build / "etc", etc, symlinks=True)
    post = etc / "init.d-posix" / "airframes" / "10040_sihsim_quadx.post"
    if post.parent.is_dir():
        post.write_text("".join(f"param set {k} {v}\n" for k, v in (SIH_EV_PARAMS if ev else SIH_POST_PARAMS).items()))
    cmd = [str(build / "bin" / "px4"), str(etc), "-s", "etc/init.d-posix/rcS", "-i", str(instance),
           "-w", str(workdir), "-d"]
    env = dict(os.environ)
    env.update(PX4_SIM_MODEL="sihsim_quadx", PX4_SYS_AUTOSTART="10040", PX4_SIMULATOR="sihsim",
               PX4_UXRCE_DDS_PORT=str(8888 + instance))
    return cmd, env


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--split", default=None)
    ap.add_argument("--instance", type=int, default=0, help="PX4 SITL instance (ports 18570+i, 8888+i)")
    ap.add_argument("--ev", action="store_true", help="EXPERIMENTAL: EKF2 on vision odometry from ground truth")
    args = ap.parse_args(argv)

    os.environ.setdefault("MAVLINK20", "1")          # ODOMETRY is a MAVLink 2 message
    from pymavlink import mavutil

    from dn_sim.scenes.indoor import IndoorSceneGenerator
    from dn_sim.scenes.spawn import takeoff_position

    scene = IndoorSceneGenerator().generate(args.seed, args.split)
    spawn_xy = takeoff_position(scene)
    session = f"{scene.seed}-{scene.split}-{int(time.time())}"
    info = {"session": session, "seed": scene.seed, "split": scene.split, "vehicle": "sih_quadx",
            "backend": "sih", "instance": args.instance, "pid": os.getpid(), "started": time.time(),
            "ready": False}
    write_session(info)

    workdir = Path(tempfile.mkdtemp(prefix=f"sih{args.instance}_", dir=demo_dir()))
    cmd, env = px4_command(args.instance, workdir, ev=args.ev)
    log = open(workdir / "px4.log", "w")
    px4 = subprocess.Popen(cmd, env=env, cwd=str(workdir), stdout=log, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL)
    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    # SIH streams the TRUE state as HIL_STATE_QUATERNION to udp 19410+i (px4-rc.mavlink)
    gt_in = mavutil.mavlink_connection(f"udpin:127.0.0.1:{19410 + args.instance}", source_system=250,
                                        dialect="common")
    # vision odometry into PX4's onboard API link (udp 14580+i), as the companion computer would send it
    ev_out = mavutil.mavlink_connection(f"udpout:127.0.0.1:{14580 + args.instance}",
                                        source_system=args.instance + 1, source_component=197, dialect="common")
    rng = np.random.default_rng(args.seed)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"[sih_app] scene seed={scene.seed} split={scene.split} instance={args.instance} spawn_xy="
          f"{spawn_xy.tolist()} px4 log={workdir / 'px4.log'}", flush=True)
    home = None
    t0 = time.time()
    try:
        while not stop["flag"]:
            if px4.poll() is not None:
                print(f"[sih_app] PX4 exited with {px4.returncode}, see {workdir / 'px4.log'}", flush=True)
                return 1
            m = gt_in.recv_match(type="HIL_STATE_QUATERNION", blocking=True, timeout=0.5)
            if m is None:
                continue
            lat, lon, alt = m.lat * 1e-7, m.lon * 1e-7, m.alt * 1e-3
            if home is None:
                home = (lat, lon, alt)
            if args.ev:
                ev_out.mav.odometry_send(**ev_odometry_fields(m, home, rng))
            p = geo_to_local_enu(lat, lon, alt, *home)
            q, v = ned_to_enu_state(m.attitude_quaternion, (m.vx * 0.01, m.vy * 0.01, m.vz * 0.01))
            pos = np.array([spawn_xy[0] + p[0], spawn_xy[1] + p[1], max(0.0, p[2])])
            t = time.time() - t0
            if not info["ready"] and t >= 3.0:
                yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                info.update(ready=True, spawn=[float(spawn_xy[0]), float(spawn_xy[1]), 0.0], start_yaw=yaw,
                            ready_wall=time.time())
                write_session(info)
                print(f"[sih_app] ready: spawn={info['spawn']} after {t:.1f} s wall", flush=True)
            pkt = gt_packet(t, pos, q, v, session)
            for port in GT_PORTS:
                out.sendto(pkt, ("127.0.0.1", port))
    finally:
        px4.terminate()
        try:
            px4.wait(5)
        except subprocess.TimeoutExpired:
            px4.kill()
        print("[sih_app] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
