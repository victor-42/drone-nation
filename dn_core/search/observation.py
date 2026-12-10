"""Search-v2 observation: egocentric map planes + candidate tokens + global features (ADR 0012 §3).

This is the ONE definition of what the search scorer sees, used by the abstract env, the training code,
the ONNX runtime and (later) the demo autonomy / real drone. Everything here is computed from onboard data
only: the world model (occupancy, coverage, object hypotheses), the belief grid, the candidate list from
`CandidateGenerator`, pose and mission time. `tests/test_search_v2.py` replays an episode's sensor messages
into a fresh onboard world model and checks the observation matches the env's (atol 1e-5).

Map planes (C, M, M) in the heading frame (row = forward, col = left), centred on the drone, sampled
nearest-neighbour from 0.4 m blocks of the take-off window maps:
  0 planning map mass (expected bears per block x 10, clipped to 1)   3 known free fraction
  1 RGB-seen fraction                                                 4 frontier present
  2 occupied fraction                                                 5 inside the take-off window
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from dn_core.geometry import angle_diff
from dn_core.grid import GridSpec

MAP_CHANNELS = ("belief", "seen", "occupied", "known_free", "frontier", "in_window")
TOKEN_FEATURES = (
    "map_v", "map_u", "dist_euclid", "path_cost", "travel_time", "p_fail", "expected_time",
    "belief_gain", "belief_gain_confirm", "coverage_gain", "yaw_change_sin", "yaw_change_cos", "confidence",
    "is_frontier", "is_nbv", "is_verify", "is_fallback", "local_unknown_frac", "local_seen_frac",
    "local_belief", "gain_per_time",
)
GLOBAL_FEATURES = ("time_frac", "n_confirmed_scaled", "known_area", "seen_area", "n_candidates_frac",
                   "n_unresolved_scaled", "belief_mass", "time_left_scaled")


@dataclass(frozen=True)
class SearchV2Schema:
    name: str = "search_v2"
    version: int = 1
    max_candidates: int = 32
    map_size: int = 64
    map_resolution: float = 0.4
    map_channels: int = len(MAP_CHANNELS)
    token_dim: int = len(TOKEN_FEATURES)
    global_dim: int = len(GLOBAL_FEATURES)
    planning_map_mode: str = "belief"     # belief | coverage  (changes the meaning of channel 0 and gains)
    prior_enabled: bool = True             # runtime placement prior on / off (changes channel 0)

    def as_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]


def schema_from_dict(d: dict) -> SearchV2Schema:
    return SearchV2Schema(**d)


@dataclass
class NavModelConfig:
    """Local-nav execution model: travel time and stuck/abort risk of a leg (ADR 0012 §3).
    Calibrated from the latest local-nav evaluation (docs/STATUS.md phase 3; PC
    ~/dn_runs/avo_eval/eval_main_aos7env.json, AOS-7 envelope, test split, 1.5-5 m legs):
    success 0.816 static / 0.766 dynamic per leg -> ~0.20 fail per 3.25 m mean leg;
    policy speed 1.37 m/s (X500 eval), VFH+ 1.11 m/s -> 1.25 m/s."""
    speed: float = 1.25
    yaw_rate: float = 1.5
    p_fail_ref: float = 0.20
    ref_leg_m: float = 3.25
    recovery_s: float = 3.0
    dwell_s: float = 0.5

    def p_fail(self, path_m):
        path_m = np.maximum(np.asarray(path_m, dtype=float), 0.0)
        return 1.0 - (1.0 - self.p_fail_ref) ** (path_m / self.ref_leg_m)

    def travel_time(self, path_m, dyaw):
        return np.asarray(path_m, dtype=float) / self.speed + np.abs(dyaw) / self.yaw_rate * 0.3 + self.dwell_s


def _block_mean(a: np.ndarray, f: int) -> np.ndarray:
    nx, ny = a.shape
    px, py = (-nx) % f, (-ny) % f
    if px or py:
        a = np.pad(a, ((0, px), (0, py)))
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).mean(axis=(1, 3))


def coarse_planes(planning_map: np.ndarray, seen: np.ndarray, cov_spec: GridSpec, occ_state: dict,
                  occ_spec: GridSpec, resolution: float) -> tuple[np.ndarray, GridSpec]:
    """Aggregate the take-off-window maps into blocks of `resolution` metres. Returns (C-1, X, Y) + spec."""
    fc = int(round(resolution / cov_spec.resolution))
    fo = int(round(resolution / occ_spec.resolution))
    belief = _block_mean(planning_map.astype(np.float64), fc) * fc * fc
    seen_c = _block_mean(seen.astype(np.float64), fc)
    occ = _block_mean(occ_state["occupied"].astype(np.float64), fo)
    free = _block_mean(occ_state["known_free"].astype(np.float64), fo)
    fr = _block_mean(occ_state["frontier"].astype(np.float64), fo) > 0
    X = min(belief.shape[0], occ.shape[0])
    Y = min(belief.shape[1], occ.shape[1])
    planes = np.stack([np.clip(belief[:X, :Y] * 10.0, 0, 1), seen_c[:X, :Y], occ[:X, :Y], free[:X, :Y],
                       fr[:X, :Y].astype(np.float64)])
    spec = GridSpec(cov_spec.origin, resolution, (X, Y))
    return planes.astype(np.float32), spec


def egocentric_crop(planes: np.ndarray, spec: GridSpec, position, yaw: float, M: int) -> np.ndarray:
    """(C, X, Y) world-aligned blocks -> (C+1, M, M) heading-frame crop (row = forward, col = left)."""
    res = spec.resolution
    k = (np.arange(M) - M / 2 + 0.5) * res
    fx, ly = np.meshgrid(k, k, indexing="ij")                   # forward, left offsets
    c, s = math.cos(yaw), math.sin(yaw)
    wx = position[0] + c * fx - s * ly
    wy = position[1] + s * fx + c * ly
    ij = spec.world_to_cell(np.stack([wx, wy], -1))
    inb = spec.in_bounds(ij)
    cl = spec.clip(ij)
    out = planes[:, cl[..., 0], cl[..., 1]] * inb[None]
    return np.concatenate([out, inb[None].astype(np.float32)]).astype(np.float32)


def _window_mean(a: np.ndarray, spec: GridSpec, xy, radius: float) -> float:
    ij = spec.world_to_cell(np.asarray(xy[:2], dtype=float))
    r = int(radius / spec.resolution)
    w = a[max(0, ij[0] - r):ij[0] + r + 1, max(0, ij[1] - r):ij[1] + r + 1]
    return float(w.mean()) if w.size else 0.0


def _window_sum(a: np.ndarray, spec: GridSpec, xy, radius: float) -> float:
    ij = spec.world_to_cell(np.asarray(xy[:2], dtype=float))
    r = int(radius / spec.resolution)
    w = a[max(0, ij[0] - r):ij[0] + r + 1, max(0, ij[1] - r):ij[1] + r + 1]
    return float(w.sum()) if w.size else 0.0


def _lg(x: float) -> float:
    return float(math.log1p(max(0.0, x) * 20.0) / 3.0)


def candidate_gains(cands, wm, belief, cruise_z: float) -> tuple[np.ndarray, np.ndarray]:
    """Belief gain (expected detections) and confirmable gain of each candidate at its own yaw."""
    if not cands:
        return np.zeros(0), np.zeros(0)
    xys = np.array([cd.position[:2] for cd in cands])
    blocked = wm.occ.occupied_mask()
    pm = belief.planning_map()
    g_all = np.zeros(len(cands))
    g_conf = np.zeros(len(cands))
    for i, cd in enumerate(cands):   # one yaw per candidate
        a, b = belief.view_gain(xys[i:i + 1], np.array([cd.yaw]), blocked, wm.occ.spec, cruise_z, pmap=pm)
        g_all[i], g_conf[i] = float(a[0, 0]), float(b[0, 0])
    return g_all, g_conf


class SearchObsBuilder:
    """Builds the scorer observation from onboard state. Deterministic, numpy only."""

    def __init__(self, schema: SearchV2Schema | None = None, nav: NavModelConfig | None = None,
                 time_budget: float = 300.0):
        self.schema = schema or SearchV2Schema()
        self.nav = nav or NavModelConfig()
        self.time_budget = time_budget

    def build(self, cands, wm, belief, position, yaw: float, time: float) -> dict:
        sch = self.schema
        K = sch.max_candidates
        position = np.asarray(position, dtype=float)
        occ = wm.occ
        occ_state = {"occupied": occ.occupied_mask(), "known_free": occ.known_free_mask(),
                     "frontier": occ.frontier_mask()}
        pm = belief.planning_map()
        planes, cspec = coarse_planes(pm, wm.coverage.seen, wm.coverage.spec, occ_state, occ.spec,
                                      sch.map_resolution)
        mp = egocentric_crop(planes, cspec, position, yaw, sch.map_size)
        n = min(len(cands), K)
        cands = cands[:n]
        g_all, g_conf = candidate_gains(cands, wm, belief, wm.envelope.cruise_z)
        tokens = np.zeros((K, sch.token_dim), dtype=np.float32)
        mask = np.zeros(K, dtype=bool)
        known = occ.known_mask()
        c, s = math.cos(yaw), math.sin(yaw)
        half = sch.map_resolution * sch.map_size / 2
        for i, cd in enumerate(cands):
            d = cd.position[:2] - position[:2]
            fx, ly = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            de = float(np.hypot(*d))
            dyaw = float(angle_diff(cd.yaw, yaw))
            tt = float(self.nav.travel_time(cd.path_cost, dyaw))
            pf = float(self.nav.p_fail(cd.path_cost))
            et = tt + pf * self.nav.recovery_s
            tokens[i] = [
                float(np.clip(fx / half, -1.05, 1.05)), float(np.clip(ly / half, -1.05, 1.05)),
                de / 10.0, cd.path_cost / 10.0, tt / 20.0, pf, et / 20.0,
                _lg(g_all[i]), _lg(g_conf[i]), cd.gain / 100.0, math.sin(dyaw), math.cos(dyaw), cd.confidence,
                cd.kind == "frontier", cd.kind == "nbv", cd.kind == "verify", cd.kind == "fallback",
                1.0 - _window_mean(known, occ.spec, cd.position, 2.0),
                _window_mean(wm.coverage.seen, wm.coverage.spec, cd.position, 2.0),
                _lg(_window_sum(pm, belief.spec, cd.position, 1.5)),
                _lg(g_all[i] / (1.0 + et) * 10.0),
            ]
            mask[i] = True
        res2 = wm.coverage.spec.resolution ** 2
        glob = np.array([
            time / self.time_budget,
            len(wm.belief.confirmed()) / 10.0,
            occ.known_area() / 200.0,
            float(wm.coverage.seen.sum()) * res2 / 200.0,
            n / K,
            len(wm.belief.unresolved()) / 10.0,
            _lg(float(pm.sum()) / 10.0),
            max(0.0, self.time_budget - time) / 300.0,
        ], dtype=np.float32)
        return {"map": mp, "tokens": tokens, "mask": mask, "global": glob,
                "belief_gain": g_all.astype(np.float32), "belief_gain_confirm": g_conf.astype(np.float32)}


OBS_KEYS = ("map", "tokens", "mask", "global")
