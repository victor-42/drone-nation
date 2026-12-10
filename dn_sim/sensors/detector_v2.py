"""Rendered-visibility detector (sim-v2, ADR 0013). Detection itself stays EMULATED (ADR 0008/0010).

1. `FrameRenderer` renders low-resolution depth + instance ids (default 80 x 60 px, the emulated RGB detector
   camera: 69 x 42 deg, pitched -15 deg) by marching rays through the scene's voxel world (torch; CPU or GPU,
   batched over cameras). Bears and look-alikes are spheres (radius = size / 2), intersected analytically.
2. Per object: `unoccluded` = pixels the object would cover with nothing in front, `visible` = pixels where it
   is the first surface -> visible_fraction = visible / unoccluded (sub-pixel objects: 1 or 0 by the centre ray).
3. `VisibilityDetectionModel` implements the search-v2 `DetectionModel` protocol (ADR 0012 §2:
   p_detect(dist, off_axis, visible_fraction), fp_rate, latency) with the same logistic form and defaults
   as `LogisticDetectionModel` on branch search-v2 (recall 0.95 near, halves at 3.5 m, edge penalty 0.3,
   visibility floor 0.5) plus a hard minimum visible fraction (a bear with < 10 % visible pixels is missed).
4. `RenderedDetector.detect(...)` returns `Detection` messages (with `visible_fraction`): true positives by
   p_detect, false positives from look-alikes (cushions, plush toys: their own p_detect x a confusion
   rate) and background (Poisson fp_rate per frame), whole-frame dropouts (WiFi link to the remote
   detector), 3D position noise growing with range. Latency: detections carry the exposure stamp; they
   arrive `latency` (0.3 s, remote detector assumption) later - the consumer applies the delay.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from dn_core.interfaces import Detection
from dn_core.voxel_world import torch_solid
from dn_sim.sensors.depth import camera_rotation


@dataclass
class DetectionModelV2Config:
    recall_near: float = 0.95
    range_half: float = 3.5
    range_softness: float = 0.5
    edge_penalty: float = 0.3
    max_range: float = 5.0
    visibility_floor: float = 0.5
    min_visible_fraction: float = 0.1
    fp_rate: float = 0.02                 # background false positives per frame
    latency: float = 0.3


class VisibilityDetectionModel:
    """DetectionModel (ADR 0012): p_detect(dist, off_axis, visible_fraction), fp_rate, latency."""

    def __init__(self, cfg: DetectionModelV2Config | None = None):
        self.cfg = cfg or DetectionModelV2Config()
        c = self.cfg
        self.fp_rate = c.fp_rate
        self.latency = c.latency
        self._norm = 1.0 / (1.0 + math.exp((0.0 - c.range_half) / c.range_softness))

    def p_detect(self, dist, off_axis, visible_fraction=1.0) -> np.ndarray:
        c = self.cfg
        dist = np.asarray(dist, dtype=float)
        vf = np.clip(np.asarray(visible_fraction, dtype=float), 0.0, 1.0)
        p_range = 1.0 / (1.0 + np.exp((dist - c.range_half) / c.range_softness)) / self._norm
        p_edge = 1.0 - (1.0 - c.edge_penalty) * np.clip(off_axis, 0.0, 1.0)
        vis = c.visibility_floor + (1.0 - c.visibility_floor) * vf
        p = c.recall_near * p_range * p_edge * vis
        p = np.where((dist <= c.max_range) & (vf >= c.min_visible_fraction) & (vf > 0), p, 0.0)
        return np.clip(p, 0.0, 1.0)


@dataclass
class RenderConfig:
    width: int = 80
    height: int = 60
    hfov_deg: float = 69.0
    vfov_deg: float = 42.0
    mount_pitch_deg: float = -15.0
    max_range: float = 5.0
    step: float = 0.025


@dataclass
class RenderedDetectorConfig:
    render: RenderConfig = field(default_factory=RenderConfig)
    model: DetectionModelV2Config = field(default_factory=DetectionModelV2Config)
    lookalike_confusion: dict = field(default_factory=lambda: {"plush_toy": 0.15, "cushion": 0.04})
    frame_dropout: float = 0.05           # whole frame lost (WiFi uplink to the remote detector)
    pos_sigma_base: float = 0.05
    pos_sigma_per_m: float = 0.04
    calibration_note: str = ("uncalibrated: detector parameters, confusion rates, dropout and 0.3 s latency are "
                             "assumptions until YOLO + the real WiFi link are measured (ADR 0013)")


def camera_dirs(rc: RenderConfig) -> np.ndarray:
    """(H*W, 3) unit ray directions in the camera frame (x forward, y left, z up), row-major from top-left."""
    az = (0.5 - (np.arange(rc.width) + 0.5) / rc.width) * math.radians(rc.hfov_deg)
    el = (0.5 - (np.arange(rc.height) + 0.5) / rc.height) * math.radians(rc.vfov_deg)
    A, E = np.meshgrid(az, el)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


class FrameRenderer:
    def __init__(self, scene, cfg: RenderConfig | None = None, device: str = "cpu"):
        self.cfg = cfg or RenderConfig()
        self.scene = scene
        self.dev = torch.device(device)
        vw = scene.world()
        self.bits = torch.tensor(vw.bits, device=self.dev)[None]
        self.res, self.shape = vw.spec.resolution, vw.spec.shape
        assert vw.spec.origin == (0.0, 0.0)
        self.ceiling = torch.tensor([scene.ceiling], device=self.dev, dtype=torch.float32)
        objs = list(scene.objects) + list(getattr(scene, "distractors", []))
        self.n_bears = len(scene.objects)
        self.kinds = ["teddy_bear"] * self.n_bears + [o.class_name for o in getattr(scene, "distractors", [])]
        self.sph = torch.tensor(np.array([[*o.position, o.size / 2] for o in objs]).reshape(-1, 4), device=self.dev,
                                dtype=torch.float32)
        self.dirs_cam = torch.tensor(camera_dirs(self.cfg), device=self.dev, dtype=torch.float32)
        self.ts = torch.arange(self.cfg.step, self.cfg.max_range + 1e-6, self.cfg.step, device=self.dev)
        self.oob_solid = True             # renderings from outside the flat (dollhouse view) set False
        self.refine = 0                   # bisection steps on the hit distance (pretty renders)

    def _solid(self, pts):
        return torch_solid(self.bits, torch.zeros(1, dtype=torch.long, device=self.dev), pts, self.res, self.shape,
                           self.ceiling, oob_solid=self.oob_solid)

    def render(self, cam_pos: np.ndarray, cam_rot: np.ndarray, chunk: int = 1200):
        """cam_pos (B,3), cam_rot (B,3,3) camera->world. Returns dict of numpy arrays:
        depth (B,H,W) (max_range = nothing), inst (B,H,W) (-1 none, k = object k), unoccluded (B,K),
        visible (B,K), first_t (B,K) (closest ray hit on the sphere, inf if none)."""
        P = torch.as_tensor(np.asarray(cam_pos, dtype=np.float32).reshape(-1, 3), device=self.dev)
        Rm = torch.as_tensor(np.asarray(cam_rot, dtype=np.float32).reshape(-1, 3, 3), device=self.dev)
        B = P.shape[0]
        D = torch.einsum("bij,rj->bri", Rm, self.dirs_cam)              # (B,R,3) world
        R = D.shape[1]
        tw = torch.empty(B, R, device=self.dev)
        for a in range(0, R, chunk):
            d = D[:, a:a + chunk]
            pts = P[:, None, None, :] + d[:, :, None, :] * self.ts[None, None, :, None]
            solid = self._solid(pts)
            hit = solid.any(-1)
            first = torch.argmax(solid.to(torch.int8), dim=-1)
            t_hit = self.ts[first]
            if self.refine:
                lo, hi = (t_hit - self.cfg.step).clamp_min(0.0), t_hit
                for _ in range(self.refine):
                    mid = (lo + hi) / 2
                    s = self._solid(P[:, None, :] + d * mid[..., None])
                    hi, lo = torch.where(s, mid, hi), torch.where(s, lo, mid)
                t_hit = hi
            tw[:, a:a + chunk] = torch.where(hit, t_hit, torch.full_like(t_hit, self.cfg.max_range))
        K = self.sph.shape[0]
        if K == 0:
            depth = tw
            inst = torch.full((B, R), -1, dtype=torch.long, device=self.dev)
            z = np.zeros((B, 0))
            return {"depth": depth.reshape(B, self.cfg.height, self.cfg.width).cpu().numpy(),
                    "inst": inst.reshape(B, self.cfg.height, self.cfg.width).cpu().numpy(),
                    "unoccluded": z, "visible": z, "first_t": z, "dirs": D.cpu().numpy()}
        oc = self.sph[None, None, :, :3] - P[:, None, None, :]           # (B,1,K,3)
        tc = (D[:, :, None, :] * oc).sum(-1)                              # (B,R,K)
        d2 = (oc * oc).sum(-1) - tc * tc
        r2 = self.sph[None, None, :, 3] ** 2
        disc = r2 - d2
        th = tc - torch.sqrt(disc.clamp_min(0.0))
        ok = (disc > 0) & (th > 0) & (th < self.cfg.max_range)
        ts = torch.where(ok, th, torch.full_like(th, float("inf")))
        tmin, kmin = ts.min(-1)                                           # nearest object along each ray
        front = tmin < tw
        depth = torch.where(front, tmin, tw)
        inst = torch.where(front, kmin, torch.full_like(kmin, -1))
        unocc = ok.sum(1)
        vis = torch.stack([(inst == k).sum(1) for k in range(K)], 1)
        first_t = ts.min(1).values
        H, W = self.cfg.height, self.cfg.width
        return {"depth": depth.reshape(B, H, W).cpu().numpy(), "inst": inst.reshape(B, H, W).cpu().numpy(),
                "unoccluded": unocc.cpu().numpy(), "visible": vis.cpu().numpy(), "first_t": first_t.cpu().numpy(),
                "dirs": D.cpu().numpy()}

    def visible_fraction(self, out: dict, cam_pos: np.ndarray) -> np.ndarray:
        """(B,K) visible fraction; objects smaller than a pixel use the line of sight to their centre."""
        un, vi = out["unoccluded"], out["visible"]
        frac = np.where(un > 0, vi / np.maximum(un, 1), 0.0)
        small = un == 0
        if small.any():
            vw = self.scene.world()
            sph = self.sph.cpu().numpy()
            for b, k in zip(*np.nonzero(small)):
                p = np.asarray(cam_pos).reshape(-1, 3)[b]
                if np.linalg.norm(sph[k, :3] - p) <= self.cfg.max_range:
                    frac[b, k] = float(vw.line_of_sight(p, sph[k, :3], end_tolerance=sph[k, 3], step=0.025)[0])
        return frac


class RenderedDetector:
    """Drop-in for NoisyGTDetector.detect(); occlusion from the rendered frame (visible pixel fraction)."""

    def __init__(self, cfg: RenderedDetectorConfig | None = None, device: str = "cpu"):
        self.cfg = cfg or RenderedDetectorConfig()
        self.model = VisibilityDetectionModel(self.cfg.model)
        self.device = device
        self._renderer: FrameRenderer | None = None
        self._scene_id = None
        self.last: dict | None = None

    def renderer(self, scene) -> FrameRenderer:
        if self._renderer is None or self._scene_id != id(scene):
            self._renderer = FrameRenderer(scene, self.cfg.render, self.device)
            self._scene_id = id(scene)
        return self._renderer

    def frustum(self, cam_pos, cam_rot, pts):
        rc = self.cfg.render
        rel = (np.asarray(pts, dtype=float) - cam_pos) @ cam_rot
        dist = np.linalg.norm(rel, axis=1)
        az = np.arctan2(rel[:, 1], rel[:, 0])
        el = np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1]))
        ha, hv = math.radians(rc.hfov_deg) / 2, math.radians(rc.vfov_deg) / 2
        ok = (rel[:, 0] > 0) & (np.abs(az) <= ha) & (np.abs(el) <= hv) & (dist <= rc.max_range)
        return ok, dist, np.maximum(np.abs(az) / ha, np.abs(el) / hv)

    def detect(self, scene, cam_pos, yaw: float, *, stamp: float, rng: np.random.Generator,
               found_ids: set[int] | None = None, body_rot: np.ndarray | None = None) -> list[Detection]:
        c = self.cfg
        cam_pos = np.asarray(cam_pos, dtype=float)
        rot = camera_rotation(yaw, c.render.mount_pitch_deg, body_rot)
        if rng.random() < c.frame_dropout:
            self.last = None
            return []
        r = self.renderer(scene)
        out = r.render(cam_pos[None], rot[None])
        frac = r.visible_fraction(out, cam_pos[None])[0]
        self.last = {"out": out, "visible_fraction": frac}
        dets: list[Detection] = []
        objs = list(scene.objects) + list(getattr(scene, "distractors", []))
        if objs:
            ok, dist, off = self.frustum(cam_pos, rot, np.array([o.position for o in objs]))
            for k in np.nonzero(ok | (out["unoccluded"][0] > 0))[0]:
                o = objs[k]
                p = float(self.model.p_detect(dist[k], min(off[k], 1.0), frac[k]))
                if k >= r.n_bears:
                    p *= c.lookalike_confusion.get(o.class_name, 0.05)
                if p <= 0 or rng.random() > p:
                    continue
                sigma = c.pos_sigma_base + c.pos_sigma_per_m * dist[k]
                est = o.position + rng.normal(0, sigma, size=3)
                conf = float(np.clip(p + rng.normal(0, 0.05), 0.05, 0.99)) if k < r.n_bears else \
                    float(rng.uniform(0.15, 0.6))
                dets.append(Detection(stamp=stamp, class_name="teddy_bear", confidence=conf, position=est,
                                      position_cov=np.eye(3) * sigma ** 2,
                                      source="rendered" if k < r.n_bears else f"rendered_fp_{o.class_name}",
                                      visible_fraction=float(frac[k])))
        # background false positives on a random rendered surface pixel
        for _ in range(rng.poisson(c.model.fp_rate)):
            depth = out["depth"][0].reshape(-1)
            cand = np.nonzero(depth < c.render.max_range - 1e-3)[0]
            if len(cand) == 0:
                break
            j = int(cand[rng.integers(len(cand))])
            pos = cam_pos + out["dirs"][0, j] * depth[j]
            dets.append(Detection(stamp=stamp, class_name="teddy_bear", confidence=float(rng.uniform(0.1, 0.6)),
                                  position=pos, position_cov=np.eye(3) * 0.04, source="rendered_fp_background",
                                  visible_fraction=1.0))
        return dets
