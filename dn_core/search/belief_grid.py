"""Probabilistic bear belief grid (ADR 0012 §1).

Per cell of the fixed take-off window (same grid as the coverage map, 0.2 m): the probability that a bear
centre lies in that cell. Stored as an accumulated log-likelihood ratio `llr` on top of a prior that is
recomputed from onboard observations (`RuntimePrior`), so the prior can sharpen as geometry is observed
without losing the evidence:

    P(bear in c | data) = sigmoid(logit(prior(c)) + llr(c))

Evidence per detector frame (the depth frame taken with the image, applied when the detection arrives,
i.e. after the detector latency):
  * miss  - every surface cell hit by a depth return inside the RGB frustum and not near a detection gets
            llr += log(1 - p_d(dist, off_axis, visible=1)). A miss at 4 m (p_d ~ 0.25) lowers the belief
            little, a miss at 1.5 m (p_d ~ 0.9) a lot. One update per cell per frame (max p_d over rays).
  * hit   - each target-class detection raises cells around its 3D estimate (Gaussian, sigma from range)
            by log(1 + p_d * g / p_fp_cell), capped at `det_llr_cap` (frames are correlated, YOLO false
            positives repeat; the cap keeps one frame from saturating the cell).
  * found - cells around confirmed hypotheses are cleared (that bear is accounted for).

Pure numpy, no ground truth anywhere: usable onboard. `mode="coverage"` turns the planning map into the old
binary 'not yet seen' map (ablation: belief vs binary coverage).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints, Detection
from dn_core.search.detection_model import DetectionModelConfig, LogisticDetectionModel
from dn_core.search.priors import RuntimePrior, RuntimePriorConfig


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class BeliefGridConfig:
    mode: str = "belief"                 # "belief" | "coverage" (ablation: binary unseen map)
    target_class: str = "teddy_bear"
    detector: DetectionModelConfig = field(default_factory=DetectionModelConfig)
    prior: RuntimePriorConfig = field(default_factory=RuntimePriorConfig)
    det_llr_cap: float = 3.0
    det_sigma_base: float = 0.10
    det_sigma_per_m: float = 0.04
    det_exclusion_radius: float = 0.45   # no miss update this close to a detection in the same frame
    found_clear_radius: float = 0.5
    llr_min: float = -12.0
    llr_max: float = 12.0
    max_surface_z: float = 3.5           # ignore returns above this (ceiling)
    coverage_seen_range: float = 3.5     # coverage mode: same range rule as CoverageMap


class BeliefGrid:
    def __init__(self, spec: GridSpec, cfg: BeliefGridConfig | None = None):
        self.cfg = cfg or BeliefGridConfig()
        self.spec = spec
        self.model = LogisticDetectionModel(self.cfg.detector)
        self.prior_model = RuntimePrior(self.cfg.prior)
        self.llr = np.zeros(spec.shape, dtype=np.float32)
        self.surface_z = np.full(spec.shape, np.nan, dtype=np.float32)
        self.seen = np.zeros(spec.shape, dtype=bool)          # inside RGB frustum + seen range at least once
        self._prior: np.ndarray | None = None
        self.n_frames = 0

    # ------------------------------------------------------------------ update
    def update(self, depth: DepthPoints | None, cam_pos: np.ndarray, cam_rot: np.ndarray,
               detections: list[Detection]) -> None:
        """Fuse one detector frame (detections + the depth frame captured with the image).
        cam_rot: RGB camera rotation (camera->world, x forward) at exposure time."""
        c = self.cfg
        cam_pos = np.asarray(cam_pos, dtype=float)
        dets = [d for d in detections if d.class_name == c.target_class and d.position is not None]
        n_frustum = 1
        if depth is not None and len(depth.points):
            pts = depth.points[depth.hit]
            pts = pts[pts[:, 2] <= c.max_surface_z]
            if len(pts):
                ij = self.spec.world_to_cell(pts[:, :2])
                inb = self.spec.in_bounds(ij)
                ij, pts = ij[inb], pts[inb]
                lin = ij[:, 0] * self.spec.shape[1] + ij[:, 1]
                flat_z = self.surface_z.reshape(-1)
                cur = np.where(np.isnan(flat_z[lin]), -np.inf, flat_z[lin])
                upd = np.full(flat_z.shape, -np.inf, dtype=np.float32)
                np.maximum.at(upd, lin, pts[:, 2].astype(np.float32))
                changed = np.unique(lin[pts[:, 2] > cur])
                if len(changed):
                    flat_z[changed] = np.fmax(np.nan_to_num(flat_z[changed], nan=-np.inf), upd[changed])
                    self._prior = None
                rel = (pts - cam_pos) @ cam_rot
                ok, dist, off = self.model.frustum(rel)
                if ok.any():
                    pd = self.model.p_detect(dist[ok], off[ok], 1.0)
                    lin_ok = lin[ok]
                    seen_ok = dist[ok] <= c.coverage_seen_range
                    self.seen.reshape(-1)[lin_ok[seen_ok]] = True
                    best = np.zeros(flat_z.shape, dtype=np.float64)
                    np.maximum.at(best, lin_ok, pd)
                    cells = np.unique(lin_ok)
                    n_frustum = len(cells)
                    if dets:
                        xy = self.spec.cell_to_world(np.stack([cells // self.spec.shape[1],
                                                               cells % self.spec.shape[1]], -1))
                        keep = np.ones(len(cells), dtype=bool)
                        for d in dets:
                            keep &= np.hypot(xy[:, 0] - d.position[0], xy[:, 1] - d.position[1]) \
                                > c.det_exclusion_radius
                        cells = cells[keep]
                    flat_llr = self.llr.reshape(-1)
                    flat_llr[cells] += np.log(np.maximum(1.0 - best[cells], 1e-6)).astype(np.float32)
        for d in dets:
            self._apply_detection(d, cam_pos, cam_rot, n_frustum)
        np.clip(self.llr, c.llr_min, c.llr_max, out=self.llr)
        self.n_frames += 1

    def _apply_detection(self, det: Detection, cam_pos, cam_rot, n_frustum: int):
        c = self.cfg
        p = np.asarray(det.position, dtype=float)
        rel = (p - cam_pos) @ cam_rot
        _, dist, off = self.model.frustum(rel[None])
        pd = float(self.model.p_detect(dist, off, 1.0)[0])
        pd = max(pd, 0.05)
        sigma = c.det_sigma_base + c.det_sigma_per_m * float(dist[0])
        r = 2.5 * sigma + self.spec.resolution
        i0, j0 = self.spec.world_to_cell(p[:2] - r)
        i1, j1 = self.spec.world_to_cell(p[:2] + r)
        i0, j0 = max(0, i0), max(0, j0)
        i1, j1 = min(self.spec.shape[0] - 1, i1), min(self.spec.shape[1] - 1, j1)
        if i1 < i0 or j1 < j0:
            return
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        xy = self.spec.cell_to_world(np.stack([ii, jj], -1))
        g = np.exp(-0.5 * ((xy[..., 0] - p[0]) ** 2 + (xy[..., 1] - p[1]) ** 2) / sigma ** 2)
        p_fp_cell = max(self.model.fp_rate, 1e-4) / max(1, n_frustum)
        conf = float(np.clip(det.confidence, 0.05, 1.0))
        llr = np.minimum(c.det_llr_cap, np.log1p(pd * conf * g / p_fp_cell))
        self.llr[i0:i1 + 1, j0:j1 + 1] += llr.astype(np.float32)

    def mark_found(self, positions) -> None:
        """Clear the belief around confirmed objects (they are found; do not search there again)."""
        c = self.cfg
        for p in positions:
            p = np.asarray(p, dtype=float)
            r = c.found_clear_radius
            i0, j0 = np.maximum(self.spec.world_to_cell(p[:2] - r), 0)
            i1, j1 = np.minimum(self.spec.world_to_cell(p[:2] + r), np.array(self.spec.shape) - 1)
            if i1 < i0 or j1 < j0:
                continue
            ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
            xy = self.spec.cell_to_world(np.stack([ii, jj], -1))
            m = np.hypot(xy[..., 0] - p[0], xy[..., 1] - p[1]) <= r
            self.llr[i0:i1 + 1, j0:j1 + 1][m] = c.llr_min

    # ------------------------------------------------------------------ queries
    def prior(self) -> np.ndarray:
        if self._prior is None:
            self._prior = self.prior_model.prior(self.surface_z, self.spec.resolution)
        return self._prior

    def posterior(self) -> np.ndarray:
        """P(bear centre in cell) (nx, ny) float32."""
        return _sigmoid(_logit(self.prior()) + self.llr).astype(np.float32)

    def planning_map(self) -> np.ndarray:
        """What planners and the scorer see. belief mode: the posterior. coverage mode (ablation): a uniform
        prior on cells not yet seen by the RGB camera, zero elsewhere (the old binary coverage idea)."""
        if self.cfg.mode == "coverage":
            area = self.spec.resolution ** 2
            p = min(self.cfg.prior.p_max, self.cfg.prior.density_uniform * area)
            return np.where(self.seen, 0.0, p).astype(np.float32)
        return self.posterior()

    def expected_mass(self) -> float:
        return float(self.planning_map().sum())

    def view_gain(self, xys: np.ndarray, yaws: np.ndarray, occ_blocked: np.ndarray, occ_spec: GridSpec,
                  cruise_z: float, *, n_rays: int = 15, step: float | None = None,
                  confirm_range: float = 2.5, pmap: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Expected number of bears detected (and detected within `confirm_range`, i.e. confirmable) from
        each (position, yaw): sum over visible cells of P(bear) * p_d. 2D ray fan over the RGB hfov stopped
        by occupied cells (unknown = transparent, optimistic), vertical FOV from the cell's observed
        surface height (unknown = floor). Integrates with the polar area element, so no double counting.
        Returns two (P, Y) arrays."""
        c = self.cfg
        m = self.model
        xys = np.atleast_2d(np.asarray(xys, dtype=float))[:, :2]
        yaws = np.atleast_1d(np.asarray(yaws, dtype=float))
        P, Y = len(xys), len(yaws)
        pm = self.planning_map() if pmap is None else pmap
        half = math.radians(c.detector.hfov_deg) / 2
        rel = np.linspace(-half, half, n_rays)
        dth = 2 * half / max(1, n_rays - 1)
        step = step or 0.5 * self.spec.resolution
        ts = np.arange(0.3, c.detector.max_range + 1e-9, step)
        ang = (yaws[:, None] + rel[None, :]).reshape(-1)
        dirs = np.stack([np.cos(ang), np.sin(ang)], -1)
        pts = xys[:, None, None, :] + dirs[None, :, None, :] * ts[None, None, :, None]   # (P, YR, S, 2)
        oij = occ_spec.world_to_cell(pts)
        oin = occ_spec.in_bounds(oij)
        oc = occ_spec.clip(oij)
        solid = occ_blocked[oc[..., 0], oc[..., 1]] | ~oin
        visible = (np.cumsum(solid, axis=-1) - solid) == 0
        bij = self.spec.world_to_cell(pts)
        bin_ = self.spec.in_bounds(bij) & visible
        bc = self.spec.clip(bij)
        p_cell = np.where(bin_, pm[bc[..., 0], bc[..., 1]], 0.0)
        z = self.surface_z[bc[..., 0], bc[..., 1]]
        z = np.where(np.isfinite(z), z, 0.0) + 0.15          # bear centre ~0.15 m above its surface
        dz = cruise_z - z
        t = ts[None, None, :]
        dep = np.arctan2(dz, t)                               # depression angle to the cell
        pitch = math.radians(-c.detector.mount_pitch_deg)
        hv = math.radians(c.detector.vfov_deg) / 2
        off_v = np.abs(dep - pitch) / hv
        off_h = np.abs(np.tile(rel, Y))[None, :, None] / half
        in_v = off_v <= 1.0
        dist3 = np.hypot(t, dz)
        pd = m.p_detect(dist3, np.maximum(off_v, off_h), 1.0) * in_v
        dA = t * dth * step / (self.spec.resolution ** 2)    # cells per sample
        w = p_cell * pd * dA
        g_all = w.sum(-1).reshape(P, Y, n_rays).sum(-1)
        g_conf = (w * (dist3 <= confirm_range)).sum(-1).reshape(P, Y, n_rays).sum(-1)
        return g_all, g_conf
