"""Bear placement priors (ADR 0012 §2).

Two halves of one contract:

* `ScenePriorSpec` - the *generative* placement distribution: where bears are put in a scene (room type
  inferred from the furniture in the room, support furniture kinds, beside / hidden / open floor). The
  abstract env samples training scenes from it (`dn_sim.tasks.search_abstract.place_objects_with_prior`)
  and sim-v2's 3D generator must adopt the same distribution (the contract; numbers in ADR 0012).
  It needs ground-truth scene semantics and is therefore SIM ONLY.

* `RuntimePrior` - what the drone may use online: a per-cell prior probability computed only from what it
  has observed itself (surface heights from its depth camera, occupancy). Cells are classified as
  unknown / floor / support surface (0.25-1.45 m high) / near a support (floor within `near_radius`) /
  tall (walls, wardrobes). Semantic labels (room type, furniture class) may only enter through
  `observed_labels`, i.e. from the drone's own perception - never from the scene generator.

Densities are expected bears per m^2 per class. Defaults are measured from 300 generated train-split
scenes under ScenePriorSpec (tools/calibrate_search_prior.py) and rounded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

# --------------------------------------------------------------------------- sim-side contract
ROOM_TYPES = ("kids_room", "bedroom", "living_room", "office", "dining", "storage", "other")


@dataclass
class ScenePriorSpec:
    """Generative bear placement distribution (training scenes; contract for sim-v2)."""
    enabled: bool = True
    # mode probabilities (renormalised)
    p_on_furniture: float = 0.45
    p_beside_furniture: float = 0.25
    p_hidden: float = 0.15          # beside furniture on the side facing a wall / other furniture (partly occluded)
    p_open_floor: float = 0.15
    # relative weight of a support of each kind (on_furniture); kinds not listed get 0.5
    support_weight: dict = field(default_factory=lambda: {
        "bed": 3.0, "sofa": 3.0, "cabinet": 1.0, "box": 1.5, "table": 1.0, "desk": 1.0, "piano": 0.5,
        "shelf": 1.5})
    # relative weight of a room by its type (applies to every mode)
    room_weight: dict = field(default_factory=lambda: {
        "kids_room": 4.0, "bedroom": 2.0, "living_room": 2.0, "office": 0.7, "dining": 0.7,
        "storage": 0.5, "other": 1.0})
    # a room with a bed is a kids room with this probability (else bedroom)
    kids_room_prob: float = 0.5
    max_support_height: float = 1.4
    hidden_max_gap: float = 0.6     # a hidden spot is within this of a wall or second piece of furniture


def room_type_from_furniture(kinds: list[str], rng: np.random.Generator, spec: ScenePriorSpec) -> str:
    """GT room type from the furniture inside (sim only)."""
    k = set(kinds)
    if "bed" in k:
        return "kids_room" if rng.random() < spec.kids_room_prob else "bedroom"
    if "sofa" in k:
        return "living_room"
    if "desk" in k:
        return "office"
    if "table" in k:
        return "dining"
    if k and k <= {"box", "cabinet", "shelf", "wardrobe"}:
        return "storage"
    return "other"


# --------------------------------------------------------------------------- onboard prior
CELL_CLASSES = ("unknown", "floor", "support", "near_support", "tall", "near_tall")


@dataclass
class RuntimePriorConfig:
    enabled: bool = True                 # False = uniform prior (ablation 'priors off')
    # bears / m^2 per observed class; measured by tools/calibrate_search_prior.py (300 flat-stage train scenes,
    # docs/results/search_v2/prior_calibration_flat.json), rounded
    density_unknown: float = 0.032       # where nothing was observed yet (mean over non-tall cells)
    density_floor: float = 0.008
    density_support: float = 0.144
    density_near_support: float = 0.050
    density_tall: float = 0.0
    density_near_tall: float = 0.013
    density_uniform: float = 0.032       # used everywhere when enabled = False
    floor_max_z: float = 0.12
    support_min_z: float = 0.25
    support_max_z: float = 1.45
    tall_min_z: float = 1.6
    near_radius: float = 0.45
    p_max: float = 0.5


class RuntimePrior:
    """Per-cell prior P(bear centre in cell) from onboard observations only."""

    def __init__(self, cfg: RuntimePriorConfig | None = None):
        self.cfg = cfg or RuntimePriorConfig()

    def classify(self, surface_z: np.ndarray, resolution: float) -> np.ndarray:
        """surface_z: (nx, ny) highest observed depth return per cell, NaN = never observed.
        Returns int8 class index into CELL_CLASSES."""
        c = self.cfg
        known = np.isfinite(surface_z)
        z = np.where(known, surface_z, 0.0)
        cls = np.zeros(surface_z.shape, dtype=np.int8)
        floor = known & (z <= c.floor_max_z)
        support = known & (z >= c.support_min_z) & (z <= c.support_max_z)
        tall = known & (z >= c.tall_min_z)
        cls[known] = 1
        cls[support] = 2
        cls[tall] = 4
        r = max(1, int(round(c.near_radius / resolution)))
        k = np.ones((2 * r + 1, 2 * r + 1), bool)
        cls[floor & ndimage.binary_dilation(tall, structure=k)] = 5
        cls[floor & ndimage.binary_dilation(support, structure=k)] = 3
        return cls

    def prior(self, surface_z: np.ndarray, resolution: float,
              observed_labels: dict | None = None) -> np.ndarray:
        """(nx, ny) float32 prior probability per cell."""
        c = self.cfg
        area = resolution * resolution
        if not c.enabled:
            return np.full(surface_z.shape, min(c.p_max, c.density_uniform * area), dtype=np.float32)
        dens = np.array([c.density_unknown, c.density_floor, c.density_support, c.density_near_support,
                         c.density_tall, c.density_near_tall], dtype=np.float32)
        p = dens[self.classify(surface_z, resolution)] * area
        if observed_labels:
            # hook for semantic perception (not in v1): {"multiplier": (nx, ny) array} from OBSERVED labels
            p = p * np.asarray(observed_labels.get("multiplier", 1.0), dtype=np.float32)
        return np.clip(p, 1e-6, c.p_max).astype(np.float32)
