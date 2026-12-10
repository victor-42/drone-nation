"""Scenes v2: generated multi-room flats in true 3D (sim-v2, ADR 0013).

Only generated scenes (Victor's decision): no external datasets.

Layout: a corridor spine with rooms on both sides and an optional end block (1-2 rooms), 6-12 rooms,
80-200 m^2, dead ends (corridor end, single-door rooms). Doors 0.8-1.0 m wide with a lintel (2.0-2.1 m)
and a leaf that is open (against the wall), half-open (30-60 deg, protrudes into the room) or closed (a room
behind a closed door is either reachable through another door or *sealed*: no bears, starts or people).

Room types (living, kitchen, bedroom, kids room, office, bath, corridor) decide the furniture. Furniture is
made of 3D parts (legs, table tops, seats, backrests, shelf boards, wall cabinets, hanging lamps, poles), so
the drone can fly under / between them and bears can hide under tables, beds and inside shelves.
Every part is rasterised into a `VoxelWorld` (5 cm voxels); `Scene.height` is the 2.5D projection for
legacy consumers.

Bears follow the search-v2 placement prior contract (ADR 0012 §3; numbers copied from
dn_core/search/priors.py on branch search-v2: modes on furniture 0.45 / beside 0.25 / hidden 0.15 / open
floor 0.15, room-type and support weights, top <= 1.4 m, separation 1.5 m, >= 1 m from take-off). The hidden
share is split into 'hidden beside' (wall or other furniture within 0.6 m behind) and the v2 additions
'under furniture' (tables, desks, beds) and 'in shelf' (between shelf boards) - allowed by ADR 0012 once the
camera can see them; the runtime prior densities must then be re-measured (search-v2 owns that).
Look-alikes (cushions, plush toys) are placed as `Scene.distractors` for the detector's false positives.

Difficulty knobs for curricula: area, rooms, clutter (furniture count scale, 0 = empty rooms), door state
probabilities, lamps, furniture_gap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from dn_core.grid import GridSpec
from dn_core.voxel_world import VoxelWorld
from dn_sim.scenes.indoor import (
    Box,
    Door,
    DynamicActor,
    Room,
    Scene,
    SceneGenerationError,
    SceneObject,
    split_of_seed,
)

MAT_NORMAL, MAT_DARK, MAT_REFLECTIVE = 0, 1, 2
ROOM_TYPES_V2 = ("living", "kitchen", "bedroom", "kids_room", "office", "bath", "corridor")
# map to the ADR 0012 room-type keys (kitchen with a table = dining; bath / corridor = other)
PRIOR_ROOM_KEY = {"living": "living_room", "kitchen": "dining", "bedroom": "bedroom", "kids_room": "kids_room",
                  "office": "office", "bath": "other", "corridor": "other"}


# --------------------------------------------------------------------------- placement prior (ADR 0012 contract)
@dataclass
class FlatPriorSpec:
    p_on_furniture: float = 0.45
    p_beside_furniture: float = 0.25
    p_hidden: float = 0.10            # beside, wall / other piece within hidden_max_gap behind
    p_under_furniture: float = 0.03   # v2 addition (from the 0.15 hidden share)
    p_in_shelf: float = 0.02          # v2 addition (from the 0.15 hidden share)
    p_open_floor: float = 0.15
    support_weight: dict = field(default_factory=lambda: {
        "bed": 3.0, "sofa": 3.0, "cabinet": 1.0, "box": 1.5, "table": 1.0, "desk": 1.0, "piano": 0.5, "shelf": 1.5})
    room_weight: dict = field(default_factory=lambda: {
        "kids_room": 4.0, "bedroom": 2.0, "living_room": 2.0, "office": 0.7, "dining": 0.7, "storage": 0.5,
        "other": 1.0})
    max_support_height: float = 1.4
    hidden_max_gap: float = 0.6


# --------------------------------------------------------------------------- config
@dataclass
class FlatConfig:
    area: tuple[float, float] = (80.0, 200.0)          # m^2 (outer footprint)
    aspect: tuple[float, float] = (1.2, 1.9)
    rooms: tuple[int, int] = (6, 12)                   # without the corridor
    resolution: float = 0.05
    ceiling: tuple[float, float] = (2.5, 2.8)
    wall_thickness: float = 0.10
    corridor_width: tuple[float, float] = (1.1, 1.4)
    min_room_side: float = 2.2
    end_block_prob: float = 0.6
    door_width: tuple[float, float] = (0.80, 1.00)
    door_height: tuple[float, float] = (2.0, 2.1)
    extra_door_prob: float = 0.25
    p_door_closed: float = 0.12
    p_door_half: float = 0.30
    p_sealed_ok: float = 0.3          # a closed door may seal a bedroom/office/bath with this probability
    door_keepout: float = 1.0
    clutter: float = 1.0               # furniture count scale (0 = empty rooms)
    furniture_gap: tuple[float, float] = (0.70, 0.90)
    furniture_wall_margin: tuple[float, float] = (0.70, 0.90)
    lamp_prob: float = 0.6             # hanging lamp per room
    num_objects: tuple[int, int] = (3, 6)
    object_class: str = "teddy_bear"
    object_size: tuple[float, float] = (0.2, 0.45)
    object_min_separation: float = 1.5
    object_start_min_dist: float = 1.0
    num_distractors: tuple[int, int] = (2, 8)
    prior: FlatPriorSpec = field(default_factory=FlatPriorSpec)
    cruise_z: float = 1.3
    slab: tuple[float, float] = (0.95, 1.65)          # flight band at cruise height (blocking for planning)
    start_clearance: float = 0.8
    num_dynamic_actors: tuple[int, int] = (0, 0)
    max_attempts: int = 40


# --------------------------------------------------------------------------- 3D parts
@dataclass
class Part:
    x0: float
    y0: float
    x1: float
    y1: float
    z0: float
    z1: float
    kind: str
    name: str
    material: int = MAT_NORMAL
    piece: int = -1
    room: int = -1


@dataclass
class _Frame:
    """Axis-aligned local frame of a piece: u along its length, v along its depth (v = 0 at the back)."""
    ox: float
    oy: float
    u: tuple[int, int]
    v: tuple[int, int]

    def rect(self, u0, u1, v0, v1):
        xs = [self.ox + self.u[0] * a + self.v[0] * b for a in (u0, u1) for b in (v0, v1)]
        ys = [self.oy + self.u[1] * a + self.v[1] * b for a in (u0, u1) for b in (v0, v1)]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass(frozen=True)
class Kind:
    name: str
    L: tuple[float, float]
    D: tuple[float, float]
    wall: bool
    support_key: str = ""          # key into FlatPriorSpec.support_weight ("" = 0.5)
    held_out: bool = False


KINDS = {k.name: k for k in (
    Kind("bed_double", (1.4, 1.8), (1.9, 2.1), True, "bed"),
    Kind("bed_single", (0.9, 1.0), (1.9, 2.0), True, "bed"),
    Kind("bunk_bed", (0.9, 1.0), (1.9, 2.0), True, "bed", held_out=True),
    Kind("sofa", (1.6, 2.4), (0.8, 1.0), True, "sofa"),
    Kind("armchair", (0.75, 0.9), (0.75, 0.9), False, "sofa"),
    Kind("table_group", (1.0, 1.6), (0.7, 0.9), False, "table"),
    Kind("coffee_table", (0.9, 1.2), (0.5, 0.7), False, "table"),
    Kind("desk", (1.2, 1.6), (0.6, 0.75), True, "desk"),
    Kind("shelf", (0.8, 1.4), (0.3, 0.4), True, "shelf"),
    Kind("divider_shelf", (1.0, 1.6), (0.35, 0.4), False, "shelf"),
    Kind("wardrobe", (1.0, 1.8), (0.55, 0.65), True),
    Kind("cabinet", (0.6, 1.2), (0.4, 0.5), True, "cabinet"),
    Kind("nightstand", (0.4, 0.5), (0.35, 0.45), True, "cabinet"),
    Kind("tv_board", (1.2, 1.8), (0.4, 0.45), True),
    Kind("kitchen_run", (2.0, 3.5), (0.6, 0.6), True),
    Kind("fridge", (0.6, 0.7), (0.6, 0.7), True),
    Kind("tub", (1.6, 1.8), (0.7, 0.8), True),
    Kind("sink", (0.6, 0.9), (0.45, 0.5), True, "cabinet"),
    Kind("toilet", (0.4, 0.45), (0.6, 0.7), True),
    Kind("floor_lamp", (0.35, 0.4), (0.35, 0.4), False),
    Kind("plant", (0.4, 0.6), (0.4, 0.6), False),
    Kind("toy_box", (0.5, 0.7), (0.35, 0.45), False, "box"),
    Kind("shoe_cabinet", (0.8, 1.2), (0.3, 0.35), True, "cabinet"),
    Kind("coat_rack", (0.4, 0.45), (0.4, 0.45), False),
    Kind("piano", (1.4, 1.6), (0.55, 0.65), True, "piano", held_out=True),
    Kind("bar_stool", (0.35, 0.4), (0.35, 0.4), False, held_out=True),
)}

# (kind, min count, max count, probability of the item at all); counts scale with cfg.clutter
ROOM_SETS = {
    "living": [("sofa", 1, 1, 1.0), ("tv_board", 1, 1, 0.8), ("coffee_table", 1, 1, 0.8), ("armchair", 0, 2, 1.0),
               ("shelf", 1, 2, 0.9), ("divider_shelf", 1, 1, 0.3), ("piano", 1, 1, 0.4), ("floor_lamp", 0, 2, 1.0),
               ("plant", 0, 2, 1.0)],
    "kitchen": [("kitchen_run", 1, 1, 1.0), ("fridge", 1, 1, 0.9), ("table_group", 1, 1, 0.7),
                ("bar_stool", 1, 2, 0.5), ("plant", 0, 1, 1.0)],
    "bedroom": [("bed_double", 1, 1, 1.0), ("wardrobe", 1, 2, 1.0), ("nightstand", 1, 2, 1.0), ("cabinet", 0, 1, 1.0),
                ("floor_lamp", 0, 1, 1.0), ("plant", 0, 1, 1.0)],
    "kids_room": [("bunk_bed", 1, 1, 0.5), ("bed_single", 1, 1, 1.0), ("shelf", 1, 2, 1.0), ("toy_box", 1, 3, 1.0),
                  ("desk", 1, 1, 0.5), ("divider_shelf", 1, 1, 0.3), ("floor_lamp", 0, 1, 1.0)],
    "office": [("desk", 1, 1, 1.0), ("shelf", 1, 2, 1.0), ("cabinet", 0, 2, 1.0), ("plant", 0, 1, 1.0),
               ("floor_lamp", 0, 1, 1.0)],
    "bath": [("tub", 1, 1, 0.8), ("sink", 1, 1, 1.0), ("toilet", 1, 1, 1.0), ("cabinet", 0, 1, 1.0)],
    "corridor": [("shoe_cabinet", 0, 1, 1.0), ("coat_rack", 0, 1, 1.0), ("shelf", 0, 1, 1.0)],
}


@dataclass
class _Piece:
    kind: str
    room: int
    box: Box                                     # footprint (z1 = top)
    parts: list[Part]
    supports: list[tuple]                        # (x0, y0, x1, y1, z_top, clearance_above, kind_key, inside)
    under: list[tuple]                           # (x0, y0, x1, y1, z_free_top)


def _legs(L, D, h, w=0.05, inset=0.03):
    return [(inset, inset + w, inset, inset + w, 0.0, h, "leg"), (L - inset - w, L - inset, inset, inset + w, 0.0, h, "leg"),
            (inset, inset + w, D - inset - w, D - inset, 0.0, h, "leg"),
            (L - inset - w, L - inset, D - inset - w, D - inset, 0.0, h, "leg")]


def _build(kind: str, L: float, D: float, rng: np.random.Generator):
    """Local parts (u0,u1,v0,v1,z0,z1,name[,material]), supports (u0,u1,v0,v1,z,clearance,inside), under
    spaces (u0,u1,v0,v1,z_free) of one piece; v = 0 is the back (wall side)."""
    P, S, U = [], [], []
    m_dark = MAT_DARK if rng.random() < 0.4 else MAT_NORMAL
    if kind in ("bed_double", "bed_single"):
        P += _legs(L, D, 0.22, 0.06)
        P += [(0, L, 0, D, 0.20, 0.50, "mattress"), (0, L, 0, 0.06, 0.0, 0.95, "headboard")]
        S.append((0.05, L - 0.05, 0.1, D - 0.05, 0.50, 2.0, False))
        U.append((0.1, L - 0.1, 0.1, D - 0.1, 0.20))
    elif kind == "bunk_bed":
        P += [(0, 0.06, 0, 0.06, 0, 1.8, "post"), (L - 0.06, L, 0, 0.06, 0, 1.8, "post"),
              (0, 0.06, D - 0.06, D, 0, 1.8, "post"), (L - 0.06, L, D - 0.06, D, 0, 1.8, "post"),
              (0, L, 0, D, 0.22, 0.45, "lower_bunk"), (0, L, 0, D, 1.35, 1.55, "upper_bunk")]
        S.append((0.05, L - 0.05, 0.1, D - 0.1, 0.45, 0.9, True))
        U.append((0.1, L - 0.1, 0.1, D - 0.1, 0.22))
    elif kind == "sofa":
        P += [(0, L, 0, D, 0.08, 0.42, "seat", m_dark), (0, L, 0, 0.2, 0.42, 0.85, "back", m_dark),
              (0, 0.15, 0, D, 0.42, 0.62, "arm", m_dark), (L - 0.15, L, 0, D, 0.42, 0.62, "arm", m_dark)]
        S.append((0.15, L - 0.15, 0.22, D - 0.05, 0.42, 2.0, False))
    elif kind == "armchair":
        P += [(0, L, 0, D, 0.08, 0.42, "seat", m_dark), (0, L, 0, 0.18, 0.42, 0.95, "back", m_dark),
              (0, 0.12, 0, D, 0.42, 0.62, "arm", m_dark), (L - 0.12, L, 0, D, 0.42, 0.62, "arm", m_dark)]
        S.append((0.12, L - 0.12, 0.2, D - 0.05, 0.42, 2.0, False))
    elif kind == "table_group":
        # table in the middle of the footprint (chairs on both long sides: 0.45 m deep zones)
        tv0, tv1 = 0.45, D - 0.45
        h = float(rng.uniform(0.72, 0.76))
        for (a, b, c, d, z0, z1, n) in _legs(L, tv1 - tv0, h - 0.04):
            P.append((a, b, c + tv0, d + tv0, z0, z1, n))
        P.append((0, L, tv0, tv1, h - 0.04, h, "top"))
        S.append((0.05, L - 0.05, tv0 + 0.05, tv1 - 0.05, h, 2.0, False))
        U.append((0.1, L - 0.1, tv0 + 0.1, tv1 - 0.1, h - 0.04))
        n_ch = int(rng.integers(1, max(2, int(L / 0.55)) + 1))
        for side in (0, 1):
            for k in range(n_ch):
                u0 = (k + 0.5) * L / n_ch - 0.22
                v0 = 0.0 if side == 0 else D - 0.42
                P += [(u0, u0 + 0.04, v0, v0 + 0.04, 0, 0.45, "chair_leg"), (u0 + 0.4, u0 + 0.44, v0, v0 + 0.04, 0, 0.45, "chair_leg"),
                      (u0, u0 + 0.04, v0 + 0.38, v0 + 0.42, 0, 0.45, "chair_leg"),
                      (u0 + 0.4, u0 + 0.44, v0 + 0.38, v0 + 0.42, 0, 0.45, "chair_leg"),
                      (u0, u0 + 0.44, v0, v0 + 0.42, 0.43, 0.47, "chair_seat")]
                bv = (v0, v0 + 0.04) if side == 0 else (v0 + 0.38, v0 + 0.42)
                P.append((u0, u0 + 0.44, bv[0], bv[1], 0.47, 0.92, "chair_back"))
    elif kind == "coffee_table":
        h = float(rng.uniform(0.40, 0.46))
        P += _legs(L, D, h - 0.04) + [(0, L, 0, D, h - 0.04, h, "top")]
        S.append((0.05, L - 0.05, 0.05, D - 0.05, h, 2.0, False))
        U.append((0.08, L - 0.08, 0.08, D - 0.08, h - 0.04))
    elif kind == "desk":
        h = float(rng.uniform(0.72, 0.76))
        P += [(0, 0.04, 0, D, 0, h, "side"), (L - 0.04, L, 0, D, 0, h, "side"), (0, L, D - 0.05, D, h - 0.04, h, "top"),
              (0, L, 0, D, h - 0.04, h, "top")]
        S.append((0.05, L - 0.05, 0.05, D - 0.05, h, 2.0, False))
        U.append((0.08, L - 0.08, 0.05, D - 0.05, h - 0.04))
    elif kind in ("shelf", "divider_shelf"):
        H = float(rng.uniform(1.6, 2.1) if kind == "shelf" else rng.uniform(1.4, 1.8))
        P += [(0, 0.03, 0, D, 0, H, "side"), (L - 0.03, L, 0, D, 0, H, "side"), (0, L, 0, D, 0, 0.08, "plinth")]
        gap = float(rng.uniform(0.35, 0.42))
        z = 0.08
        boards = [z]
        while z + gap < H - 0.05:
            z += gap
            boards.append(z)
        for zb in boards[1:]:
            P.append((0.03, L - 0.03, 0, D, zb - 0.03, zb, "board"))
        P.append((0, L, 0, D, H - 0.03, H, "top"))
        for k, zb in enumerate(boards):
            nxt = boards[k + 1] - 0.03 if k + 1 < len(boards) else H - 0.03
            S.append((0.05, L - 0.05, 0.03, D - 0.03, zb, nxt - zb, True))
        S.append((0.05, L - 0.05, 0.03, D - 0.03, H, 2.0, False))
    elif kind == "wardrobe":
        m = MAT_REFLECTIVE if rng.random() < 0.3 else MAT_NORMAL       # mirror doors
        P.append((0, L, 0, D, 0, float(rng.uniform(2.0, 2.3)), "body", m))
    elif kind in ("cabinet", "nightstand", "shoe_cabinet"):
        H = float(rng.uniform(0.8, 1.1) if kind == "cabinet" else rng.uniform(0.5, 0.6) if kind == "nightstand"
                  else rng.uniform(0.9, 1.1))
        P += _legs(L, D, 0.1, 0.04) + [(0, L, 0, D, 0.1, H, "body")]
        S.append((0.03, L - 0.03, 0.03, D - 0.03, H, 2.0, False))
    elif kind == "tv_board":
        P += [(0, L, 0, D, 0, 0.45, "board", MAT_DARK),
              (0.15, L - 0.15, 0.08, 0.14, 0.45, float(rng.uniform(1.0, 1.2)), "tv", MAT_REFLECTIVE)]
        S.append((0.03, 0.15, 0.03, D - 0.03, 0.45, 2.0, False))
    elif kind == "kitchen_run":
        P += [(0, L, 0, D, 0, 0.9, "counter"), (0, L, 0, 0.35, 1.45, 2.15, "wall_cabinet")]
    elif kind == "fridge":
        P.append((0, L, 0, D, 0, float(rng.uniform(1.8, 2.0)), "fridge",
                  MAT_REFLECTIVE if rng.random() < 0.5 else MAT_NORMAL))
    elif kind == "tub":
        P.append((0, L, 0, D, 0, 0.55, "tub"))
    elif kind == "sink":
        P += [(0, L, 0, D, 0, 0.85, "sink_cabinet"), (0.05, L - 0.05, 0, 0.04, 1.1, 1.8, "mirror", MAT_REFLECTIVE)]
        S.append((0.03, L - 0.03, 0.1, D - 0.03, 0.85, 0.25, False))
    elif kind == "toilet":
        P += [(0.05, L - 0.05, 0.15, D, 0, 0.42, "bowl"), (0, L, 0, 0.18, 0, 0.8, "tank")]
    elif kind == "floor_lamp":
        c = L / 2
        P += [(c - 0.15, c + 0.15, D / 2 - 0.15, D / 2 + 0.15, 0, 0.03, "base"),
              (c - 0.02, c + 0.02, D / 2 - 0.02, D / 2 + 0.02, 0, 1.55, "pole"),
              (c - 0.17, c + 0.17, D / 2 - 0.17, D / 2 + 0.17, 1.5, 1.8, "shade")]
    elif kind == "plant":
        P += [(L / 2 - 0.18, L / 2 + 0.18, D / 2 - 0.18, D / 2 + 0.18, 0, 0.4, "pot"),
              (0, L, 0, D, 0.4, float(rng.uniform(1.0, 1.6)), "foliage")]
    elif kind == "toy_box":
        H = float(rng.uniform(0.4, 0.5))
        P.append((0, L, 0, D, 0, H, "box"))
        S.append((0.03, L - 0.03, 0.03, D - 0.03, H, 2.0, False))
    elif kind == "coat_rack":
        c = L / 2
        P += [(c - 0.15, c + 0.15, D / 2 - 0.15, D / 2 + 0.15, 0, 0.03, "base"),
              (c - 0.02, c + 0.02, D / 2 - 0.02, D / 2 + 0.02, 0, 1.8, "pole"),
              (c - 0.2, c + 0.2, D / 2 - 0.2, D / 2 + 0.2, 1.65, 1.72, "hooks")]
    elif kind == "piano":
        H = float(rng.uniform(1.2, 1.35))
        P += [(0, L, 0, D, 0, H, "body", MAT_DARK)]
        S.append((0.05, L - 0.05, 0.05, D - 0.1, H, 2.0, False))
    elif kind == "bar_stool":
        c = L / 2
        P += [(c - 0.02, c + 0.02, D / 2 - 0.02, D / 2 + 0.02, 0, 0.72, "pole"),
              (c - 0.15, c + 0.15, D / 2 - 0.15, D / 2 + 0.15, 0, 0.03, "base"), (0, L, 0, D, 0.7, 0.75, "seat")]
    else:
        raise ValueError(kind)
    return P, S, U


# --------------------------------------------------------------------------- generator
class FlatSceneGenerator:
    """Generated multi-room flats in 3D (see module doc). `generate(seed)` is deterministic."""

    def __init__(self, cfg: FlatConfig | None = None):
        self.cfg = cfg or FlatConfig()
        if self.cfg.wall_thickness < 2 * self.cfg.resolution - 1e-9:
            raise ValueError("wall_thickness must be >= 2 cells")

    def generate(self, seed: int, split: str | None = None) -> Scene:
        split = split or split_of_seed(seed)
        rng = np.random.default_rng([seed, 2026])
        last = None
        for _ in range(self.cfg.max_attempts):
            try:
                return self._generate_once(rng, seed, split)
            except SceneGenerationError as err:
                last = err
        raise SceneGenerationError(f"seed {seed}: no valid flat after {self.cfg.max_attempts} attempts ({last})")

    # ------------------------------------------------------------------ layout
    def _layout(self, rng):
        c = self.cfg
        t = c.wall_thickness
        area = float(rng.uniform(*c.area))
        asp = float(rng.uniform(*c.aspect))
        W, H = math.sqrt(area * asp), math.sqrt(area / asp)
        cw = float(rng.uniform(*c.corridor_width))
        ms = c.min_room_side
        lo_y, hi_y = ms + t, H - ms - t - cw
        if hi_y < lo_y:
            raise SceneGenerationError("flat too narrow for a corridor with rooms on both sides")
        cy0 = float(rng.uniform(lo_y, hi_y))
        cy1 = cy0 + cw
        end_w = float(rng.uniform(3.0, 5.0)) if rng.random() < c.end_block_prob and W > 3 * ms + 3.0 else 0.0
        xE = W - t / 2 - end_w if end_w > 0 else W - t / 2          # wall line closing the strips
        strip_len = xE - t / 2 - t / 2
        n_max_strip = int(strip_len // (ms + t))
        n_end_max = 2 if (end_w > 0 and H - 2 * t > 2 * ms + 1.5) else (1 if end_w > 0 else 0)
        hi_n = min(c.rooms[1], 2 * n_max_strip + n_end_max)
        if hi_n < c.rooms[0]:
            raise SceneGenerationError(f"flat {W:.1f}x{H:.1f} fits only {hi_n} rooms")
        n = int(rng.integers(c.rooms[0], hi_n + 1))
        n_end = min(n_end_max, max(0 if end_w == 0 else 1, n - 2 * n_max_strip), n_end_max)
        if end_w > 0 and n_end == 0:
            n_end = 1
        n_strips = n - n_end
        n_bot = int(np.clip(rng.integers(n_strips // 2, n_strips - n_strips // 2 + 1), 1, n_max_strip))
        n_top = n_strips - n_bot
        if n_top < 1 or n_top > n_max_strip:
            n_top = int(np.clip(n_top, 1, n_max_strip))
            n_bot = int(np.clip(n_strips - n_top, 1, n_max_strip))
        rooms, types_hint = [], []

        def split_strip(k, y0, y1):
            extra = strip_len - k * (ms + t)
            w = ms + extra * rng.dirichlet(np.ones(k) * 2.0)
            xs = t / 2 + np.concatenate([[0.0], np.cumsum(w + t)])
            xs[-1] = xE
            for a, b in zip(xs[:-1], xs[1:]):
                rooms.append([a + t / 2, y0, b - t / 2, y1])
                types_hint.append("strip")
        split_strip(n_bot, t, cy0 - t)
        split_strip(n_top, cy1 + t, H - t)
        corridor = [t, cy0, xE - t / 2, cy1]
        if n_end == 1:
            rooms.append([xE + t / 2, t, W - t, H - t])
            types_hint.append("end")
        elif n_end == 2:
            # split line outside the corridor's y range so one end room contains the corridor mouth
            if rng.random() < 0.5 and cy0 - t - ms > ms:
                ys = float(rng.uniform(t + ms, cy0 - t / 2 - 0.05))
            else:
                ys = float(rng.uniform(cy1 + t / 2 + 0.05, H - t - ms)) if H - t - ms > cy1 + t / 2 + 0.05 else -1.0
            if ys < 0:
                raise SceneGenerationError("end block cannot be split into two rooms")
            rooms.append([xE + t / 2, t, W - t, ys - t / 2])
            rooms.append([xE + t / 2, ys + t / 2, W - t, H - t])
            types_hint += ["end", "end"]
        return W, H, cw, cy0, cy1, xE, corridor, rooms, n_bot, n_top

    # ------------------------------------------------------------------ main
    def _generate_once(self, rng, seed, split):
        c = self.cfg
        t = c.wall_thickness
        W, H, cw, cy0, cy1, xE, corridor, rects, n_bot, n_top = self._layout(rng)
        ceiling = float(rng.uniform(*c.ceiling))
        spec = GridSpec.from_bounds(0.0, 0.0, W, H, c.resolution)
        vw = VoxelWorld.empty(spec, ceiling)
        # everything solid, then carve rooms + corridor
        vw.bits[:] = np.int64(_full_bits(ceiling))
        rooms = [Room(i, *r) for i, r in enumerate(rects)]
        corr = Room(len(rooms), *corridor)
        all_rooms = rooms + [corr]
        for r in all_rooms:
            vw.clear_box(r.x0, r.y0, r.x1, r.y1, 0.0, ceiling + 0.1)
        # ---- doors
        doors, door_meta = [], []

        def add_door(axis, coord, s0, s1, ra, rb, inside_room):
            width = float(rng.uniform(*c.door_width))
            span = s1 - s0
            if span < width + 0.1:
                width = span - 0.1
                if width < c.door_width[0] - 1e-9:
                    return False
            margin = min(0.3, (span - width) / 2)
            lo = s0 + margin + float(rng.uniform(0.0, max(1e-9, span - width - 2 * margin)))
            doors.append(Door(axis, coord, lo, lo + width, (ra, rb)))
            door_meta.append({"inside": inside_room, "height": float(rng.uniform(*c.door_height)),
                              "hinge_lo": bool(rng.random() < 0.5)})
            return True
        cid = corr.id
        for r in rooms:
            if abs(r.y1 - (cy0 - t)) < 1e-6:          # bottom strip room: door in the wall y = cy0 - t/2
                s0, s1 = max(r.x0, corr.x0), min(r.x1, corr.x1)
                if not add_door("y", cy0 - t / 2, s0, s1, r.id, cid, r.id):
                    raise SceneGenerationError("no door span")
            elif abs(r.y0 - (cy1 + t)) < 1e-6:
                s0, s1 = max(r.x0, corr.x0), min(r.x1, corr.x1)
                if not add_door("y", cy1 + t / 2, s0, s1, r.id, cid, r.id):
                    raise SceneGenerationError("no door span")
        end_rooms = [r for r in rooms if r.x0 > xE]
        for r in end_rooms:
            if r.y0 <= cy0 and r.y1 >= cy1:
                if not add_door("x", xE, cy0, cy1, r.id, cid, r.id):
                    raise SceneGenerationError("no end door")
        if len(end_rooms) == 2:
            a, b = end_rooms
            add_door("y", (a.y1 + b.y0) / 2, max(a.x0, b.x0), min(a.x1, b.x1), a.id, b.id,
                     b.id if (a.y0 <= cy0 and a.y1 >= cy1) else a.id)
        # extra doors between neighbouring rooms (same strip; strip <-> end block)
        for i, a in enumerate(rooms):
            for b in rooms[i + 1:]:
                if rng.random() >= c.extra_door_prob:
                    continue
                if abs(a.x1 + t - b.x0) < 1e-6 or abs(b.x1 + t - a.x0) < 1e-6:
                    s0, s1 = max(a.y0, b.y0), min(a.y1, b.y1)
                    if s1 - s0 >= c.door_width[1] + 0.6:
                        coord = (a.x1 + b.x0) / 2 if a.x1 < b.x0 else (b.x1 + a.x0) / 2
                        add_door("x", coord, s0, s1, a.id, b.id, b.id)
        # door states (closed only if the room stays reachable, or it may be sealed)
        types = self._room_types(rng, rooms)
        states = self._door_states(rng, doors, door_meta, rooms, cid, types)
        sealed = self._sealed_rooms(doors, states, len(all_rooms), cid)
        parts: list[Part] = []
        for d, m, st in zip(doors, door_meta, states):
            self._carve_door(vw, d, m, st, ceiling, parts, all_rooms)
        # ---- furniture
        room_types = types + ["corridor"]
        keepouts = self._door_keepouts(doors)
        pieces: list[_Piece] = []
        for r, rt in zip(all_rooms, room_types):
            pieces += self._furnish(rng, r, rt, keepouts, split)
        for p in pieces:
            parts += p.parts
        parts += self._lamps(rng, all_rooms, room_types, pieces, ceiling)
        material = np.zeros(spec.shape, dtype=np.uint8)
        for p in parts:
            if p.kind == "door_frame":
                continue
            vw.add_box(p.x0, p.y0, p.x1, p.y1, p.z0, p.z1)
            if p.material and p.z1 > 0.2:
                i0, j0, i1, j1 = vw.cell_range(p.x0, p.y0, p.x1, p.y1)
                material[i0:max(i1, i0 + 1), j0:max(j1, j0 + 1)] = p.material
        # ---- start, objects, look-alikes, people
        block = vw.blocking(*c.slab)
        from dn_core.planning.distance import clearance_map
        clear = clearance_map(block, c.resolution)
        room_id = np.full(spec.shape, -1, dtype=np.int16)
        for r in all_rooms:
            i0, j0, i1, j1 = vw.cell_range(r.x0, r.y0, r.x1, r.y1)
            room_id[i0:i1, j0:j1] = r.id
        open_room = np.isin(room_id, [r.id for r in all_rooms if r.id not in sealed])
        ok = np.argwhere((clear >= c.start_clearance) & open_room)
        if len(ok) == 0:
            raise SceneGenerationError("no start cell")
        sxy = spec.cell_to_world(ok[int(rng.integers(len(ok)))])
        start = np.array([sxy[0], sxy[1], c.cruise_z])
        objects = self._place_bears(rng, vw, pieces, all_rooms, room_types, sealed, start)
        distractors = self._place_distractors(rng, vw, pieces, all_rooms, room_types, sealed, objects)
        actors = self._place_actors(rng, vw, spec, start, open_room)
        boxes = [p.box for p in pieces]
        for d, st in zip(doors, states):
            d.state = st                       # type: ignore[attr-defined]
        scene = Scene(seed, split, spec, vw.projected_height(), ceiling, room_id, all_rooms, doors, boxes, objects,
                      start, float(rng.uniform(-math.pi, math.pi)), actors, voxels=vw, parts=parts,
                      material=material, room_types=room_types, distractors=distractors, generator="flat_v2")
        scene.sealed_rooms = sorted(sealed)    # type: ignore[attr-defined]
        return scene

    # ------------------------------------------------------------------ rooms / doors
    def _room_types(self, rng, rooms):
        order = np.argsort([-r.area for r in rooms])
        types = [""] * len(rooms)
        types[order[0]] = "living"
        rest = [int(i) for i in order[1:]]
        small = sorted(rest, key=lambda i: rooms[i].area)
        types[small[0]] = "bath"
        rest.remove(small[0])
        if len(rooms) >= 9 and rng.random() < 0.5:
            types[small[1]] = "bath"
            rest.remove(small[1])
        mid = [i for i in rest if rooms[i].area >= 6.0] or rest
        k = mid[int(rng.integers(len(mid)))]
        types[k] = "kitchen"
        rest.remove(k)
        for i in rest:
            types[i] = str(rng.choice(["bedroom", "kids_room", "office"], p=[0.35, 0.4, 0.25]))
        return types

    def _door_states(self, rng, doors, meta, rooms, cid, types):
        c = self.cfg
        states = []
        for _d in doors:
            u = rng.random()
            states.append("closed" if u < c.p_door_closed else ("half" if u < c.p_door_closed + c.p_door_half else "open"))
        n_rooms = len(rooms) + 1
        for i, _d in enumerate(doors):
            if states[i] != "closed":
                continue
            states[i] = "open"
            before = self._sealed_rooms(doors, states, n_rooms, cid)
            states[i] = "closed"
            after = self._sealed_rooms(doors, states, n_rooms, cid)
            newly = after - before
            if not newly:
                continue
            ok = all(j < len(types) and types[j] in ("bedroom", "office", "bath") for j in newly) and \
                rng.random() < c.p_sealed_ok and len(newly) == 1
            if not ok:
                states[i] = "half" if rng.random() < 0.5 else "open"
        return states

    @staticmethod
    def _sealed_rooms(doors, states, n_rooms, cid) -> set[int]:
        adj = {i: set() for i in range(n_rooms)}
        for d, s in zip(doors, states):
            if s != "closed":
                a, b = d.rooms
                adj[a].add(b)
                adj[b].add(a)
        seen, stack = {cid}, [cid]
        while stack:
            k = stack.pop()
            for j in adj[k]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return set(range(n_rooms)) - seen

    def _carve_door(self, vw, d, m, state, ceiling, parts, rooms):
        t = self.cfg.wall_thickness
        dh = m["height"]
        if d.axis == "x":
            x0, x1, y0, y1 = d.coord - t / 2 - 1e-3, d.coord + t / 2 + 1e-3, d.lo, d.hi
        else:
            x0, x1, y0, y1 = d.lo, d.coord - t / 2 - 1e-3, d.hi, d.coord + t / 2 + 1e-3
            x0, y0, x1, y1 = d.lo, d.coord - t / 2 - 1e-3, d.hi, d.coord + t / 2 + 1e-3
        vw.clear_box(x0, y0, x1, y1, 0.0, dh)
        if state == "closed":
            parts.append(Part(x0, y0, x1, y1, 0.01, dh - 0.01, "door", "leaf_closed", room=m["inside"]))
            return
        room = rooms[m["inside"]]
        w = d.width
        ang = math.radians(90.0 if state == "open" else float(np.random.default_rng(int(d.lo * 1000)).uniform(65, 80)))
        # hinge on the inside wall face; leaf direction rotates from 'along the opening' towards the room
        if d.axis == "x":
            into = 1.0 if room.x0 > d.coord else -1.0
            face = d.coord + into * t / 2
            hinge = np.array([face, d.lo if m["hinge_lo"] else d.hi])
            along = np.array([0.0, 1.0 if m["hinge_lo"] else -1.0])
            normal = np.array([into, 0.0])
        else:
            into = 1.0 if room.y0 > d.coord else -1.0
            face = d.coord + into * t / 2
            hinge = np.array([d.lo if m["hinge_lo"] else d.hi, face])
            along = np.array([1.0 if m["hinge_lo"] else -1.0, 0.0])
            normal = np.array([0.0, into])
        direction = math.cos(ang) * along + math.sin(ang) * normal
        side = math.cos(ang + math.pi / 2) * along + math.sin(ang + math.pi / 2) * normal
        hinge = hinge - along * 0.035              # the hinge sits in the frame: the leaf does not narrow the opening
        # rasterise the leaf (4 cm thick, sampled densely so diagonal leaves stay ray-tight)
        for s in np.arange(0.0, w, 0.02):
            for q in np.arange(0.0, 0.06, 0.02):
                p = hinge + direction * s + side * (q - 0.03) + normal * 0.03
                parts.append(Part(p[0] - 0.025, p[1] - 0.025, p[0] + 0.025, p[1] + 0.025, 0.01, dh - 0.01, "door",
                                  "leaf_" + state, room=m["inside"]))

    def _door_keepouts(self, doors):
        k, t = self.cfg.door_keepout, self.cfg.wall_thickness
        out = []
        for d in doors:
            if d.axis == "x":
                out.append(Box(d.coord - k - t, d.lo - 0.15, d.coord + k + t, d.hi + 0.15, 0.0, "keepout"))
            else:
                out.append(Box(d.lo - 0.15, d.coord - k - t, d.hi + 0.15, d.coord + k + t, 0.0, "keepout"))
        return out

    # ------------------------------------------------------------------ furniture
    def _furnish(self, rng, room, rtype, keepouts, split):
        c = self.cfg
        pieces: list[_Piece] = []
        if c.clutter <= 0:
            return pieces
        wall_pieces_gap = 0.02
        for kind_name, lo, hi, p in ROOM_SETS[rtype]:
            kind = KINDS[kind_name]
            if kind.held_out and split != "test":
                continue
            if rng.random() >= p:
                continue
            n = int(rng.integers(lo, hi + 1))
            n = int(math.floor(n * c.clutter + rng.random()))
            if kind_name in ("bed_double", "bed_single", "bunk_bed") and any(q.kind.startswith(("bed", "bunk")) for q in pieces):
                continue
            for _ in range(n):
                for _try in range(25):
                    pc = self._try_piece(rng, kind, room, keepouts, pieces, wall_pieces_gap)
                    if pc is not None:
                        pieces.append(pc)
                        break
        return pieces

    def _try_piece(self, rng, kind: Kind, room: Room, keepouts, pieces, wall_gap):
        c = self.cfg
        L, D = float(rng.uniform(*kind.L)), float(rng.uniform(*kind.D))
        if kind.name == "table_group":
            D = D + 0.9                                 # chair zones on both long sides
        if kind.name == "desk":
            D_fp = D + 0.55                             # chair in front
        else:
            D_fp = D
        if kind.wall:
            side = int(rng.integers(4))
            along_len = (room.x1 - room.x0) if side < 2 else (room.y1 - room.y0)
            depth_len = (room.y1 - room.y0) if side < 2 else (room.x1 - room.x0)
            if along_len < L + 0.1 or depth_len < D_fp + 0.8:
                return None
            a0 = float(rng.uniform((room.x0 if side < 2 else room.y0), (room.x1 if side < 2 else room.y1) - L))
            fr = {0: _Frame(a0, room.y0, (1, 0), (0, 1)), 1: _Frame(a0, room.y1, (1, 0), (0, -1)),
                  2: _Frame(room.x0, a0, (0, 1), (1, 0)), 3: _Frame(room.x1, a0, (0, 1), (-1, 0))}[side]
        else:
            o = int(rng.integers(4))
            lx, ly = (L, D_fp) if o < 2 else (D_fp, L)
            m = float(rng.uniform(*c.furniture_wall_margin))
            if room.x1 - room.x0 < lx + 2 * m or room.y1 - room.y0 < ly + 2 * m:
                return None
            fx0 = float(rng.uniform(room.x0 + m, room.x1 - m - lx))
            fy0 = float(rng.uniform(room.y0 + m, room.y1 - m - ly))
            fr = {0: _Frame(fx0, fy0, (1, 0), (0, 1)), 1: _Frame(fx0, fy0 + ly, (1, 0), (0, -1)),
                  2: _Frame(fx0, fy0, (0, 1), (1, 0)), 3: _Frame(fx0 + lx, fy0, (0, 1), (-1, 0))}[o]
        x0, y0, x1, y1 = fr.rect(0, L, 0, D_fp)
        box = Box(x0, y0, x1, y1, 0.0, kind.name, room.id)
        if any(box.overlaps(k, gap=0.02) for k in keepouts):
            return None
        gap = float(rng.uniform(*c.furniture_gap))
        for q in pieces:
            g = wall_gap if (kind.wall and KINDS[q.kind].wall) else gap
            if box.overlaps(q.box, gap=g):
                return None
        P, S, U = _build(kind.name, L, D, rng)
        parts, top = [], 0.0
        for item in P:
            u0, u1, v0, v1, z0, z1, name = item[:7]
            mat = item[7] if len(item) > 7 else MAT_NORMAL
            rx0, ry0, rx1, ry1 = fr.rect(u0, u1, v0, v1)
            parts.append(Part(rx0, ry0, rx1, ry1, z0, z1, kind.name, name, mat, room=room.id))
            top = max(top, z1)
        if kind.name == "desk":                          # office chair in front of the desk
            u = float(rng.uniform(0.2, max(0.21, L - 0.65)))
            for (a, b, cc, d, z0, z1, n) in [(u + 0.2, u + 0.25, D + 0.2, D + 0.25, 0, 0.45, "chair_pole"),
                                            (u, u + 0.45, D + 0.05, D + 0.5, 0, 0.04, "chair_base"),
                                            (u, u + 0.45, D + 0.05, D + 0.5, 0.45, 0.5, "chair_seat"),
                                            (u, u + 0.45, D + 0.46, D + 0.5, 0.5, 1.0, "chair_back")]:
                rx0, ry0, rx1, ry1 = fr.rect(a, b, cc, d)
                parts.append(Part(rx0, ry0, rx1, ry1, z0, z1, "office_chair", n, room=room.id))
        box.z1 = top
        sup = [(*fr.rect(u0, u1, v0, v1), z, clr, kind.support_key, inside) for (u0, u1, v0, v1, z, clr, inside) in S]
        und = [(*fr.rect(u0, u1, v0, v1), zf) for (u0, u1, v0, v1, zf) in U]
        return _Piece(kind.name, room.id, box, parts, sup, und)

    def _lamps(self, rng, rooms, types, pieces, ceiling):
        c = self.cfg
        out = []
        for r, rt in zip(rooms, types):
            if rt in ("corridor", "bath") or rng.random() >= c.lamp_prob * min(1.0, c.clutter + 0.3):
                continue
            tables = [p for p in pieces if p.room == r.id and p.kind == "table_group"]
            if tables:
                b = tables[0].box
                cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
                bottom = float(rng.uniform(1.35, 1.6))      # pendant over the dining table
            else:
                cx, cy = (r.x0 + r.x1) / 2 + float(rng.uniform(-0.5, 0.5)), (r.y0 + r.y1) / 2 + float(rng.uniform(-0.5, 0.5))
                bottom = float(rng.uniform(1.85, 2.15))
            s = float(rng.uniform(0.3, 0.45)) / 2
            h = float(rng.uniform(0.2, 0.3))
            out += [Part(cx - s, cy - s, cx + s, cy + s, bottom, bottom + h, "hanging_lamp", "shade", room=r.id),
                    Part(cx - 0.02, cy - 0.02, cx + 0.02, cy + 0.02, bottom + h, ceiling + 0.05, "hanging_lamp", "cord",
                         room=r.id)]
        return out

    # ------------------------------------------------------------------ bears / look-alikes / people
    def _object_free(self, vw: VoxelWorld, pos, size) -> bool:
        h = size / 2 - 0.01
        g = np.linspace(-h, h, 4)
        pts = np.array([[pos[0] + a, pos[1] + b, pos[2] + cz] for a in g for b in g for cz in np.linspace(-h + 0.01, h, 4)])
        return not vw.solid(pts).any()

    def _place_bears(self, rng, vw, pieces, rooms, types, sealed, start):
        c, pr = self.cfg, self.cfg.prior
        n = int(rng.integers(c.num_objects[0], c.num_objects[1] + 1))
        modes = ("on_furniture", "beside_furniture", "hidden", "under_furniture", "in_shelf", "open_floor")
        p = np.array([pr.p_on_furniture, pr.p_beside_furniture, pr.p_hidden, pr.p_under_furniture, pr.p_in_shelf,
                      pr.p_open_floor])
        p = p / p.sum()
        rw = {r.id: pr.room_weight.get(PRIOR_ROOM_KEY[t], 1.0) for r, t in zip(rooms, types)}
        live = [q for q in pieces if q.room not in sealed]
        objs: list[SceneObject] = []
        # the mode is drawn once per bear (contract probabilities) and up to 40 spots are tried in that mode before
        # the mode is redrawn - drawing a new mode per attempt would under-represent the hard modes (hidden, under)
        for _ in range(n * 4):
            if len(objs) >= n:
                break
            mode = modes[int(rng.choice(len(modes), p=p))]
            for _try in range(40):
                size = float(rng.uniform(*c.object_size))
                pos = self._sample_spot(rng, mode, size, live, rooms, rw, sealed, vw)
                if pos is None:
                    continue
                pos, size, room = pos
                if np.linalg.norm(pos[:2] - start[:2]) < c.object_start_min_dist:
                    continue
                if any(np.linalg.norm(o.position[:2] - pos[:2]) < c.object_min_separation for o in objs):
                    continue
                objs.append(SceneObject(len(objs), c.object_class, pos, size, mode, room))
                break
        if len(objs) < c.num_objects[0]:
            raise SceneGenerationError(f"could only place {len(objs)} bears")
        return objs

    def _sample_spot(self, rng, mode, size, pieces, rooms, rw, sealed, vw):
        pr = self.cfg.prior
        if mode in ("on_furniture", "in_shelf"):
            cand = [(q, s) for q in pieces for s in q.supports
                    if s[7] == (mode == "in_shelf") and s[4] <= pr.max_support_height and s[5] >= size + 0.02
                    and s[2] - s[0] >= size and s[3] - s[1] >= size]
            if not cand:
                return None
            w = np.array([rw[q.room] * pr.support_weight.get(s[6], 0.5) for q, s in cand])
            q, s = cand[int(rng.choice(len(cand), p=w / w.sum()))]
            pos = np.array([rng.uniform(s[0] + size / 2, s[2] - size / 2), rng.uniform(s[1] + size / 2, s[3] - size / 2),
                            s[4] + size / 2 + 0.005])
            room = q.room
        elif mode == "under_furniture":
            cand = [(q, u) for q in pieces for u in q.under]
            if not cand:
                return None
            w = np.array([rw[q.room] for q, _ in cand])
            q, u = cand[int(rng.choice(len(cand), p=w / w.sum()))]
            size = min(size, u[4] - 0.03)
            if size < 0.15 or u[2] - u[0] < size or u[3] - u[1] < size:
                return None
            # partly under: the centre lies 0-0.15 m inside one edge of the under-space (a bear deep under a bed
            # cannot be seen from cruise height within the detector range)
            ux0, uy0, ux1, uy1 = u[0] + size / 2, u[1] + size / 2, u[2] - size / 2, u[3] - size / 2
            side = int(rng.integers(4))
            inset = float(rng.uniform(0.0, 0.15))
            x = {0: rng.uniform(ux0, ux1), 1: rng.uniform(ux0, ux1), 2: u[0] + inset, 3: u[2] - inset}[side]
            y = {0: u[1] + inset, 1: u[3] - inset, 2: rng.uniform(uy0, uy1), 3: rng.uniform(uy0, uy1)}[side]
            pos = np.array([float(x), float(y), size / 2 + 0.005])
            room = q.room
        elif mode in ("beside_furniture", "hidden"):
            if not pieces:
                return None
            w = np.array([rw[q.room] for q in pieces])
            q = pieces[int(rng.choice(len(pieces), p=w / w.sum()))]
            b = q.box
            side = int(rng.integers(4))
            off = size / 2 + float(rng.uniform(0.03, 0.25))
            x, y = {0: (rng.uniform(b.x0, b.x1), b.y0 - off), 1: (rng.uniform(b.x0, b.x1), b.y1 + off),
                    2: (b.x0 - off, rng.uniform(b.y0, b.y1)), 3: (b.x1 + off, rng.uniform(b.y0, b.y1))}[side]
            pos = np.array([float(x), float(y), size / 2 + 0.005])
            room = q.room
            if mode == "hidden":
                away = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}[side]
                probe = np.array([[pos[0] + away[0] * (size / 2 + s), pos[1] + away[1] * (size / 2 + s), 0.15]
                                  for s in np.arange(0.02, pr.hidden_max_gap, 0.025)])
                if not vw.solid(probe).any():
                    return None
        else:   # open floor: rooms weighted by type x area
            live = [r for r in rooms if r.id not in sealed]
            w = np.array([rw[r.id] * r.area for r in live])
            r = live[int(rng.choice(len(live), p=w / w.sum()))]
            if r.x1 - r.x0 < 1.0 or r.y1 - r.y0 < 1.0:
                return None
            pos = np.array([rng.uniform(r.x0 + 0.4, r.x1 - 0.4), rng.uniform(r.y0 + 0.4, r.y1 - 0.4), size / 2 + 0.005])
            room = r.id
        ij = vw.spec.world_to_cell(pos[:2])
        if not vw.spec.in_bounds(ij) or not self._object_free(vw, pos, size):
            return None
        return pos, size, room

    def _place_distractors(self, rng, vw, pieces, rooms, types, sealed, objs):
        c = self.cfg
        n = int(rng.integers(c.num_distractors[0], c.num_distractors[1] + 1))
        n = int(round(n * min(1.0, c.clutter)))
        out: list[SceneObject] = []
        live = [q for q in pieces if q.room not in sealed]
        soft = [(q, s) for q in live for s in q.supports if s[6] in ("bed", "sofa") and not s[7]]
        kidsy = [(q, s) for q in live for s in q.supports if types[q.room] in ("kids_room", "bedroom", "living")
                 and s[4] <= 1.4 and s[5] >= 0.3]
        for _ in range(n * 30):
            if len(out) >= n:
                break
            if rng.random() < 0.45 and soft:
                cls, size = "cushion", float(rng.uniform(0.35, 0.45))
                q, s = soft[int(rng.integers(len(soft)))]
            elif kidsy:
                cls, size = "plush_toy", float(rng.uniform(0.15, 0.35))
                q, s = kidsy[int(rng.integers(len(kidsy)))]
            else:
                continue
            if s[2] - s[0] < size or s[3] - s[1] < size or s[5] < size + 0.02:
                continue
            pos = np.array([rng.uniform(s[0] + size / 2, s[2] - size / 2), rng.uniform(s[1] + size / 2, s[3] - size / 2),
                            s[4] + size / 2 + 0.005])
            if any(np.linalg.norm(o.position - pos) < (o.size + size) / 2 + 0.05 for o in list(objs) + out):
                continue
            if not self._object_free(vw, pos, size):
                continue
            out.append(SceneObject(len(out), cls, pos, size, "lookalike", q.room))
        return out

    def _place_actors(self, rng, vw, spec, start, open_room):
        lo, hi = self.cfg.num_dynamic_actors
        n = int(rng.integers(lo, hi + 1)) if hi > 0 else 0
        if n == 0:
            return []
        from dn_core.planning.distance import clearance_map, segment_free
        clear = clearance_map(vw.blocking(0.05, 1.8), spec.resolution)
        ok = np.argwhere((clear >= 0.5) & open_room)
        actors = []
        for _ in range(n * 20):
            if len(actors) >= n or len(ok) < 2:
                break
            a = spec.cell_to_world(ok[int(rng.integers(len(ok)))])
            b = spec.cell_to_world(ok[int(rng.integers(len(ok)))])
            if np.linalg.norm(a - start[:2]) < 1.5 or not (1.5 < np.linalg.norm(b - a) < 6.0):
                continue
            if not segment_free(clear >= 0.35, spec, a, b):
                continue
            actors.append(DynamicActor(a, b, float(rng.uniform(0.4, 1.2)), phase=float(rng.uniform(0, 5))))
        return actors


def _full_bits(ceiling: float) -> int:
    from dn_core.voxel_world import NZ, column_bits
    return column_bits(0.0, min(ceiling + 0.1, NZ * 0.05))


def flat_summary(scene: Scene) -> dict:
    s = scene.summary()
    states = [getattr(d, "state", "open") for d in scene.doors]
    s.update({
        "generator": scene.generator,
        "room_types": scene.room_types,
        "floor_area_m2": round(float(sum(r.area for r in scene.rooms)), 1),
        "doors_closed": states.count("closed"), "doors_half": states.count("half"),
        "door_widths": [round(d.width, 2) for d in scene.doors],
        "sealed_rooms": list(getattr(scene, "sealed_rooms", [])),
        "distractors": [o.class_name for o in scene.distractors],
        "parts": len(scene.parts),
    })
    return s
