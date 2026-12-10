"""Procedural 2.5D indoor scene generator (rooms, doors, furniture, hidden objects).

Representation: a height field at `resolution` (default 5 cm). Each cell stores
the top height of the solid standing on the floor there. Walls reach the
ceiling. This is enough for the abstract search env, the CPU stand-in of the
local-nav task, mapping and visibility. Isaac scenes are *built from* the same
`Scene` (dn_sim.scenes.export) so every tier sees the same layout.

Known simplifications (documented, deliberate for v1):
  * no overhangs: a table is a solid block from the floor to its top, nothing
    can hide *under* it yet;
  * objects (bears) are not part of the height field (like v0, they never
    block depth rays or the drone);
  * door openings go floor-to-ceiling (no lintel).

Generalisation splits (PLAN §3.6): the split is a pure function of the seed
(`split_of_seed`), and the test split additionally unlocks furniture kinds
never used in training (`held_out=True` in the catalog).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from dn_core.grid import GridSpec

if TYPE_CHECKING:
    from dn_core.voxel_world import VoxelWorld

SPLITS = ("train", "val", "test")


def split_of_seed(seed: int) -> str:
    """Deterministic split membership: 80% train, 10% val, 10% test."""
    r = (seed * 2654435761) % 2**32 % 10
    return "train" if r < 8 else ("val" if r == 8 else "test")


def seeds_for_split(split: str, n: int, start: int = 0) -> list[int]:
    out, s = [], start
    while len(out) < n:
        if split_of_seed(s) == split:
            out.append(s)
        s += 1
    return out


# --------------------------------------------------------------------------- catalog
@dataclass(frozen=True)
class FurnitureKind:
    name: str
    size_x: tuple[float, float]
    size_y: tuple[float, float]
    height: tuple[float, float]
    against_wall: bool
    supports_objects: bool
    held_out: bool = False      # only appears in the test split
    weight: float = 1.0


CATALOG: tuple[FurnitureKind, ...] = (
    FurnitureKind("sofa", (1.6, 2.4), (0.8, 1.0), (0.75, 0.9), True, True, weight=1.0),
    FurnitureKind("bed", (1.9, 2.1), (0.9, 1.8), (0.5, 0.65), True, True, weight=0.6),
    FurnitureKind("table", (0.8, 1.6), (0.6, 1.0), (0.72, 0.78), False, True, weight=1.0),
    FurnitureKind("shelf", (0.8, 1.4), (0.3, 0.45), (1.6, 2.1), True, True, weight=1.0),
    FurnitureKind("wardrobe", (1.0, 1.8), (0.55, 0.65), (2.0, 2.3), True, False, weight=0.6),
    FurnitureKind("cabinet", (0.6, 1.2), (0.4, 0.5), (0.8, 1.1), True, True, weight=0.8),
    FurnitureKind("chair", (0.45, 0.55), (0.45, 0.55), (0.85, 1.0), False, False, weight=1.0),
    FurnitureKind("box", (0.3, 0.7), (0.3, 0.7), (0.3, 1.1), False, True, weight=1.2),
    # held out for the test split only (lesson: report generalisation on unseen assets)
    FurnitureKind("piano", (1.4, 1.6), (0.55, 0.65), (1.2, 1.35), True, True, held_out=True, weight=0.5),
    FurnitureKind("desk", (1.2, 1.8), (0.6, 0.8), (0.72, 0.78), True, True, held_out=True, weight=0.8),
    FurnitureKind("plant", (0.4, 0.6), (0.4, 0.6), (1.0, 1.8), False, False, held_out=True, weight=0.6),
)


def _against_wall(kind_name: str) -> bool:
    return any(k.against_wall for k in CATALOG if k.name == kind_name)


# --------------------------------------------------------------------------- config
@dataclass
class SceneConfig:
    size_x: tuple[float, float] = (10.0, 16.0)
    size_y: tuple[float, float] = (8.0, 13.0)
    resolution: float = 0.05
    ceiling: tuple[float, float] = (2.6, 3.0)
    wall_thickness: float = 0.10
    min_room_size: float = 3.0
    max_rooms: int = 6
    door_width: tuple[float, float] = (0.80, 1.00)  # real interior doors; AOS 7 EVO needs >= 2*(0.24+0.10)
    extra_door_prob: float = 0.3
    door_keepout: float = 1.0         # free floor in front of / behind every door (m)
    # free space between furniture pieces (ADR 0010, AOS 7 EVO radius 0.24 m, planning inflation 0.34 m):
    # a gap is drawn per piece from `furniture_gap` = realistic narrow passages (>= 2 x 0.34 m is plannable);
    # two wall-standing pieces may form a narrower niche (`wall_furniture_gap`, not a passage). Free-standing
    # pieces keep `furniture_wall_margin` to the walls (also a passage).
    furniture_gap: tuple[float, float] = (0.70, 0.90)
    wall_furniture_gap: float = 0.5
    furniture_wall_margin: tuple[float, float] = (0.70, 0.90)
    furniture_per_room: tuple[int, int] = (2, 5)
    num_objects: tuple[int, int] = (3, 5)
    object_class: str = "teddy_bear"
    object_size: tuple[float, float] = (0.2, 0.45)
    object_min_separation: float = 1.5
    # prior over where objects are placed (PLAN §3.6: "bears are placed by a prior")
    p_on_furniture: float = 0.45
    p_beside_furniture: float = 0.40
    p_open_floor: float = 0.15
    max_support_height: float = 1.4   # v1: no bears on top of wardrobes/tall shelves (camera cannot look up; ADR 0003)
    cruise_z: float = 1.3
    start_clearance: float = 0.8
    # a bear must not overlap the take-off spot (it used to: PhysX then "finds" it immediately on arming,
    # which also crashes the airframe into it). One that lands too close is moved behind the vehicle
    # instead - still near, but outside the front camera's cone until it turns around.
    start_object_clearance: float = 0.6
    behind_start_distance: tuple[float, float] = (1.0, 1.8)
    behind_start_half_angle_deg: float = 60.0    # how far off dead-behind (opposite the take-off yaw) is OK
    num_dynamic_actors: tuple[int, int] = (0, 0)
    max_attempts: int = 50


# --------------------------------------------------------------------------- scene types
@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    z1: float
    kind: str
    room: int = -1
    z0: float = 0.0

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2])

    def overlaps(self, other: Box, gap: float = 0.0) -> bool:
        return not (self.x1 + gap <= other.x0 or other.x1 + gap <= self.x0 or
                    self.y1 + gap <= other.y0 or other.y1 + gap <= self.y0)


@dataclass
class Room:
    id: int
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return self.x0 + margin <= x <= self.x1 - margin and self.y0 + margin <= y <= self.y1 - margin


@dataclass
class Door:
    axis: str               # "x": wall runs along y at x = coord; "y": wall runs along x at y = coord
    coord: float
    lo: float
    hi: float
    rooms: tuple[int, int]

    @property
    def center(self) -> np.ndarray:
        mid = 0.5 * (self.lo + self.hi)
        return np.array([self.coord, mid]) if self.axis == "x" else np.array([mid, self.coord])

    @property
    def width(self) -> float:
        return self.hi - self.lo


@dataclass
class SceneObject:
    id: int
    class_name: str
    position: np.ndarray        # (3,) centre
    size: float
    placement: str              # on_furniture | beside_furniture | open_floor
    room: int


@dataclass
class DynamicActor:
    """A walking person: a vertical cylinder ping-ponging between two points."""
    a: np.ndarray
    b: np.ndarray
    speed: float
    radius: float = 0.25
    height: float = 1.8
    phase: float = 0.0

    def position(self, t: float) -> np.ndarray:
        length = float(np.linalg.norm(self.b - self.a))
        if length < 1e-6:
            return self.a.copy()
        s = (self.phase + self.speed * t) % (2 * length)
        s = s if s <= length else 2 * length - s
        return self.a + (self.b - self.a) * (s / length)

    def velocity(self, t: float) -> np.ndarray:
        length = float(np.linalg.norm(self.b - self.a))
        if length < 1e-6:
            return np.zeros(2)
        s = (self.phase + self.speed * t) % (2 * length)
        direction = (self.b - self.a) / length
        return direction * self.speed * (1.0 if s <= length else -1.0)


@dataclass
class Scene:
    seed: int
    split: str
    spec: GridSpec
    height: np.ndarray          # (nx, ny) float32 top height per cell
    ceiling: float
    room_id: np.ndarray         # (nx, ny) int16, -1 = wall/outside
    rooms: list[Room]
    doors: list[Door]
    boxes: list[Box]
    objects: list[SceneObject]
    start_position: np.ndarray  # (3,)
    start_yaw: float
    dynamic_actors: list[DynamicActor] = field(default_factory=list)
    # ---- sim-v2 (ADR 0013), None/empty for 2.5D scenes. `height` stays a valid 2.5D projection.
    voxels: VoxelWorld | None = None        # true 3D occupancy (5 cm voxels)
    parts: list = field(default_factory=list)          # 3D boxes (Part) the voxels were built from (render/USD)
    material: np.ndarray | None = None      # (nx, ny) uint8 surface material: 0 normal, 1 dark, 2 reflective
    room_types: list[str] = field(default_factory=list)
    distractors: list[SceneObject] = field(default_factory=list)   # bear look-alikes (cushions, plush toys)
    generator: str = "indoor_v1"

    @property
    def is_3d(self) -> bool:
        return self.voxels is not None

    def world(self) -> VoxelWorld:
        """VoxelWorld of the scene (built from the height field for 2.5D scenes, cached)."""
        if self.voxels is not None:
            return self.voxels
        if "_world_cache" not in self.__dict__:
            from dn_core.voxel_world import VoxelWorld
            self.__dict__["_world_cache"] = VoxelWorld.from_heightfield(self.height, self.spec, self.ceiling)
        return self.__dict__["_world_cache"]

    def obstacle_mask(self, z_lo: float) -> np.ndarray:
        """Cells with something rising above z_lo (i.e. relevant at flight height >= z_lo)."""
        return self.height > z_lo

    def room_at(self, xy) -> int:
        ij = self.spec.world_to_cell(np.asarray(xy, dtype=float))
        if not self.spec.in_bounds(ij):
            return -1
        return int(self.room_id[ij[0], ij[1]])

    def height_at(self, xy) -> np.ndarray:
        ij = self.spec.clip(self.spec.world_to_cell(np.asarray(xy, dtype=float)))
        return self.height[ij[..., 0], ij[..., 1]]

    def object_positions(self) -> np.ndarray:
        return np.array([o.position for o in self.objects]).reshape(-1, 3)

    def summary(self) -> dict:
        return {
            "seed": self.seed, "split": self.split,
            "size": [round(e, 2) for e in self.spec.extent],
            "rooms": len(self.rooms), "doors": len(self.doors), "furniture": len(self.boxes),
            "objects": len(self.objects),
            "placements": [o.placement for o in self.objects],
        }


class SceneGenerationError(RuntimeError):
    pass


# --------------------------------------------------------------------------- generator
class IndoorSceneGenerator:
    def __init__(self, cfg: SceneConfig | None = None):
        self.cfg = cfg or SceneConfig()
        if self.cfg.wall_thickness < 2 * self.cfg.resolution - 1e-9:
            raise ValueError("wall_thickness must be >= 2 cells, otherwise ray marching can tunnel through walls")

    # public -----------------------------------------------------------------
    def generate(self, seed: int, split: str | None = None) -> Scene:
        split = split or split_of_seed(seed)
        rng = np.random.default_rng(seed)
        last_err = None
        for _ in range(self.cfg.max_attempts):
            try:
                return self._generate_once(rng, seed, split)
            except SceneGenerationError as err:   # resample with the same rng stream
                last_err = err
        raise SceneGenerationError(f"seed {seed}: no valid scene after {self.cfg.max_attempts} attempts ({last_err})")

    # internals --------------------------------------------------------------
    def _generate_once(self, rng: np.random.Generator, seed: int, split: str) -> Scene:
        c = self.cfg
        sx = float(rng.uniform(*c.size_x))
        sy = float(rng.uniform(*c.size_y))
        ceiling = float(rng.uniform(*c.ceiling))
        spec = GridSpec.from_bounds(0.0, 0.0, sx, sy, c.resolution)
        height = np.zeros(spec.shape, dtype=np.float32)

        t = c.wall_thickness
        leaves, splits = self._bsp(rng, (t, t, sx - t, sy - t))
        rooms = [Room(i, *r) for i, r in enumerate(leaves)]

        # outer walls
        self._fill(height, spec, 0, 0, sx, t, ceiling)
        self._fill(height, spec, 0, sy - t, sx, sy, ceiling)
        self._fill(height, spec, 0, 0, t, sy, ceiling)
        self._fill(height, spec, sx - t, 0, sx, sy, ceiling)
        # interior walls
        for axis, coord, lo, hi in splits:
            if axis == "x":
                self._fill(height, spec, coord - t / 2, lo, coord + t / 2, hi, ceiling)
            else:
                self._fill(height, spec, lo, coord - t / 2, hi, coord + t / 2, ceiling)

        doors = self._place_doors(rng, rooms, splits)
        for d in doors:
            if d.axis == "x":
                self._fill(height, spec, d.coord - t, d.lo, d.coord + t, d.hi, 0.0)
            else:
                self._fill(height, spec, d.lo, d.coord - t, d.hi, d.coord + t, 0.0)

        room_id = np.full(spec.shape, -1, dtype=np.int16)
        for r in rooms:
            i0, j0 = spec.world_to_cell(np.array([r.x0, r.y0]))
            i1, j1 = spec.world_to_cell(np.array([r.x1 - 1e-6, r.y1 - 1e-6]))
            room_id[i0:i1 + 1, j0:j1 + 1] = r.id
        room_id[height >= ceiling - 1e-6] = -1

        boxes = self._place_furniture(rng, rooms, doors, split)
        for b in boxes:
            self._fill(height, spec, b.x0, b.y0, b.x1, b.y1, b.z1, mode="max")

        objects = self._place_objects(rng, rooms, boxes, height, spec, room_id)
        start, yaw = self._place_start(rng, height, spec, rooms)
        objects = self._relocate_bears_near_start(rng, objects, start, yaw, height, spec, room_id)
        actors = self._place_actors(rng, rooms, height, spec, start)
        return Scene(seed, split, spec, height, ceiling, room_id, rooms, doors, boxes, objects,
                     start, yaw, actors)

    @staticmethod
    def _fill(height, spec, x0, y0, x1, y1, value, mode="set"):
        i0 = max(0, int(math.floor((x0 - spec.origin[0]) / spec.resolution + 1e-9)))
        j0 = max(0, int(math.floor((y0 - spec.origin[1]) / spec.resolution + 1e-9)))
        i1 = min(spec.shape[0], int(math.ceil((x1 - spec.origin[0]) / spec.resolution - 1e-9)))
        j1 = min(spec.shape[1], int(math.ceil((y1 - spec.origin[1]) / spec.resolution - 1e-9)))
        if i1 <= i0 or j1 <= j0:
            return
        if mode == "max":
            np.maximum(height[i0:i1, j0:j1], value, out=height[i0:i1, j0:j1])
        else:
            height[i0:i1, j0:j1] = value

    def _bsp(self, rng, rect):
        c = self.cfg
        leaves, splits = [], []
        stack = [(rect, 0)]
        while stack:
            (x0, y0, x1, y1), depth = stack.pop()
            w, h = x1 - x0, y1 - y0
            can_x = w >= 2 * c.min_room_size
            can_y = h >= 2 * c.min_room_size
            room_budget_left = len(leaves) + len(stack) + 1 < c.max_rooms
            stop = not (can_x or can_y) or not room_budget_left or (depth >= 1 and rng.random() < 0.25)
            if stop:
                leaves.append((x0, y0, x1, y1))
                continue
            axis = "x" if (can_x and (not can_y or w >= h)) else "y"
            if axis == "x":
                cut = float(rng.uniform(x0 + c.min_room_size, x1 - c.min_room_size))
                splits.append(("x", cut, y0, y1))
                stack += [((x0, y0, cut, y1), depth + 1), ((cut, y0, x1, y1), depth + 1)]
            else:
                cut = float(rng.uniform(y0 + c.min_room_size, y1 - c.min_room_size))
                splits.append(("y", cut, x0, x1))
                stack += [((x0, y0, x1, cut), depth + 1), ((x0, cut, x1, y1), depth + 1)]
        # shrink leaf rects by half a wall where they touch interior walls
        t2 = self.cfg.wall_thickness / 2
        shrunk = []
        for x0, y0, x1, y1 in leaves:
            shrunk.append((x0 + (t2 if x0 > self.cfg.wall_thickness + 1e-6 else 0.0),
                           y0 + (t2 if y0 > self.cfg.wall_thickness + 1e-6 else 0.0),
                           x1, y1))
        # x1/y1 sides: shrink if not the outer wall (outer max coordinate unknown here -> handled by caller walls)
        return [self._shrink_far(r, rect) for r in shrunk], splits

    def _shrink_far(self, r, outer):
        t2 = self.cfg.wall_thickness / 2
        x0, y0, x1, y1 = r
        if x1 < outer[2] - 1e-6:
            x1 -= t2
        if y1 < outer[3] - 1e-6:
            y1 -= t2
        return (x0, y0, x1, y1)

    def _adjacent_spans(self, rooms, axis, coord, lo, hi):
        """Pairs of rooms facing each other across the wall line, with the overlapping span."""
        t = self.cfg.wall_thickness
        side_a, side_b = [], []
        for r in rooms:
            if axis == "x":
                if abs(r.x1 - (coord - t / 2)) < 1e-6:
                    side_a.append(r)
                elif abs(r.x0 - (coord + t / 2)) < 1e-6:
                    side_b.append(r)
            else:
                if abs(r.y1 - (coord - t / 2)) < 1e-6:
                    side_a.append(r)
                elif abs(r.y0 - (coord + t / 2)) < 1e-6:
                    side_b.append(r)
        pairs = []
        for a in side_a:
            for b in side_b:
                if axis == "x":
                    s0, s1 = max(a.y0, b.y0, lo), min(a.y1, b.y1, hi)
                else:
                    s0, s1 = max(a.x0, b.x0, lo), min(a.x1, b.x1, hi)
                if s1 - s0 > 0:
                    pairs.append((a.id, b.id, s0, s1))
        return pairs

    def _place_doors(self, rng, rooms, splits):
        c = self.cfg
        doors = []
        margin = 0.3
        for axis, coord, lo, hi in splits:
            pairs = self._adjacent_spans(rooms, axis, coord, lo, hi)
            width = float(rng.uniform(*c.door_width))
            fitting = [p for p in pairs if p[3] - p[2] >= width + 2 * margin]
            if not fitting:
                raise SceneGenerationError("split line has no span wide enough for a door")
            order = rng.permutation(len(fitting))
            for k, idx in enumerate(order):
                if k > 0 and rng.random() > c.extra_door_prob:
                    continue
                a, b, s0, s1 = fitting[idx]
                start = float(rng.uniform(s0 + margin, s1 - margin - width))
                doors.append(Door(axis, coord, start, start + width, (a, b)))
        return doors

    def _door_keepouts(self, doors):
        k, t = self.cfg.door_keepout, self.cfg.wall_thickness
        out = []
        for d in doors:
            if d.axis == "x":
                out.append(Box(d.coord - k - t, d.lo - 0.1, d.coord + k + t, d.hi + 0.1, 0.0, "keepout"))
            else:
                out.append(Box(d.lo - 0.1, d.coord - k - t, d.hi + 0.1, d.coord + k + t, 0.0, "keepout"))
        return out

    def _place_furniture(self, rng, rooms, doors, split):
        c = self.cfg
        kinds = [k for k in CATALOG if (not k.held_out or split == "test")]
        weights = np.array([k.weight for k in kinds])
        weights /= weights.sum()
        keepouts = self._door_keepouts(doors)
        boxes: list[Box] = []
        for room in rooms:
            n = int(rng.integers(c.furniture_per_room[0], c.furniture_per_room[1] + 1))
            if n > 0:
                n = max(1, int(round(n * min(1.5, room.area / 12.0))))
            placed = 0
            for _ in range(n * 15):
                if placed >= n:
                    break
                kind = kinds[int(rng.choice(len(kinds), p=weights))]
                box = self._sample_box(rng, kind, room, float(rng.uniform(*c.furniture_wall_margin)))
                if box is None:
                    continue
                if any(box.overlaps(o, gap=0.05) for o in keepouts):
                    continue
                gap = float(rng.uniform(*c.furniture_gap))      # leave flyable / walkable gaps between pieces
                if any(box.overlaps(o, gap=c.wall_furniture_gap if (kind.against_wall and _against_wall(o.kind))
                                    else gap) for o in boxes):
                    continue
                boxes.append(box)
                placed += 1
        return boxes

    @staticmethod
    def _sample_box(rng, kind: FurnitureKind, room: Room, wall_margin: float = 0.6) -> Box | None:
        lx = float(rng.uniform(*kind.size_x))
        ly = float(rng.uniform(*kind.size_y))
        h = float(rng.uniform(*kind.height))
        if kind.against_wall:
            side = int(rng.integers(4))
            if side in (0, 1):      # along a wall parallel to x (south / north)
                if room.x1 - room.x0 < lx + 0.2:
                    return None
                x0 = float(rng.uniform(room.x0, room.x1 - lx))
                y0 = room.y0 if side == 0 else room.y1 - ly
                return Box(x0, y0, x0 + lx, y0 + ly, h, kind.name, room.id)
            lx, ly = ly, lx         # rotate so the long side faces the wall
            if room.y1 - room.y0 < ly + 0.2:
                return None
            y0 = float(rng.uniform(room.y0, room.y1 - ly))
            x0 = room.x0 if side == 2 else room.x1 - lx
            return Box(x0, y0, x0 + lx, y0 + ly, h, kind.name, room.id)
        if rng.random() < 0.5:
            lx, ly = ly, lx
        m = wall_margin
        if room.x1 - room.x0 < lx + 2 * m or room.y1 - room.y0 < ly + 2 * m:
            return None
        x0 = float(rng.uniform(room.x0 + m, room.x1 - m - lx))
        y0 = float(rng.uniform(room.y0 + m, room.y1 - m - ly))
        return Box(x0, y0, x0 + lx, y0 + ly, h, kind.name, room.id)

    @staticmethod
    def _valid_object_footprint(pos, size, room, height, spec, room_id, objects, min_sep) -> bool:
        """Shared footprint check for a candidate bear: in bounds, nothing taller than its bottom under
        the whole footprint (floor/furniture-top support, no overlap with furniture), inside `room` (if
        given), and `min_sep` away from every already-placed bear. Used by both `_place_objects` and
        `_relocate_bears_near_start`."""
        half = size / 2
        corners = np.array([[pos[0] + dx, pos[1] + dy] for dx in (-half, 0, half) for dy in (-half, 0, half)])
        ij = spec.world_to_cell(corners)
        if not spec.in_bounds(ij).all():
            return False
        if (height[ij[:, 0], ij[:, 1]] > pos[2] - half + 1e-3).any():
            return False
        # every cell under the footprint: the 9 samples above can step over a 2-cell wall when the object
        # is wider than the wall, and `beside_furniture` can land behind the room's wall
        i0, j0 = ij.min(axis=0)
        i1, j1 = ij.max(axis=0)
        if (height[i0:i1 + 1, j0:j1 + 1] > pos[2] - half + 1e-3).any():
            return False
        if room_id is not None and room is not None and (room_id[i0:i1 + 1, j0:j1 + 1] != room).any():
            return False
        return all(np.linalg.norm(o.position[:2] - pos[:2]) >= min_sep for o in objects)

    def _place_objects(self, rng, rooms, boxes, height, spec, room_id=None):
        c = self.cfg
        n = int(rng.integers(c.num_objects[0], c.num_objects[1] + 1))
        p = np.array([c.p_on_furniture, c.p_beside_furniture, c.p_open_floor], dtype=float)
        objects: list[SceneObject] = []
        # spread bears across rooms instead of wherever furniture happens to concentrate: shuffle the
        # room order once and cycle through it, restricting furniture candidates to the room being
        # filled (a room with no qualifying furniture just falls back towards open_floor).
        room_order = [int(i) for i in rng.permutation(len(rooms))]
        k = 0
        while len(objects) < n and k < n * 60:
            room = rooms[room_order[k % len(room_order)]]
            k += 1
            if room.x1 - room.x0 < 1.0 or room.y1 - room.y0 < 1.0:
                continue
            supports = [b for b in boxes if b.room == room.id
                       and next(kk for kk in CATALOG if kk.name == b.kind).supports_objects
                       and b.z1 <= c.max_support_height]
            room_boxes = [b for b in boxes if b.room == room.id]
            w = {"on_furniture": p[0] if supports else 0.0, "beside_furniture": p[1] if room_boxes else 0.0,
                "open_floor": p[2]}
            tot = sum(w.values())
            if tot <= 0:
                continue
            names = list(w)
            mode = names[int(rng.choice(len(names), p=[w[nm] / tot for nm in names]))]
            size = float(rng.uniform(*c.object_size))
            if mode == "on_furniture":
                b = supports[int(rng.integers(len(supports)))]
                if b.x1 - b.x0 < size or b.y1 - b.y0 < size:
                    continue
                x = float(rng.uniform(b.x0 + size / 2, b.x1 - size / 2))
                y = float(rng.uniform(b.y0 + size / 2, b.y1 - size / 2))
                pos = np.array([x, y, b.z1 + size / 2])
            elif mode == "beside_furniture":
                b = room_boxes[int(rng.integers(len(room_boxes)))]
                side = int(rng.integers(4))
                off = size / 2 + float(rng.uniform(0.03, 0.25))
                if side == 0:
                    x, y = float(rng.uniform(b.x0, b.x1)), b.y0 - off
                elif side == 1:
                    x, y = float(rng.uniform(b.x0, b.x1)), b.y1 + off
                elif side == 2:
                    x, y = b.x0 - off, float(rng.uniform(b.y0, b.y1))
                else:
                    x, y = b.x1 + off, float(rng.uniform(b.y0, b.y1))
                pos = np.array([x, y, size / 2])
            else:
                pos = np.array([float(rng.uniform(room.x0 + 0.4, room.x1 - 0.4)),
                                float(rng.uniform(room.y0 + 0.4, room.y1 - 0.4)), size / 2])
            if self._valid_object_footprint(pos, size, room.id, height, spec, room_id, objects,
                                            c.object_min_separation):
                objects.append(SceneObject(len(objects), c.object_class, pos, size, mode, room.id))
        if len(objects) < c.num_objects[0]:
            raise SceneGenerationError(f"could only place {len(objects)} objects")
        return objects

    def _relocate_bears_near_start(self, rng, objects, start, start_yaw, height, spec, room_id):
        """A bear inside `start_object_clearance` of the take-off point used to let PhysX "find" it - and
        crash the airframe into it - the instant the sim armed. Move it directly behind the vehicle
        instead: still near, but outside the front camera's cone (`behind_start_half_angle_deg` either
        side of dead-behind) until the drone turns around."""
        c = self.cfg
        room0 = int(room_id[tuple(spec.world_to_cell(np.asarray(start[:2], dtype=float)))]) \
            if room_id is not None else None
        for idx, o in enumerate(objects):
            if np.linalg.norm(o.position[:2] - start[:2]) >= c.start_object_clearance:
                continue
            others = objects[:idx] + objects[idx + 1:]
            back, half = start_yaw + math.pi, math.radians(c.behind_start_half_angle_deg)
            for ang_half, (lo, hi), room in ((half, c.behind_start_distance, room0),
                                             (math.pi, (c.start_object_clearance, c.start_object_clearance + 0.6),
                                              o.room)):
                placed = False
                for _ in range(60):
                    ang = back + float(rng.uniform(-ang_half, ang_half))
                    dist = float(rng.uniform(lo, hi))
                    pos = np.array([start[0] + dist * math.cos(ang), start[1] + dist * math.sin(ang), o.size / 2])
                    if self._valid_object_footprint(pos, o.size, room, height, spec, room_id, others,
                                                    c.object_min_separation):
                        objects[idx] = SceneObject(o.id, o.class_name, pos, o.size, "open_floor",
                                                   room if room is not None else o.room)
                        placed = True
                        break
                if placed:
                    break
        return objects

    def _place_start(self, rng, height, spec, rooms):
        from dn_core.planning.distance import clearance_map

        clear = clearance_map(height > self.cfg.cruise_z - 0.4, spec.resolution)
        ok = np.argwhere(clear >= self.cfg.start_clearance)
        if len(ok) == 0:
            raise SceneGenerationError("no start cell with enough clearance")
        ij = ok[int(rng.integers(len(ok)))]
        xy = spec.cell_to_world(ij)
        return np.array([xy[0], xy[1], self.cfg.cruise_z]), float(rng.uniform(-math.pi, math.pi))

    def _place_actors(self, rng, rooms, height, spec, start):
        from dn_core.planning.distance import clearance_map

        lo, hi = self.cfg.num_dynamic_actors
        n = int(rng.integers(lo, hi + 1)) if hi > 0 else 0
        if n == 0:
            return []
        clear = clearance_map(height > 0.05, spec.resolution)
        ok = np.argwhere(clear >= 0.5)
        actors = []
        for _ in range(n * 20):
            if len(actors) >= n or len(ok) < 2:
                break
            a = spec.cell_to_world(ok[int(rng.integers(len(ok)))])
            b = spec.cell_to_world(ok[int(rng.integers(len(ok)))])
            if np.linalg.norm(a - start[:2]) < 1.5 or not (1.5 < np.linalg.norm(b - a) < 6.0):
                continue
            from dn_core.planning.distance import segment_free
            if not segment_free(clear >= 0.35, spec, a, b):
                continue
            actors.append(DynamicActor(a, b, float(rng.uniform(0.4, 1.2)), phase=float(rng.uniform(0, 5))))
        return actors
