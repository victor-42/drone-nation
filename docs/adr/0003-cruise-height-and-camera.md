# ADR 0003 – Fixed cruise height and a down-pitched camera (v1)

**Decision.** v1 searches at one cruise height (1.3 m) with a forward camera pitched 15° down
(D435-class: depth 87°×58°, RGB 69°×42°). Planner goals are 3D, but the candidate generator only
proposes cruise-height viewpoints for now.

**Why.** It keeps the occupancy map a single slab and makes floor-level and furniture-top objects
(the common hiding places) visible from 1.6–3 m. The first oracle runs showed that without the FOV
constraint the env contained objects nobody can see (bears on wardrobes above the camera's upper FOV
edge) — exactly v0's "env unsolvable" failure, so the solvability check is FOV-aware and the
placement prior excludes supports above 1.4 m.

**Revisit when.** Multi-height viewpoints (e.g. a "high" verify view at 2 m) are cheap to add to the
candidate generator once the 3D voxel map replaces the slab map.
