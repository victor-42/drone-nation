# ADR 0002 – 2.5D height-field scenes for Tier 0 and the CPU stand-ins

**Decision.** Procedural scenes are 2.5D height fields (5 cm cells, top height per cell, walls to the
ceiling) generated from a BSP room layout with doors, a furniture catalog and a placement prior for
the objects. The same `Scene` is exported (`dn_sim.scenes.export`) to build Isaac/USD scenes.

**Why.** It is enough for depth ray-casting, occlusion-aware detection, mapping, path planning and
collision checks, it is fast on a CPU, and it makes the abstract env and the local-nav stand-in
reproducible without Isaac. Lesson #4: every generated scenario is checked for solvability
(reachable rooms, every object visible *within the camera FOV* and confirmable from some reachable
pose) before use.

**Known limitations (deliberate for v1).**
- No overhangs: nothing can hide *under* a table yet; tables are solid blocks.
- Objects are not part of the height field (they never block depth rays or the drone).
- Door openings are floor-to-ceiling.
- Bears only on supports ≤ 1.4 m (`SceneConfig.max_support_height`) because a drone at 1.3 m with a
  down-pitched camera cannot look on top of a wardrobe (ADR 0003).
Tier 1 (Isaac) removes the first three automatically by using real meshes.
