"""Top-down rendering of scenes, maps and trajectories to PNG (numpy + zlib only, no matplotlib).

    python -m tools.render_scene --seed 3 --out scene.png
    python -m tools.render_scene --seed 3 --planner classical --out episode.png   # runs one search episode

Colours: walls black, furniture grey (darker = taller), objects red (green once found), start blue,
trajectory orange, mapped-occupied cells purple tint, RGB-seen cells light yellow tint.
"""
from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from dn_sim.scenes.indoor import IndoorSceneGenerator, Scene


def save_png(path: str | Path, rgb: np.ndarray):
    """Write an (H, W, 3) uint8 image as PNG."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def render(scene: Scene, *, trajectory=None, found: set[int] | None = None, world_model=None,
           scale: int = 4) -> np.ndarray:
    """Image with x to the right and y up (row 0 = max y). One scene cell = `scale` pixels."""
    h = scene.height
    img = np.full(h.shape + (3,), 255, dtype=np.float32)
    furn = (h > 0.01) & (h < scene.ceiling - 1e-6)
    shade = 200 - 120 * np.clip(h / 2.2, 0, 1)
    img[furn] = shade[furn, None]
    img[h >= scene.ceiling - 1e-6] = 0
    if world_model is not None:
        cov = world_model.coverage
        f = int(round(cov.spec.resolution / scene.spec.resolution))
        seen = np.kron(cov.seen, np.ones((f, f), dtype=bool))[:h.shape[0], :h.shape[1]]
        img[seen & ~furn & (h < scene.ceiling - 1e-6)] = [255, 250, 205]
        occ = world_model.occ
        f2 = int(round(occ.spec.resolution / scene.spec.resolution))
        om = np.kron(occ.occupied_mask(), np.ones((f2, f2), dtype=bool))[:h.shape[0], :h.shape[1]]
        img[om] = img[om] * 0.5 + np.array([128, 0, 128]) * 0.5
    img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)

    def px(xy):
        ij = (np.asarray(xy, dtype=float)[..., :2] - np.asarray(scene.spec.origin)) / scene.spec.resolution * scale
        return ij.astype(int)

    def dot(xy, color, r=3):
        i, j = px(xy)
        img[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = color

    if trajectory is not None and len(trajectory) > 1:
        tr = np.asarray(trajectory)
        for a, b in zip(tr[:-1], tr[1:]):
            for t in np.linspace(0, 1, 12):
                dot(a + (b - a) * t, [255, 140, 0], r=1)
    for o in scene.objects:
        dot(o.position, [0, 170, 0] if found and o.id in found else [220, 0, 0], r=4)
    dot(scene.start_position, [0, 0, 255], r=4)
    # array is [ix, iy]; image wants rows = -y, cols = x
    return np.flipud(np.transpose(img, (1, 0, 2))).clip(0, 255).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--planner", choices=["none", "oracle", "classical", "random"], default="none")
    ap.add_argument("--out", default="scene.png")
    args = ap.parse_args(argv)
    if args.planner == "none":
        scene = IndoorSceneGenerator().generate(args.seed)
        save_png(args.out, render(scene))
    else:
        from dn_core.planning.planners import ClassicalPlanner, OraclePlanner, RandomPlanner
        from dn_sim.tasks.search_abstract import AbstractSearchEnv, run_episode
        env = AbstractSearchEnv()
        planner = {"oracle": OraclePlanner, "classical": ClassicalPlanner, "random": RandomPlanner}[args.planner]()
        m = run_episode(env, planner, args.seed)
        save_png(args.out, render(env.scene, trajectory=env.trajectory, found=set(env.found), world_model=env.wm))
        print({k: m[k] for k in ("n_found", "n_objects", "time", "done_reason")})
    print(args.out)


if __name__ == "__main__":
    main()
