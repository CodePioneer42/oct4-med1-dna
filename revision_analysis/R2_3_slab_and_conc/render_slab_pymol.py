#!/usr/bin/env python3
"""Headless PyMOL orthographic 3D bead-and-bond renderer for slab box snapshots.

Matches /home/tjh/TJH/paper_analysis/render_snapshot_pymol.py lighting,
orthoscopic camera, and CGO bead/bond styling, while safely skipping
cross-PBC bond segments (> 2.0 nm) so periodic box wrapping stays clean.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct

from pymol import cmd
from pymol.cgo import COLOR, CYLINDER, SPHERE


def rgb(hex_color: str) -> list[float]:
    return [int(hex_color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]


def render() -> None:
    scene_path = Path(os.environ["SLAB_PYMOL_SCENE"])
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    points = list(struct.iter_unpack("<fff", scene_path.with_suffix(".bin").read_bytes()))

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("orthoscopic", 1)
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 1)
    cmd.set("ambient", 0.48)
    cmd.set("direct", 0.55)
    cmd.set("specular", 0.12)
    cmd.set("shininess", 25)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_trace_fog", 0)
    cmd.set("max_threads", 8)

    color = rgb(scene["color"])
    radius = float(scene["radius"])
    cyl_radius = radius * 0.55
    max_bond_sq = 2.0 * 2.0

    obj: list[float] = [COLOR] + color
    offset = 0
    for n_beads in scene["chain_lengths"]:
        xyz = points[offset : offset + n_beads]
        offset += n_beads
        for pt in xyz:
            obj.extend([SPHERE, pt[0], pt[1], pt[2], radius])
        for a, b in zip(xyz[:-1], xyz[1:]):
            dx = a[0] - b[0]
            dy = a[1] - b[1]
            dz = a[2] - b[2]
            if dx * dx + dy * dy + dz * dz <= max_bond_sq:
                obj.extend(
                    [CYLINDER, a[0], a[1], a[2], b[0], b[1], b[2], cyl_radius]
                    + color
                    + color
                )

    cmd.load_cgo(obj, "med1_slab")

    width, height = scene["pixels"]
    half_y = float(scene["half_span"][1])
    fov = 20.0
    distance = half_y / math.tan(math.radians(fov / 2.0))
    depth = max(abs(pt[2]) for pt in points) + 5.0

    cmd.viewport(width, height)
    cmd.set("field_of_view", fov)
    cmd.set_view([
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, -float(distance),
        0.0, 0.0, 0.0,
        float(distance - depth), float(distance + depth), fov,
    ])
    cmd.ray(width, height)
    cmd.png(scene["output"], dpi=600)


render()
