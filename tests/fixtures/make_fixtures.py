"""Regenerate the test STLs:  pip install trimesh manifold3d && python tests/fixtures/make_fixtures.py

All sizes in mm. The L-bracket matches the blueprint's first CAD design: 40 mm legs,
20 mm wide, 4 mm thick, one 5 mm hole per leg, with a sharp or 5 mm filleted inside corner.
"""
import os

import numpy as np
import trimesh
from trimesh.creation import box, cylinder

HERE = os.path.dirname(os.path.abspath(__file__))


def l_bracket(fillet: float = 0.0) -> trimesh.Trimesh:
    h = box(extents=(40, 20, 4)); h.apply_translation((20, 10, 2))
    v = box(extents=(4, 20, 40)); v.apply_translation((2, 10, 20))
    m = trimesh.boolean.union([h, v])
    if fillet:
        r = fillet
        blk = box(extents=(r, 20, r)); blk.apply_translation((4 + r / 2, 10, 4 + r / 2))
        cyl = cylinder(radius=r, height=22, sections=64)
        cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
        cyl.apply_translation((4 + r, 10, 4 + r))
        m = trimesh.boolean.union([m, trimesh.boolean.difference([blk, cyl])])
    c1 = cylinder(radius=2.5, height=10, sections=48); c1.apply_translation((28, 10, 2))
    c2 = cylinder(radius=2.5, height=10, sections=48)
    c2.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    c2.apply_translation((2, 10, 28))
    return trimesh.boolean.difference([m, c1, c2])


def hollow_box() -> trimesh.Trimesh:
    outer = box(extents=(30, 30, 30))
    inner = box(extents=(20, 20, 20))
    inner.invert()  # inward-facing shell = sealed cavity
    return trimesh.util.concatenate([outer, inner])


def thin_plate() -> trimesh.Trimesh:
    return box(extents=(50, 30, 0.5))


def t_overhang() -> trimesh.Trimesh:
    # a "T" standing on its stem: the bar's underside is a 90 degree overhang
    stem = box(extents=(6, 10, 30)); stem.apply_translation((0, 0, 15))
    bar = box(extents=(40, 10, 6)); bar.apply_translation((0, 0, 33))
    return trimesh.boolean.union([stem, bar])


def open_box() -> trimesh.Trimesh:
    m = box(extents=(10, 10, 10))
    m.update_faces(np.arange(len(m.faces)) > 1)  # drop two triangles: not watertight
    m.remove_unreferenced_vertices()
    return m


if __name__ == "__main__":
    parts = {
        "bracket_sharp.stl": l_bracket(0.0),
        "bracket_fillet.stl": l_bracket(5.0),
        "hollow_box.stl": hollow_box(),
        "thin_plate.stl": thin_plate(),
        "t_overhang.stl": t_overhang(),
        "open_box.stl": open_box(),
    }
    for name, mesh in parts.items():
        mesh.export(os.path.join(HERE, name))
        print(name, len(mesh.faces), "watertight" if mesh.is_watertight else "open")
