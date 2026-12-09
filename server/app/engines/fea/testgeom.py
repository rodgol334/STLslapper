"""Test geometry for verifying and validating the FEA engine, written as STL.

Dimensions follow experiments/cad/geometry.json (specimen bar and L-bracket)
from the specimen design work, and section 9 of the blueprint (cantilever,
plate with a hole). All in millimetres. Built with Gmsh's OpenCASCADE kernel
so no CAD program is needed; the printed parts come from the STEP files in
experiments/cad/.
"""

from __future__ import annotations

import os


def _export(path: str, size: float) -> str:
    import gmsh
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 96)
    gmsh.model.mesh.generate(2)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    gmsh.write(path)
    return path


def _start(name: str):
    import gmsh
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.model.add(name)
    return gmsh


def box(path: str, lx: float, ly: float, lz: float, size: float | None = None) -> str:
    """A rectangular block from the origin to (lx, ly, lz)."""
    gmsh = _start("box")
    try:
        gmsh.model.occ.addBox(0, 0, 0, lx, ly, lz)
        return _export(path, size or min(lx, ly, lz))
    finally:
        gmsh.finalize()


def specimen_bar(path: str) -> str:
    """ISO 178 bar, 80 x 10 x 4 mm, lying flat: x = length, y = width, z = thickness."""
    return box(path, 80.0, 10.0, 4.0, size=2.0)


def l_bracket(path: str, fillet: float = 0.0, leg: float = 40.0, width: float = 20.0,
              thickness: float = 4.0, hole_d: float = 5.5, hole_from_outer: float = 32.0) -> str:
    """L-bracket in the specimen thread's frame: outer corner at the origin,
    leg A along +X (z 0..t), leg B along +Z (x 0..t), width along +Y.
    One hole per leg, ``hole_from_outer`` from the outer faces, centred on the width."""
    gmsh = _start("l_bracket")
    try:
        occ = gmsh.model.occ
        t, f = thickness, fillet
        # L outline in the XZ plane (y = 0), extruded along +Y
        P = lambda x, z: occ.addPoint(x, 0, z)
        p0, p1, p2 = P(0, 0), P(leg, 0), P(leg, t)
        p5, p6 = P(t, leg), P(0, leg)
        curves = [occ.addLine(p0, p1), occ.addLine(p1, p2)]
        if f > 0:
            p3, p4, c = P(t + f, t), P(t, t + f), P(t + f, t + f)
            curves += [occ.addLine(p2, p3), occ.addCircleArc(p3, c, p4), occ.addLine(p4, p5)]
        else:
            p3 = P(t, t)
            curves += [occ.addLine(p2, p3), occ.addLine(p3, p5)]
        curves += [occ.addLine(p5, p6), occ.addLine(p6, p0)]
        surf = occ.addPlaneSurface([occ.addCurveLoop(curves)])
        ext = occ.extrude([(2, surf)], 0, width, 0)
        vol = [e[1] for e in ext if e[0] == 3][0]
        r = hole_d / 2
        ha = occ.addCylinder(hole_from_outer, width / 2, -1, 0, 0, thickness + 2, r)
        hb = occ.addCylinder(-1, width / 2, hole_from_outer, thickness + 2, 0, 0, r)
        occ.cut([(3, vol)], [(3, ha), (3, hb)])
        return _export(path, 1.5)
    finally:
        gmsh.finalize()


def plate_with_hole_quarter(path: str, half_width: float = 25.0, half_length: float = 50.0,
                            radius: float = 2.5, half_thickness: float = 1.0) -> str:
    """One eighth of a plate with a central hole (symmetric in x, y and z):
    x 0..half_length, y 0..half_width, z 0..half_thickness, hole at the origin."""
    gmsh = _start("plate")
    try:
        occ = gmsh.model.occ
        p = occ.addBox(0, 0, 0, half_length, half_width, half_thickness)
        h = occ.addCylinder(0, 0, -1, 0, 0, half_thickness + 2, radius)
        occ.cut([(3, p)], [(3, h)])
        return _export(path, 2.0)
    finally:
        gmsh.finalize()


def cantilever(path: str, length: float = 100.0, b: float = 10.0, h: float = 10.0) -> str:
    return box(path, length, b, h, size=min(b, h) / 2)


__all__ = ["box", "specimen_bar", "l_bracket", "plate_with_hole_quarter", "cantilever"]
