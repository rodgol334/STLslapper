"""Geometry at the FEA hotspot, for Model 1's inputs 12 and 13.

* min_section_mm2: area of the cross-section through the hotspot, cut
  perpendicular to the principal stress direction (the section that carries
  that stress). Only the piece of the section containing the hotspot counts.
* wall_mm: wall thickness at the hotspot, by a ray cast from the nearest
  surface point straight inward.

Both from the STL itself, in millimetres.
"""

from __future__ import annotations

import numpy as np
import trimesh


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero direction")
    return v / n


def section_area_mm2(mesh: trimesh.Trimesh, point_mm, normal) -> float | None:
    """Area of the closed cross-section region that contains (or is nearest to) the point."""
    p = np.asarray(point_mm, float)
    n = _unit(normal)
    # Nudge the plane a hair inward so a hotspot on an edge does not miss the part.
    sec = mesh.section(plane_origin=p, plane_normal=n)
    if sec is None:
        return None
    planar, to_3d = sec.to_2D()
    polys = list(planar.polygons_full)
    if not polys:
        return None
    from shapely.geometry import Point

    inv = np.linalg.inv(to_3d)
    q = (inv @ np.append(p, 1.0))[:2]
    pt = Point(q)
    best = min(polys, key=lambda poly: poly.distance(pt))
    return float(best.area)


def wall_thickness_mm(mesh: trimesh.Trimesh, point_mm) -> float | None:
    """Distance through the part from the surface point nearest ``point_mm``,
    along the inward normal of that surface."""
    closest, _, tri = trimesh.proximity.closest_point(mesh, [point_mm])
    origin = closest[0]
    inward = -mesh.face_normals[tri[0]]
    start = origin + inward * 1e-4 * max(mesh.scale, 1.0)
    locs, _, _ = mesh.ray.intersects_location([start], [inward])
    if len(locs) == 0:
        return None
    d = np.linalg.norm(locs - origin, axis=1)
    d = d[d > 1e-6]
    return float(d.min()) if len(d) else None


def hotspot_features(mesh_mm: trimesh.Trimesh, location_mm, principal_direction) -> dict:
    area = section_area_mm2(mesh_mm, location_mm, principal_direction)
    wall = wall_thickness_mm(mesh_mm, location_mm)
    return {"min_section_mm2": area, "wall_mm": wall}
