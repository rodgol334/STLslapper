"""Map the contract's Region types onto boundary facets of the volume mesh.

The volume mesh's surface is not the STL's triangles (Gmsh remeshes it), so
each region is evaluated on the facets of the tetrahedral mesh:

* FaceRegion  : each boundary facet is matched to its nearest STL triangle;
                it is selected if that triangle is one the user clicked.
* PatchRegion : facet centroid within ``radius`` of ``point`` and facet normal
                within ``normal_tolerance_deg`` of ``normal``.
* BoxRegion   : facet centroid inside the box.
* PlaneRegion : facet centroid within ``tolerance`` of the plane, and (if
                ``same_facing_only``) facet normal within 60 degrees of it.

All region coordinates are in the STL's own units; ``scale`` converts them
to metres (the mesh is already in metres).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

try:  # app.engines.fea as a package, or engines.fea with server/app on sys.path
    from ...contracts import BoxRegion, FaceRegion, PatchRegion, PlaneRegion
except ImportError:  # pragma: no cover
    from contracts import BoxRegion, FaceRegion, PatchRegion, PlaneRegion  # type: ignore


@dataclass
class Boundary:
    facets: np.ndarray     # (n,) boundary facet indices into mesh.facets
    centroids: np.ndarray  # (n, 3), metres
    normals: np.ndarray    # (n, 3), unit, pointing out of the part
    areas: np.ndarray      # (n,), m^2


def boundary_of(mesh) -> Boundary:
    """Boundary facets of a skfem MeshTet with outward normals."""
    facets = mesh.boundary_facets()
    p = mesh.p
    tri = mesh.facets[:, facets]
    a, b, c = p[:, tri[0]].T, p[:, tri[1]].T, p[:, tri[2]].T
    n = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(n, axis=1)
    n = n / (2 * areas[:, None])
    centroids = (a + b + c) / 3
    tet = mesh.f2t[0, facets]
    tet_centroids = p[:, mesh.t[:, tet]].mean(axis=1).T
    flip = np.einsum("ij,ij->i", n, centroids - tet_centroids) < 0
    n[flip] *= -1
    return Boundary(facets=facets, centroids=centroids, normals=n, areas=areas)


class RegionError(ValueError):
    """A support or load region selects nothing. The message is for the user."""


def _vec(v) -> np.ndarray:
    return np.asarray(v.as_tuple(), float)


def select(region, bnd: Boundary, scale: float, surface: trimesh.Trimesh | None = None,
           nearest_triangle: np.ndarray | None = None) -> np.ndarray:
    """Return a boolean mask over ``bnd.facets``."""
    c, n = bnd.centroids, bnd.normals
    if isinstance(region, FaceRegion):
        if nearest_triangle is None:
            raise ValueError("FaceRegion needs the nearest STL triangle for each facet")
        ids = np.asarray(region.face_ids)
        if surface is not None and ids.max() >= len(surface.faces):
            raise RegionError("Some selected faces do not exist in this STL "
                              "(was the file changed after selecting?).")
        return np.isin(nearest_triangle, ids)
    if isinstance(region, PatchRegion):
        d = np.linalg.norm(c - _vec(region.point) * scale, axis=1)
        cosang = n @ _vec(region.normal)
        return (d <= region.radius * scale) & (cosang >= np.cos(np.radians(region.normal_tolerance_deg)))
    if isinstance(region, BoxRegion):
        lo, hi = _vec(region.min) * scale, _vec(region.max) * scale
        eps = 1e-9
        return np.all((c >= lo - eps) & (c <= hi + eps), axis=1)
    if isinstance(region, PlaneRegion):
        nn = _vec(region.normal)
        dist = np.abs((c - _vec(region.point) * scale) @ nn)
        mask = dist <= region.tolerance * scale
        if region.same_facing_only:
            mask &= (n @ nn) >= 0.5
        return mask
    raise TypeError(f"Unknown region type {type(region).__name__}")


def nearest_triangles(surface: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Index of the STL triangle closest to each point (both in metres)."""
    _, _, tri = trimesh.proximity.closest_point(surface, points)
    return np.asarray(tri, dtype=np.int64)


def surface_samples(surface: trimesh.Trimesh, count: int = 40_000, seed: int = 0):
    """Evenly spread points on the part's surface, with the normal and STL
    triangle of each. Used to find where supports and loads are before the
    volume mesh exists, so the mesh can be made finer there."""
    pts, tri = trimesh.sample.sample_surface_even(surface, count, seed=seed)
    # sample_surface_even can return fewer points; that is fine
    return pts, surface.face_normals[tri], tri


def region_points(region, samples, scale: float, surface: trimesh.Trimesh) -> np.ndarray:
    """Sample points (metres) that fall in ``region``."""
    pts, normals, tri = samples
    bnd = Boundary(facets=np.arange(len(pts)), centroids=pts, normals=normals,
                   areas=np.ones(len(pts)))
    mask = select(region, bnd, scale, surface, tri)
    return pts[mask]
