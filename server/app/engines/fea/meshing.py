"""STL surface -> tetrahedral volume mesh, using Gmsh.

The STL is loaded and checked with trimesh, scaled to metres, then handed to
Gmsh. Gmsh splits the triangle soup into smooth patches (classifySurfaces),
rebuilds a surface it can remesh, and fills the inside with tetrahedra.
If remeshing the surface fails (common on noisy scans), it falls back to
using the STL's own triangles as the boundary.

Gmsh keeps global state, so this must run in one thread per process. The
job queue already runs FEA in worker processes.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import trimesh

from .inputs import MeshOptions


REFINE_FACTOR = 4          # smallest element near supports and loads = size / this
MIN_FACETS_PER_REGION = 40  # refine a support or load region until it has about this many
MAX_REFINE_POINTS = 4000


class MeshingError(RuntimeError):
    """The part could not be turned into a volume mesh. The message is
    written for the user."""


@dataclass
class VolumeMesh:
    points: np.ndarray        # (3, n_nodes), metres
    tets: np.ndarray          # (4, n_tets)
    surface: trimesh.Trimesh  # the STL, scaled to metres, after repair
    size: float               # target element size used, metres
    method: str               # "remeshed" or "stl_surface"
    notes: list[str] = field(default_factory=list)


def load_surface(stl_path: str, scale: float) -> tuple[trimesh.Trimesh, list[str]]:
    """Load, repair and scale the STL. Raises MeshingError if it does not
    enclose a volume."""
    notes: list[str] = []
    try:
        mesh = trimesh.load_mesh(stl_path, force="mesh", process=True)
    except Exception as exc:  # trimesh raises many types on bad files
        raise MeshingError(f"Could not read the STL file: {exc}") from exc
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise MeshingError("The file contains no triangles.")

    if not mesh.is_watertight:
        mesh.merge_vertices()
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        if mesh.is_watertight:
            notes.append("The STL had small gaps that were closed automatically.")
    if not mesh.is_watertight:
        raise MeshingError(
            "The STL is not a closed solid (it has holes or loose edges), so it "
            "has no inside to fill with elements. Repair it in your slicer or "
            "CAD tool (for example, export again as a solid) and upload again."
        )
    if mesh.body_count > 1:
        notes.append(f"The STL contains {mesh.body_count} separate bodies; they are analysed "
                     "together but do not touch, so each needs its own support.")
    if mesh.volume < 0:
        mesh.invert()

    mesh.apply_scale(scale)
    return mesh, notes


def default_size(surface: trimesh.Trimesh) -> float:
    """Element size from the part: about half its typical wall thickness.

    For a thin-walled part, 2 * volume / area is close to its wall thickness,
    so half of that puts 2 to 3 quadratic elements through each wall, which is
    enough for bending stresses within a few percent.
    """
    thickness = 2.0 * surface.volume / surface.area
    diag = float(np.linalg.norm(surface.extents))
    return max(0.5 * thickness, diag / 200.0)


def _run_gmsh(stl_file: str, size: float, opts: MeshOptions, remesh: bool,
              refine_points: list | None = None):
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("part")
        gmsh.merge(stl_file)
        angle = math.radians(opts.feature_angle_deg)
        if remesh:
            gmsh.model.mesh.classifySurfaces(angle, True, True, math.pi)
            gmsh.model.mesh.createGeometry()
        else:
            gmsh.model.mesh.classifySurfaces(angle, True, False, math.pi)
            gmsh.model.mesh.createGeometry()
        surfaces = [s[1] for s in gmsh.model.getEntities(2)]
        loop = gmsh.model.geo.addSurfaceLoop(surfaces)
        gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()

        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size / REFINE_FACTOR)
        if refine_points:
            # Finer elements where supports and loads act, so a narrow contact
            # strip or a small patch is covered by enough facets and the local
            # stresses resolve. Each entry is (points, local element size).
            field = gmsh.model.mesh.field
            ths = []
            for pts_xyz, h_local in refine_points:
                pts = [gmsh.model.geo.addPoint(*p) for p in pts_xyz]
                gmsh.model.geo.synchronize()
                d = field.add("Distance")
                field.setNumbers(d, "PointsList", pts)
                th = field.add("Threshold")
                field.setNumber(th, "InField", d)
                field.setNumber(th, "SizeMin", h_local)
                field.setNumber(th, "SizeMax", size)
                field.setNumber(th, "DistMin", h_local)
                field.setNumber(th, "DistMax", h_local + size)
                ths.append(th)
            mn = field.add("Min")
            field.setNumbers(mn, "FieldsList", ths)
            field.setAsBackgroundMesh(mn)
        gmsh.model.mesh.generate(3)

        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        etypes, _, enodes = gmsh.model.mesh.getElements(3)
        tets = None
        for et, en in zip(etypes, enodes):
            if et == 4:  # 4-node tetrahedron
                tets = np.asarray(en, dtype=np.int64).reshape(-1, 4)
        if tets is None or len(tets) == 0:
            raise MeshingError("Gmsh produced no tetrahedra.")
        coords = np.asarray(coords).reshape(-1, 3)
        tag_to_row = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
        tag_to_row[node_tags.astype(np.int64)] = np.arange(len(node_tags))
        tets = tag_to_row[tets]
        used, inverse = np.unique(tets, return_inverse=True)
        points = coords[used].T.copy()
        tets = inverse.reshape(-1, 4).T.copy()
        return points, tets
    finally:
        gmsh.finalize()


def _fix_orientation(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    a, b, c, d = (points[:, tets[i]] for i in range(4))
    vol = np.einsum("ij,ij->j", np.cross(b - a, c - a, axis=0), d - a)
    bad = vol < 0
    t = tets.copy()
    t[1, bad], t[2, bad] = tets[2, bad], tets[1, bad]
    return t


def volume_mesh(stl_path: str, scale: float, opts: MeshOptions | None = None,
                refine=None) -> VolumeMesh:
    """Mesh the STL. ``refine(surface, size)`` may return a list of
    (points in metres, local element size) pairs to mesh more finely."""
    opts = opts or MeshOptions()
    surface, notes = load_surface(stl_path, scale)
    size = opts.size * scale if opts.size else default_size(surface)
    refine_points = refine(surface, size) if refine else None
    if refine_points:
        rng = np.random.default_rng(0)
        per = MAX_REFINE_POINTS // len(refine_points)
        refine_points = [(p if len(p) <= per else p[rng.choice(len(p), per, replace=False)], h)
                         for p, h in refine_points if len(p)]

    with tempfile.TemporaryDirectory() as tmp:
        stl_file = os.path.join(tmp, "part.stl")
        surface.export(stl_file)

        last_error: Exception | None = None
        for remesh in (True, False):
            h = size
            try:
                for _ in range(4):
                    points, tets = _run_gmsh(stl_file, h, opts, remesh, refine_points)
                    if tets.shape[1] <= opts.max_elements:
                        break
                    factor = (tets.shape[1] / opts.max_elements) ** (1 / 3) * 1.1
                    h *= factor
                    notes_msg = (f"Mesh coarsened to stay under {opts.max_elements:,} elements; "
                                 "peak stresses may be less accurate.")
                    if notes_msg not in notes:
                        notes.append(notes_msg)
                else:
                    raise MeshingError("Could not get the mesh under the element limit.")
                tets = _fix_orientation(points, tets)
                method = "remeshed" if remesh else "stl_surface"
                if not remesh:
                    notes.append("The surface could not be remeshed, so the STL's own triangles "
                                 "were used. Long thin triangles in the STL can lower accuracy.")
                return VolumeMesh(points=points, tets=tets, surface=surface, size=h,
                                  method=method, notes=notes)
            except MeshingError as exc:
                last_error = exc
            except Exception as exc:  # gmsh raises plain Exception
                last_error = exc
        raise MeshingError(
            "The volume mesher failed on this part. This usually means the STL "
            f"has self-intersections. Details: {last_error}"
        )
