"""The Sprint 1 test cases, set up for FEA exactly as they are tested.

Numbers come from experiments/cad/geometry.json (the specimen and test
design), with the same values built in as a fallback. Geometry is built in
the "model frame" of geometry.json:

  specimen bar  x = length (80), y = width b (10), z = thickness h (4);
                loaded down (-z) onto the 10 mm face at mid-span.
  L-bracket     outer corner at the origin; leg A along +X (z 0..4), leg B
                along +Z (x 0..4), width along +Y. Leg A is bolted to the
                wall, the load hangs from leg B's hole, pulling -X.

Print orientation only changes which way the layers run, so it enters as the
material's build direction in this frame (``build_direction``).

Run as a script to print the datasheet-FEA failure load F_fea for every
round-1 configuration, which Model 1 needs as its baseline:

    python -m engines.fea.cases --material material.json [--csv out.csv]

where material.json is a contract MaterialModel (SI units, with the
across-layer fields filled in for FDM).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import trimesh

from .inputs import FEAJob, MeshOptions

try:
    from ...contracts import (BoxRegion, FaceRegion, Load, MaterialModel, PatchRegion,
                              PlaneRegion, Support, Vec3)
except ImportError:  # pragma: no cover
    from contracts import (BoxRegion, FaceRegion, Load, MaterialModel, PatchRegion,  # type: ignore
                           PlaneRegion, Support, Vec3)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
GEOMETRY_JSON = os.path.join(REPO_ROOT, "experiments", "cad", "geometry.json")

DEFAULTS = {
    "specimen_bar": {"length": 80.0, "width_b": 10.0, "thickness_h": 4.0,
                     "test": {"span_L": 64.0}},
    "l_bracket": {"leg_length": 40.0, "width": 20.0, "thickness": 4.0, "hole_diameter": 5.5,
                  "hole_center_from_outer_face": 32.0, "hole_center_across_width": 10.0,
                  "variants": {"sharp": {"inside_fillet_radius": 0.0},
                               "fillet5": {"inside_fillet_radius": 5.0}}},
}

# Build direction (printer +Z) in the model frame, per print orientation.
BUILD_DIRECTION = {
    ("bar", "flat"): (0.0, 0.0, 1.0),      # 80 x 10 face on the bed
    ("bar", "edge"): (0.0, 1.0, 0.0),      # 80 x 4 face on the bed
    ("bar", "upright"): (1.0, 0.0, 0.0),   # 10 x 4 end on the bed: bending crosses layers
    ("bracket", "side"): (0.0, 1.0, 0.0),  # L outline on the bed
    ("bracket", "standing"): (0.0, 0.0, 1.0),  # leg A's outer face on the bed
}


def V(x, y, z) -> Vec3:
    return Vec3(x=float(x), y=float(y), z=float(z))


def load_geometry(path: str | None = None) -> dict:
    path = path or GEOMETRY_JSON
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return DEFAULTS


def make_test_parts(out_dir: str, geometry: dict | None = None) -> dict[str, str]:
    """Write the bar and both bracket variants as STL (mm, model frame)."""
    from . import testgeom

    g = geometry or load_geometry()
    bar, br = g["specimen_bar"], g["l_bracket"]
    os.makedirs(out_dir, exist_ok=True)
    paths = {"bar": testgeom.box(os.path.join(out_dir, "specimen_bar.stl"), bar["length"],
                                 bar["width_b"], bar["thickness_h"], size=2.0)}
    for name, v in br["variants"].items():
        paths[f"bracket_{name}"] = testgeom.l_bracket(
            os.path.join(out_dir, f"l_bracket_{name}.stl"), fillet=v["inside_fillet_radius"],
            leg=br["leg_length"], width=br["width"], thickness=br["thickness"],
            hole_d=br["hole_diameter"], hole_from_outer=br["hole_center_from_outer_face"])
    return paths


def with_build_direction(material: MaterialModel, part: str, orientation: str) -> MaterialModel:
    """Copy of an FDM material with its layers set for a print orientation."""
    if not material.is_transversely_isotropic and material.youngs_modulus_across is None:
        return material  # isotropic: orientation does not matter
    return material.model_copy(update={"build_direction": V(*BUILD_DIRECTION[(part, orientation)])})


# --------------------------------------------------------------------------
# Three-point bending of the specimen bar
# --------------------------------------------------------------------------

def bar_three_point_job(stl_path: str, material: MaterialModel, force_n: float = 100.0,
                        span: float | None = None, contact_width: float = 0.5,
                        **job_kwargs) -> FEAJob:
    """Bar resting on two rounded supports ``span`` apart, pushed down at mid-span.

    The STL may be in any position; its longest side is taken as the length,
    its shortest as the thickness (the loading direction), from its bounding
    box. A rounded support touches the bar along a line, so each support and
    the nose act on a strip ``contact_width`` mm wide across the bar. The
    left support is pinned (holds all three directions), the right one is a
    roller (holds only the loading direction); both let the bar tilt.
    """
    m = trimesh.load_mesh(stl_path, force="mesh")
    lo, hi = m.bounds
    ext = hi - lo
    ax_len, ax_thk = int(np.argmax(ext)), int(np.argmin(ext))
    span = span or load_geometry()["specimen_bar"]["test"]["span_L"]
    mid = (lo[ax_len] + hi[ax_len]) / 2

    def strip(center, at_max: bool):
        a, b = lo.copy() - 1.0, hi.copy() + 1.0
        a[ax_len], b[ax_len] = center - contact_width / 2, center + contact_width / 2
        face = hi[ax_thk] if at_max else lo[ax_thk]
        a[ax_thk], b[ax_thk] = face - 0.01, face + 0.01
        return BoxRegion(min=V(*a), max=V(*b))

    axis = "xyz"[ax_thk]
    down = np.zeros(3)
    down[ax_thk] = -1.0
    supports = [
        Support(id="support-left", region=strip(mid - span / 2, False), kind="pinned"),
        Support(id="support-right", region=strip(mid + span / 2, False), kind="roller",
                fixed_axes=[axis]),
    ]
    loads = [Load(id="nose", region=strip(mid, True), magnitude=force_n, direction=V(*down))]
    return FEAJob(stl_path=stl_path, units="mm", material=material, supports=supports,
                  loads=loads, **job_kwargs)


def flexural_stress(force_n: float, span: float, b: float, h: float) -> float:
    """Beam theory: sigma_f = 3 F L / (2 b h^2), in Pa for N and mm."""
    return 3 * force_n * span / (2 * b * h ** 2) * 1e6


# --------------------------------------------------------------------------
# L-bracket hung from a wall
# --------------------------------------------------------------------------

def hole_wall_faces(stl_path: str, center, axis, radius: float, tol: float = 0.25) -> list[int]:
    """STL triangles on a cylindrical hole wall (for loads through a hole)."""
    m = trimesh.load_mesh(stl_path, force="mesh", process=True)
    c = np.asarray(center, float)
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    rel = m.triangles_center - c
    radial = rel - np.outer(rel @ a, a)
    r = np.linalg.norm(radial, axis=1)
    sideways = np.abs(m.face_normals @ a) < 0.3
    return np.flatnonzero((np.abs(r - radius) < tol) & sideways).tolist()


def l_bracket_job(stl_path: str, material: MaterialModel, force_n: float = 50.0,
                  geometry: dict | None = None, washer_od: float = 10.0,
                  **job_kwargs) -> FEAJob:
    """The bracket test of geometry.json: leg A bolted to a wall, the load
    hanging from leg B's hole, straight down (-X in the model frame).

    Supports, as geometry.json suggests: the washer annulus on leg A's outer
    face is fixed; the rest of that face bears on the wall (its Z movement is
    held, a first approximation of contact that can only push). The load is
    spread over leg B's hole wall, where the S-hook wire bears.
    """
    g = (geometry or load_geometry())["l_bracket"]
    t = g["thickness"]
    hc, hy, r = g["hole_center_from_outer_face"], g["hole_center_across_width"], g["hole_diameter"] / 2
    washer = PatchRegion(point=V(hc, hy, 0.0), normal=V(0, 0, -1), radius=washer_od / 2,
                         normal_tolerance_deg=10)
    wall = PlaneRegion(point=V(0, 0, 0), normal=V(0, 0, -1), tolerance=0.01)
    hole_b = hole_wall_faces(stl_path, center=(t / 2, hy, hc), axis=(1, 0, 0), radius=r)
    if not hole_b:
        raise ValueError("Could not find leg B's hole wall in the STL; is it in the model frame?")
    supports = [Support(id="washer", region=washer, kind="fixed"),
                Support(id="wall", region=wall, kind="roller", fixed_axes=["z"])]
    loads = [Load(id="s-hook", region=FaceRegion(face_ids=hole_b), magnitude=force_n,
                  direction=V(-1, 0, 0))]
    return FEAJob(stl_path=stl_path, units="mm", material=material, supports=supports,
                  loads=loads, **job_kwargs)


# --------------------------------------------------------------------------
# F_fea table for Model 1
# --------------------------------------------------------------------------

def failure_load_table(material: MaterialModel, out_dir: str, mesh: MeshOptions | None = None,
                       convergence_check: bool = True) -> list[dict]:
    """Datasheet-FEA failure load for every bar orientation and bracket
    variant/orientation. With linear FEA the failure load does not depend on
    the load used, so each case is solved once at a nominal load."""
    from .solver import run_fea

    paths = make_test_parts(out_dir)
    g = load_geometry()
    rows = []
    for orient in ("flat", "edge", "upright"):
        mat = with_build_direction(material, "bar", orient)
        job = bar_three_point_job(paths["bar"], mat, mesh=mesh or MeshOptions(),
                                  convergence_check=convergence_check)
        res, _ = run_fea(job, return_fields=False)
        rows.append(_row("specimen_bar", orient, res, g, paths["bar"]))
    for variant in g["l_bracket"]["variants"]:
        for orient in ("side", "standing"):
            mat = with_build_direction(material, "bracket", orient)
            job = l_bracket_job(paths[f"bracket_{variant}"], mat, mesh=mesh or MeshOptions(),
                                convergence_check=convergence_check)
            res, _ = run_fea(job, return_fields=False)
            rows.append(_row(f"l_bracket_{variant}", orient, res, g, paths[f"bracket_{variant}"]))
    return rows


def _row(part, orient, res, g, stl_path: str | None = None) -> dict:
    h = res.hotspots[0] if res.hotspots else None
    geo = {"min_section_mm2": None, "wall_mm": None}
    if h is not None and stl_path:  # Model 1 inputs 12 and 13 (geometry at the hotspot)
        from ..model1.hotspot_geometry import hotspot_features
        mesh = trimesh.load_mesh(stl_path, force="mesh")
        geo = hotspot_features(mesh, h.location.as_tuple(), h.principal_direction.as_tuple())
    return {
        "part": part, "orientation": orient, "material": res.material,
        "f_fea_n": round(res.failure_load.value, 2) if res.failure_load else None,
        "governing": res.governing,
        "min_safety_factor_at_applied": round(res.min_safety_factor.value, 3),
        "applied_n": res.applied_force.value if res.applied_force else None,
        "hotspot_mm": [round(v, 2) for v in h.location.as_tuple()] if h else None,
        "angle_to_layers_deg": round(h.angle_to_layers_deg, 1) if h and h.angle_to_layers_deg is not None else None,
        "stress_concentration": round(res.stress_concentration.value, 3) if res.stress_concentration else None,
        "principal_direction": [round(v, 4) for v in h.principal_direction.as_tuple()] if h else None,
        "min_section_mm2": round(geo["min_section_mm2"], 3) if geo["min_section_mm2"] else None,
        "wall_mm": round(geo["wall_mm"], 3) if geo["wall_mm"] else None,
        "sharp_corner": bool(h and h.at_sharp_inside_corner),
        "converged": h.converged if h else None,
        "elements": res.mesh.elements, "seconds": round(res.elapsed_s, 1),
        "warnings": " | ".join(res.warnings),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="F_fea for the Sprint 1 test pieces")
    ap.add_argument("--material", required=True, help="MaterialModel JSON file (SI units)")
    ap.add_argument("--csv", help="write the table here")
    ap.add_argument("--work", default="fea_cases", help="folder for the generated STLs")
    ap.add_argument("--no-convergence", action="store_true", help="skip the coarse re-solve")
    a = ap.parse_args(argv)
    with open(a.material) as f:
        material = MaterialModel.model_validate_json(f.read())
    rows = failure_load_table(material, a.work, convergence_check=not a.no_convergence)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    wr = csv.DictWriter(sys.stdout, fieldnames=["part", "orientation", "f_fea_n", "governing",
                                                 "hotspot_mm", "angle_to_layers_deg", "sharp_corner"],
                        extrasaction="ignore")
    wr.writeheader()
    wr.writerows(rows)


if __name__ == "__main__":
    main()
