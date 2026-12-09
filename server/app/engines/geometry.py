"""Geometry engine (blueprint section 7).

``analyze(stl_bytes, ...)`` loads an STL, scales it to millimetres using the
units the user gave, and runs the geometry checks: basic mesh health, wall
thickness (inward ray casts), cross sections, sharp inside corners, holes,
internal cavities, and the process-specific rules for FDM, resin, powder bed,
injection molding, CNC, sheet metal and casting. It returns a
``GeometryReport`` whose findings carry locations in the file's own
coordinates so the viewer can mark them.

Everything here is a rule applied to geometry: no simulation, no AI. Each
finding says how reliable its method is on an STL (section 7, "Features and
how reliably each can be extracted").

``select_region_faces(mesh, region)`` maps a load/support ``Region`` onto STL
triangle indices; the FEA engine reuses it.

Pure functions, no global state, safe to run in a worker process.
"""

from __future__ import annotations

import io
import math
import time

import numpy as np
import trimesh
from shapely.geometry import Polygon

try:  # works both as a package (app.engines.geometry) and from the app/ folder
    from ..contracts import (
        BoxRegion, FaceRegion, FdmParams, Finding, GeometryReport, LengthUnit, PatchRegion, PlaneRegion,
        ProcessId, ProcessParams, Vec3, length_scale_to_mm, rule_value,
    )
except ImportError:  # pragma: no cover
    from contracts import (  # type: ignore
        BoxRegion, FaceRegion, FdmParams, Finding, GeometryReport, LengthUnit, PatchRegion, PlaneRegion,
        ProcessId, ProcessParams, Vec3, length_scale_to_mm, rule_value,
    )

MAX_TRIANGLES = 2_000_000
RAY_SAMPLES = 4000           # faces sampled for thickness and visibility rays
SECTION_SLICES = 25          # cross sections per axis
HOLE_SLICES = 15             # slices per axis when looking for round holes
SHARP_CONCAVE_DEG = 50.0     # concave edges sharper than this count as sharp inside corners
OVERHANG_DEG = 45.0          # FDM: surfaces more than 45 degrees past vertical need support
MAX_MARKERS = 8

# Printer build volumes in mm (X, Y, Z). Values from the manufacturers' spec pages.
PRINTERS: dict[str, dict] = {
    "bambu_p1s": {"label": "Bambu Lab P1S", "volume": (256, 256, 256)},
    "bambu_x1c": {"label": "Bambu Lab X1 Carbon", "volume": (256, 256, 256)},
    "bambu_a1": {"label": "Bambu Lab A1", "volume": (256, 256, 256)},
    "bambu_a1_mini": {"label": "Bambu Lab A1 mini", "volume": (180, 180, 180)},
    "prusa_mk4": {"label": "Prusa MK4", "volume": (250, 210, 220)},
    "prusa_mini": {"label": "Prusa MINI+", "volume": (180, 180, 180)},
    "creality_ender3": {"label": "Creality Ender-3 V2", "volume": (220, 220, 250)},
    "other": {"label": "Other / not listed", "volume": None},
}

# Minimum wall rules of thumb per process, mm (warning below this). FDM uses 2 x nozzle.
MIN_WALL_MM = {
    ProcessId.sla: 0.6,
    ProcessId.sls: 0.8,
    ProcessId.mjf: 0.8,
    ProcessId.injection_molding: 0.8,
    ProcessId.cnc_milling: 1.0,
    ProcessId.cnc_turning: 1.0,
    ProcessId.casting: 3.0,
}


class GeometryError(ValueError):
    """The file can't be analysed (not a mesh, empty, too big)."""


# ---------------------------------------------------------------- loading
def load_mesh(data: bytes, file_type: str = "stl") -> trimesh.Trimesh:
    try:
        mesh = trimesh.load(io.BytesIO(data), file_type=file_type, force="mesh", process=True)
    except Exception as exc:  # trimesh raises many types on bad input
        raise GeometryError(f"could not parse the file ({exc})") from exc
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or len(mesh.faces) == 0:
        raise GeometryError("the file contains no triangles")
    if len(mesh.faces) > MAX_TRIANGLES:
        raise GeometryError(f"the mesh has {len(mesh.faces):,} triangles; the limit is {MAX_TRIANGLES:,}")
    return mesh


# ---------------------------------------------------------------- small helpers
def _v(p, scale: float = 1.0) -> Vec3:
    """Point in mm -> Vec3 in file units (divide by the mm scale)."""
    return Vec3(x=round(float(p[0]) / scale, 4), y=round(float(p[1]) / scale, 4), z=round(float(p[2]) / scale, 4))


def _spread(points: np.ndarray, min_dist: float, limit: int = MAX_MARKERS, weights: np.ndarray | None = None) -> np.ndarray:
    """Pick up to ``limit`` points at least ``min_dist`` apart (most important first)."""
    if len(points) == 0:
        return points.reshape(0, 3)
    order = np.argsort(-weights) if weights is not None else np.arange(len(points))
    chosen: list[np.ndarray] = []
    for i in order:
        p = points[i]
        if all(np.linalg.norm(p - q) >= min_dist for q in chosen):
            chosen.append(p)
            if len(chosen) >= limit:
                break
    return np.array(chosen)


def _sample_faces(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    """Face indices to cast rays from: all faces if few, else an area-weighted sample."""
    count = len(mesh.faces)
    if count <= n:
        return np.arange(count)
    rng = np.random.default_rng(seed)
    p = mesh.area_faces / mesh.area_faces.sum()
    return np.unique(rng.choice(count, size=n, replace=True, p=p))


def _first_hit_distance(mesh: trimesh.Trimesh, origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Distance to the first surface hit along each ray, NaN if nothing is hit."""
    out = np.full(len(origins), np.nan)
    if len(origins) == 0:
        return out
    locations, index_ray, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
    if len(index_ray):
        d = np.einsum("ij,ij->i", locations - origins[index_ray], directions[index_ray])
        out[index_ray] = d
    return out


def _wall_thickness(mesh: trimesh.Trimesh, faces: np.ndarray, eps: float) -> np.ndarray:
    """Ray cast inward from each face centroid to the opposite surface (section 7).

    A ray from the end face of a plate runs along the plate and reports its length, not its
    thickness. So faces whose ray is much longer than typical are checked with the largest
    inscribed sphere touching that point: if the sphere is much smaller than the ray, the face
    is an end face or sits next to an edge, its thickness is not defined, and it is dropped (NaN).
    Truly thick blocks keep their ray value because their sphere is large too.
    """
    normals = mesh.face_normals[faces]
    centers = mesh.triangles_center[faces]
    t = _first_hit_distance(mesh, centers - normals * eps, -normals)
    ok = np.isfinite(t)
    if np.count_nonzero(ok) > 3:
        long = ok & (t > 1.5 * np.median(t[ok]))
        idx = np.nonzero(long)[0][:400]
        if len(idx):
            try:
                sphere = trimesh.proximity.thickness(mesh, centers[idx], normals=normals[idx], method="max_sphere")
                good = np.isfinite(sphere) & (sphere > 0)
                drop = idx[good & (sphere < 0.5 * t[idx])]
                t[drop] = np.nan
            except Exception:
                pass
    return t


def _visible(mesh: trimesh.Trimesh, faces: np.ndarray, direction: np.ndarray, eps: float) -> np.ndarray:
    """True where a ray from the face along ``direction`` escapes the part (nothing in the way)."""
    origins = mesh.triangles_center[faces] + mesh.face_normals[faces] * eps
    dirs = np.tile(direction, (len(faces), 1))
    hit = mesh.ray.intersects_any(origins, dirs)
    return ~hit


# ---------------------------------------------------------------- region selection (shared with FEA)
def select_region_faces(mesh: trimesh.Trimesh, region) -> np.ndarray:
    """Triangle indices of ``mesh`` (in file units) covered by a contracts Region."""
    centers = mesh.triangles_center
    normals = mesh.face_normals
    if isinstance(region, FaceRegion):
        ids = np.array(region.face_ids, dtype=np.int64)
        return np.unique(ids[ids < len(mesh.faces)])
    if isinstance(region, PatchRegion):
        p = np.array(region.point.as_tuple())
        n = np.array(region.normal.as_tuple())
        # distance from the point to each triangle (not its centroid), so big triangles on coarse
        # STLs are still picked when the click lands inside them
        near = np.linalg.norm(centers - p, axis=1) <= region.radius + np.sqrt(mesh.area_faces) * 2
        close = np.zeros(len(mesh.faces), bool)
        if np.any(near):
            idx = np.nonzero(near)[0]
            closest = trimesh.triangles.closest_point(mesh.triangles[idx], np.tile(p, (len(idx), 1)))
            close[idx] = np.linalg.norm(closest - p, axis=1) <= region.radius
        facing = normals @ n >= math.cos(math.radians(region.normal_tolerance_deg))
        return np.nonzero(close & facing)[0]
    if isinstance(region, BoxRegion):
        lo = np.array(region.min.as_tuple())
        hi = np.array(region.max.as_tuple())
        return np.nonzero(np.all((centers >= lo) & (centers <= hi), axis=1))[0]
    if isinstance(region, PlaneRegion):
        p = np.array(region.point.as_tuple())
        n = np.array(region.normal.as_tuple())
        on_plane = np.abs((centers - p) @ n) <= region.tolerance
        if region.same_facing_only:
            on_plane &= normals @ n > 0.9
        return np.nonzero(on_plane)[0]
    raise TypeError(f"unknown region type {type(region).__name__}")


# ---------------------------------------------------------------- individual checks
def _cross_sections(mesh: trimesh.Trimesh) -> tuple[float | None, np.ndarray | None, str | None, dict]:
    """Smallest cross-section area over slices along X, Y and Z (ends excluded)."""
    lo, hi = mesh.bounds
    best_area, best_point, best_axis = None, None, None
    per_axis: dict[str, float] = {}
    for axis, name in enumerate("xyz"):
        length = hi[axis] - lo[axis]
        if length <= 0:
            continue
        normal = np.zeros(3)
        normal[axis] = 1.0
        heights = np.linspace(0.03, 0.97, SECTION_SLICES) * length
        origin = lo.copy()
        try:
            sections = mesh.section_multiplane(plane_origin=origin, plane_normal=normal, heights=heights)
        except Exception:
            continue
        axis_min = None
        for h, sec in zip(heights, sections):
            if sec is None:
                continue
            try:
                area = float(sum(p.area for p in sec.polygons_full))
            except Exception:
                continue
            if area <= 0:
                continue
            if axis_min is None or area < axis_min:
                axis_min = area
            if best_area is None or area < best_area:
                best_area = area
                pt = mesh.bounds.mean(axis=0).copy()   # marker at the slice, centred in the box
                pt[axis] = lo[axis] + h
                best_point, best_axis = pt, name
        if axis_min is not None:
            per_axis[name] = axis_min
    return best_area, best_point, best_axis, per_axis


def _holes(mesh: trimesh.Trimesh) -> list[dict]:
    """Approximate round through-holes: circular inner rings in cross sections (section 7)."""
    lo, hi = mesh.bounds
    found: list[dict] = []
    for axis, name in enumerate("xyz"):
        normal = np.zeros(3)
        normal[axis] = 1.0
        for frac in np.linspace(0.04, 0.96, HOLE_SLICES):
            origin = lo.copy()
            origin[axis] = lo[axis] + frac * (hi[axis] - lo[axis])
            try:
                sec = mesh.section(plane_origin=origin, plane_normal=normal)
                if sec is None:
                    continue
                planar, to_3d = sec.to_2D()
                polys = planar.polygons_full
            except Exception:
                continue
            for poly in polys:
                for ring in poly.interiors:
                    hole = Polygon(ring)
                    if hole.area <= 0 or hole.length <= 0:
                        continue
                    circularity = 4 * math.pi * hole.area / hole.length**2
                    if circularity < 0.85:
                        continue
                    d = 2 * math.sqrt(hole.area / math.pi)
                    c2 = np.array([hole.centroid.x, hole.centroid.y, 0.0, 1.0])
                    c3 = (to_3d @ c2)[:3]
                    dup = False
                    for h in found:
                        if h["axis"] == name and abs(h["diameter"] - d) <= 0.05 * d + 0.05:
                            delta = c3 - h["center"]
                            delta[axis] = 0
                            if np.linalg.norm(delta) <= 0.25 * d + 0.1:
                                dup = True
                                break
                    if not dup:
                        found.append({"axis": name, "diameter": d, "center": c3, "circularity": circularity})
    return found


def _concave_edges(mesh: trimesh.Trimesh):
    """Sharp inside edges: concave neighbours whose normals differ by more than SHARP_CONCAVE_DEG."""
    if len(mesh.face_adjacency) == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros((0, 3))
    angles = np.degrees(mesh.face_adjacency_angles)
    concave = ~mesh.face_adjacency_convex
    sharp = concave & (angles > SHARP_CONCAVE_DEG)
    edges = mesh.face_adjacency_edges[sharp]
    a = mesh.vertices[edges[:, 0]]
    b = mesh.vertices[edges[:, 1]]
    mids = (a + b) / 2
    lengths = np.linalg.norm(b - a, axis=1)
    dirs = (b - a) / np.maximum(lengths[:, None], 1e-12)
    return mids, lengths, angles[sharp], dirs


# ---------------------------------------------------------------- main entry point
def analyze(
    data: bytes,
    cad_file_id: str,
    units: LengthUnit = "mm",
    process_id: ProcessId | None = None,
    params: ProcessParams | None = None,
) -> GeometryReport:
    t0 = time.perf_counter()
    params = params or ProcessParams()
    process_id = ProcessId(process_id) if process_id is not None else None
    scale = length_scale_to_mm(units)
    mesh = load_mesh(data)
    mesh.apply_scale(scale)  # work in mm from here on; locations are divided by scale on output

    findings: list[Finding] = []
    run: list[str] = []
    skipped: dict[str, str] = {}
    feats: dict[str, float] = {}

    lo, hi = mesh.bounds
    extents = hi - lo
    diag = float(np.linalg.norm(extents)) or 1.0
    eps = 1e-4 * diag
    watertight = bool(mesh.is_watertight)
    winding = bool(mesh.is_winding_consistent)
    bodies = int(mesh.body_count)

    # ---------- basic mesh health
    run.append("mesh.health")
    if not watertight:
        findings.append(Finding(
            check="mesh.watertight", severity="problem",
            title="The mesh has gaps (not watertight)",
            detail="Volume, wall thickness and FEA need a closed surface. Re-export from CAD, or repair the mesh "
                   "(for example in your slicer or Meshmixer) and upload it again. Thickness results below may be wrong.",
            reliability="exact",
        ))
    if not winding:
        findings.append(Finding(
            check="mesh.winding", severity="warning",
            title="Some triangles face the wrong way",
            detail="Inconsistent triangle winding usually means a bad export. Most slicers repair this, but FEA meshing may fail.",
            reliability="exact",
        ))
    degenerate = int(np.count_nonzero(mesh.area_faces < 1e-12 * diag**2))
    if degenerate:
        findings.append(Finding(
            check="mesh.degenerate", severity="info",
            title=f"{degenerate} zero-area triangles",
            detail="These carry no geometry and are ignored.",
            reliability="exact",
        ))

    # ---------- units sanity (section 5: a wrong answer is off by 25 to 1000 times)
    run.append("units.sanity")
    longest = float(extents.max())
    if longest < 2.0:
        findings.append(Finding(
            check="units.too_small", severity="warning",
            title=f"The part is only {longest:.3g} mm across",
            detail="That is unusually small. If the file was exported in metres or inches, change the units answer.",
            measured=rule_value(longest, "mm"), reliability="heuristic",
        ))
    elif longest > 3000.0:
        findings.append(Finding(
            check="units.too_large", severity="warning",
            title=f"The part is {longest / 1000:.3g} m across",
            detail="That is unusually large. If the file is in millimetres, change the units answer.",
            measured=rule_value(longest, "mm"), reliability="heuristic",
        ))

    volume = com = None
    cavities = 0
    if watertight and winding:
        volume = abs(float(mesh.volume))
        com = mesh.center_mass
        # internal cavities: closed inner shells show up as extra bodies with inward normals
        if bodies > 1:
            run.append("cavities")
            try:
                parts = mesh.split(only_watertight=False)
                cavities = sum(1 for p in parts if p.is_watertight and p.volume < 0)
            except Exception as exc:
                skipped["cavities"] = f"split failed: {exc}"
    else:
        skipped["volume"] = "needs a watertight mesh"
        skipped["cavities"] = "needs a watertight mesh"

    if bodies > 1 and cavities < bodies - 1:
        findings.append(Finding(
            check="mesh.bodies", severity="warning",
            title=f"The file contains {bodies - cavities} separate solids",
            detail="Each solid is analysed together here. If they are meant to be one part, join them in CAD; "
                   "if they are separate parts, upload them one at a time for FEA.",
            reliability="exact",
        ))
    if cavities:
        findings.append(Finding(
            check="geometry.cavities", severity="info",
            title=f"{cavities} sealed internal cavit{'y' if cavities == 1 else 'ies'}",
            detail="A fully enclosed empty space inside the part.",
            reliability="good",
        ))

    # ---------- wall thickness map
    thickness = None
    t_faces = _sample_faces(mesh, RAY_SAMPLES)
    if watertight:
        run.append("wall_thickness")
        thickness = _wall_thickness(mesh, t_faces, eps)
        ok = np.isfinite(thickness) & (thickness > eps * 2)
        t_faces, thickness = t_faces[ok], thickness[ok]
        if len(thickness) == 0:
            thickness = None
            skipped["wall_thickness"] = "no inward rays hit the opposite surface"
    else:
        skipped["wall_thickness"] = "needs a watertight mesh"

    min_wall = med_wall = None
    if thickness is not None:
        w = mesh.area_faces[t_faces]
        min_wall = float(np.percentile(thickness, 1))  # 1st percentile: robust to a few stray rays
        med_wall = float(np.median(thickness))
        feats.update(
            wall_min_mm=float(thickness.min()), wall_p1_mm=min_wall, wall_p5_mm=float(np.percentile(thickness, 5)),
            wall_median_mm=med_wall, wall_max_mm=float(thickness.max()),
            wall_cv=float(np.sqrt(np.cov(thickness, aweights=w)) / max(np.average(thickness, weights=w), 1e-9))
            if len(thickness) > 1 else 0.0,
        )

    # ---------- cross sections
    run.append("cross_sections")
    min_sec, min_sec_pt, min_sec_axis, per_axis = _cross_sections(mesh)
    if min_sec is not None:
        feats["section_min_mm2"] = min_sec
        for k, v in per_axis.items():
            feats[f"section_min_{k}_mm2"] = v
        feats["slenderness"] = longest / math.sqrt(min_sec)
        findings.append(Finding(
            check="geometry.min_section", severity="info",
            title=f"Smallest cross section: {min_sec:.1f} mm² (slicing along {min_sec_axis.upper()})",
            detail="Under bending or pulling, the smallest cross section is usually where stress is highest. "
                   "It is a likely weak spot if the load passes through it.",
            locations=[_v(min_sec_pt, scale)], measured=rule_value(min_sec, "mm^2"), reliability="good",
        ))

    # ---------- sharp inside corners (stress concentrations)
    run.append("sharp_inside_corners")
    mids, lengths, angles, edge_dirs = _concave_edges(mesh)
    sharp_len = float(lengths.sum())
    feats["sharp_concave_edge_length_mm"] = sharp_len
    feats["sharp_concave_max_angle_deg"] = float(angles.max()) if len(angles) else 0.0
    if sharp_len > 0.02 * longest:
        pts = _spread(mids, 0.08 * diag, weights=lengths)
        fillet = max(1.0, round(0.5 * (med_wall or 2.0), 1))
        findings.append(Finding(
            check="geometry.sharp_inside_corner", severity="warning",
            title=f"Sharp inside corners ({sharp_len:.0f} mm of edge)",
            detail="Sharp inside corners concentrate stress, often 2 to 3 times the nominal value, and are where "
                   f"brackets and clips usually crack. Add a fillet of at least {fillet:g} mm "
                   "(about half the wall thickness) to the corners marked.",
            locations=[_v(p, scale) for p in pts], measured=rule_value(sharp_len, "mm", "total sharp concave edge length"),
            reliability="good",
        ))

    # ---------- holes
    run.append("holes")
    holes = _holes(mesh) if watertight else []
    if not watertight:
        skipped["holes"] = "needs a watertight mesh"
    feats["hole_count"] = float(len(holes))
    if holes:
        feats["hole_min_d_mm"] = float(min(h["diameter"] for h in holes))
        ds = ", ".join(f"{h['diameter']:.1f}" for h in sorted(holes, key=lambda h: h["diameter"])[:8])
        findings.append(Finding(
            check="geometry.holes", severity="info",
            title=f"{len(holes)} round hole{'s' if len(holes) != 1 else ''} found (⌀ {ds} mm)",
            detail="Diameters are estimated from cross sections of the triangle mesh, so expect ± a few percent. "
                   "Material around a hole carries extra stress; keep at least one hole diameter of material to the nearest edge.",
            locations=[_v(h["center"], scale) for h in holes[:MAX_MARKERS]], reliability="approximate",
        ))

    # ---------- shape features for the ML models (section 7, engineered numbers)
    sx, sy, sz = sorted(float(e) for e in extents)
    feats.update(
        extent_small_mm=sx, extent_mid_mm=sy, extent_large_mm=sz,
        surface_area_mm2=float(mesh.area), triangles=float(len(mesh.faces)), bodies=float(bodies),
        cavities=float(cavities),
    )
    if volume:
        feats.update(
            volume_mm3=volume,
            bbox_fill_ratio=volume / max(float(np.prod(extents)), 1e-9),
            area_to_volume_per_mm=float(mesh.area) / volume,
            compactness=36 * math.pi * volume**2 / float(mesh.area) ** 3,
        )

    # ---------- process-specific checks
    if process_id == ProcessId.fdm:
        _fdm_checks(mesh, params, findings, run, skipped, feats, thickness, t_faces, scale, eps, diag, watertight)
    elif process_id in (ProcessId.sla, ProcessId.sls, ProcessId.mjf):
        _printing_checks(process_id, findings, run, thickness, t_faces, mesh, scale, cavities, diag)
    elif process_id == ProcessId.injection_molding:
        _molding_checks(mesh, params, findings, run, skipped, feats, thickness, t_faces, scale, eps, diag, watertight,
                        cavities, process_id)
    elif process_id == ProcessId.casting:
        _casting_checks(mesh, findings, run, skipped, feats, thickness, t_faces, scale, eps, diag, watertight, cavities)
    elif process_id == ProcessId.cnc_milling:
        _cnc_checks(mesh, params, findings, run, skipped, thickness, t_faces, scale, eps, diag, watertight,
                    mids, lengths, edge_dirs, cavities)
    elif process_id == ProcessId.cnc_turning:
        skipped["cnc_turning"] = "turning checks are not written yet"
    elif process_id == ProcessId.sheet_metal:
        _sheet_checks(findings, run, skipped, feats, thickness, t_faces, mesh, scale)
    elif process_id is None:
        skipped["process_checks"] = "no process chosen; process-specific checks run once one is picked"

    order = {"problem": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: order[f.severity])

    return GeometryReport(
        cad_file_id=cad_file_id,
        units=units,
        triangles=int(len(mesh.faces)),
        watertight=watertight,
        winding_consistent=winding,
        bodies=bodies - cavities,
        extents_mm=Vec3(x=float(extents[0]), y=float(extents[1]), z=float(extents[2])),
        bounding_box_min_mm=Vec3(x=float(lo[0]), y=float(lo[1]), z=float(lo[2])),
        surface_area_mm2=float(mesh.area),
        volume_mm3=volume,
        center_of_mass_mm=Vec3(x=float(com[0]), y=float(com[1]), z=float(com[2])) if com is not None else None,
        min_wall_mm=min_wall,
        median_wall_mm=med_wall,
        min_section_area_mm2=min_sec,
        findings=findings,
        features={k: round(float(v), 6) for k, v in feats.items()},
        checks_run=run,
        checks_skipped=skipped,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


# ---------------------------------------------------------------- shared wall check
def _thin_wall_finding(check, limit_mm, why, thickness, t_faces, mesh, scale, diag, process_id, problem_below=None):
    if thickness is None:
        return None
    thin = thickness < limit_mm
    if not np.any(thin):
        return None
    tmin = float(thickness[thin].min())
    area = float(mesh.area_faces[t_faces[thin]].sum())
    pts = _spread(mesh.triangles_center[t_faces[thin]], 0.08 * diag, weights=-thickness[thin])
    severity = "problem" if problem_below is not None and tmin < problem_below else "warning"
    return Finding(
        check=check, severity=severity,
        title=f"Walls as thin as {tmin:.2f} mm (limit {limit_mm:.2f} mm)",
        detail=f"About {area:.0f} mm² of surface sits on walls thinner than {limit_mm:.2f} mm. {why}",
        locations=[_v(p, scale) for p in pts], measured=rule_value(tmin, "mm"),
        limit=rule_value(limit_mm, "mm"), process_id=process_id, reliability="good",
    )


# ---------------------------------------------------------------- FDM
def _orientation_scores(mesh: trimesh.Trimesh, eps_layer: float) -> list[dict]:
    """Overhang area and bed contact area for each of the six axis-aligned build directions."""
    cos_over = math.sin(math.radians(OVERHANG_DEG))  # n . up < -sin(45) -> overhang steeper than 45 deg
    out = []
    names = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
    dirs = [np.array(d, float) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    for name, up in zip(names, dirs):
        dots = mesh.face_normals @ up
        heights = mesh.triangles_center @ up
        base = heights.min()
        on_bed = heights <= base + eps_layer
        over = (dots < -cos_over) & ~on_bed
        contact = (dots < -0.999) & on_bed
        out.append({
            "name": name, "up": up,
            "overhang_area": float(mesh.area_faces[over].sum()),
            "contact_area": float(mesh.area_faces[contact].sum()),
            "height": float(heights.max() - base),
            "over_mask": over,
        })
    return out


def _fdm_checks(mesh, params, findings, run, skipped, feats, thickness, t_faces, scale, eps, diag, watertight):
    fdm = params.fdm
    if fdm is None:
        fdm = FdmParams()
    pid = ProcessId.fdm
    up = np.array(fdm.build_direction.as_tuple())

    # min wall vs 2 x nozzle width
    run.append("fdm.min_wall")
    f = _thin_wall_finding(
        "fdm.min_wall", 2 * fdm.nozzle_mm,
        f"With a {fdm.nozzle_mm:g} mm nozzle, walls under two line widths print as a single line or not at all, "
        "and are weak. Thicken them, or use a smaller nozzle.",
        thickness, t_faces, mesh, scale, diag, pid, problem_below=fdm.nozzle_mm,
    )
    if f:
        findings.append(f)
    elif thickness is None:
        skipped["fdm.min_wall"] = "wall thickness unavailable"

    # overhangs and bed contact for the chosen direction, plus the best axis-aligned alternative
    run.append("fdm.overhangs")
    run.append("fdm.bed_contact")
    layer = max(fdm.layer_height_mm, 1e-3)
    scores = _orientation_scores(mesh, layer)
    dots = mesh.face_normals @ up
    heights = mesh.triangles_center @ up
    base = heights.min()
    on_bed = heights <= base + layer
    over = (dots < -math.sin(math.radians(OVERHANG_DEG))) & ~on_bed
    over_area = float(mesh.area_faces[over].sum())
    contact = float(mesh.area_faces[(dots < -0.999) & on_bed].sum())
    feats["fdm_overhang_area_mm2"] = over_area
    feats["fdm_overhang_fraction"] = over_area / max(float(mesh.area), 1e-9)
    feats["fdm_bed_contact_mm2"] = contact
    if over_area > 0.01 * mesh.area:
        pts = _spread(mesh.triangles_center[over], 0.08 * diag, weights=mesh.area_faces[over])
        findings.append(Finding(
            check="fdm.overhangs", severity="warning",
            title=f"{over_area:.0f} mm² of overhang needs support in this orientation",
            detail=f"Surfaces tilted more than {OVERHANG_DEG:.0f}° past vertical print poorly without supports, "
                   "and supported surfaces come out rough.",
            locations=[_v(p, scale) for p in pts], measured=rule_value(over_area, "mm^2"), process_id=pid,
            reliability="good",
        ))
    if contact < 0.02 * mesh.area and contact < 100:
        findings.append(Finding(
            check="fdm.bed_contact", severity="warning",
            title=f"Only {contact:.0f} mm² touches the print bed",
            detail="A small first layer can pop off mid-print. Use a brim, or print it on a larger flat face.",
            measured=rule_value(contact, "mm^2"), process_id=pid, reliability="good",
        ))

    if fdm.orientation_can_change:
        best = min(scores, key=lambda s: (s["overhang_area"], -s["contact_area"]))
        if best["overhang_area"] + 1 < over_area:
            findings.append(Finding(
                check="fdm.orientation", severity="info",
                title=f"Printing with {best['name']} up needs less support",
                detail=f"Overhang drops from {over_area:.0f} to {best['overhang_area']:.0f} mm² and "
                       f"{best['contact_area']:.0f} mm² sits on the bed. Strength matters too: FDM parts are weakest "
                       "across layers, so make sure the main bending stress runs along the layers, not across them.",
                process_id=pid, reliability="good",
            ))

    # build volume fit
    run.append("fdm.build_volume")
    printer = PRINTERS.get(fdm.printer)
    if printer and printer["volume"]:
        vol = np.array(printer["volume"], float)
        ext = mesh.extents
        if not np.all(np.sort(ext) <= np.sort(vol)):
            findings.append(Finding(
                check="fdm.build_volume", severity="problem",
                title=f"Too big for the {printer['label']} in any orientation",
                detail=f"The part is {ext[0]:.0f} × {ext[1]:.0f} × {ext[2]:.0f} mm; the build volume is "
                       f"{vol[0]:.0f} × {vol[1]:.0f} × {vol[2]:.0f} mm. Split it into parts or scale it down.",
                process_id=pid, reliability="exact",
            ))
        elif abs(up[2]) > 0.99 and not np.all(ext <= vol):
            findings.append(Finding(
                check="fdm.build_volume", severity="warning",
                title=f"Fits the {printer['label']} only if rotated",
                detail="It fits the build volume in another orientation.",
                process_id=pid, reliability="exact",
            ))
    else:
        skipped["fdm.build_volume"] = "printer not listed"

    # warping and bridging (section 7: needs thermal sim / not implemented, warning only)
    footprint = sorted(mesh.extents)[-2:]
    if max(footprint) > 150:
        findings.append(Finding(
            check="fdm.warping", severity="info",
            title="Large footprint: watch for warping",
            detail="Long flat parts can lift at the corners, especially in ABS, ASA and nylon. Use an enclosure and a brim. "
                   "This is a rule of thumb; predicting warping needs a thermal simulation.",
            process_id=pid, reliability="heuristic",
        ))
    skipped["fdm.bridging"] = "bridge span detection is not written yet"


# ---------------------------------------------------------------- SLA / SLS / MJF
def _printing_checks(pid, findings, run, thickness, t_faces, mesh, scale, cavities, diag):
    run.append(f"{pid.value}.min_wall")
    f = _thin_wall_finding(f"{pid.value}.min_wall", MIN_WALL_MM[pid],
                           "Thinner walls may break during printing or cleaning.",
                           thickness, t_faces, mesh, scale, diag, pid)
    if f:
        findings.append(f)
    if cavities:
        what = "uncured resin" if pid == ProcessId.sla else "unfused powder"
        findings.append(Finding(
            check=f"{pid.value}.trapped_material", severity="problem",
            title=f"Sealed cavity will trap {what}",
            detail="Add at least two drain or escape holes (about 3 mm or larger) into each sealed cavity.",
            process_id=pid, reliability="good",
        ))


# ---------------------------------------------------------------- visibility for molds and machining
def _visibility(mesh, faces, eps):
    dirs = {n: np.array(d, float) for n, d in
            (("+X", (1, 0, 0)), ("-X", (-1, 0, 0)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0)), ("+Z", (0, 0, 1)), ("-Z", (0, 0, -1)))}
    out = {}
    for name, d in dirs.items():
        facing = mesh.face_normals[faces] @ d > -0.05   # side walls count: the tool's side or a drill reaches them
        vis = np.zeros(len(faces), bool)
        if np.any(facing):
            vis[facing] = _visible(mesh, faces[facing], d, eps)
        out[name] = vis
    return out, dirs


def _draft_finding(mesh, pull, pid, scale, diag, min_draft_deg=1.0):
    dots = np.abs(mesh.face_normals @ pull)
    # walls within min_draft of parallel to the pull direction (and not flat faces)
    no_draft = dots < math.sin(math.radians(min_draft_deg))
    area = float(mesh.area_faces[no_draft].sum())
    if area < 0.01 * mesh.area:
        return None, area
    pts = _spread(mesh.triangles_center[no_draft], 0.08 * diag, weights=mesh.area_faces[no_draft])
    return Finding(
        check=f"{pid.value}.draft", severity="warning",
        title=f"{area:.0f} mm² of wall has less than {min_draft_deg:g}° draft",
        detail="Walls parallel to the pull direction drag on the tool and can stick. Add 1 to 2° of draft "
               "(more on textured surfaces). Draft is estimated from triangle normals, so curved faces are approximate.",
        locations=[_v(p, scale) for p in pts], measured=rule_value(area, "mm^2"),
        limit=rule_value(min_draft_deg, "deg"), process_id=pid, reliability="approximate",
    ), area


def _molding_checks(mesh, params, findings, run, skipped, feats, thickness, t_faces, scale, eps, diag, watertight,
                    cavities, pid):
    pull = np.array((params.molding.pull_direction if params.molding else Vec3(x=0, y=0, z=1)).as_tuple())
    run.append("molding.draft")
    f, area = _draft_finding(mesh, pull, pid, scale, diag)
    feats["mold_no_draft_area_mm2"] = area
    if f:
        findings.append(f)

    run.append("molding.min_wall")
    f = _thin_wall_finding("injection_molding.min_wall", MIN_WALL_MM[pid],
                           "Thin sections may not fill.", thickness, t_faces, mesh, scale, diag, pid)
    if f:
        findings.append(f)

    if thickness is not None and len(thickness) > 3:
        run.append("molding.wall_uniformity")
        p5, p95 = np.percentile(thickness, [5, 95])
        ratio = float(p95 / max(p5, 1e-6))
        feats["wall_p95_p5_ratio"] = ratio
        if ratio > 2.0:
            thick = thickness > max(2 * p5, 0.0)
            pts = _spread(mesh.triangles_center[t_faces[thick]], 0.08 * diag, weights=thickness[thick])
            findings.append(Finding(
                check="injection_molding.wall_uniformity", severity="warning",
                title=f"Uneven walls: thickest is {ratio:.1f}× the thinnest",
                detail="Thick sections cool slower and cause sink marks and warping. Core them out so walls stay "
                       "within about 25% of each other.",
                locations=[_v(p, scale) for p in pts], measured=rule_value(ratio, "1"), limit=rule_value(2.0, "1"),
                process_id=pid, reliability="good",
            ))
    else:
        skipped["molding.wall_uniformity"] = "wall thickness unavailable"

    if watertight:
        run.append("molding.undercuts")
        faces = _sample_faces(mesh, RAY_SAMPLES, seed=1)
        n = mesh.face_normals[faces]
        dots = n @ pull
        up_vis = np.ones(len(faces), bool)
        dn_vis = np.ones(len(faces), bool)
        sel_up, sel_dn = dots > 0.05, dots < -0.05
        if np.any(sel_up):
            up_vis[sel_up] = _visible(mesh, faces[sel_up], pull, eps)
        if np.any(sel_dn):
            dn_vis[sel_dn] = _visible(mesh, faces[sel_dn], -pull, eps)
        under = (sel_up & ~up_vis) | (sel_dn & ~dn_vis)
        u_area = float(mesh.area_faces[faces[under]].sum() * (mesh.area / max(mesh.area_faces[faces].sum(), 1e-9)))
        feats["mold_undercut_area_mm2"] = u_area
        if u_area > 0.005 * mesh.area:
            pts = _spread(mesh.triangles_center[faces[under]], 0.08 * diag)
            findings.append(Finding(
                check="injection_molding.undercuts", severity="problem",
                title=f"Undercuts: about {u_area:.0f} mm² can't release along the pull direction",
                detail="These surfaces are hidden from both mold halves. They need side actions or lifters (which raise "
                       "tooling cost), or a design change so every surface can be seen from one side.",
                locations=[_v(p, scale) for p in pts], process_id=pid, reliability="good",
            ))
    else:
        skipped["molding.undercuts"] = "needs a watertight mesh"
    if cavities:
        findings.append(Finding(
            check="injection_molding.cavity", severity="problem",
            title="Sealed internal cavity can't be molded",
            detail="A closed hollow can't be formed by a two-part mold. Open it up or split the part.",
            process_id=pid, reliability="good",
        ))
    skipped["molding.rib_ratio"] = "rib detection is not written yet"


def _casting_checks(mesh, findings, run, skipped, feats, thickness, t_faces, scale, eps, diag, watertight, cavities):
    pid = ProcessId.casting
    run.append("casting.draft")
    f, _ = _draft_finding(mesh, np.array((0.0, 0.0, 1.0)), pid, scale, diag)
    if f:
        f.detail += " Draft is checked against the file's Z axis as the pull direction."
        findings.append(f)
    run.append("casting.min_wall")
    f = _thin_wall_finding("casting.min_wall", MIN_WALL_MM[pid], "Thin sections may not fill before the metal freezes.",
                           thickness, t_faces, mesh, scale, diag, pid)
    if f:
        findings.append(f)
    if thickness is not None and len(thickness) > 3:
        run.append("casting.hot_spots")
        med = float(np.median(thickness))
        hot = thickness > 2.5 * med
        if np.any(hot):
            pts = _spread(mesh.triangles_center[t_faces[hot]], 0.08 * diag, weights=thickness[hot])
            findings.append(Finding(
                check="casting.hot_spots", severity="warning",
                title="Isolated thick sections (hot spots)",
                detail=f"Sections over 2.5× the typical wall ({med:.1f} mm) solidify last and tend to shrink "
                       "or trap porosity. Core them out or feed them with a riser.",
                locations=[_v(p, scale) for p in pts], process_id=pid, reliability="heuristic",
            ))
    skipped["casting.wall_transitions"] = "abrupt transition detection is not written yet"


def _cnc_checks(mesh, params, findings, run, skipped, thickness, t_faces, scale, eps, diag, watertight,
                mids, lengths, edge_dirs, cavities):
    pid = ProcessId.cnc_milling
    cnc = params.cnc
    tool_r = cnc.min_tool_radius_mm if cnc else 1.5
    axes = cnc.axes if cnc else 3

    run.append("cnc.inside_corners")
    vertical = np.abs(edge_dirs[:, 2]) > 0.9 if len(edge_dirs) else np.zeros(0, bool)
    if np.any(vertical):
        pts = _spread(mids[vertical], 0.08 * diag, weights=lengths[vertical])
        findings.append(Finding(
            check="cnc.inside_corners", severity="warning",
            title="Sharp vertical inside corners can't be milled",
            detail=f"A round end mill leaves at least its radius ({tool_r:g} mm) in every inside corner along the tool "
                   f"axis. Add a corner radius of {tool_r * 1.1:.1f} mm or more, or accept EDM/extra cost.",
            locations=[_v(p, scale) for p in pts], limit=rule_value(tool_r, "mm"), process_id=pid, reliability="good",
        ))

    run.append("cnc.min_wall")
    f = _thin_wall_finding("cnc.min_wall", MIN_WALL_MM[pid], "Thin walls chatter and deflect while cutting.",
                           thickness, t_faces, mesh, scale, diag, pid)
    if f:
        findings.append(f)

    if watertight:
        run.append("cnc.reachability")
        faces = _sample_faces(mesh, RAY_SAMPLES, seed=2)
        vis, _ = _visibility(mesh, faces, eps)
        from_top = vis["+Z"]
        anywhere = np.zeros(len(faces), bool)
        for v in vis.values():
            anywhere |= v
        # flat-bottomed faces facing exactly down/sideways are reached by the tool's side; only flag hidden ones
        hidden_top = ~from_top & (mesh.face_normals[faces][:, 2] < 0.05)
        # greedy set cover: how many approach directions are needed to see every reachable face
        remaining = anywhere.copy()
        need_setups = 0
        while np.any(remaining) and need_setups < 6:
            best = max(vis.values(), key=lambda v: np.count_nonzero(v & remaining))
            remaining &= ~best
            need_setups += 1
        if np.any(~anywhere):
            pts = _spread(mesh.triangles_center[faces[~anywhere]], 0.08 * diag)
            findings.append(Finding(
                check="cnc.unreachable", severity="problem",
                title="Some surfaces can't be reached from any side",
                detail="These faces are hidden from all six axis directions (internal pockets, undercuts). "
                       "They need 5-axis machining, special tools, or a design change.",
                locations=[_v(p, scale) for p in pts], process_id=pid, reliability="good",
            ))
        if axes == 3 and np.any(hidden_top) and need_setups > 1:
            findings.append(Finding(
                check="cnc.setups", severity="info",
                title=f"Needs about {need_setups} setups on a 3-axis machine",
                detail="Some faces can't be reached from the top. Each extra setup means re-clamping the part, "
                       "which adds time and alignment error.",
                process_id=pid, reliability="approximate",
            ))
    else:
        skipped["cnc.reachability"] = "needs a watertight mesh"
    if cavities:
        findings.append(Finding(
            check="cnc.cavity", severity="problem", title="Sealed internal cavity can't be machined",
            detail="Split the part or open the cavity.", process_id=pid, reliability="good",
        ))
    skipped["cnc.pocket_ratio"] = "pocket depth-to-width detection is not written yet"


def _sheet_checks(findings, run, skipped, feats, thickness, t_faces, mesh, scale):
    pid = ProcessId.sheet_metal
    run.append("sheet_metal.uniform_thickness")
    if thickness is None or len(thickness) < 4:
        skipped["sheet_metal.uniform_thickness"] = "wall thickness unavailable"
        return
    med = float(np.median(thickness))
    spread = float(np.percentile(thickness, 90) / max(np.percentile(thickness, 10), 1e-9))
    feats["sheet_thickness_spread"] = spread
    if spread > 1.3 or med > 8:
        findings.append(Finding(
            check="sheet_metal.uniform_thickness", severity="problem",
            title="This doesn't look like sheet metal",
            detail=f"Sheet parts have one constant thickness. Here the walls range about {spread:.1f}× "
                   f"(median {med:.1f} mm). Consider CNC, casting or 3D printing instead.",
            measured=rule_value(spread, "1"), process_id=pid, reliability="good",
        ))
    else:
        findings.append(Finding(
            check="sheet_metal.uniform_thickness", severity="info",
            title=f"Uniform thickness of about {med:.2f} mm",
            detail="Bend radius should be at least the sheet thickness, and holes at least 2× thickness from a bend.",
            measured=rule_value(med, "mm"), process_id=pid, reliability="good",
        ))
    skipped["sheet_metal.bends"] = "bend radius and hole-to-bend checks are not written yet"
