"""Batch FEA runs to make training data for the FEA surrogate (Model 2).

Blueprint section 8, Model 2: a graph network learns to predict the von Mises
stress at every surface vertex for a 1 N load, from the part's surface mesh
plus which vertices are supported and loaded. This module produces those
examples by running the real FEA many times with random supports and loads.

One example = one (part, supports, load) combination, saved as
``<out>/samples/<id>.npz`` with a line in ``<out>/manifest.jsonl``.

The graph is the surface of the FEA mesh (evenly sized triangles), not the
STL's own triangles, which are often few and long (a box has 12). Arrays:

    vertices        (V, 3)  float32  surface nodes, millimetres
    faces           (F, 3)  int32    surface triangles
    vertex_normals  (V, 3)  float32  outward
    support_mask    (V,)    bool     node is on a supported facet
    load_mask       (V,)    bool     node is on a loaded facet
    load_vector     (3,)    float32  unit force direction (the load is 1 N)
    von_mises       (V,)    float32  Pa, for the 1 N load (nodal average)
    displacement    (V, 3)  float32  metres, for the 1 N load
    stl_von_mises   (S,)    float32  the same stress at the STL's own vertices,
                                     for the viewer, with stl_vertices (S, 3)

Linear elasticity scales with the load, so a 1 N result times the real load
gives the real stress. With an isotropic material, stress for a given force
does not depend on Young's modulus (only displacement does), so one
reference material is enough; Poisson's ratio is recorded in the manifest.

Parts come from a folder of STLs, from built-in parametric families (bars,
L-brackets with random fillets, plates with holes), or both. Run from the
server/app folder:

    python -m engines.fea.dataset --out ../../data/fea_dataset --parametric 50 \
        --samples-per-part 4 --workers 4
    python -m engines.fea.dataset --out ../../data/fea_dataset --stl-dir ~/stls --units mm

Splits for training must be by part (``part_id`` in the manifest), never by
load case, so the test set only has shapes the model has not seen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
from dataclasses import dataclass

import numpy as np
import trimesh

from .inputs import FEAJob, MeshOptions, simple_material

try:
    from ...contracts import FaceRegion, Load, Support, Vec3
except ImportError:  # pragma: no cover
    from contracts import FaceRegion, Load, Support, Vec3  # type: ignore

REFERENCE_E = 3.5e9
REFERENCE_NU = 0.35


@dataclass
class PartSpec:
    part_id: str
    stl_path: str
    units: str
    family: str
    params: dict


# --------------------------------------------------------------------------
# Parts
# --------------------------------------------------------------------------

def parametric_parts(n: int, out_dir: str, seed: int = 0) -> list[PartSpec]:
    """Random members of simple families, written as STL into ``out_dir``."""
    from . import testgeom

    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    parts = []
    for i in range(n):
        fam = ["l_bracket", "bar", "plate_hole"][i % 3]
        if fam == "l_bracket":
            t = float(rng.uniform(2.5, 6))
            p = dict(leg=float(rng.uniform(25, 60)), width=float(rng.uniform(10, 30)),
                     thickness=t, fillet=float(rng.choice([0.0, rng.uniform(1, 2 * t)])),
                     hole_d=float(rng.uniform(3, 6)))
            p["hole_from_outer"] = float(rng.uniform(p["thickness"] + p["hole_d"], p["leg"] - p["hole_d"]))
            p["hole_d"] = min(p["hole_d"], 0.6 * p["width"])
            make = lambda path, p=p: testgeom.l_bracket(path, **p)
        elif fam == "bar":
            p = dict(lx=float(rng.uniform(30, 120)), ly=float(rng.uniform(5, 25)),
                     lz=float(rng.uniform(2, 10)))
            make = lambda path, p=p: testgeom.box(path, p["lx"], p["ly"], p["lz"],
                                                  size=min(p["ly"], p["lz"]))
        else:
            hw = float(rng.uniform(10, 30))
            p = dict(half_width=hw, half_length=float(rng.uniform(1.5, 3) * hw),
                     radius=float(rng.uniform(0.1, 0.5) * hw), half_thickness=float(rng.uniform(1, 3)))
            make = lambda path, p=p: testgeom.plate_with_hole_quarter(path, **p)
        key = hashlib.sha1(json.dumps([fam, p], sort_keys=True).encode()).hexdigest()[:10]
        path = os.path.join(out_dir, f"{fam}_{key}.stl")
        if not os.path.exists(path):
            make(path)
        parts.append(PartSpec(part_id=f"{fam}_{key}", stl_path=path, units="mm", family=fam, params=p))
    return parts


def folder_parts(stl_dir: str, units: str) -> list[PartSpec]:
    parts = []
    for name in sorted(os.listdir(stl_dir)):
        if name.lower().endswith(".stl"):
            path = os.path.join(stl_dir, name)
            with open(path, "rb") as f:
                key = hashlib.sha1(f.read()).hexdigest()[:10]
            parts.append(PartSpec(part_id=f"file_{key}", stl_path=path, units=units,
                                  family="file", params={"name": name}))
    return parts


# --------------------------------------------------------------------------
# Random load cases
# --------------------------------------------------------------------------

def random_case(mesh: trimesh.Trimesh, rng: np.random.Generator):
    """Pick a support face group and a load face group on flat patches.

    Face groups are trimesh's coplanar facets (plus single triangles for
    curved areas). The support goes on a reasonably large flat patch, the
    load on another patch at least 30% of the part's size away, pushing in a
    random direction that has a component into the surface (so it is not
    pure shear on a tiny patch).
    """
    groups = [np.asarray(g) for g in mesh.facets]
    if not groups:
        raise ValueError("no flat patches to put supports or loads on")
    areas = np.array([mesh.area_faces[g].sum() for g in groups])
    centroids = np.array([(mesh.triangles_center[g] * mesh.area_faces[g, None]).sum(0) / a
                          for g, a in zip(groups, areas)])
    normals = np.array([mesh.face_normals[g[0]] for g in groups])
    diag = float(np.linalg.norm(mesh.extents))

    big = np.flatnonzero(areas >= 0.02 * mesh.area)
    if len(big) < 2:
        big = np.argsort(-areas)[:max(2, len(areas))]
    s = int(rng.choice(big, p=areas[big] / areas[big].sum()))
    far = [g for g in range(len(groups))
           if g != s and np.linalg.norm(centroids[g] - centroids[s]) > 0.3 * diag
           and areas[g] >= 0.002 * mesh.area]
    if not far:
        raise ValueError("no patch far enough from the support for a load")
    l = int(rng.choice(far))
    inward = -normals[l]
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    if d @ inward < 0.2:  # mix in the inward normal so the load presses on the patch
        d = d + inward * (0.2 - d @ inward + rng.uniform(0, 0.8))
        d /= np.linalg.norm(d)
    return groups[s], groups[l], d


# --------------------------------------------------------------------------
# One sample
# --------------------------------------------------------------------------

def run_sample(part: PartSpec, case_index: int, out_dir: str, seed: int,
               max_elements: int) -> dict:
    from .solver import run_fea

    rng = np.random.default_rng([seed, case_index, int(part.part_id.encode().hex()[:12], 16)])
    sample_id = f"{part.part_id}_c{case_index:03d}"
    rec = {"sample_id": sample_id, "part_id": part.part_id, "family": part.family,
           "params": part.params, "stl": os.path.abspath(part.stl_path), "units": part.units,
           "case": case_index}
    t0 = time.perf_counter()
    try:
        surf = trimesh.load_mesh(part.stl_path, force="mesh", process=True)
        sup_faces, load_faces, direction = random_case(surf, rng)
        support = Support(id="s1", region=FaceRegion(face_ids=sup_faces.tolist()), kind="fixed")
        load = Load(id="l1", region=FaceRegion(face_ids=load_faces.tolist()), kind="force",
                    magnitude=1.0, direction=Vec3(x=direction[0], y=direction[1], z=direction[2]))
        mat = simple_material("reference isotropic", REFERENCE_E, REFERENCE_NU, 1.0,
                              kind="assumption", note="unit strength: safety factor = 1/stress")
        job = FEAJob(stl_path=part.stl_path, units=part.units, material=mat, supports=[support],
                     loads=[load], mesh=MeshOptions(max_elements=max_elements), n_hotspots=3)
        result, fields = run_fea(job)

        # Graph = surface of the FEA mesh, renumbered to its own nodes.
        bf = fields.boundary_faces
        nodes, faces = np.unique(bf, return_inverse=True)
        faces = faces.reshape(-1, 3)
        V = len(nodes)
        sup_mask = np.zeros(V, bool)
        sup_mask[faces[fields.boundary_support].ravel()] = True
        load_mask = np.zeros(V, bool)
        load_mask[faces[fields.boundary_load].ravel()] = True
        pts = fields.points[:, nodes].T
        # outward vertex normals: area-weighted average of the outward facet normals
        fn = fields.boundary_normals * fields.boundary_areas[:, None]
        vn = np.zeros((V, 3))
        for k in range(3):
            np.add.at(vn, faces[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
        np.savez_compressed(
            os.path.join(out_dir, "samples", f"{sample_id}.npz"),
            vertices=(pts / job.scale).astype(np.float32),
            faces=faces.astype(np.int32),
            vertex_normals=vn.astype(np.float32),
            support_mask=sup_mask, load_mask=load_mask,
            load_vector=np.asarray(direction, np.float32),
            von_mises=fields.von_mises_node[nodes].astype(np.float32),
            displacement=fields.displacement[:, nodes].T.astype(np.float32),
            stl_vertices=np.asarray(surf.vertices, np.float32),
            stl_von_mises=fields.surface_von_mises.astype(np.float32),
        )
        rec.update(ok=True, file=f"samples/{sample_id}.npz", load_vector=direction.tolist(),
                   support_faces=len(sup_faces), load_faces=len(load_faces),
                   elements=result.mesh.elements, dofs=result.mesh.dofs,
                   max_von_mises_pa=result.max_von_mises.value,
                   max_displacement_m=result.max_displacement.value,
                   equilibrium_error=result.equilibrium_error,
                   hotspots=[h.location.as_tuple() for h in result.hotspots],
                   sharp_corner_hotspot=bool(result.hotspots and result.hotspots[0].at_sharp_inside_corner),
                   warnings=result.warnings, E=REFERENCE_E, nu=REFERENCE_NU)
    except Exception as exc:
        rec.update(ok=False, error=f"{type(exc).__name__}: {exc}",
                   trace=traceback.format_exc(limit=3))
    rec["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return rec


def _worker(args):
    return run_sample(*args)


def generate(parts: list[PartSpec], out_dir: str, samples_per_part: int, workers: int,
             seed: int, max_elements: int) -> list[dict]:
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    done = set()
    if os.path.exists(manifest):  # resume: skip samples already made
        with open(manifest) as f:
            for line in f:
                r = json.loads(line)
                if r.get("ok"):
                    done.add(r["sample_id"])
    tasks = [(p, c, out_dir, seed, max_elements) for p in parts for c in range(samples_per_part)
             if f"{p.part_id}_c{c:03d}" not in done]
    out = []
    ctx = mp.get_context("spawn")  # Gmsh is not fork-safe
    with ctx.Pool(max(1, workers), maxtasksperchild=20) as pool, open(manifest, "a") as mf:
        for i, rec in enumerate(pool.imap_unordered(_worker, tasks), start=1):
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            out.append(rec)
            status = "ok" if rec.get("ok") else f"FAILED ({rec.get('error')})"
            print(f"[{i}/{len(tasks)}] {rec['sample_id']} {status} {rec['elapsed_s']}s", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--stl-dir", help="folder of STL files to use")
    ap.add_argument("--units", default="mm", choices=["mm", "in", "m"], help="units of those STLs")
    ap.add_argument("--parametric", type=int, default=0, help="number of generated parts")
    ap.add_argument("--samples-per-part", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-elements", type=int, default=25_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    parts: list[PartSpec] = []
    if a.parametric:
        parts += parametric_parts(a.parametric, os.path.join(a.out, "parts"), a.seed)
    if a.stl_dir:
        parts += folder_parts(os.path.expanduser(a.stl_dir), a.units)
    if not parts:
        ap.error("give --parametric N and/or --stl-dir")
    recs = generate(parts, a.out, a.samples_per_part, a.workers, a.seed, a.max_elements)
    ok = sum(r.get("ok", False) for r in recs)
    print(f"done: {ok} of {len(recs)} samples succeeded; manifest at {a.out}/manifest.jsonl")


if __name__ == "__main__":
    main()
