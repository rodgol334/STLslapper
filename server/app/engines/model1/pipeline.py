"""Strength estimate for an uploaded part: datasheet FEA, then Model 1.

``run_fea_for_model1`` runs in a worker process (Gmsh keeps global state and
a solve takes seconds to a minute). It returns plain JSON: the FEA summary,
the per-vertex heat map for the viewer, and the hotspot geometry Model 1
needs. ``predict_from_fea`` then runs Model 1 in the server process (a few
milliseconds).

Materials come from data/materials/<file>.json: contract MaterialModels whose
every value cites a row in data/materials/sources.csv.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

try:
    from ...contracts import AnalysisRequest, MaterialModel, Vec3
except ImportError:  # pragma: no cover
    from contracts import AnalysisRequest, MaterialModel, Vec3  # type: ignore

from .features import RawFeatures
from .predictor import Context, Model1, Prediction

APP_DIR = Path(__file__).resolve().parents[2]
MATERIAL_DIRS = [
    Path(os.environ["MATERIALS_DIR"]) if os.environ.get("MATERIALS_DIR") else None,
    APP_DIR.parent.parent / "data" / "materials",    # repo checkout
    APP_DIR.parent / "data" / "materials",           # Docker: /server/data/materials
]
# Material family (contract MaterialFamily value) -> datasheet file. Add PETG
# here once its TDS values are entered with sources.
DATASHEETS = {"PLA": "pla_bambu_basic.json"}


class NoDatasheet(LookupError):
    pass


def load_material(family: str) -> MaterialModel:
    name = DATASHEETS.get(family)
    if name is None:
        raise NoDatasheet(f"No sourced datasheet values for {family} yet. "
                          f"Available: {', '.join(DATASHEETS)}.")
    for d in MATERIAL_DIRS:
        if d is not None and (d / name).exists():
            return MaterialModel.model_validate_json((d / name).read_text())
    raise NoDatasheet(f"Datasheet file {name} not found.")


def material_for_request(req: AnalysisRequest) -> MaterialModel:
    m = req.material
    family = m.family.value if m.family is not None else None
    if family is None:
        raise NoDatasheet("Choose a material (PLA for now) to run the stress analysis.")
    mat = load_material(family)
    fdm = req.process_params.fdm
    if req.process_id is not None and req.process_id.value == "fdm" and fdm is not None:
        return mat.model_copy(update={"build_direction": fdm.build_direction})
    if req.process_id is not None and req.process_id.value != "fdm":
        # Not printed: no layers. Use the in-plane (best-case) values, labelled.
        return mat.model_copy(update={"youngs_modulus_across": None, "shear_modulus_across": None,
                                      "poissons_ratio_across": None, "tensile_strength_across": None,
                                      "build_direction": None,
                                      "name": mat.name + " (in-plane values, no layers)"})
    return mat.model_copy(update={"build_direction": Vec3(x=0, y=0, z=1)})


def run_fea_for_model1(stl: bytes, request_json: str, material_json: str,
                       with_viewer: bool = True) -> dict:
    """Worker-process entry point. Returns JSON-friendly results."""
    import trimesh

    from ..fea import FEAJob, run_fea
    from .hotspot_geometry import hotspot_features

    req = AnalysisRequest.model_validate_json(request_json)
    mat = MaterialModel.model_validate_json(material_json)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "part.stl")
        with open(path, "wb") as f:
            f.write(stl)
        job = FEAJob.from_request(req, path, mat)
        result, fields = run_fea(job, return_fields=with_viewer)
        geo = {"min_section_mm2": None, "wall_mm": None}
        if result.hotspots:
            h = result.hotspots[0]
            mesh = trimesh.load_mesh(path, force="mesh")
            mesh.apply_scale(job.scale * 1e3)             # file units -> mm
            loc = [c * job.scale * 1e3 for c in h.location.as_tuple()]
            try:
                geo = hotspot_features(mesh, loc, h.principal_direction.as_tuple())
            except Exception as exc:  # pragma: no cover - geometry edge cases
                geo["error"] = f"{type(exc).__name__}: {exc}"
        return {
            "fea": json.loads(result.model_dump_json()),
            "hotspot_geometry": geo,
            "viewer": fields.viewer_payload(job.scale) if (with_viewer and fields is not None) else None,
        }


def raw_features(req: AnalysisRequest, fea: dict, geo: dict) -> RawFeatures | None:
    fdm = req.process_params.fdm
    hs = fea.get("hotspots") or []
    if fdm is None or not hs:
        return None
    h = hs[0]
    angle = h.get("angle_to_layers_deg")
    kt = (fea.get("stress_concentration") or {}).get("value")
    fam = req.material.family.value.lower() if req.material.family is not None else ""
    return RawFeatures(
        layer_height_mm=fdm.layer_height_mm, walls=fdm.walls, infill_pct=fdm.infill_percent,
        infill_pattern=fdm.infill_pattern, material_family=fam,
        angle_to_layers_deg=angle if angle is not None else 0.0,
        min_section_mm2=geo.get("min_section_mm2") or 0.0, wall_mm=geo.get("wall_mm") or 0.0,
        stress_concentration=kt or 1.0,
    )


def predict_from_fea(model: Model1, req: AnalysisRequest, fea: dict, geo: dict,
                     people_at_risk: bool) -> Prediction:
    f_fea = (fea.get("failure_load") or {}).get("value")
    ctx = Context(
        process_id=req.process_id.value if req.process_id is not None else None,
        load_nature=max([req.load_nature.value] + [l.nature.value for l in req.loads],
                        key=lambda n: n != "static"),
        max_temperature_c=req.environment.max_temperature_c if req.environment.known else None,
        has_loads=bool(req.loads), has_supports=bool(req.supports), people_at_risk=people_at_risk,
    )
    raw = raw_features(req, fea, geo)
    if raw is None:
        p = Prediction(status="refused", f_fea_n=f_fea, model_version=model.version,
                       data_kind=model.data_kind, n_train=model.stats.get("n_train"))
        p.reasons.append("Model 1 needs FDM print settings and an FEA weak spot.")
        if people_at_risk:
            p.reasons.append("If this part breaking could hurt someone, consult an engineer.")
        return p
    return model.predict(raw, f_fea, ctx)
