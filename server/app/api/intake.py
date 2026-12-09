"""Intake and geometry endpoints (blueprint sections 5 and 7).

GET  /api/intake/options   every choice the intake form offers, with labels
POST /api/analysis         save the user's answers (an AnalysisRequest) for the uploaded file
GET  /api/analysis         the saved answers, the workflow (A to E) and what is missing
POST /api/geometry         run the geometry checks on the uploaded file
POST /api/units            change the file's units after upload
GET  /api/geometry         the last geometry report

The session store lives in main.py; ``make_router`` receives what it needs so
this module doesn't import main (no circular imports).
"""

from __future__ import annotations

import asyncio
import hashlib
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from fastapi import APIRouter, Cookie, HTTPException, Request
from pydantic import BaseModel

from contracts import (
    DEFAULT_PRIORITIES, AnalysisRequest, ApplicationCategory, GeometryReport, LengthUnit,
    LoadNature, MaterialFamily, Mode, ProcessId, ProcessParams,
)
from engines import geometry

LABELS = {
    "mode": {
        "manufacture": "Make it (recommend how and from what)",
        "simulation_only": "Simulation only (I know the material)",
        "material_comparison": "Compare materials",
        "process_comparison": "Compare ways to make it",
        "design_optimization": "Make the design stronger",
    },
    "process": {
        "fdm": "3D print: FDM (filament)",
        "sla": "3D print: resin (SLA/DLP)",
        "sls": "3D print: SLS (nylon powder)",
        "mjf": "3D print: MJF",
        "injection_molding": "Injection mold",
        "cnc_milling": "CNC mill",
        "cnc_turning": "CNC lathe",
        "sheet_metal": "Sheet metal",
        "casting": "Cast",
    },
    "application": {
        "bracket": "Bracket or mount",
        "structural_support": "Structural support",
        "enclosure": "Enclosure or case",
        "connector": "Connector or clip",
        "mechanism_part": "Moving mechanism part",
        "prototype": "Prototype",
        "consumer_product": "Consumer product",
        "other": "Something else",
    },
    "load_nature": {
        "static": "Steady (it just holds a weight)",
        "cyclic": "Repeated (loaded and unloaded many times)",
        "impact": "Impact (dropped or hit)",
        "vibration": "Vibration",
        "unknown": "Don't know",
    },
    "priority": {
        "strength": "Strength", "weight": "Light weight", "cost": "Low cost", "impact": "Impact resistance",
        "heat": "Heat resistance", "accuracy": "Accuracy", "speed": "Fast to make", "sustainability": "Sustainability",
    },
}

# "Load unknown" presets (section 5): labelled as assumptions. Force in N.
LOAD_PRESETS = [
    {"id": "shelf_2kg", "label": "A 2 kg shelf", "newtons": 19.6},
    {"id": "hand_press", "label": "A hand pressing hard", "newtons": 100.0},
    {"id": "speaker_3kg", "label": "A 3 kg speaker", "newtons": 29.4},
    {"id": "body_weight", "label": "An adult leaning on it (40 kg)", "newtons": 392.0},
]


def _request_key(data: bytes, units: str, process_id: str | None, params: ProcessParams) -> str:
    h = hashlib.sha256(data[:1 << 20])
    h.update(str(len(data)).encode())
    h.update(f"|{units}|{process_id}|{params.model_dump_json()}".encode())
    return h.hexdigest()


class GeometryRunRequest(BaseModel):
    """Optional overrides; by default the saved intake answers are used."""

    units: LengthUnit | None = None
    process_id: ProcessId | None = None
    process_params: ProcessParams | None = None


class UnitsBody(BaseModel):
    units: LengthUnit


def make_router(
    get_session: Callable,
    cookie_name: str,
    pool: Callable[[], ProcessPoolExecutor | None],
    timeout_s: float,
) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["intake"])

    def session_for(session_id: str | None):
        return get_session(session_id)

    @router.get("/intake/options")
    async def intake_options():
        return {
            "modes": [{"id": m.value, "label": LABELS["mode"][m.value]} for m in Mode],
            "processes": [{"id": p.value, "label": LABELS["process"][p.value]} for p in ProcessId],
            "applications": [{"id": a.value, "label": LABELS["application"][a.value]} for a in ApplicationCategory],
            "material_families": [m.value for m in MaterialFamily],
            "load_natures": [{"id": n.value, "label": LABELS["load_nature"][n.value]} for n in LoadNature],
            "priorities": [{"id": p.value, "label": LABELS["priority"][p.value]} for p in DEFAULT_PRIORITIES],
            "units": ["mm", "in", "m"],
            "printers": [{"id": k, "label": v["label"], "volume_mm": v["volume"]} for k, v in geometry.PRINTERS.items()],
            "load_presets": LOAD_PRESETS,
        }

    @router.post("/units")
    async def set_units(body: UnitsBody, session_id: str | None = Cookie(None, alias=cookie_name)):
        session = session_for(session_id)
        session.units = body.units
        if session.analysis is not None:
            session.analysis = session.analysis.model_copy(update={"units": body.units})
        session.chat = None   # rebuild Gemini's context with the new sizes
        session.touch()
        return {"units": body.units}

    @router.post("/analysis")
    async def save_analysis(body: AnalysisRequest, session_id: str | None = Cookie(None, alias=cookie_name)):
        session = session_for(session_id)
        if body.cad_file_id != session.file_id:
            raise HTTPException(status_code=409, detail="These answers are for a different upload. Upload the file again.")
        session.analysis = body
        session.units = body.units
        session.chat = None          # the next chat message rebuilds Gemini's context with these answers
        session.touch()
        return _analysis_summary(body)

    @router.get("/analysis")
    async def get_analysis(session_id: str | None = Cookie(None, alias=cookie_name)):
        session = session_for(session_id)
        if session.analysis is None:
            raise HTTPException(status_code=404, detail="No answers saved yet.")
        return _analysis_summary(session.analysis)

    @router.post("/geometry", response_model=GeometryReport)
    async def run_geometry(request: Request, session_id: str | None = Cookie(None, alias=cookie_name)):
        session = session_for(session_id)
        raw = await request.body()
        overrides = GeometryRunRequest.model_validate_json(raw) if raw.strip() else GeometryRunRequest()
        a = session.analysis
        units = overrides.units or (a.units if a else session.units)
        process_id = overrides.process_id or (a.process_id if a else None)
        params = overrides.process_params or (a.process_params if a else ProcessParams())

        key = _request_key(session.stl, units, process_id.value if process_id else None, params)
        if session.geometry is not None and session.geometry_key == key:
            return session.geometry

        executor = pool()
        loop = asyncio.get_running_loop()
        job = loop.run_in_executor(executor, geometry.analyze, session.stl, session.file_id, units, process_id, params)
        try:
            report = await asyncio.wait_for(job, timeout=timeout_s)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail=f"The geometry checks took longer than {timeout_s:.0f} s.")
        except geometry.GeometryError as exc:
            raise HTTPException(status_code=422, detail=f"Could not analyse the file: {exc}")

        if a is not None:  # face ids picked in the viewer must exist in this mesh
            bad = [r.id for r in [*a.loads, *a.supports]
                   if r.region.kind == "faces" and max(r.region.face_ids) >= report.triangles]
            if bad:
                raise HTTPException(status_code=422, detail=f"Regions point at triangles that don't exist: {', '.join(bad)}")

        session.geometry, session.geometry_key = report, key
        session.chat = None
        session.touch()
        return report

    @router.get("/geometry", response_model=GeometryReport)
    async def get_geometry(session_id: str | None = Cookie(None, alias=cookie_name)):
        session = session_for(session_id)
        if session.geometry is None:
            raise HTTPException(status_code=404, detail="The geometry checks haven't run yet.")
        return session.geometry

    return router


def _analysis_summary(req: AnalysisRequest) -> dict:
    return {
        "workflow": req.workflow(),
        "gaps": [g.model_dump() for g in req.gaps()],
        "can_run_fea": req.can_run_fea(),
        "request": req.model_dump(mode="json"),
    }
