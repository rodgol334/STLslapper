"""Strength endpoints: datasheet FEA plus the Model 1 correction (blueprint sections 8 and 9).

POST /api/strength   run FEA on the uploaded part with the saved intake answers,
                     then Model 1. Body (optional): {"people_at_risk": bool, "viewer": bool}
GET  /api/strength   the last result
GET  /api/model1     the model card: version, data kind, training size, validation metrics

Every number carries a badge: "Datasheet" for the material values,
"Simulated" for FEA, "AI estimate" for Model 1. Model 1 refuses (and says why)
whenever the refusal rules in engines/model1/predictor.py apply.
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from fastapi import APIRouter, Cookie, HTTPException, Request
from pydantic import BaseModel

from engines.model1 import ModelNotFound, load_model
from engines.model1.pipeline import NoDatasheet, material_for_request, predict_from_fea, run_fea_for_model1


class StrengthRequest(BaseModel):
    people_at_risk: bool = False
    viewer: bool = True


def _model_card() -> dict:
    try:
        m = load_model()
    except ModelNotFound as exc:
        return {"available": False, "reason": str(exc)}
    metrics = {}
    try:
        metrics = json.loads((m.dir / "metrics.json").read_text())
    except (OSError, ValueError):
        pass
    cv = (metrics.get("cv") or {}).get("results") or {}
    return {
        "available": True, "version": m.version, "data_kind": m.data_kind,
        "n_train": m.stats.get("n_train"), "material_families": sorted(m.material_families),
        "created": m.stats.get("created"),
        "cv_mean_abs_rel_error_load": {k: v.get("mean_abs_rel_error_load") for k, v in cv.items()},
        "best_by_cv": metrics.get("best_by_cv_mae_log"),
        "warning": metrics.get("warning"),
    }


def make_router(get_session: Callable, cookie_name: str,
                pool: Callable[[], ProcessPoolExecutor | None], timeout_s: float) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["strength"])

    @router.get("/model1")
    async def model1_card():
        return _model_card()

    @router.post("/strength")
    async def run_strength(request: Request, session_id: str | None = Cookie(None, alias=cookie_name)):
        session = get_session(session_id)
        raw = await request.body()
        body = StrengthRequest.model_validate_json(raw) if raw.strip() else StrengthRequest()
        req = session.analysis
        if req is None:
            raise HTTPException(status_code=409, detail="Save the answers about the part first.")
        if not req.can_run_fea():
            raise HTTPException(status_code=409, detail="The stress analysis needs at least one support, "
                                "one load, confirmed units and a material.")
        try:
            material = material_for_request(req)
        except NoDatasheet as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        loop = asyncio.get_running_loop()
        job = loop.run_in_executor(pool(), run_fea_for_model1, session.stl, req.model_dump_json(),
                                   material.model_dump_json(), body.viewer)
        try:
            out = await asyncio.wait_for(job, timeout=timeout_s)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail=f"The stress analysis took longer than {timeout_s:.0f} s.")
        except Exception as exc:  # FEAError, MeshingError, RegionError carry user-facing messages
            raise HTTPException(status_code=422, detail=f"Stress analysis failed: {exc}")

        fea = out["fea"]
        try:
            model = load_model()
            pred = predict_from_fea(model, req, fea, out["hotspot_geometry"], body.people_at_risk).to_json()
        except ModelNotFound as exc:
            pred = {"status": "refused", "reasons": [str(exc)], "notes": []}
        result = {
            "material": {"name": material.name, "badge": "Datasheet",
                         "strength_pa": material.tensile_strength.model_dump(),
                         "strength_across_pa": material.tensile_strength_across.model_dump()
                         if material.tensile_strength_across else None},
            "fea": fea,
            "datasheet_failure_load": {**(fea.get("failure_load") or {}), "badge": "Simulated"},
            "model1": {**pred, "badge": "AI estimate"},
            "hotspot_geometry": out["hotspot_geometry"],
            "viewer": out["viewer"],
            "caveat": fea.get("caveat"),
        }
        session.strength = result
        session.touch()
        return result

    @router.get("/strength")
    async def last_strength(session_id: str | None = Cookie(None, alias=cookie_name)):
        session = get_session(session_id)
        if getattr(session, "strength", None) is None:
            raise HTTPException(status_code=404, detail="The stress analysis hasn't run yet.")
        return session.strength

    return router
