import pytest
from pydantic import ValidationError

from contracts import AnalysisRequest, Load, MaterialChoice, Value, length_scale_to_m

BASE = {"cad_file_id": "abc", "mode": "manufacture", "application": {"category": "bracket"}}
PATCH = {"kind": "patch", "point": {"x": 40, "y": 10, "z": 4}, "normal": {"x": 0, "y": 0, "z": 1}, "radius": 5}


def req(**kw):
    return AnalysisRequest.model_validate({**BASE, **kw})


@pytest.mark.parametrize("process,material,mode,expected", [
    ("fdm", None, "manufacture", "A"),
    (None, {"kind": "family", "family": "PLA"}, "manufacture", "B"),
    ("fdm", {"kind": "family", "family": "PETG"}, "manufacture", "C"),
    (None, None, "manufacture", "D"),
    (None, {"kind": "grade", "grade_id": "bambu-pla-basic"}, "simulation_only", "E"),
])
def test_workflow_decision(process, material, mode, expected):
    kw = {"process_id": process, "mode": mode}
    if material:
        kw["material"] = material
    assert req(**kw).workflow() == expected


def test_load_direction_is_normalised_and_force_vector():
    load = Load.model_validate({"region": PATCH, "magnitude": 50, "direction": {"x": 0, "y": 0, "z": -10}})
    assert load.direction.z == -1
    assert load.force_vector_n() == (0, 0, -50)


def test_force_needs_direction_and_positive_magnitude():
    with pytest.raises(ValidationError):
        Load.model_validate({"region": PATCH, "magnitude": 50})
    with pytest.raises(ValidationError):
        Load.model_validate({"region": PATCH, "magnitude": -5, "direction": {"x": 0, "y": 0, "z": 1}})


def test_region_discriminator_and_zero_normal_rejected():
    with pytest.raises(ValidationError):
        Load.model_validate({"region": {**PATCH, "normal": {"x": 0, "y": 0, "z": 0}}, "magnitude": 1,
                             "direction": {"x": 0, "y": 0, "z": 1}})
    with pytest.raises(ValidationError):
        Load.model_validate({"region": {"kind": "sphere"}, "magnitude": 1, "direction": {"x": 0, "y": 0, "z": 1}})


def test_gaps_follow_section_5():
    r = req(process_id="fdm", load_nature="unknown", units_confirmed=False)
    fields = {g.field for g in r.gaps()}
    assert {"loads_and_supports", "operating_temperature", "units", "load_nature"} <= fields
    assert not r.can_run_fea()


def test_complete_request_can_run_fea_and_fills_fdm_defaults():
    r = req(
        process_id="fdm",
        material={"kind": "family", "family": "PLA"},
        loads=[{"region": PATCH, "magnitude": 50, "direction": {"x": 0, "y": 0, "z": -1}}],
        supports=[{"region": {"kind": "faces", "face_ids": [0, 1, 2]}, "kind": "fixed"}],
        environment={"max_temperature_c": 25},
    )
    assert r.can_run_fea()
    assert r.process_params.fdm.nozzle_mm == 0.4
    assert r.gaps() == []


def test_priorities_unique_and_completed():
    r = req(priorities=["cost", "strength"])
    assert r.priorities[:2] == ["cost", "strength"] and len(r.priorities) == 8
    with pytest.raises(ValidationError):
        req(priorities=["cost", "cost"])


def test_rules():
    with pytest.raises(ValidationError):
        req(mode="simulation_only")                    # needs a material
    with pytest.raises(ValidationError):
        req(process_id="injection_molding")            # needs a quantity
    with pytest.raises(ValidationError):
        MaterialChoice(kind="grade")
    with pytest.raises(ValidationError):
        req(unknown_field=1)                           # typos fail loudly
    with pytest.raises(ValidationError):
        Value.model_validate({"value": 1, "unit": "Pa", "low": 2, "high": 1, "provenance": {"kind": "rule"}})


def test_units():
    assert length_scale_to_m("mm") == 1e-3 and length_scale_to_m("in") == 0.0254
