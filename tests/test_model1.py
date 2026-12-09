"""Model 1: features, refusal rules, the training pipeline on synthetic data,
and the /api/strength endpoint (blueprint section 8)."""

import json
import math
import os
import sys

import numpy as np
import pytest

from engines.model1 import FEATURES, Context, Model1, RawFeatures, raw_vector
from engines.model1.features import Normalizer, fill_values
from engines.model1.network import KnockdownNet, n_weights

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTH_MODEL = os.path.join(ROOT, "models", "fdm_knockdown", "v0-synthetic")


def bar(**kw):
    d = dict(layer_height_mm=0.2, walls=2, infill_pct=20, infill_pattern="gyroid", material_family="pla",
             angle_to_layers_deg=0.0, min_section_mm2=40.0, wall_mm=4.0, stress_concentration=1.57)
    d.update(kw)
    return RawFeatures(**d)


def test_eighteen_features_and_encoding():
    assert len(FEATURES) == 18
    v = raw_vector(bar(angle_to_layers_deg=90), {"nozzle_temp_c": 220, "print_speed_mm_s": 200, "days_since_print": 3})
    assert v.shape == (18,)
    assert v[5] == pytest.approx(1.0) and v[6] == pytest.approx(0.0, abs=1e-12)   # sin, cos of 90 degrees
    assert v[8] == 1 and v[7] == v[9] == 0                                          # gyroid one-hot
    assert v[10] == 1 and v[11] == 0                                                # PLA
    assert v[12] == pytest.approx(math.log(40))
    assert v[17] == 1                                                               # nozzle temp missing


def test_network_size_matches_blueprint():
    assert 5000 < n_weights(KnockdownNet()) < 6000


def test_frozen_features_ignored_and_refused():
    recs = [bar(layer_height_mm=lh, walls=w, angle_to_layers_deg=a)
            for lh in (0.12, 0.28) for w in (2, 4) for a in (0, 90)]
    fill = fill_values(recs)
    X = np.stack([raw_vector(r, fill) for r in recs])
    norm = Normalizer.fit(X, fill)
    frozen = {FEATURES[i] for i in np.flatnonzero(norm.frozen)}
    assert "infill_pct" in frozen and "log_min_section_mm2" in frozen and "layer_height_mm" not in frozen
    # a bigger part: geometry is only a note; another infill: refusal
    refuse, note = norm.frozen_differences(raw_vector(bar(min_section_mm2=90), fill))
    assert refuse == [] and note == ["log_min_section_mm2"]
    refuse, _ = norm.frozen_differences(raw_vector(bar(infill_pct=50), fill))
    assert refuse == ["infill_pct"]
    # frozen inputs reach the network as the training value
    z1 = norm.transform(raw_vector(bar(min_section_mm2=40), fill))
    z2 = norm.transform(raw_vector(bar(min_section_mm2=400), fill))
    assert np.allclose(z1, z2)
    assert norm.out_of_range(raw_vector(bar(layer_height_mm=0.4), fill)) == ["layer_height_mm"]


@pytest.fixture(scope="module")
def synth_model():
    if not os.path.exists(os.path.join(SYNTH_MODEL, "stats.json")):
        pytest.skip("models/fdm_knockdown/v0-synthetic not built")
    return Model1(SYNTH_MODEL)


def test_synthetic_model_refuses_unless_demo(synth_model):
    p = synth_model.predict(bar(layer_height_mm=0.2), 120.0, Context(), allow_synthetic=False)
    assert p.status == "refused" and p.f_pred_n is None
    assert any("synthetic" in r for r in p.reasons)
    p = synth_model.predict(bar(layer_height_mm=0.2), 120.0, Context(), allow_synthetic=True)
    assert p.status == "demo"
    assert p.low_n < p.f_pred_n < p.high_n


@pytest.mark.parametrize("raw,ctx,needle", [
    (bar(material_family="petg"), Context(), "PETG"),
    (bar(infill_pct=60), Context(), "infill percentage"),
    (bar(layer_height_mm=0.5), Context(), "layer height"),
    (bar(), Context(load_nature="impact"), "impact"),
    (bar(), Context(max_temperature_c=60), "temperature"),
    (bar(), Context(process_id="sla"), "FDM"),
    (bar(), Context(people_at_risk=True), "consult an engineer"),
    (bar(), Context(has_loads=False), "Loads and supports"),
    (bar(infill_pattern="honeycomb"), Context(), "honeycomb"),
])
def test_refusal_rules(synth_model, raw, ctx, needle):
    p = synth_model.predict(raw, 120.0, ctx, allow_synthetic=True)
    assert p.status == "refused", p
    assert any(needle in r for r in p.reasons), p.reasons
    assert p.f_pred_n is None and p.low_n is None


def test_synthetic_metrics_file(synth_model):
    met = json.loads(open(os.path.join(SYNTH_MODEL, "metrics.json")).read())
    assert met["data_kind"] == "synthetic" and "SYNTHETIC" in met["warning"]
    res = met["cv"]["results"]
    for name in ("a_datasheet_fea_only", "b_constant_per_orientation", "c_linear_regression",
                 "d_gradient_boosting", "e_gaussian_process", "model1_ensemble"):
        assert name in res
    # the invented truth has a large knockdown, so any learned model beats "no correction"
    assert res["model1_ensemble"]["mae_log"] < res["a_datasheet_fea_only"]["mae_log"]


def test_training_pipeline_end_to_end(tmp_path, monkeypatch):
    """synthetic.py -> build_dataset.py -> train_model1.py, tiny settings, into tmp."""
    sys.path.insert(0, os.path.join(ROOT, "training"))
    import build_dataset, common, synthetic, train_model1

    cols, rows = synthetic.make(seed=3)
    meas = tmp_path / "synthetic.csv"
    common.write_csv(meas, cols, rows)
    ds_rows, skipped = build_dataset.build(meas, common.FEA_TABLE)
    assert len(ds_rows) == 36 and not skipped
    ds = tmp_path / "dataset.csv"
    common.write_csv(ds, build_dataset.COLUMNS, ds_rows)
    monkeypatch.setattr(train_model1, "MODELS", tmp_path / "models")
    args = train_model1.argparse.Namespace(dataset=ds, version="vtest-synthetic", holdout="edge/0.12/4",
                                           folds=3, seeds=2, epochs=150, patience=20, spread_factor=2.0,
                                           maha_factor=1.5, device="cpu", plots=False)
    met = train_model1.run(args)
    assert met["data_kind"] == "synthetic" and met["n_test"] == 3
    m = Model1(tmp_path / "models" / "vtest-synthetic")
    assert len(m.nets) == 2


# ---------------------------------------------------------------- API
@pytest.fixture()
def client(monkeypatch):
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("NGROK_AUTHTOKEN", None)
    import main
    from fastapi.testclient import TestClient

    main.GEMINI_API_KEY = None
    main.NGROK_AUTHTOKEN = None
    monkeypatch.setattr(main.upload_limiter, "interval", 0)
    with TestClient(main.app, base_url="https://testserver") as c:
        yield c


def test_model_card(client):
    card = client.get("/api/model1").json()
    assert card["available"] and card["version"]


def test_strength_endpoint_on_bracket(client, tmp_path, monkeypatch):
    from engines.fea import cases

    monkeypatch.setenv("MODEL1_ALLOW_SYNTHETIC", "1")
    path = cases.make_test_parts(str(tmp_path))["bracket_fillet5"]
    with open(path, "rb") as f:
        res = client.post("/stl", files={"file": ("bracket.stl", f.read(), "model/stl")}, data={"units": "mm"})
    file_id = res.json()["file_id"]
    body = {
        "cad_file_id": file_id, "mode": "manufacture",
        "application": {"category": "bracket"}, "process_id": "fdm", "units": "mm",
        "material": {"kind": "family", "family": "PLA"},
        "process_params": {"fdm": {"layer_height_mm": 0.28, "walls": 2, "infill_percent": 20,
                                   "infill_pattern": "gyroid", "build_direction": {"x": 0, "y": 1, "z": 0}}},
        "supports": [{"id": "wall", "kind": "fixed", "region": {"kind": "plane", "point": {"x": 0, "y": 0, "z": 0},
                                                                "normal": {"x": 0, "y": 0, "z": -1}, "tolerance": 0.01}}],
        "loads": [{"id": "end", "magnitude": 50, "direction": {"x": -1, "y": 0, "z": 0},
                   "region": {"kind": "plane", "point": {"x": 0, "y": 0, "z": 40},
                              "normal": {"x": 0, "y": 0, "z": 1}, "tolerance": 0.01}}],
    }
    assert client.post("/api/analysis", json=body).status_code == 200
    r = client.post("/api/strength", json={"viewer": False})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["datasheet_failure_load"]["value"] > 0 and out["datasheet_failure_load"]["badge"] == "Simulated"
    m1 = out["model1"]
    assert m1["badge"] == "AI estimate" and m1["status"] in ("demo", "refused")
    if m1["status"] == "demo":
        assert m1["low_n"] < m1["f_pred_n"] < m1["high_n"]
    r = client.post("/api/strength", json={"people_at_risk": True, "viewer": False})
    assert r.json()["model1"]["status"] == "refused"
