import os

import pytest
from fastapi.testclient import TestClient

from conftest import fixture_bytes

os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("NGROK_AUTHTOKEN", None)
import main  # noqa: E402

main.GEMINI_API_KEY = None
main.NGROK_AUTHTOKEN = None


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main.upload_limiter, "interval", 0)   # tests upload back to back
    monkeypatch.setattr(main.chat_limiter, "interval", 0)
    # https base URL so the Secure session cookie is sent back
    with TestClient(main.app, base_url="https://testserver") as c:
        yield c


def upload(client, name="bracket_sharp.stl", units="mm"):
    res = client.post("/stl", files={"file": (name, fixture_bytes(name), "model/stl")}, data={"units": units})
    assert res.status_code == 200, res.text
    return res.json()


def intake(file_id, **kw):
    body = {
        "cad_file_id": file_id,
        "mode": "manufacture",
        "application": {"category": "bracket", "description": "holds a shelf"},
        "process_id": "fdm",
        "units": "mm",
        "loads": [{"id": "load-1", "region": {"kind": "patch", "point": {"x": 38, "y": 10, "z": 4},
                                              "normal": {"x": 0, "y": 0, "z": 1}, "radius": 3},
                   "magnitude": 50, "direction": {"x": 0, "y": 0, "z": -1}}],
        "supports": [{"id": "support-1", "region": {"kind": "faces", "face_ids": [0, 1]}, "kind": "fixed"}],
        "material": {"kind": "none"},
    }
    body.update(kw)
    return body


def test_pages_served(client):
    for path in ("/", "/slap", "/info", "/analyze"):
        assert client.get(path).status_code == 200, path


def test_runs_without_gemini_or_ngrok(client):
    upload(client)
    res = client.post("/chat", json={"prompt": "hi"})
    assert res.status_code == 503


def test_options(client):
    o = client.get("/api/intake/options").json()
    assert {m["id"] for m in o["modes"]} >= {"manufacture", "simulation_only"}
    assert any(p["id"] == "bambu_p1s" for p in o["printers"])


def test_upload_returns_file_id_and_units(client):
    info = upload(client, units="in")
    assert info["units"] == "in" and len(info["file_id"]) == 32


def test_analysis_roundtrip_and_geometry(client):
    info = upload(client)
    res = client.post("/api/analysis", json=intake(info["file_id"]))
    assert res.status_code == 200, res.text
    out = res.json()
    assert out["workflow"] == "A"
    assert not out["can_run_fea"]                         # no material yet
    assert client.get("/api/analysis").json()["workflow"] == "A"

    report = client.post("/api/geometry").json()
    assert report["cad_file_id"] == info["file_id"]
    assert any(f["check"] == "geometry.sharp_inside_corner" for f in report["findings"])
    assert "fdm.overhangs" in report["checks_run"]
    assert client.get("/api/geometry").json()["triangles"] == report["triangles"]


def test_geometry_without_intake_uses_upload_units(client):
    upload(client, units="in")
    r = client.post("/api/geometry", json={}).json()
    assert r["extents_mm"]["x"] == pytest.approx(40 * 25.4)


def test_analysis_wrong_file_and_bad_body(client):
    upload(client)
    assert client.post("/api/analysis", json=intake("not-this-file")).status_code == 409
    info = upload(client)
    bad = intake(info["file_id"], loads=[{"region": {"kind": "faces", "face_ids": [0]}, "magnitude": -1,
                                          "direction": {"x": 0, "y": 0, "z": 1}}])
    assert client.post("/api/analysis", json=bad).status_code == 422


def test_face_ids_out_of_range(client):
    info = upload(client)
    body = intake(info["file_id"], supports=[{"id": "s", "region": {"kind": "faces", "face_ids": [99999]}}])
    assert client.post("/api/analysis", json=body).status_code == 200
    assert client.post("/api/geometry").status_code == 422


def test_no_session(client):
    assert client.get("/api/analysis").status_code == 404
    assert client.post("/api/geometry").status_code == 404


def test_units_change_after_upload(client):
    upload(client)
    assert client.post("/api/units", json={"units": "in"}).status_code == 200
    r = client.post("/api/geometry").json()
    assert r["units"] == "in" and r["extents_mm"]["x"] == pytest.approx(40 * 25.4)
    assert client.post("/api/units", json={"units": "ft"}).status_code == 422
