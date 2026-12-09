import numpy as np
import pytest

from conftest import fixture_bytes
from contracts import BoxRegion, CncParams, FaceRegion, FdmParams, MoldingParams, PatchRegion, PlaneRegion, ProcessParams
from engines import geometry


def checks(report):
    return {f.check: f for f in report.findings}


def test_bracket_basics_and_hole_detection():
    r = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f1", "mm", "fdm")
    assert r.watertight and r.bodies == 1
    assert r.extents_mm.x == pytest.approx(40) and r.extents_mm.z == pytest.approx(40)
    assert r.median_wall_mm == pytest.approx(4, abs=0.05)
    # smallest section is through a 5 mm hole: 20 x 4 - 5 x 4 = 60 mm^2
    assert r.min_section_area_mm2 == pytest.approx(60, rel=0.03)
    holes = checks(r)["geometry.holes"]
    assert r.features["hole_count"] == 2
    assert r.features["hole_min_d_mm"] == pytest.approx(5, rel=0.03)
    assert len(holes.locations) == 2


def test_sharp_corner_flagged_fillet_not():
    sharp = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f1", "mm", "fdm")
    fillet = geometry.analyze(fixture_bytes("bracket_fillet.stl"), "f2", "mm", "fdm")
    corner = checks(sharp)["geometry.sharp_inside_corner"]
    assert corner.severity == "warning"
    loc = corner.locations[0]
    assert (loc.x, loc.z) == pytest.approx((4, 4), abs=0.5)          # the inside corner
    assert "geometry.sharp_inside_corner" not in checks(fillet)


def test_units_scale_everything():
    r = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f1", "in", None)
    assert r.extents_mm.x == pytest.approx(40 * 25.4)
    # locations stay in file units so the viewer can place markers
    assert checks(r)["geometry.sharp_inside_corner"].locations[0].x == pytest.approx(4, abs=0.5)


def test_units_sanity_warning():
    r = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f1", "m", None)
    assert "units.too_large" in checks(r)


def test_thin_wall_fdm():
    r = geometry.analyze(fixture_bytes("thin_plate.stl"), "f", "mm", "fdm", ProcessParams(fdm=FdmParams(nozzle_mm=0.4)))
    f = checks(r)["fdm.min_wall"]
    assert f.measured.value == pytest.approx(0.5, abs=0.01)
    assert f.limit.value == pytest.approx(0.8)
    assert f.severity == "warning"     # thinner than 2 nozzle widths, thicker than 1


def test_overhang_and_orientation_suggestion():
    r = geometry.analyze(fixture_bytes("t_overhang.stl"), "f", "mm", "fdm")
    c = checks(r)
    assert c["fdm.overhangs"].measured.value == pytest.approx(2 * 17 * 10, rel=0.01)   # underside of the bar
    assert "fdm.orientation" in c


def test_cavity_detected_and_resin_trap():
    r = geometry.analyze(fixture_bytes("hollow_box.stl"), "f", "mm", "sla")
    c = checks(r)
    assert r.features["cavities"] == 1 and r.bodies == 1
    assert c["sla.trapped_material"].severity == "problem"
    assert r.volume_mm3 == pytest.approx(30**3 - 20**3, rel=1e-6)


def test_open_mesh_reported_and_checks_skipped():
    r = geometry.analyze(fixture_bytes("open_box.stl"), "f", "mm", "fdm")
    assert not r.watertight
    assert checks(r)["mesh.watertight"].severity == "problem"
    assert "wall_thickness" in r.checks_skipped and r.volume_mm3 is None


def test_build_volume():
    r = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f", "in", "fdm",
                         ProcessParams(fdm=FdmParams(printer="bambu_p1s")))
    assert checks(r)["fdm.build_volume"].severity == "problem"


def test_molding_and_cnc_rules_run():
    r = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f", "mm", "injection_molding",
                         ProcessParams(molding=MoldingParams(quantity=5000)))
    c = checks(r)
    assert "injection_molding.draft" in c
    assert "injection_molding.undercuts" in c          # the hole across the pull direction
    r = geometry.analyze(fixture_bytes("bracket_sharp.stl"), "f", "mm", "cnc_milling",
                         ProcessParams(cnc=CncParams(quantity=5)))
    assert "cnc.unreachable" not in checks(r)          # holes are drilled, faces reachable


def test_not_a_mesh():
    with pytest.raises(geometry.GeometryError):
        geometry.analyze(b"solid nothing\nendsolid nothing\n", "f", "mm", None)


def test_select_region_faces():
    mesh = geometry.load_mesh(fixture_bytes("bracket_sharp.stl"))
    top = geometry.select_region_faces(mesh, PatchRegion(
        point={"x": 36, "y": 10, "z": 4}, normal={"x": 0, "y": 0, "z": 1}, radius=6))
    assert len(top) > 0 and np.all(mesh.face_normals[top][:, 2] > 0.9)
    plane = geometry.select_region_faces(mesh, PlaneRegion(
        point={"x": 0, "y": 0, "z": 0}, normal={"x": 0, "y": 0, "z": -1}, tolerance=0.01))
    assert mesh.area_faces[plane].sum() == pytest.approx(40 * 20 - np.pi * 2.5**2, rel=0.01)
    box = geometry.select_region_faces(mesh, BoxRegion(min={"x": -1, "y": -1, "z": 39}, max={"x": 5, "y": 21, "z": 41}))
    assert len(box) > 0
    ids = geometry.select_region_faces(mesh, FaceRegion(face_ids=[0, 1, 10**6]))
    assert list(ids) == [0, 1]


def test_patch_picks_large_triangle_under_the_click():
    mesh = geometry.load_mesh(fixture_bytes("thin_plate.stl"))   # 12 big triangles
    ids = geometry.select_region_faces(mesh, PatchRegion(
        point={"x": 1, "y": 1, "z": 0.25}, normal={"x": 0, "y": 0, "z": 1}, radius=0.5))
    assert len(ids) >= 1 and np.all(mesh.face_normals[ids][:, 2] > 0.99)
