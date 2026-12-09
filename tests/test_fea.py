"""FEA engine: verification against textbook answers (blueprint section 9) and
validation cases from the Sprint 1 test geometry.

Targets: cantilever and three-point bending within 3% of beam theory, plate
with a hole within 6% of the handbook stress concentration, an upright bar
failing across its layers, and the filleted L-bracket outlasting the sharp one.
"""

import json
import os

import numpy as np
import pytest
from skfem import Basis, MeshTet, asm

from contracts import (AnalysisRequest, BoxRegion, Load, LoadNature, PlaneRegion, Support,
                       Vec3)
from engines.fea import (FEAError, FEAJob, MeshOptions, MeshingError, RegionError, run_fea,
                         simple_material)
from engines.fea import cases, testgeom
from engines.fea.inputs import isotropic_tensor, transversely_isotropic_tensor
from engines.fea.solver import _element, assemble_stiffness, stiffness_form

E_PLA, NU = 3.5e9, 0.35


def V(x, y, z):
    return Vec3(x=x, y=y, z=z)


def plane(p, n, tol=0.01):
    return PlaneRegion(point=V(*p), normal=V(*n), tolerance=tol)


@pytest.fixture(scope="session")
def geo(tmp_path_factory):
    d = tmp_path_factory.mktemp("fea_geometry")
    paths = cases.make_test_parts(str(d))
    paths["cantilever"] = testgeom.cantilever(str(d / "cantilever.stl"))
    paths["plate"] = testgeom.plate_with_hole_quarter(str(d / "plate.stl"))
    return paths


@pytest.fixture(scope="session")
def pla():
    return simple_material("PLA test values", E_PLA, NU, 60e6, kind="assumption")


@pytest.fixture(scope="session")
def pla_fdm():
    return simple_material("PLA FDM test values", E_PLA, NU, 60e6, kind="assumption",
                           E_across=2.8e9, G_across=1.0e9, nu_across=0.3,
                           strength_across=25e6, build_direction=(0, 0, 1))


# ------------------------------------------------------------------ building blocks

def test_fast_assembly_matches_scikit_fem_forms():
    m = MeshTet.init_tensor(*[np.linspace(0, 1, 4)] * 3)
    b = Basis(m, _element(2), intorder=2)
    for C in (isotropic_tensor(70e9, 0.33),
              transversely_isotropic_tensor(3.5e9, 0.35, 2.8e9, 0.3, 1e9, (1, 1, 0))):
        K1 = asm(stiffness_form(C), b)
        K2 = assemble_stiffness(b, C, chunk=17)
        assert abs(K1 - K2).max() <= 1e-10 * abs(K1).max()


def test_transversely_isotropic_tensor_is_symmetric_and_rotates():
    C = transversely_isotropic_tensor(3.5e9, 0.35, 2.0e9, 0.3, 1e9, (0, 0, 1))
    assert np.allclose(C, C.transpose(2, 3, 0, 1))
    # along the build direction the material is softer
    assert C[2, 2, 2, 2] < C[0, 0, 0, 0]
    Cx = transversely_isotropic_tensor(3.5e9, 0.35, 2.0e9, 0.3, 1e9, (1, 0, 0))
    assert Cx[0, 0, 0, 0] == pytest.approx(C[2, 2, 2, 2])


# ------------------------------------------------------------------ verification (section 9)

def test_cantilever_matches_beam_theory(geo, pla):
    L, b, h, F = 100.0, 10.0, 10.0, 100.0
    job = FEAJob(stl_path=geo["cantilever"], units="mm", material=pla,
                 supports=[Support(id="wall", region=plane((0, 0, 0), (-1, 0, 0)))],
                 loads=[Load(id="tip", region=plane((L, 0, 0), (1, 0, 0)), magnitude=F,
                             direction=V(0, 0, -1))])
    r, f = run_fea(job)
    I = b * h ** 3 / 12 * 1e-12
    p = f.points
    tip = np.abs(p[0] - L * 1e-3) < 1e-7
    deflection = -f.displacement[2, tip].mean()
    assert deflection == pytest.approx(F * (L * 1e-3) ** 3 / (3 * E_PLA * I), rel=0.03)
    # bending stress on the top face half way along: M c / I
    mid_top = (np.abs(p[0] - 0.05) < 0.003) & (np.abs(p[2] - h * 1e-3) < 1e-7)
    sxx = f.stress_node[mid_top, 0].mean()
    assert sxx == pytest.approx(F * (L / 2 * 1e-3) * (h / 2 * 1e-3) / I, rel=0.03)
    assert r.equilibrium_error < 1e-6
    # the weak spot is at the clamped root, but the root itself is excluded (support)
    assert r.hotspots[0].location.x < 0.25 * L


def test_plate_with_hole_stress_concentration(geo):
    """One eighth of a 50 mm wide, 2 mm thick plate with a 5 mm hole (d/W = 0.1),
    symmetric on x = 0, y = 0 and z = 0, pulled at 10 MPa."""
    al = simple_material("aluminium test values", 70e9, 0.33, 270e6)
    sig = 10e6
    job = FEAJob(
        stl_path=geo["plate"], units="mm", material=al, mesh=MeshOptions(size=0.6),
        supports=[Support(id="sx", region=plane((0, 0, 0), (-1, 0, 0)), kind="roller", fixed_axes=["x"]),
                  Support(id="sy", region=plane((0, 0, 0), (0, -1, 0)), kind="roller", fixed_axes=["y"]),
                  Support(id="sz", region=plane((0, 0, 0), (0, 0, -1)), kind="roller")],
        loads=[Load(id="pull", region=plane((50, 0, 0), (1, 0, 0)), magnitude=sig * 25e-6,
                    direction=V(1, 0, 0))],
        bc_exclusion=0)
    r, f = run_fea(job)
    dW = 0.1  # Peterson: Kt on the net section for a hole in a finite-width plate
    kt_net = 3 - 3.14 * dW + 3.667 * dW ** 2 - 1.527 * dW ** 3
    expected = kt_net * sig / (1 - dW)
    p = f.points
    edge = (np.abs(p[0]) < 1e-7) & (np.abs(p[1] - 2.5e-3) < 1e-4)
    assert f.stress_node[edge, 0].max() == pytest.approx(expected, rel=0.06)
    loc = r.hotspots[0].location
    assert abs(loc.x) < 0.5 and abs(loc.y - 2.5) < 0.5   # weak spot at the hole edge


# ------------------------------------------------------------------ Sprint 1 test pieces

def test_three_point_bending_bar_matches_formula(geo, pla):
    F = 100.0
    job = cases.bar_three_point_job(geo["bar"], pla, force_n=F)
    r, f = run_fea(job)
    sigma = cases.flexural_stress(F, 64, 10, 4)          # 60 MPa
    # failure load from FEA vs beam theory with the same strength
    assert r.failure_load.value == pytest.approx(F * 60e6 / sigma, rel=0.03)
    hs = r.hotspots[0]
    assert abs(hs.location.x - 40) < 3 and hs.location.z == pytest.approx(0, abs=0.05)
    p = f.points
    mid = (np.abs(p[0] - 0.04) < 0.0008) & (np.abs(p[2]) < 1e-7)
    I = 10 * 4 ** 3 / 12 * 1e-12
    assert -f.displacement[2, mid].mean() == pytest.approx(F * 0.064 ** 3 / (48 * E_PLA * I), rel=0.03)


def test_upright_bar_fails_across_layers(geo, pla_fdm):
    flat = run_fea(cases.bar_three_point_job(geo["bar"], cases.with_build_direction(pla_fdm, "bar", "flat")),
                   return_fields=False)[0]
    up = run_fea(cases.bar_three_point_job(geo["bar"], cases.with_build_direction(pla_fdm, "bar", "upright")),
                 return_fields=False)[0]
    assert flat.governing == "in_plane" and up.governing == "across_layers"
    assert up.hotspots[0].angle_to_layers_deg > 80 and flat.hotspots[0].angle_to_layers_deg < 10
    # failure load scales with the strength that governs: 25 / 60
    assert up.failure_load.value / flat.failure_load.value == pytest.approx(25 / 60, rel=0.05)


def test_l_bracket_fillet_outlasts_sharp_corner(geo, pla):
    sharp = run_fea(cases.l_bracket_job(geo["bracket_sharp"], pla, convergence_check=True),
                    return_fields=False)[0]
    fillet = run_fea(cases.l_bracket_job(geo["bracket_fillet5"], pla, convergence_check=True),
                     return_fields=False)[0]
    for r in (sharp, fillet):
        h = r.hotspots[0].location
        assert h.x < 10 and h.z < 10            # weak spot at the inside corner
        assert r.equilibrium_error < 1e-6
    assert sharp.hotspots[0].at_sharp_inside_corner and not sharp.hotspots[0].converged
    assert any("sharp inside corner" in w for w in sharp.warnings)
    assert not fillet.hotspots[0].at_sharp_inside_corner and fillet.convergence.converged
    assert fillet.failure_load.value > 1.3 * sharp.failure_load.value


# ------------------------------------------------------------------ errors and adapters

def test_errors_are_explained(geo, pla, tmp_path):
    load = Load(id="l", region=plane((80, 0, 0), (1, 0, 0)), magnitude=1, direction=V(0, 0, -1))
    with pytest.raises(FEAError, match="support"):
        run_fea(FEAJob(stl_path=geo["bar"], units="mm", material=pla, supports=[], loads=[load]))
    miss = Support(id="far", region=BoxRegion(min=V(500, 500, 500), max=V(600, 600, 600)))
    with pytest.raises(RegionError, match="far"):
        run_fea(FEAJob(stl_path=geo["bar"], units="mm", material=pla, supports=[miss], loads=[load]))
    roller = Support(id="r", region=plane((0, 0, 0), (-1, 0, 0)), kind="roller")
    with pytest.raises(FEAError, match="hold the part still"):
        run_fea(FEAJob(stl_path=geo["bar"], units="mm", material=pla, supports=[roller], loads=[load]))
    import trimesh
    tube = trimesh.creation.cylinder(radius=5, height=10, sections=32)  # remove both ends
    tube.update_faces(np.flatnonzero(np.abs(tube.face_normals[:, 2]) < 0.9))
    tube.export(tmp_path / "open.stl")
    with pytest.raises(MeshingError, match="not a closed solid"):
        run_fea(FEAJob(stl_path=str(tmp_path / "open.stl"), units="mm", material=pla,
                       supports=[roller], loads=[load]))


def test_job_from_analysis_request(geo, pla):
    req = AnalysisRequest(
        cad_file_id="bar", mode="simulation_only", application={"category": "bracket"},
        material={"kind": "family", "family": "PLA"}, units="mm", load_nature=LoadNature.cyclic,
        supports=[Support(id="s", region=plane((0, 0, 0), (-1, 0, 0)))],
        loads=[Load(id="l", region=plane((80, 0, 0), (1, 0, 0)), magnitude=5, direction=V(0, 0, -1))])
    job = FEAJob.from_request(req, geo["bar"], pla)
    assert job.loads[0].nature == LoadNature.cyclic
    r, _ = run_fea(job, return_fields=False)
    assert any("fatigue" in w for w in r.warnings)
    json.loads(r.model_dump_json())  # the summary is plain JSON


def test_dataset_sample(geo, tmp_path):
    from engines.fea.dataset import PartSpec, generate
    part = PartSpec(part_id="bar", stl_path=geo["bar"], units="mm", family="bar", params={})
    recs = generate([part], str(tmp_path), samples_per_part=1, workers=1, seed=1, max_elements=8000)
    assert recs[0]["ok"], recs[0].get("error")
    d = np.load(tmp_path / recs[0]["file"])
    assert d["support_mask"].any() and d["load_mask"].any()
    assert len(d["von_mises"]) == len(d["vertices"]) and np.all(d["von_mises"] >= 0)
    assert np.linalg.norm(d["load_vector"]) == pytest.approx(1, rel=1e-5)
    assert os.path.exists(tmp_path / "manifest.jsonl")
