"""Inputs to the FEA engine.

Loads, supports and regions are the shared contract types from
``app/contracts.py`` (owned by the intake work); this module does not
redefine them. It only adds what is specific to the solver:

* ``SolverMaterial``: the stiffness tensor and strengths in SI, built from a
  contract ``MaterialModel`` (isotropic, or transversely isotropic for FDM).
* ``MeshOptions``: element size, element cap, element order.
* ``FEAJob``: one analysis (STL path + units + material + loads + supports).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

try:  # app.engines.fea as a package, or engines.fea with server/app on sys.path
    from ...contracts import (  # noqa: F401  (re-exported for callers and tests)
        AnalysisRequest, Load, LoadNature, MaterialModel, Provenance, Support, Value, Vec3,
        length_scale_to_m,
    )
except ImportError:  # pragma: no cover
    from contracts import (  # type: ignore  # noqa: F401
        AnalysisRequest, Load, LoadNature, MaterialModel, Provenance, Support, Value, Vec3,
        length_scale_to_m,
    )

FailureCriterion = Literal["von_mises", "max_principal"]


# --------------------------------------------------------------------------
# Material as the solver sees it
# --------------------------------------------------------------------------

@dataclass
class SolverMaterial:
    """Stiffness and strength in SI units.

    For an isotropic material ``layer_normal`` is None and the safety factor
    is ``strength / criterion stress``. For a transversely isotropic (FDM)
    material the layers lie in the plane normal to ``layer_normal``; failure
    is checked twice: in-plane stress against ``strength``, and the stress
    pulling layers apart (normal to them) against ``strength_across``.
    """

    name: str
    C: np.ndarray                     # (3, 3, 3, 3) stiffness tensor, Pa
    strength: float                   # Pa
    E_ref: float                      # Pa, in-plane modulus (for reporting)
    nu_ref: float
    strength_across: float | None = None
    layer_normal: np.ndarray | None = None
    failure_criterion: FailureCriterion = "von_mises"
    density: float | None = None
    provenance: str = ""

    @property
    def anisotropic(self) -> bool:
        return self.layer_normal is not None


def isotropic_tensor(E: float, nu: float) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    I = np.eye(3)
    return (lam * np.einsum("ij,kl->ijkl", I, I)
            + mu * (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I)))


def transversely_isotropic_tensor(E_p: float, nu_p: float, E_t: float, nu_tp: float,
                                  G_t: float, build_direction: Sequence[float]) -> np.ndarray:
    """Stiffness tensor with layers in the plane normal to ``build_direction``.

    E_p, nu_p   in the layer plane
    E_t         along the build direction (across layers)
    nu_tp       in-plane strain caused by stress across layers: e_p = -nu_tp * s_t / E_t
    G_t         shear between layers
    """
    Gp = E_p / (2 * (1 + nu_p))
    # Compliance in local axes (1, 2 in plane, 3 = build direction); Voigt order
    # 11, 22, 33, 23, 13, 12 with engineering shear strains.
    S = np.zeros((6, 6))
    S[0, 0] = S[1, 1] = 1 / E_p
    S[2, 2] = 1 / E_t
    S[0, 1] = S[1, 0] = -nu_p / E_p
    S[0, 2] = S[2, 0] = S[1, 2] = S[2, 1] = -nu_tp / E_t
    S[3, 3] = S[4, 4] = 1 / G_t
    S[5, 5] = 1 / Gp
    if np.any(np.linalg.eigvalsh(S) <= 0):
        raise ValueError("These elastic constants are not physically possible "
                         "(the compliance matrix is not positive definite).")
    C_local = voigt_to_tensor(np.linalg.inv(S))
    R = local_frame(build_direction)  # rows are the local axes in global coordinates
    return np.einsum("ai,bj,ck,dl,abcd->ijkl", R, R, R, R, C_local)


def voigt_to_tensor(C6: np.ndarray) -> np.ndarray:
    idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3,
           (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
    C = np.zeros((3, 3, 3, 3))
    for (i, j), a in idx.items():
        for (k, l), b in idx.items():
            C[i, j, k, l] = C6[a, b]
    return C


def local_frame(direction: Sequence[float]) -> np.ndarray:
    """Orthonormal frame (rows) whose third row is ``direction``."""
    e3 = np.asarray(direction, float)
    e3 = e3 / np.linalg.norm(e3)
    helper = np.array([1.0, 0, 0]) if abs(e3[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(helper, e3)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    return np.vstack([e1, e2, e3])


def _si(v: Value, expected: str) -> float:
    if v.unit != expected:
        raise ValueError(f"Expected a value in {expected}, got {v.value} {v.unit}")
    return float(v.value)


def solver_material(m: MaterialModel,
                    failure_criterion: FailureCriterion = "von_mises") -> SolverMaterial:
    """Build the solver's material from the shared ``MaterialModel``."""
    E = _si(m.youngs_modulus, "Pa")
    nu = float(m.poissons_ratio.value)
    strength = _si(m.tensile_strength, "Pa")
    density = _si(m.density, "kg/m^3") if m.density is not None else None
    prov = m.tensile_strength.provenance.kind
    if not m.is_transversely_isotropic:
        return SolverMaterial(name=m.name, C=isotropic_tensor(E, nu), strength=strength,
                              E_ref=E, nu_ref=nu, failure_criterion=failure_criterion,
                              density=density, provenance=prov)

    E_t = _si(m.youngs_modulus_across, "Pa")
    nu_tp = float(m.poissons_ratio_across.value) if m.poissons_ratio_across else nu * E_t / E
    G_t = (_si(m.shear_modulus_across, "Pa") if m.shear_modulus_across
           else E_t / (2 * (1 + nu)))  # assumption when no interlayer shear data exists
    s_across = (_si(m.tensile_strength_across, "Pa") if m.tensile_strength_across
                else strength)
    bd = np.asarray(m.build_direction.unit().as_tuple())
    C = transversely_isotropic_tensor(E, nu, E_t, nu_tp, G_t, bd)
    return SolverMaterial(name=m.name, C=C, strength=strength, E_ref=E, nu_ref=nu,
                          strength_across=s_across, layer_normal=bd,
                          failure_criterion=failure_criterion, density=density,
                          provenance=prov)


def simple_material(name: str, E: float, nu: float, strength: float,
                    density: float | None = None, kind: str = "datasheet",
                    note: str | None = None, **across) -> MaterialModel:
    """Convenience for scripts and tests: a MaterialModel from plain SI numbers.

    Pass E_across, G_across, nu_across, strength_across and build_direction
    (a 3-tuple) as keyword arguments for a transversely isotropic material.
    """
    prov = Provenance(kind=kind, note=note)

    def val(x, unit):
        return Value(value=float(x), unit=unit, provenance=prov)

    kw = {}
    if "E_across" in across:
        kw["youngs_modulus_across"] = val(across["E_across"], "Pa")
        kw["build_direction"] = Vec3(**dict(zip("xyz", across.get("build_direction", (0, 0, 1)))))
    if "G_across" in across:
        kw["shear_modulus_across"] = val(across["G_across"], "Pa")
    if "nu_across" in across:
        kw["poissons_ratio_across"] = val(across["nu_across"], "1")
    if "strength_across" in across:
        kw["tensile_strength_across"] = val(across["strength_across"], "Pa")
    return MaterialModel(
        name=name, youngs_modulus=val(E, "Pa"), poissons_ratio=val(nu, "1"),
        tensile_strength=val(strength, "Pa"),
        density=val(density, "kg/m^3") if density else None, **kw)


# --------------------------------------------------------------------------
# Mesh options and the job
# --------------------------------------------------------------------------

@dataclass
class MeshOptions:
    """How fine the volume mesh is.

    size          target element edge length in the STL's units. None picks
                  one from the part (about half the typical wall thickness).
    max_elements  cap on tetrahedra. If the first mesh is bigger it is
                  coarsened, and the result says so. 40,000 quadratic
                  tetrahedra is about 180,000 unknowns, which the direct
                  solver handles in well under a minute on a laptop.
    order         2 = quadratic tetrahedra (default; accurate in bending),
                  1 = linear (fast but too stiff; quick previews only).
    """

    size: float | None = None
    max_elements: int = 40_000
    order: int = 2
    feature_angle_deg: float = 40.0


@dataclass
class FEAJob:
    stl_path: str
    units: Literal["mm", "in", "m"]
    material: MaterialModel
    supports: list[Support]
    loads: list[Load]
    mesh: MeshOptions = field(default_factory=MeshOptions)
    failure_criterion: FailureCriterion = "von_mises"
    convergence_check: bool = False
    n_hotspots: int = 3
    # Elements within this distance (STL units) of a support or load are left
    # out of the weak-spot ranking. None = one element size; 0 = rank everything.
    bc_exclusion: float | None = None

    @property
    def scale(self) -> float:
        return length_scale_to_m(self.units)

    @staticmethod
    def from_request(request: AnalysisRequest, stl_path: str, material: MaterialModel,
                     **kwargs) -> "FEAJob":
        """Build a job from the intake's AnalysisRequest plus the material the
        material engine resolved for it."""
        if not request.can_run_fea():
            raise ValueError("FEA needs loads, supports, confirmed units and a material.")
        loads = []
        for load in request.loads:
            # The request-level answer to question 6 applies unless a load overrides it.
            if load.nature == LoadNature.static and request.load_nature != LoadNature.static:
                load = load.model_copy(update={"nature": request.load_nature})
            loads.append(load)
        return FEAJob(stl_path=stl_path, units=request.units, material=material,
                      supports=list(request.supports), loads=loads, **kwargs)
