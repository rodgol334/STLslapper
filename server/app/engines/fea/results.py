"""What the FEA engine returns.

``FEAResult`` is the small, JSON-friendly summary that goes to the results
page, the ranking engine and Model 1. Every number is a contract ``Value``
with provenance kind "fea". ``FEAFields`` holds the full arrays (mesh,
displacement, stress per node, per STL vertex) for the viewer heat map and
for surrogate training data; it is not sent as JSON unless asked for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

try:  # app.engines.fea as a package, or engines.fea with server/app on sys.path
    from ...contracts import Provenance, Value, Vec3
except ImportError:  # pragma: no cover
    from contracts import Provenance, Value, Vec3  # type: ignore

CAVEAT = ("This simulation estimates behavior under the loads and assumptions listed. "
          "It does not prove the real part is safe.")

Governing = Literal["von_mises", "max_principal", "in_plane", "across_layers"]


def fea_value(x: float, unit: str, note: str | None = None) -> Value:
    return Value(value=float(x), unit=unit, provenance=Provenance(kind="fea", note=note))


class Hotspot(BaseModel):
    """One weak spot: a high-stress region, ranked by how close it is to failing."""

    rank: int
    location: Vec3                       # STL file coordinates and units
    von_mises: Value                     # Pa
    max_principal: Value                 # Pa
    safety_factor: Value                 # strength / stress, unit "1"
    governing: Governing                 # which check gives that safety factor
    principal_direction: Vec3            # unit vector of the largest principal stress
    angle_to_layers_deg: float | None = None   # FDM: angle between that direction and the layer plane
    layer_normal_stress: Value | None = None   # FDM: stress pulling layers apart, Pa
    surface_normal: Vec3 | None = None   # outward normal of the nearest surface
    face_ids: list[int] = Field(default_factory=list)  # nearby STL triangles, for the viewer
    converged: bool | None = None        # None when no convergence check was run
    at_sharp_inside_corner: bool = False # stress singularity: the peak value is mesh-dependent


class MeshInfo(BaseModel):
    nodes: int
    elements: int
    element_order: int
    dofs: int
    element_size: Value                  # m
    method: str


class Convergence(BaseModel):
    coarse_peak: Value
    fine_peak: Value
    change_percent: float
    converged: bool
    message: str


class FEAResult(BaseModel):
    ok: bool = True
    material: str
    anisotropic: bool
    max_von_mises: Value
    max_principal: Value
    max_displacement: Value              # m
    min_safety_factor: Value             # unit "1"
    governing: Governing
    failure_load: Value | None = None    # N: total applied force times min safety factor
    applied_force: Value | None = None   # N: magnitude of the summed force loads
    stress_concentration: Value | None = None   # peak / nominal (95th percentile), unit "1"
    hotspots: list[Hotspot]
    support_load_peak: Value | None = None        # Pa, at supports/loads (excluded from ranking)
    support_load_safety_factor: Value | None = None
    mesh: MeshInfo
    equilibrium_error: float             # |sum reactions + sum loads| / |sum loads|
    convergence: Convergence | None = None
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    caveat: str = CAVEAT
    elapsed_s: float = 0.0


@dataclass
class FEAFields:
    """Full-field results, SI units."""

    points: np.ndarray            # (3, n_nodes) mesh vertices, m
    tets: np.ndarray              # (4, n_tets)
    displacement: np.ndarray      # (3, n_nodes) m, at mesh vertices
    von_mises_node: np.ndarray    # (n_nodes,) Pa, averaged from element corners
    stress_node: np.ndarray       # (n_nodes, 6) Pa, averaged; xx, yy, zz, yz, xz, xy
    safety_factor_node: np.ndarray  # (n_nodes,)
    von_mises_elem: np.ndarray    # (n_tets,) Pa, peak over each element's quadrature points
    safety_factor_elem: np.ndarray  # (n_tets,)
    surface_vertices: np.ndarray  # (n_v, 3) STL vertices, m
    surface_faces: np.ndarray     # (n_f, 3) STL triangles
    surface_von_mises: np.ndarray  # (n_v,) Pa at STL vertices
    surface_safety_factor: np.ndarray  # (n_v,)
    surface_displacement: np.ndarray   # (n_v, 3) m
    boundary_faces: np.ndarray | None = None    # (n_b, 3) mesh-node triangles on the part's surface
    boundary_support: np.ndarray | None = None  # (n_b,) bool, facet is in a support region
    boundary_load: np.ndarray | None = None     # (n_b,) bool, facet is in a load region
    boundary_normals: np.ndarray | None = None  # (n_b, 3) outward unit normals
    boundary_areas: np.ndarray | None = None    # (n_b,) m^2

    def viewer_payload(self, scale: float) -> dict:
        """Per-vertex values for the three.js heat map, keyed to the uploaded
        STL's vertex order (after trimesh merges duplicate vertices)."""
        return {
            "vertices": (self.surface_vertices / scale).round(6).tolist(),
            "faces": self.surface_faces.tolist(),
            "von_mises_pa": self.surface_von_mises.round(1).tolist(),
            "safety_factor": np.minimum(self.surface_safety_factor, 1e3).round(3).tolist(),
            "displacement_m": self.surface_displacement.tolist(),
        }
