"""FEA engine: STL + supports + loads + material -> stress, safety factor, weak spots.

    from engines.fea import FEAJob, run_fea
    result, fields = run_fea(job)

See solver.py for the pipeline and README.md in this folder for usage.
"""

from .inputs import FEAJob, MeshOptions, SolverMaterial, simple_material, solver_material
from .meshing import MeshingError
from .regions import RegionError
from .results import FEAFields, FEAResult, Hotspot
from .solver import FEAError, run_fea

__all__ = ["FEAJob", "MeshOptions", "SolverMaterial", "simple_material", "solver_material",
           "MeshingError", "RegionError", "FEAFields", "FEAResult", "Hotspot", "FEAError",
           "run_fea"]
