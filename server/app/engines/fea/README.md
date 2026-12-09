# FEA engine

Takes an STL, where it is held (supports), where it is pushed or pulled
(loads) and a material, and returns the stress everywhere, the safety
factor, the predicted failure load and the top weak spots. Blueprint
section 9. Static, linear elastic, small deflections.

```
STL ──trimesh──> checked, scaled to metres
    ──gmsh──────> quadratic tetrahedra (finer where small supports/loads act)
    ──regions───> which boundary facets each Support / Load covers
    ──scikit-fem─> K u = f, solved directly (SuperLU) or by multigrid (pyamg)
    ──post──────> stress at every element corner: von Mises, principal,
                  stress across layers (FDM), safety factor, weak spots
```

## Using it

Supports, loads and regions are the shared types in `app/contracts.py`
(region coordinates in the STL's own units). Material is a contract
`MaterialModel` in SI units.

```python
from contracts import Load, PlaneRegion, Support, Vec3
from engines.fea import FEAJob, run_fea, simple_material

pla = simple_material("PLA, from TDS row ...", E=3.5e9, nu=0.35, strength=50e6)
wall = PlaneRegion(point=Vec3(x=0, y=0, z=0), normal=Vec3(x=-1, y=0, z=0), tolerance=0.01)
tip = PlaneRegion(point=Vec3(x=100, y=0, z=0), normal=Vec3(x=1, y=0, z=0), tolerance=0.01)
job = FEAJob(stl_path="part.stl", units="mm", material=pla,
             supports=[Support(id="wall", region=wall, kind="fixed")],
             loads=[Load(id="tip", region=tip, magnitude=50, direction=Vec3(x=0, y=0, z=-1))],
             convergence_check=True)
result, fields = run_fea(job)
result.min_safety_factor.value, result.failure_load.value, result.hotspots[0].location
fields.viewer_payload(job.scale)   # per-vertex von Mises / safety factor for three.js
```

From the intake: `FEAJob.from_request(analysis_request, stl_path, material)`.

Run it in a worker process (the job queue): Gmsh keeps global state and a
solve takes seconds to a minute.

### What comes back (`FEAResult`, all `Value`s with provenance "fea")

| Field | Meaning |
|---|---|
| `max_von_mises`, `max_principal` | Peak stress away from supports and loads, Pa |
| `max_displacement` | m |
| `min_safety_factor`, `governing` | strength / stress at the worst point, and which check set it: `von_mises`, `max_principal`, `in_plane` or `across_layers` (FDM) |
| `failure_load` | Total applied force x min safety factor, N. This is **F_fea** for Model 1 |
| `stress_concentration` | Peak / 95th-percentile von Mises (a Model 1 input) |
| `hotspots` | Top weak spots: location (STL units), stress, safety factor, principal direction, angle to the layers (FDM), nearby STL face ids for the viewer, `at_sharp_inside_corner`, `converged` |
| `support_load_peak` | Highest stress right at a support or load. Not ranked (see below) |
| `equilibrium_error` | Reactions vs applied loads; ~1e-12 when the solve is right |
| `convergence` | With `convergence_check=True`: peak stress on a 1.6x coarser mesh vs the final one |
| `warnings`, `notes`, `caveat` | Plain-language limits for the results page |

`fields` (`FEAFields`) has the full arrays: mesh, displacement, nodal stress
(6 components), safety factor, the same values at the STL's vertices, and the
mesh's surface triangles with support/load flags.

## Modelling choices (and why)

* **Quadratic tetrahedra** by default. Linear ones are far too stiff in
  bending (73% of the true stress on the cantilever test); quadratic ones
  are within 0.3%.
* **Element size** defaults to half the typical wall thickness
  (2 x volume / area), capped at 40,000 elements (about 180,000 unknowns,
  a direct solve in well under a minute). When capped, the result says so.
* **Supports.** `fixed` holds every node of the region. `pinned` and
  `roller` on a long thin flat strip (a rounded support or knife edge under a
  bar) let the part tilt over the line: the strip's normal movement follows a
  rigid tilt instead of being zero node by node. Without that, a bar on two
  supports comes out 25% too stiff. On compact or curved areas they hold the
  nodes (`roller` only along its axes, default the face normal).
* **Small support and load areas get finer elements**, so a 0.5 mm contact
  strip is covered by enough facets.
* **Weak spots ignore the elements touching supports and loads**
  (within one element size, `bc_exclusion`). Rigid supports and patch loads
  create local stress peaks that depend on how the part is really held, which
  linear FEA cannot resolve. That peak is still reported
  (`support_load_peak`), with a warning if it is worse than the ranked spots.
* **Sharp inside corners** have no finite peak stress in a linear model (it
  keeps rising as the mesh is refined). Weak spots on a sharp concave STL
  edge are flagged `at_sharp_inside_corner` and `converged=False`, and the
  result warns that the safety factor there is optimistic. Compare failure
  loads between designs, not peak stresses.
* **FDM materials** are transversely isotropic: in-plane E, nu; across-layer
  E, G, nu; in-plane and across-layer strength; layers normal to the build
  direction (printer +Z, in the STL's frame). Failure is checked twice: von
  Mises against the in-plane strength, and the stress pulling layers apart
  against the across-layer strength. Missing across-layer shear modulus
  defaults to E_across / (2 (1 + nu)), an assumption.
* **STL facets matter.** A hole drawn with 24 segments gives a 12% higher
  peak than one with 96, because each facet corner is a tiny notch. Export
  STLs at fine resolution for analysis.

## Verification (tests/test_fea.py)

| Case | Reference | Result |
|---|---|---|
| Cantilever 100 x 10 x 10 mm, tip load | F L^3 / 3EI, M c / I | deflection -0.3%, stress +0.1% |
| Plate with a hole, d/W = 0.1, tension | Peterson Kt = 3.02 on gross stress | -3% to +4% through the thickness |
| Specimen bar, three-point bending (64 mm span) | 3 F L / 2 b h^2, F L^3 / 48 EI | failure load +0.8%, deflection +0.8% |
| Bar printed upright vs flat (FDM) | across-layer strength governs | ratio 25/60 as expected, layers at 90 degrees |
| L-bracket, sharp vs 5 mm fillet | weak spot at inside corner | sharp corner flagged; fillet carries ~1.5x more |

Still to do (blueprint): cross-check one bracket in CalculiX or FreeCAD FEM.

## F_fea for the round-1 test pieces

```
cd server/app
python -m engines.fea.cases --material pla.json --csv ../../data/fea/f_fea_round1.csv
```

`pla.json` (for example `data/materials/pla_bambu_basic.json`) is a `MaterialModel` with the TDS values and their sources. It
prints F_fea for the bar (flat, edge, upright) and both bracket variants
(side, standing), using the geometry and test setup in
`experiments/cad/geometry.json`. Each row also has the hotspot's principal
direction, cross-section area and wall thickness, which Model 1 uses as inputs
(`training/README.md`).

## Training data for the FEA surrogate (Model 2)

```
cd server/app
python -m engines.fea.dataset --out ../../data/fea_dataset --parametric 300 --samples-per-part 4
python -m engines.fea.dataset --out ../../data/fea_dataset --stl-dir ~/Downloads/brackets --units mm
```

Each sample is one part with a random fixed face and a random 1 N load on
another face, saved as an `.npz` (surface nodes, triangles, normals,
support/load flags, load direction, von Mises per node, displacement), plus a
line in `manifest.jsonl`. Re-running resumes where it stopped. Split training
data by `part_id`, never by load case. On 4 cores, a small part takes 1 to 3 s
and an L-bracket about 10 s per sample.

## Files

| File | What |
|---|---|
| `inputs.py` | `FEAJob`, `MeshOptions`, contract `MaterialModel` -> stiffness tensor |
| `meshing.py` | STL checks and repair, Gmsh volume meshing, element cap |
| `regions.py` | Contract regions -> boundary facets of the mesh |
| `solver.py` | Assembly, supports (incl. tilting line supports), solve, stresses, weak spots |
| `results.py` | `FEAResult`, `Hotspot`, `FEAFields` |
| `cases.py` | The Sprint 1 bar and bracket tests; F_fea table |
| `dataset.py` | Batch generator for surrogate training data |
| `testgeom.py` | Test geometry as STL (bar, bracket, plate with hole, cantilever) |
