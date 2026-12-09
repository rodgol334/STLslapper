"""Linear elastic FEA with scikit-fem.

run_fea(job) does the whole pipeline:

1. mesh the STL into tetrahedra (meshing.py)
2. find the boundary facets each support and load acts on (regions.py)
3. assemble the stiffness matrix K and the load vector f
4. fix the supported degrees of freedom and solve K u = f
5. compute strain, stress, von Mises, principal stresses and the safety
   factor at every quadrature point
6. pick the weak spots, check equilibrium, optionally re-solve on a finer
   mesh to see whether the peak stress has converged.

Quadratic (10-node) tetrahedra are the default. Stiffness is written as a
general anisotropic tensor, so isotropic and FDM (transversely isotropic)
materials use the same code.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from skfem import (Basis, BilinearForm, ElementTetP1, ElementTetP2, ElementVector,
                   FacetBasis, Functional, LinearForm, MeshTet, asm, condense)
from skfem.helpers import sym_grad

try:  # app.engines.fea as a package, or engines.fea with server/app on sys.path
    from ...contracts import FaceRegion, Vec3
except ImportError:  # pragma: no cover
    from contracts import FaceRegion, Vec3  # type: ignore
from .inputs import FEAJob, SolverMaterial, solver_material
from .meshing import MeshingError, VolumeMesh, volume_mesh
from .regions import (Boundary, RegionError, boundary_of, nearest_triangles, region_points,
                      select, surface_samples)
from .results import (Convergence, FEAFields, FEAResult, Hotspot, MeshInfo,
                      fea_value)

DIRECT_SOLVER_MAX_DOFS = 200_000   # above this, algebraic multigrid + CG uses less memory
AXES = {"x": "u^1", "y": "u^2", "z": "u^3"}


class FEAError(RuntimeError):
    """The analysis could not be run. The message is written for the user."""


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------

_VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def tensor_to_voigt(C: np.ndarray) -> np.ndarray:
    C6 = np.zeros((6, 6))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            C6[a, b] = C[i, j, k, l]
    return C6


def _voigt_strain(E):
    return [E[0, 0], E[1, 1], E[2, 2], 2 * E[1, 2], 2 * E[0, 2], 2 * E[0, 1]]


def assemble_stiffness(basis: Basis, C: np.ndarray, chunk: int = 20_000):
    """Global stiffness matrix K = sum over elements of B^T C B dV.

    Vectorised over elements with batched matrix products instead of
    scikit-fem's generic form assembly (which loops over every pair of local
    basis functions); about 5x faster and gives the same matrix (checked in
    the tests against skfem.asm with ``stiffness_form``).
    """
    import scipy.sparse as sp

    C6 = tensor_to_voigt(C)
    nb, ne, N = len(basis.basis), basis.nelems, basis.N
    ed = basis.element_dofs                                  # (nb, ne)
    K = sp.csr_matrix((N, N))
    for s in range(0, ne, chunk):
        sl = slice(s, s + chunk)
        g = np.stack([basis.basis[i][0].grad[..., sl, :] for i in range(nb)])  # (nb, 3, 3, ec, nq)
        B = np.stack([g[:, 0, 0], g[:, 1, 1], g[:, 2, 2], g[:, 1, 2] + g[:, 2, 1],
                      g[:, 0, 2] + g[:, 2, 0], g[:, 0, 1] + g[:, 1, 0]], axis=1)  # (nb, 6, ec, nq)
        B = np.transpose(B, (2, 3, 1, 0))                    # (ec, nq, 6, nb)
        CB = np.einsum("ab,eqbj->eqaj", C6, B) * basis.dx[sl][:, :, None, None]
        Ke = np.matmul(np.swapaxes(B, 2, 3), CB).sum(axis=1)  # (ec, nb, nb)
        d = ed[:, sl].T                                       # (ec, nb)
        rows = np.repeat(d[:, :, None], nb, axis=2).ravel()
        cols = np.repeat(d[:, None, :], nb, axis=1).ravel()
        K = K + sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(N, N)).tocsr()
    return K


def stiffness_form(C: np.ndarray) -> BilinearForm:
    """The same stiffness as a scikit-fem form (reference implementation)."""
    C6 = tensor_to_voigt(C)
    C6[np.abs(C6) < 1e-12 * np.abs(C6).max()] = 0.0
    nz = [(a, b, C6[a, b]) for a in range(6) for b in range(6) if C6[a, b] != 0.0]

    @BilinearForm
    def a(u, v, w):
        eu = _voigt_strain(sym_grad(u))
        ev = _voigt_strain(sym_grad(v))
        out = 0.0
        for i, j, c in nz:
            out = out + c * eu[j] * ev[i]
        return out

    return a


def _element(order: int):
    return ElementVector(ElementTetP2() if order == 2 else ElementTetP1())


def _load_vector(job: FEAJob, mesh: MeshTet, elem, basis: Basis, bnd: Boundary,
                 masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (f, total applied force vector in N)."""
    f = np.zeros(basis.N)
    total = np.zeros(3)
    for load, mask in zip(job.loads, masks):
        facets = bnd.facets[mask]
        fb = FacetBasis(mesh, elem, facets=facets, intorder=4)
        area = asm(Functional(lambda w: 1.0 + 0.0 * w.x[0]), fb)
        if load.kind == "force":
            F = np.asarray(load.force_vector_n(), float)
            t = F / area

            @LinearForm
            def lf(v, w, t=t):
                return t[0] * v[0] + t[1] * v[1] + t[2] * v[2]
            total += F
        else:  # pressure, Pa
            p = float(load.magnitude)
            if load.direction is None:
                @LinearForm
                def lf(v, w, p=p):  # pushes into the surface: along -n
                    return -p * (w.n[0] * v[0] + w.n[1] * v[1] + w.n[2] * v[2])
                total += -p * (bnd.normals[mask] * bnd.areas[mask, None]).sum(axis=0)
            else:
                d = np.asarray(load.direction.as_tuple(), float)

                @LinearForm
                def lf(v, w, p=p, d=d):
                    return p * (d[0] * v[0] + d[1] * v[1] + d[2] * v[2])
                total += p * area * d
        f += asm(lf, fb)
    return f, total


class _Hinges:
    """Extra unknowns for line supports that let the part tilt over them.

    A rounded support or a knife edge touches a part along a line and lets it
    rotate. Holding every node of the narrow contact strip would clamp it
    instead (a much stiffer and wrong answer for a bar on two rollers). So for
    pinned and roller supports on a long, thin, flat strip, the displacement
    normal to the strip is not set to zero node by node; it is tied to a rigid
    tilt of the strip about its long axis:

        u_n(node) = theta * d(node)

    where d is the node's distance from the strip's centre line. Tangential
    directions, when held, are fixed node by node, which does not restrain
    the tilt to first order because the strip is flat. Compact or curved
    support areas are held node by node.
    """

    def __init__(self):
        self.rows: list[np.ndarray] = []    # dofs replaced by a tilt
        self.coefs: list[np.ndarray] = []   # d values for those dofs
        self.count = 0

    def add(self, dofs: np.ndarray, d: np.ndarray):
        self.rows.append(dofs)
        self.coefs.append(d)
        self.count += 1

    def transform(self, N: int):
        """T with u = T @ [u; theta]: identity, plus one column per tilt."""
        import scipy.sparse as sp
        rows = [np.arange(N)]
        cols = [np.arange(N)]
        vals = [np.ones(N)]
        for k, (r, c) in enumerate(zip(self.rows, self.coefs)):
            rows.append(r)
            cols.append(np.full(len(r), N + k))
            vals.append(c)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(N, N + self.count))


def _support_dofs(job: FEAJob, basis: Basis, bnd: Boundary,
                  masks: list[np.ndarray]) -> tuple[np.ndarray, _Hinges, list[str]]:
    """Degrees of freedom held at zero, plus the tilting (hinged) ones."""
    notes = []
    dofs = []
    hinges = _Hinges()
    hinge_list = []
    xyz = basis.doflocs
    for sup, mask in zip(job.supports, masks):
        facets = bnd.facets[mask]
        view = basis.get_dofs(facets=facets)
        w = bnd.areas[mask]
        n = (bnd.normals[mask] * w[:, None]).sum(axis=0)
        n /= max(np.linalg.norm(n), 1e-30)
        flat = bool(np.all(bnd.normals[mask] @ n > np.cos(np.radians(10))))
        k_n = int(np.argmax(np.abs(n)))
        axis_aligned = abs(n[k_n]) >= np.cos(np.radians(10))

        if sup.fixed_axes:
            axes = list(sup.fixed_axes)
        elif sup.kind in ("fixed", "pinned"):
            axes = ["x", "y", "z"]
        else:  # roller with no axes: hold the direction normal to the face
            if not axis_aligned:
                raise FEAError(
                    f"Support '{sup.id}' is a roller on a face that is not square to an "
                    "axis. Give it fixed_axes (for example ['z']) so the solver knows "
                    "which direction it holds.")
            axes = ["xyz"[k_n]]

        # Line contact? (long thin flat strip, e.g. a rounded support under a bar)
        c = (bnd.centroids[mask] * w[:, None]).sum(axis=0) / w.sum()
        rel = bnd.centroids[mask] - c
        rel_in = rel - np.outer(rel @ n, n)
        cov = (rel_in * w[:, None]).T @ rel_in / w.sum()
        evals, evecs = np.linalg.eigh(cov)        # ascending; the smallest is ~n
        elongation = np.sqrt(evals[2] / max(evals[1], 1e-30))

        hinge_axis = None
        if sup.kind in ("pinned", "roller") and elongation >= 3.0:
            if flat and axis_aligned and "xyz"[k_n] in axes:
                hinge_axis = "xyz"[k_n]
            else:
                notes.append(f"Support '{sup.id}' is a {sup.kind} line contact on a face that is "
                             "curved or not square to an axis, so it is held rigidly (it cannot "
                             "tilt). That makes the part a little stiffer near it.")

        for ax in axes:
            if ax != hinge_axis:
                dofs.append(view.all(AXES[ax]))
        if hinge_axis is not None:
            hd = view.all(AXES[hinge_axis])
            short_axis = evecs[:, 1]
            # tilting about the long axis moves points by their distance along the short one
            hinge_list.append((sup.id, hd, (xyz[:, hd].T - c) @ short_axis))

    fixed = np.unique(np.concatenate(dofs)).astype(np.int64) if dofs else np.array([], np.int64)
    for sid, hd, d in hinge_list:
        if np.isin(hd, fixed).any():
            # overlaps a rigidly held region, so it cannot tilt anyway
            dofs.append(hd)
            notes.append(f"Support '{sid}' overlaps another support, so it is held rigidly.")
        else:
            hinges.add(hd, d)
    D = np.unique(np.concatenate(dofs)).astype(np.int64)
    if hinges.count:
        # hinge rows are expressed through the tilt unknowns, not solved for directly
        D = np.unique(np.concatenate([D, *hinges.rows]))
    return D, hinges, notes


def _rigid_body_modes(basis: Basis, keep: np.ndarray) -> np.ndarray:
    x = basis.doflocs
    allv = basis.get_dofs()
    comp = np.zeros(basis.N, dtype=int)
    for k, ax in enumerate("xyz"):
        comp[allv.all(AXES[ax])] = k
    B = np.zeros((basis.N, 6))
    for k in range(3):
        B[comp == k, k] = 1.0
    cx, cy, cz = (x - x.mean(axis=1, keepdims=True))
    # rotations about x, y, z: u = omega x r
    B[comp == 1, 3], B[comp == 2, 3] = -cz[comp == 1], cy[comp == 2]
    B[comp == 0, 4], B[comp == 2, 4] = cz[comp == 0], -cx[comp == 2]
    B[comp == 0, 5], B[comp == 1, 5] = -cy[comp == 0], cx[comp == 1]
    return B[keep]


def _solve(K, f, D, basis, hinges: _Hinges) -> tuple[np.ndarray, str]:
    N = K.shape[0]
    if hinges.count:
        T = hinges.transform(N)
        K = (T.T @ K @ T).tocsr()
        f = T.T @ f
    A, b, x, I = condense(K, f, D=D)
    if len(I) <= DIRECT_SOLVER_MAX_DOFS:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                # Minimum-degree ordering on A + A^T suits a symmetric stiffness
                # matrix: about 2x faster and half the memory of the default.
                lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A",
                          options=dict(SymmetricMode=True))
                xi = lu.solve(b)
                if np.linalg.norm(A @ xi - b) > 1e-6 * np.linalg.norm(b):
                    raise RuntimeError("inaccurate solve")
            except Exception as exc:
                raise FEAError("The supports do not hold the part still (it could slide or "
                               "spin freely), so there is no unique answer. Add a support, "
                               "or use 'fixed' instead of 'pinned' or 'roller'.") from exc
        method = "direct"
    else:
        import pyamg
        B = _rigid_body_modes(basis, I[I < N])
        if hinges.count:
            B = np.vstack([B, np.zeros((int((I >= N).sum()), 6))])
        ml = pyamg.smoothed_aggregation_solver(A.tocsr(), B=B, max_coarse=500)
        res: list[float] = []
        xi = ml.solve(b, tol=1e-8, accel="cg", maxiter=2000, residuals=res)
        if res[-1] / max(res[0], 1e-300) > 1e-5:
            raise FEAError("The iterative solver did not converge. The supports may not "
                           "hold the part still, or the mesh has very poor elements.")
        method = "amg-cg"
    x = x.copy()
    x[I] = xi
    if hinges.count:
        x = T @ x
    if not np.all(np.isfinite(x)):
        raise FEAError("The solve produced invalid numbers. Check that the supports hold "
                       "the part still.")
    return x, method


# --------------------------------------------------------------------------
# Stress post-processing
# --------------------------------------------------------------------------

_VERTS = (np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
          np.full(4, 1.0 / 24.0))


def _stresses(mesh: MeshTet, elem, u: np.ndarray, mat: SolverMaterial):
    """Stress state at the four corners of every element.

    Quadratic elements have linear strain inside each element, so von Mises
    and the largest principal stress (both convex in the stress) reach their
    element maximum at a corner. Evaluating there gives the exact element peak
    and the usual unaveraged corner values that nodal averaging starts from.
    Arrays have shape (n_elem, 4), or (n_elem, 4, 3[, 3]).
    """
    corner_basis = Basis(mesh, elem, quadrature=_VERTS)
    uh = corner_basis.interpolate(u)
    E = sym_grad(uh)                                      # (3, 3, ne, 4)
    S = np.einsum("ijkl,kl...->ij...", mat.C, E)          # (3, 3, ne, 4)
    S = np.moveaxis(S, (0, 1), (-2, -1))                  # (ne, 4, 3, 3)
    tr = np.trace(S, axis1=-2, axis2=-1)
    dev = S - tr[..., None, None] / 3 * np.eye(3)
    vm = np.sqrt(1.5 * np.einsum("...ij,...ij->...", dev, dev))
    w, V = np.linalg.eigh(S)                              # ascending
    out = {"S": S, "vm": vm, "s1": w[..., 2], "e1": V[..., :, 2], "s3": w[..., 0]}
    if mat.anisotropic:
        n = mat.layer_normal
        out["snn"] = np.einsum("i,...ij,j->...", n, S, n)
    return out


def _utilization(st: dict, mat: SolverMaterial) -> tuple[np.ndarray, np.ndarray]:
    """stress / strength at each point (1 / safety factor) and which check governs.

    governing code: 0 von Mises, 1 max principal, 2 in-plane, 3 across layers.
    """
    if mat.anisotropic:
        u_in = st["vm"] / mat.strength
        u_across = np.maximum(st["snn"], 0.0) / mat.strength_across
        gov = np.where(u_across > u_in, 3, 2)
        return np.maximum(u_in, u_across), gov
    if mat.failure_criterion == "max_principal":
        return np.maximum(st["s1"], 0.0) / mat.strength, np.ones_like(st["vm"], dtype=int)
    return st["vm"] / mat.strength, np.zeros_like(st["vm"], dtype=int)


GOV_NAMES = ["von_mises", "max_principal", "in_plane", "across_layers"]


def _tet_volumes(p, t):
    a, b, c, d = (p[:, t[i]] for i in range(4))
    return np.abs(np.einsum("ij,ij->j", np.cross(b - a, c - a, axis=0), d - a)) / 6


def _weighted_percentile(x, w, q):
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cw, q / 100 * cw[-1])])


# --------------------------------------------------------------------------
# One solve
# --------------------------------------------------------------------------

class _Solved:
    pass


def _solve_once(job: FEAJob, mat: SolverMaterial, vm_: VolumeMesh) -> _Solved:
    mesh = MeshTet(vm_.points, vm_.tets)
    elem = _element(job.mesh.order)
    basis = Basis(mesh, elem, intorder=2 if job.mesh.order == 2 else 1)
    bnd = boundary_of(mesh)
    s = job.scale

    nearest = None
    if any(isinstance(x.region, FaceRegion) for x in [*job.supports, *job.loads]):
        nearest = nearest_triangles(vm_.surface, bnd.centroids)

    def masks_for(items, what):
        out = []
        for it in items:
            m = select(it.region, bnd, s, vm_.surface, nearest)
            if not m.any():
                raise RegionError(f"{what} '{it.id}' does not touch the part's surface. "
                                  "Check its position and the file's units.")
            out.append(m)
        return out

    sup_masks = masks_for(job.supports, "Support")
    load_masks = masks_for(job.loads, "Load")

    K = assemble_stiffness(basis, mat.C)
    f, total_force = _load_vector(job, mesh, elem, basis, bnd, load_masks)
    D, hinges, notes = _support_dofs(job, basis, bnd, sup_masks)
    t_solve = time.perf_counter()
    u, method = _solve(K, f, D, basis, hinges)
    t_solve = time.perf_counter() - t_solve

    # Equilibrium: reactions at the supports must balance the applied loads.
    r = K @ u - f
    comp = np.zeros(basis.N, dtype=int)
    for k, ax in enumerate("xyz"):
        comp[basis.get_dofs().all(AXES[ax])] = k
    reactions = np.array([r[D][comp[D] == k].sum() for k in range(3)])
    applied = np.array([f[comp == k].sum() for k in range(3)])
    eq_err = float(np.linalg.norm(reactions + applied) / max(np.linalg.norm(applied), 1e-30))

    st = _stresses(mesh, elem, u, mat)
    util, gov = _utilization(st, mat)

    # Elements touching a support or load: stresses there depend on exactly how
    # the part is held or pushed (contact), which linear FEA cannot resolve, and
    # rigid supports create artificial peaks. They are reported separately and
    # left out of the weak-spot ranking (Saint-Venant's principle).
    r_ex = (job.bc_exclusion * s if job.bc_exclusion is not None else vm_.size)
    near_bc = np.zeros(mesh.t.shape[1], dtype=bool)
    if r_ex > 0:
        bc_pts = bnd.centroids[np.any(np.vstack(sup_masks + load_masks), axis=0)]
        tree = cKDTree(bc_pts)
        for k in range(4):
            dist, _ = tree.query(mesh.p[:, mesh.t[k]].T, distance_upper_bound=r_ex)
            near_bc |= np.isfinite(dist)
    ranked = util.copy()
    ranked[near_bc] = 0.0

    o = _Solved()
    o.mesh, o.basis, o.bnd, o.u, o.st, o.util, o.gov = mesh, basis, bnd, u, st, ranked, gov
    o.util_all, o.near_bc = util, near_bc
    o.total_force, o.eq_err, o.notes, o.solver = total_force, eq_err, notes, method
    o.vm_ = vm_
    o.t_solve = t_solve
    o.sup_masks, o.load_masks = sup_masks, load_masks
    return o


# --------------------------------------------------------------------------
# Weak spots
# --------------------------------------------------------------------------

def _sharp_inside_edges(surface, min_angle_deg: float = 30.0):
    """End points of STL edges where two faces meet at a concave (inside)
    angle sharper than ``min_angle_deg``. Stress at such an edge has no finite
    peak in linear elasticity: it keeps growing as the mesh is refined."""
    ang = surface.face_adjacency_angles
    concave = ~surface.face_adjacency_convex
    edges = surface.face_adjacency_edges[concave & (ang > np.radians(min_angle_deg))]
    v = surface.vertices
    return v[edges[:, 0]], v[edges[:, 1]]


def _dist_to_segments(p, a, b):
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0, 1)
    return np.linalg.norm(a + t[:, None] * ab - p, axis=1)


def _hotspots(o: _Solved, job: FEAJob, mat: SolverMaterial, n: int) -> list[Hotspot]:
    p, t = o.mesh.p, o.mesh.t
    ne = t.shape[1]
    qbest = np.argmax(o.util, axis=1)
    idx = np.arange(ne)
    util_e = o.util[idx, qbest]
    corner_pts = p[:, t[qbest, idx]].T                   # worst corner of each element
    surface = o.vm_.surface
    diag = float(np.linalg.norm(surface.extents))
    radius = 0.15 * diag
    build_dir = mat.layer_normal

    picked: list[int] = []
    for e in np.argsort(-util_e)[: min(ne, 20000)]:
        if all(np.linalg.norm(corner_pts[e] - corner_pts[k]) > radius for k in picked):
            picked.append(int(e))
            if len(picked) == n:
                break

    if not picked:
        return []
    sharp = _sharp_inside_edges(surface)
    sp, _, tri = surface.nearest.on_surface(corner_pts[picked])
    tri_centroids = surface.triangles_center
    tree = cKDTree(tri_centroids)
    out = []
    for rank, (e, loc, ti) in enumerate(zip(picked, sp, tri), start=1):
        q = qbest[e]
        u_ = float(util_e[e])
        sf = 1.0 / u_ if u_ > 0 else float("inf")
        e1 = o.st["e1"][e, q]
        hs = Hotspot(
            rank=rank,
            location=Vec3(**dict(zip("xyz", (loc / job.scale).tolist()))),
            von_mises=fea_value(o.st["vm"][e, q], "Pa"),
            max_principal=fea_value(o.st["s1"][e, q], "Pa"),
            safety_factor=fea_value(min(sf, 1e6), "1"),
            governing=GOV_NAMES[int(o.gov[e, q])],
            principal_direction=Vec3(**dict(zip("xyz", e1.tolist()))),
            surface_normal=Vec3(**dict(zip("xyz", surface.face_normals[ti].tolist()))),
            face_ids=sorted(int(i) for i in tree.query_ball_point(loc, r=max(2 * o.vm_.size, 1e-9))),
        )
        if len(sharp[0]):
            hs.at_sharp_inside_corner = bool(
                _dist_to_segments(loc, *sharp).min() <= max(0.75 * o.vm_.size, 1e-6))
        if build_dir is not None:
            hs.angle_to_layers_deg = float(np.degrees(np.arcsin(min(1.0, abs(e1 @ build_dir)))))
            hs.layer_normal_stress = fea_value(o.st["snn"][e, q], "Pa")
        out.append(hs)
    return out


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def _refiner(job: FEAJob):
    """Returns the callback volume_mesh uses to refine where supports and loads act.

    Only small regions are refined: each gets an element size that puts about
    MIN_FACETS_PER_REGION facets on it, between size / REFINE_FACTOR and size.
    A support covering a whole face needs no refinement; a 0.5 mm wide strip
    under a roller does.
    """
    from .meshing import MIN_FACETS_PER_REGION, REFINE_FACTOR

    def refine(surface, size):
        n = int(min(60_000, max(5_000, surface.area / (size / 6) ** 2)))
        samples = surface_samples(surface, count=n)
        per_point_area = surface.area / max(len(samples[0]), 1)
        out = []
        for x in [*job.supports, *job.loads]:
            pts = region_points(x.region, samples, job.scale, surface)
            if not len(pts):
                continue
            area = len(pts) * per_point_area
            # facets of size h have area ~ 0.43 h^2
            h = np.sqrt(area / (0.43 * MIN_FACETS_PER_REGION))
            h = float(np.clip(h, size / REFINE_FACTOR, size))
            if h < 0.95 * size:
                out.append((pts, h))
        return out
    return refine


def run_fea(job: FEAJob, return_fields: bool = True) -> tuple[FEAResult, FEAFields | None]:
    """Run one static linear-elastic analysis. Raises FEAError, MeshingError or
    RegionError with a message meant for the user."""
    t0 = time.perf_counter()
    if not job.supports:
        raise FEAError("Add at least one support: without one the part would fly away.")
    if not job.loads:
        raise FEAError("Add at least one load: stress cannot be computed without one.")
    mat = solver_material(job.material, job.failure_criterion)

    warnings_: list[str] = []
    for load in job.loads:
        if load.nature.value != "static":
            warnings_.append(
                f"Load '{load.id}' is {load.nature.value}. This is a static analysis: it "
                "says nothing about fatigue, impact or vibration life.")
    if mat.anisotropic:
        warnings_.append("FDM material: layer-to-layer (across-layer) properties are only as "
                         "good as the measured interlayer strength.")

    vm_ = volume_mesh(job.stl_path, job.scale, job.mesh, refine=_refiner(job))
    o = _solve_once(job, mat, vm_)

    convergence = None
    if job.convergence_check:
        # Re-solve on a mesh 1.6x coarser than the one used for the result and
        # compare peak stress. A converged peak barely moves; a peak at a sharp
        # inside corner keeps rising as elements shrink (it is a singularity).
        coarse_opts = type(job.mesh)(**{**job.mesh.__dict__, "size": vm_.size * 1.6 / job.scale})
        vm_coarse = volume_mesh(job.stl_path, job.scale, coarse_opts, refine=_refiner(job))
        coarse = _solve_once(job, mat, vm_coarse)
        cp, fp = float(coarse.util.max()), float(o.util.max())
        change = (fp - cp) / max(fp, 1e-30) * 100
        ok = abs(change) <= 10.0
        msg = ("Peak stress changed by {:.1f}% between a coarse and the final mesh: "
               "converged.".format(change) if ok else
               "Peak stress changed by {:.1f}% between a coarse and the final mesh. That "
               "happens at sharp inside corners and point-like loads, where the true peak "
               "depends on the corner radius and grows as the mesh gets finer. Treat the peak "
               "there as unreliable; adding a fillet is the fix.".format(change))
        convergence = Convergence(
            coarse_peak=fea_value(cp * _ref_strength(mat), "Pa", "utilization x strength"),
            fine_peak=fea_value(fp * _ref_strength(mat), "Pa", "utilization x strength"),
            change_percent=change, converged=ok, message=msg)
        if not ok:
            warnings_.append(msg)

    hot = _hotspots(o, job, mat, job.n_hotspots)
    if convergence is not None and hot:
        hot[0].converged = convergence.converged
    for h in hot:
        if h.at_sharp_inside_corner:
            h.converged = False
    if hot and hot[0].at_sharp_inside_corner:
        warnings_.append(
            "The worst weak spot is a sharp inside corner. In a simulation the stress there "
            "has no true maximum (it keeps rising as the mesh gets finer), so its safety "
            "factor and failure load are optimistic estimates. Real parts often crack "
            "there first. Adding a fillet (a rounded inside corner) is the fix.")

    # Fields at mesh vertices: volume-weighted average of element corner values
    p, t = o.mesh.p, o.mesh.t
    vols = _tet_volumes(p, t)
    util_e = o.util.max(axis=1)
    nn = p.shape[1]
    w_c = np.repeat(vols[:, None], 4, axis=1)            # (ne, 4)
    wsum = np.bincount(t.T.ravel(), weights=w_c.ravel(), minlength=nn)

    def node_avg(vals):                                   # vals (ne, 4)
        return np.bincount(t.T.ravel(), weights=(vals * w_c).ravel(), minlength=nn) / wsum

    vm_node = node_avg(o.st["vm"])
    util_node = node_avg(o.util)
    S = o.st["S"]
    stress_node = np.stack([node_avg(S[..., i, j]) for i, j in _VOIGT], axis=1)  # (nn, 6)
    vm_e_mean = o.st["vm"].mean(axis=1)
    disp = o.u[o.basis.nodal_dofs]                       # (3, n_nodes)
    dmag = np.linalg.norm(disp, axis=0)

    bc_util = o.util_all[o.near_bc].max() if o.near_bc.any() else 0.0
    bc_vm = float(o.st["vm"][o.near_bc].max()) if o.near_bc.any() else 0.0

    i_max = int(np.argmax(util_e))
    sf_min = 1.0 / float(util_e[i_max]) if util_e[i_max] > 0 else float("inf")
    gov_name = GOV_NAMES[int(o.gov[i_max, int(np.argmax(o.util[i_max]))])]
    vm_peak = float(o.st["vm"][~o.near_bc].max())
    s1_peak = float(o.st["s1"][~o.near_bc].max())
    vm_p95 = _weighted_percentile(vm_e_mean, vols, 95)

    diag = float(np.linalg.norm(vm_.surface.extents))
    if dmag.max() > 0.2 * diag:
        warnings_.append("The part deflects by more than 20% of its size. Linear analysis is "
                         "only valid for small deflections, and the supports may not hold it.")

    force_mag = float(np.linalg.norm(o.total_force))
    only_forces = all(l.kind == "force" for l in job.loads)
    result = FEAResult(
        material=mat.name,
        anisotropic=mat.anisotropic,
        max_von_mises=fea_value(vm_peak, "Pa"),
        max_principal=fea_value(s1_peak, "Pa"),
        max_displacement=fea_value(dmag.max(), "m"),
        min_safety_factor=fea_value(min(sf_min, 1e6), "1",
                                    f"{mat.provenance} strength / {gov_name.replace('_', ' ')} stress"),
        governing=gov_name,
        failure_load=(fea_value(force_mag * sf_min, "N",
                                "load at which peak stress reaches strength (linear scaling)")
                      if only_forces and force_mag > 0 else None),
        applied_force=fea_value(force_mag, "N") if force_mag > 0 else None,
        stress_concentration=(fea_value(vm_peak / vm_p95, "1", "peak / 95th percentile von Mises")
                              if vm_p95 > 0 else None),
        hotspots=hot,
        support_load_peak=fea_value(bc_vm, "Pa", "highest von Mises right at a support or load; not ranked"),
        support_load_safety_factor=fea_value(min(1.0 / bc_util, 1e6) if bc_util > 0 else 1e6, "1"),
        mesh=MeshInfo(nodes=int(nn), elements=int(t.shape[1]), element_order=job.mesh.order,
                      dofs=int(o.basis.N), element_size=fea_value(vm_.size, "m"),
                      method=f"{vm_.method}, {o.solver} solver"),
        equilibrium_error=o.eq_err,
        convergence=convergence,
        warnings=warnings_,
        notes=[*vm_.notes, *o.notes],
        elapsed_s=time.perf_counter() - t0,
    )
    if 0 < sf_min < 1e6 and bc_util > 0 and 1.0 / bc_util < sf_min:
        result.warnings.append(
            "Stress right where the part is held or loaded is higher than at the ranked weak "
            f"spots (safety factor {1.0 / bc_util:.2f}). FEA cannot judge contact stress well; "
            "check that a bolt hole or clamp area will not crush or tear.")
    if o.eq_err > 1e-3:
        result.warnings.append(f"Reactions do not balance the loads (error {o.eq_err:.1e}); "
                               "the solve may be inaccurate.")

    fields = None
    if return_fields:
        surf = vm_.surface
        tree = cKDTree(p.T)
        _, near = tree.query(surf.vertices)
        sf_node = np.where(util_node > 0, 1.0 / np.maximum(util_node, 1e-30), np.inf)
        fields = FEAFields(
            points=p, tets=t, displacement=disp, von_mises_node=vm_node, stress_node=stress_node,
            safety_factor_node=sf_node, von_mises_elem=o.st["vm"].max(axis=1),
            safety_factor_elem=1.0 / np.maximum(util_e, 1e-30),
            surface_vertices=np.asarray(surf.vertices), surface_faces=np.asarray(surf.faces),
            surface_von_mises=vm_node[near], surface_safety_factor=sf_node[near],
            surface_displacement=disp[:, near].T,
            boundary_faces=o.mesh.facets[:, o.bnd.facets].T.copy(),
            boundary_support=np.any(np.vstack(o.sup_masks), axis=0),
            boundary_load=np.any(np.vstack(o.load_masks), axis=0),
            boundary_normals=o.bnd.normals, boundary_areas=o.bnd.areas)
    return result, fields


def _ref_strength(mat: SolverMaterial) -> float:
    return mat.strength


__all__ = ["run_fea", "FEAError", "MeshingError", "RegionError"]
