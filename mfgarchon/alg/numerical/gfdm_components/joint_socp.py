"""
Joint SOCP-constrained GFDM stencil weights.

One cone program per stencil gives the Laplacian and gradient weights together, subject to:

    A^T L = e_lap                       (Laplacian 2nd-order consistency)
    A^T D[d,:] = e_grad_d                (gradient 2nd-order consistency)
    L_j >= eps_pos for j != center        (M-matrix on -Δ_h)
    ||D[:, j]||_2 <= C * L_j / h_i        (per-edge cone bound)

The cone lets each edge's diffusion absorb its advection, which is the comparison principle's argument for the central
scheme.

Scope of the guarantee:
    These constraints are enforced PER STENCIL: each collocation row's off-diagonal Laplacian weights satisfy them in
    isolation. This does NOT guarantee that the ASSEMBLED HJB iteration matrix (I/dt - D*L + alpha*D_grad) is an
    M-matrix: the signed drift term alpha*D_grad can flip an off-diagonal positive once |alpha| is large relative to
    the diffusion D (a Peclet-like condition). The discrete maximum principle for the assembled system is therefore
    NOT a-priori guaranteed by per-stencil feasibility. Use `monotonicity_enforcer.verify_assembled_m_matrix(...)`
    (and the `critical_drift_for_dmp(...)` threshold) to check the assembled M-matrix / DMP property for a specific
    problem and discretization. They hold on interior rows only. A boundary row is its BC row, and a no-flux or
    Neumann row is a GFDM normal-gradient stencil with mixed signs, not an M-matrix row.

Solver: cvxpy + CLARABEL.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from mfgarchon.alg.numerical.gfdm_components.taylor_least_squares import TaylorLeastSquares, rows_of
from mfgarchon.utils.mfg_logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.alg.numerical.gfdm_components.stencil_rows import Cloud, StencilRows

logger = get_logger(__name__)

cp = None
_CVXPY_AVAILABLE: bool | None = None

#: The C of the cone bound in `JointSOCP`'s programs
_CONE_CONSTANT = 8.0


@dataclass(frozen=True)
class JointSOCP:
    """``HJBGFDMSolver(stencil=JointSOCP(TaylorLeastSquares(...)))``: each interior row's Laplacian and gradient weights from
    the joint cone program above, over the neighbourhoods of a least-squares fit. It runs in 1-D and 2-D and needs cvxpy. A
    cloud with an interior row it cannot place is refused when the solver is built, naming the rows.

    The scheme is not monotone as a whole: the rows hold one by one, a large drift can turn an off-diagonal weight of the
    assembled matrix positive, and the rows of the walls are the fit's.

    Attributes
    ----------
    fit : TaylorLeastSquares
        The neighbourhoods, the obstacle that hides a neighbour, the rows of the walls, and the length of the program's
        kernel: ``delta``, or without one the length that the fit has at the node.
    max_stencil_enlargements : int
        How many times an infeasible row's stencil is rebuilt with ``enlargement_step`` more of its nearest nodes and
        the program solved again. A larger stencil can make a row feasible whose neighbours lie on one side, beside a
        wall, a corner or an obstacle. With the fit's ``obstacle_sdf`` the added nodes are filtered for visibility; without
        it they can lie across a wall. Default 0: no enlargement.
    enlargement_step : int
        Nodes added at each enlargement. Default 2. Read only where ``max_stencil_enlargements`` is above 0.
    allow_relaxed_rows : bool
        Give an infeasible row the relaxed program's weights instead of refusing the cloud. They carry slack on the
        M-matrix or the cone constraint, so the row is not monotone: such rows are reported in one warning, with
        their count and the largest M-matrix slack, and are not counted as feasible. A row whose neighbourhood does
        not contain its node is refused either way. Default False.
    check_dmp : bool
        Warn, once per solver, when a solve's drift exceeds the threshold up to which the interior rows of the
        assembled matrix are M-matrix rows. The solution does not change. Default False.
    """

    fit: TaylorLeastSquares
    max_stencil_enlargements: int = 0
    enlargement_step: int = 2
    allow_relaxed_rows: bool = False
    check_dmp: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.fit, TaylorLeastSquares):
            raise TypeError(
                f"JointSOCP: fit is {self.fit!r}, and it takes a TaylorLeastSquares(...), whose neighbourhoods its program "
                "runs over."
            )

    def __call__(self, cloud: Cloud) -> StencilRows:
        fit = self.fit._on(cloud)
        weights = {i: fit.get_derivative_weights(i) for i in range(len(cloud.points))}
        placed = self._placed(cloud, fit.neighborhoods)
        weights |= {i: placed.get_weights_dict(i) for i in placed.stencils}
        return rows_of({i: given for i, given in weights.items() if given is not None}, cloud)

    def _placed(self, cloud: Cloud, neighborhoods: list[dict]) -> PrecomputedJointSocpStencils:
        """The programs' solutions at the interior nodes, which are refused where one has none."""
        placed = PrecomputedJointSocpStencils(
            points=cloud.points,
            interior_indices=np.setdiff1d(np.arange(len(cloud.points)), [wall.index for wall in cloud.boundary]),
            delta=self.fit.delta,
            neighborhoods=dict(enumerate(neighborhoods)),
            cone_constant_C=_CONE_CONSTANT,
            use_relaxed_fallback=self.allow_relaxed_rows,
            max_stencil_enlargements=self.max_stencil_enlargements,
            enlargement_step=self.enlargement_step,
            obstacle_sdf=self.fit.obstacle_sdf,
            visibility_samples=self.fit.visibility_samples,
            visibility_margin=self.fit.visibility_margin,
            cloud=cloud.points_with_images,
        )
        if placed.unplaced_rows:
            raise ValueError(_refusal(placed.unplaced_rows, cloud.points))
        stats, rows = placed.stats, sorted(placed.relaxed_rows)
        logger.info(
            f"JointSOCP: {stats['n_feasible']} of {stats['n_interior']} interior rows feasible ({stats['n_fast_path']} by the "
            f"least-squares fast path, {stats['n_socp']} by CLARABEL, {stats['n_enlarged']} on an enlarged stencil), "
            f"{len(rows)} relaxed, in {stats['time_ms']:.1f} ms"
        )
        if rows:
            logger.warning(
                f"JointSOCP(..., allow_relaxed_rows=True): {len(rows)} interior row(s) use relaxed-SOCP weights, max eps_M = "
                f"{stats['max_eps_M']:.4g}. They carry slack on the M-matrix or the cone constraint, so they are not monotone "
                f"and are not counted as feasible (#1689). Rows, first 10: {rows[:10]}."
            )
        return placed


def _refusal(unplaced: dict[int, str], points: np.ndarray) -> str:
    """The refusal for interior rows the joint SOCP could not place: their count, the first ten with their coordinates
    and reasons, and the way forward for each reason present."""
    rows = sorted(unplaced)
    listed = "; ".join(f"{i} at {np.round(points[i], 6).tolist()}: {unplaced[i]}" for i in rows[:10])
    reasons = set(unplaced.values())
    remedies = []
    if any(reason.startswith("SOCP-infeasible") for reason in reasons):
        remedies.append(
            "Where the SOCP is infeasible: JointSOCP(..., max_stencil_enlargements=N) retries each such row with up to "
            "N * enlargement_step more neighbours. The added points are visibility-filtered only when the fit has an "
            "obstacle_sdf; without it they can cross a wall, so a domain with obstacles should give it. Unless it is "
            "already set, JointSOCP(..., allow_relaxed_rows=True) accepts relaxed-SOCP rows, which carry slack on the "
            "M-matrix or the cone constraint: they are reported, not monotone, and not counted as feasible. A reason "
            "that lists the relaxed SOCP means the row failed that too."
        )
    if "its neighbourhood does not contain it" in reasons:
        remedies.append(
            "A row whose neighbourhood does not contain it has obstacle_sdf at most visibility_margin at its node, so "
            "the visibility filter removed the node from its own stencil. A node on or inside the obstacle "
            "(obstacle_sdf <= 0) is not an interior node of the domain: remove it, or make it a boundary node. "
            "Otherwise move it out of the margin, or reduce visibility_margin. allow_relaxed_rows does not apply to it."
        )
    if "no neighbourhood" in reasons:
        remedies.append("A row with no neighbourhood is refused whatever the options.")
    return (
        f"JointSOCP: {len(rows)} interior row(s) have no joint-SOCP stencil, so it cannot give them monotone weights (#1689). "
        f"Rows, first 10: {listed}. " + " ".join(remedies)
    )


def _cvxpy() -> bool:
    """Import cvxpy on first use; report whether it is usable. Caches either way.

    Deferred so that importing a backend does not import cvxpy.

    True means that the import succeeded. ``importlib.util.find_spec``, which `hjb_gfdm`'s ``CVXPY_AVAILABLE``
    asks, finds an installed cvxpy that fails to import, so the two differ there; the callers below must know
    whether they can call it.
    """
    global cp, _CVXPY_AVAILABLE
    if _CVXPY_AVAILABLE is None:
        try:
            import cvxpy as _cp

            cp = _cp
            _CVXPY_AVAILABLE = True
        except ImportError:
            cp = None
            _CVXPY_AVAILABLE = False
    return _CVXPY_AVAILABLE


# =============================================================================
# Wendland kernel + Taylor matrix helpers
# =============================================================================


def wendland_phi31(q: np.ndarray | float) -> np.ndarray | float:
    """Wendland $\\phi_{3,1}$ kernel: $(1-q)_+^4 (4q + 1)$.

    Compactly supported on $[0, 1]$, twice continuously differentiable at the support boundary. The C^2 Wendland
    kernel.
    """
    q = np.asarray(q)
    pos = np.maximum(1.0 - q, 0.0)
    return (pos**4) * (4.0 * q + 1.0)


def wendland_stencil_weights(offsets: np.ndarray, delta: float) -> np.ndarray:
    """Per-neighbor Wendland weights at distance $r_j = \\|\\text{offset}_j\\|$
    over support radius $\\delta$.

    Args:
        offsets: shape (n,) for 1D or (n, d) for d-dim
        delta:   support radius (kernel evaluated at $r/\\delta$)

    Returns:
        weights shape (n,), with $w_j = \\phi_{3,1}(\\|\\text{offset}_j\\|/\\delta)$,
        floored at 1e-12 to avoid singular weighted-LSQ.
    """
    offsets = np.asarray(offsets)
    if offsets.ndim == 1:
        r = np.abs(offsets)
    else:
        r = np.linalg.norm(offsets, axis=-1)
    w = wendland_phi31(r / float(delta))
    return np.maximum(w, 1e-12)


def build_taylor_matrix_1d(offsets: np.ndarray) -> tuple[np.ndarray, list]:
    """Build 2nd-order Taylor matrix A in 1D.

    Row j = (1, dx_j, dx_j^2/2). Column ordering: [(0,), (1,), (2,)].
    """
    multi_indices = [(0,), (1,), (2,)]
    offsets = np.asarray(offsets).reshape(-1)
    n = offsets.shape[0]
    A = np.zeros((n, 3))
    A[:, 0] = 1.0
    A[:, 1] = offsets
    A[:, 2] = 0.5 * offsets**2
    return A, multi_indices


def build_taylor_matrix_2d(offsets: np.ndarray) -> tuple[np.ndarray, list]:
    """Build 2nd-order Taylor matrix A in 2D.

    Row j = (1, dx_j, dy_j, dx_j^2/2, dx_j dy_j, dy_j^2/2).
    Column ordering: [(0,0), (1,0), (0,1), (2,0), (1,1), (0,2)].
    """
    multi_indices = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    n = offsets.shape[0]
    A = np.zeros((n, 6))
    A[:, 0] = 1.0
    A[:, 1] = offsets[:, 0]
    A[:, 2] = offsets[:, 1]
    A[:, 3] = 0.5 * offsets[:, 0] ** 2
    A[:, 4] = offsets[:, 0] * offsets[:, 1]
    A[:, 5] = 0.5 * offsets[:, 1] ** 2
    return A, multi_indices


# =============================================================================
# Joint SOCP solver: one stencil
# =============================================================================


def solve_joint_socp_at_stencil(
    A: np.ndarray,
    center_idx: int,
    h_i: float,
    C: float,
    eps_pos: float = 0.0,
    solver: str = "CLARABEL",
    dimension: int | None = None,
    wendland_w: np.ndarray | None = None,
) -> dict:
    """Solve the joint SOCP-constrained QP at one stencil. Dimension-agnostic.

    Args:
        A: Taylor matrix shape (n, k). Number of Taylor columns determines the
           ambient dimension: k=3 → 1D, k=6 → 2D. Override via `dimension=`.
        center_idx: index of the center node within the n neighbors.
        h_i: characteristic stencil scale (median neighbor distance).
        C: per-edge kappa upper bound. Smaller = tighter monotonicity.
        eps_pos: minimum required positivity for off-center L_j (default 0.0).
        solver: cvxpy solver name (default CLARABEL, supports SOCP).
        dimension: ambient dimension (1 or 2). If None, inferred from A.shape[1]:
                   3 → 1D, 6 → 2D.
        wendland_w: optional per-neighbor weights, shape (n,). When provided, the objective uses $\\sum_j (1/w_j)
            (L_j^2 + \\|D_{:,j}\\|^2)$ — whose minimiser under the consistency equations alone is the Wendland-Taylor
            least-squares stencil. None weighs every neighbor alike, which on a wide stencil gives weights far from
            that one and a less accurate stencil.

        Pass `wendland_stencil_weights(offsets, delta)` to compute.

    Returns:
        dict with keys:
            status:    "feasible" | "infeasible" | "solver_error"
            L:         shape (n,) Laplacian weights, or None
            D:         shape (d, n) gradient weights (d = dimension), or None
            kappa_max: max achieved per-edge kappa, or inf
            objective: cvxpy objective value (None for fast-path return)
            via:       "wendland_lsq_fast_path" | "socp_clarabel"
    """
    if not _cvxpy():
        return {
            "status": "solver_error",
            "message": "cvxpy not installed; cannot run joint SOCP. pip install cvxpy.",
            "L": None,
            "D": None,
            "kappa_max": np.inf,
            "objective": None,
        }

    n, k = A.shape
    if dimension is None:
        dimension = {3: 1, 6: 2}.get(k)
        if dimension is None:
            raise ValueError(f"Cannot infer dimension from A.shape[1]={k}; pass dimension= explicitly.")

    if dimension == 1:
        e_lap = np.array([0.0, 0.0, 1.0])
        e_grad = [np.array([0.0, 1.0, 0.0])]
    elif dimension == 2:
        e_lap = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        e_grad = [
            np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        ]
    else:
        raise ValueError(f"Only dimension 1 or 2 supported, got {dimension}")

    # --- Fast path ---
    # The Wendland least-squares stencil, where it already satisfies the constraints. It spares CLARABEL an
    # ill-conditioned program at small h, where the L weights scale as 1/h^2.
    if wendland_w is not None:
        try:
            W_diag = np.diag(np.asarray(wendland_w, dtype=float))
            ATA = A.T @ W_diag @ A
            # One solve for [e_lap, e_grad[0], ..., e_grad[d-1]] as columns, and no inv(), which loses digits that
            # decide a nearly infeasible stencil.
            rhs = np.column_stack([e_lap, *e_grad])  # shape (k, 1+dimension)
            sol = np.linalg.solve(ATA, rhs)  # shape (k, 1+dimension)
            WA = W_diag @ A
            L_lsq = WA @ sol[:, 0]
            D_lsq = (WA @ sol[:, 1:]).T  # shape (dimension, n)

            L_off = np.delete(L_lsq, center_idx)
            m_matrix_ok = bool(np.all(L_off >= eps_pos - 1e-12))
            cone_ok = True
            kappas_lsq = []
            for j in range(n):
                if j == center_idx:
                    continue
                if L_lsq[j] <= 1e-12:
                    cone_ok = False
                    kappas_lsq.append(np.inf)
                    continue
                k_j = h_i * np.linalg.norm(D_lsq[:, j]) / L_lsq[j]
                kappas_lsq.append(k_j)
                if k_j > C + 1e-9:
                    cone_ok = False

            if m_matrix_ok and cone_ok:
                return {
                    "status": "feasible",
                    "L": L_lsq,
                    "D": D_lsq,
                    "kappa_max": float(max(kappas_lsq)) if kappas_lsq else np.nan,
                    "objective": None,
                    "via": "wendland_lsq_fast_path",
                }
        except (np.linalg.LinAlgError, ValueError):
            pass  # fall through to SOCP

    # --- Slow path: the cone program ---
    L = cp.Variable(n)
    D = cp.Variable((dimension, n))

    constraints = [e_lap == A.T @ L]
    for d in range(dimension):
        constraints.append(A.T @ D[d, :] == e_grad[d])
    for j in range(n):
        if j == center_idx:
            continue
        constraints.append(L[j] >= eps_pos)
        constraints.append(cp.norm(D[:, j], 2) <= (C / h_i) * L[j])

    if wendland_w is None:
        obj = cp.Minimize(cp.sum_squares(L) + cp.sum_squares(D))
    else:
        if len(wendland_w) != n:
            raise ValueError(f"wendland_w length {len(wendland_w)} != n={n}")
        # Cap 1/w_j, which grows without bound toward the support's edge, to bound the conditioning
        w = np.asarray(wendland_w, dtype=float)
        MAX_INV_W = 1000.0
        inv_w_raw = 1.0 / w
        inv_w_min = 1.0 / float(w.max())
        inv_w = np.minimum(inv_w_raw, MAX_INV_W * inv_w_min)
        D_sq_per_col = cp.sum(cp.square(D), axis=0)
        obj = cp.Minimize(inv_w @ cp.square(L) + inv_w @ D_sq_per_col)

    prob = cp.Problem(obj, constraints)

    try:
        prob.solve(solver=solver, verbose=False)
    except cp.error.SolverError as e:
        return {
            "status": "solver_error",
            "message": str(e),
            "L": None,
            "D": None,
            "kappa_max": np.inf,
            "objective": None,
        }

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return {
            "status": "infeasible" if prob.status == "infeasible" else prob.status,
            "L": None,
            "D": None,
            "kappa_max": np.inf,
            "objective": None,
        }

    L_val = L.value
    D_val = D.value
    kappas = []
    for j in range(n):
        if j == center_idx:
            continue
        if L_val[j] <= 1e-12:
            kappas.append(np.inf)
        else:
            kappas.append(h_i * np.linalg.norm(D_val[:, j]) / L_val[j])
    kmax = float(np.max(kappas)) if kappas else np.nan

    return {
        "status": "feasible",
        "L": L_val,
        "D": D_val,
        "kappa_max": kmax,
        "objective": float(prob.value),
        "via": "socp_clarabel",
    }


def solve_relaxed_joint_socp_at_stencil(
    A: np.ndarray,
    center_idx: int,
    h_i: float,
    C: float,
    eps_pos: float = 0.0,
    solver: str = "CLARABEL",
    dimension: int | None = None,
    wendland_w: np.ndarray | None = None,
    lambda_M: float = 1.0e4,
    lambda_C: float = 1.0e4,
) -> dict:
    """The joint SOCP with slack on the M-matrix and cone constraints.

    Replaces hard constraints `L_j >= 0` and `||D[:,j]|| <= C * L_j / h` with
    slack-penalty soft versions:

        L_j >= -ε_M_j,   ε_M_j >= 0   (penalty: λ_M * ε_M_j²)
        ||D[:,j]|| <= (C/h) * (L_j + ε_C_j),   ε_C_j >= 0   (penalty: λ_C * ε_C_j²)

    The equality constraints `A^T L = e_lap`, `A^T D = e_grad` (consistency) are kept, and a solution exists
    wherever they have one.

    A row with slack is not monotone. Where `solve_joint_socp_at_stencil` is feasible the penalties keep the slack
    small, and not 0.

    Returns: dict with same keys as solve_joint_socp_at_stencil + "eps_M_max" and "eps_C_max" diagnostics, the
    largest slacks. Status is "feasible" where the solver reaches an optimum.
    """
    if not _cvxpy():
        return {
            "status": "solver_error",
            "message": "cvxpy not installed",
            "L": None,
            "D": None,
            "kappa_max": np.inf,
            "objective": None,
        }

    n, k = A.shape
    if dimension is None:
        dimension = {3: 1, 6: 2}.get(k)
        if dimension is None:
            raise ValueError(f"Cannot infer dimension from A.shape[1]={k}")

    if dimension == 1:
        e_lap = np.array([0.0, 0.0, 1.0])
        e_grad = [np.array([0.0, 1.0, 0.0])]
    elif dimension == 2:
        e_lap = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        e_grad = [np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])]
    else:
        raise ValueError(f"Only dimension 1 or 2 supported, got {dimension}")

    L = cp.Variable(n)
    D = cp.Variable((dimension, n))
    eps_M = cp.Variable(n, nonneg=True)  # M-matrix slack
    eps_C = cp.Variable(n, nonneg=True)  # cone slack

    constraints = [e_lap == A.T @ L]
    for d in range(dimension):
        constraints.append(A.T @ D[d, :] == e_grad[d])
    for j in range(n):
        if j == center_idx:
            continue
        # L_j >= eps_pos - eps_M_j
        constraints.append(L[j] + eps_M[j] >= eps_pos)
        # ||D[:,j]||_2 <= (C/h) * (L_j + eps_C_j)
        constraints.append(cp.norm(D[:, j], 2) <= (C / h_i) * (L[j] + eps_C[j]))

    if wendland_w is None:
        base_obj = cp.sum_squares(L) + cp.sum_squares(D)
    else:
        w = np.asarray(wendland_w, dtype=float)
        MAX_INV_W = 1000.0
        inv_w = np.minimum(1.0 / w, MAX_INV_W / float(w.max()))
        D_sq_per_col = cp.sum(cp.square(D), axis=0)
        base_obj = inv_w @ cp.square(L) + inv_w @ D_sq_per_col

    obj = cp.Minimize(base_obj + lambda_M * cp.sum_squares(eps_M) + lambda_C * cp.sum_squares(eps_C))

    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=solver, verbose=False)
    except cp.error.SolverError as e:
        return {
            "status": "solver_error",
            "message": str(e),
            "L": None,
            "D": None,
            "kappa_max": np.inf,
            "objective": None,
        }

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return {"status": prob.status, "L": None, "D": None, "kappa_max": np.inf, "objective": None}

    L_val = L.value
    D_val = D.value
    eps_M_max = float(np.max(eps_M.value))
    eps_C_max = float(np.max(eps_C.value))
    kappas = []
    for j in range(n):
        if j == center_idx:
            continue
        denom = L_val[j] + eps_C.value[j]
        if denom <= 1e-12:
            kappas.append(np.inf)
        else:
            kappas.append(h_i * np.linalg.norm(D_val[:, j]) / denom)
    kmax = float(np.max(kappas)) if kappas else np.nan

    return {
        "status": "feasible",
        "L": L_val,
        "D": D_val,
        "kappa_max": kmax,
        "objective": float(prob.value),
        "via": "relaxed_socp_clarabel",
        "eps_M_max": eps_M_max,
        "eps_C_max": eps_C_max,
    }


# =============================================================================
# Precomputed joint SOCP stencils
# =============================================================================


@dataclass
class JointSocpStencilData:
    """Precomputed joint SOCP weights for a single point's stencil."""

    L: np.ndarray  # Laplacian weights, shape (n_neighbors,)
    D: np.ndarray  # Gradient weights, shape (dimension, n_neighbors)
    neighbor_indices: np.ndarray
    offsets: np.ndarray  # the neighbors' displacements from the center, shape (n_neighbors, dimension)
    center_in_neighbors: int
    kappa_max: float
    via: str  # "wendland_lsq_fast_path" | "socp_clarabel"


class PrecomputedJointSocpStencils:
    """The joint SOCP stencil weights of the interior nodes. A boundary node's row is its BC row, which replaces the PDE
    row before any solve reads it.

    Parameters
    ----------
    points : np.ndarray
        Collocation points, shape (n_total, dimension).
    interior_indices : np.ndarray
        Indices of the nodes that get a stencil.
    delta : float | None
        Wendland kernel support radius. Used for distance-weighted SOCP
        objective via `wendland_stencil_weights`. None: each neighbourhood's own ``"delta"``.
    neighborhoods : dict
        Each node's neighbourhood, as ``TaylorOperator.neighborhoods`` holds it: each weight belongs to one of its
        ``"indices"``, or to a node that enlargement added. A neighbour's displacement is its place in ``"points"``, where
        an image across a periodic axis has its own, minus the centre's.
    cloud : tuple[np.ndarray, np.ndarray] | None
        What enlargement searches, ``TaylorOperator.points_with_images()``: the points with their images across a
        periodic axis, and the index of each in ``points``. None (default): ``points`` themselves.
    cone_constant_C : float
        Per-edge cone bound: ||D_{ij}||_2 <= (C / h_i) * L_{ij}. Default 1.0.
    eps_pos : float
        Minimum off-center Laplacian weight (M-matrix slack). Default 0.0.
    max_stencil_enlargements : int
        When > 0, a stencil that remains infeasible after C-bisection is rebuilt with ``enlargement_step`` additional
        next-nearest cloud points and the SOCP retried, up to this many enlargement steps. This can place a stencil
        whose neighbors lie on one side (beside a wall, a corner or an obstacle), which a larger C does not. Default
        0: no enlargement. The enlarged neighbor set is in ``JointSocpStencilData.neighbor_indices``; ``neighborhoods``
        does not change.
    enlargement_step : int
        Number of next-nearest cloud points added per enlargement step. Default 2.
    obstacle_sdf : Callable | None
        Signed-distance function of the obstacle region (``obstacle_sdf(x) < 0`` means x is INSIDE the obstacle).
        Enlargement drops candidates whose line of sight to the center it blocks, by the filter the neighborhoods were
        built with
        (``geometry.visibility.filter_visible_neighbors``), so it couples no node across an obstacle. None (default):
        no filter. Read only when ``max_stencil_enlargements > 0``.
    visibility_samples : int
        Interior samples per candidate edge for the obstacle line-of-sight test
        during enlargement. Default 10.
    visibility_margin : float
        Safety margin for obstacle proximity during the enlargement visibility
        test. Default 0.0.

    Attributes
    ----------
    stencils : dict[int, JointSocpStencilData]
        Precomputed weights at each interior node the joint SOCP placed, and, with
        ``use_relaxed_fallback``, at each relaxed row.
    relaxed_rows : dict[int, float]
        Each relaxed row, with the largest M-matrix slack ``eps_M`` its relaxed SOCP needed. Its weights are in
        ``stencils``; it is not monotone and not counted in ``n_feasible``.
    unplaced_rows : dict[int, str]
        Each interior node with no stencil, and why: no neighbourhood; a neighbourhood that does not contain the
        node, which the visibility filter leaves for a node whose ``obstacle_sdf`` is at most ``visibility_margin``,
        a node on or inside the obstacle included; or no feasible SOCP after the tiers that ran (C-bisection when
        ``cone_constant_C_max`` allows a step, enlargement when enabled, the relaxed SOCP when enabled).
        `JointSOCP` refuses a cloud with any.
    stats : dict
        Precomputation statistics: n_feasible (exact rows only), n_infeasible,
        n_fast_path, n_socp, n_relaxed_fallback, max_eps_M, n_enlarged,
        max_enlargement_steps, time_ms.
    """

    # Points queried beyond the requested additions, since the nearest ones are already in the stencil
    _ENLARGE_POOL = 8

    def __init__(
        self,
        points: np.ndarray,
        interior_indices: np.ndarray,
        delta: float | None,
        neighborhoods: dict,
        cone_constant_C: float = 1.0,
        eps_pos: float = 0.0,
        cone_constant_C_max: float | None = None,
        cone_constant_C_growth: float = 2.0,
        use_relaxed_fallback: bool = False,
        lambda_M: float = 1.0e4,
        lambda_C: float = 1.0e4,
        max_stencil_enlargements: int = 0,
        enlargement_step: int = 2,
        obstacle_sdf: Callable[..., np.ndarray] | None = None,
        visibility_samples: int = 10,
        visibility_margin: float = 0.0,
        cloud: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        if not _cvxpy():
            raise ImportError("cvxpy is required for joint SOCP. Install with: pip install cvxpy")
        self._points = np.asarray(points)
        self._interior_indices = np.asarray(interior_indices)
        self._delta = None if delta is None else float(delta)
        self._C = float(cone_constant_C)
        self._eps_pos = float(eps_pos)
        self._neighborhoods = neighborhoods
        # The cap on C. None: C is not raised. Otherwise an infeasible stencil is tried again with C *=
        # cone_constant_C_growth while C stays at or below it.
        self._C_max = float(cone_constant_C_max) if cone_constant_C_max is not None else None
        self._C_growth = float(cone_constant_C_growth)
        # Relaxed rows, for stencils no exact tier places. They carry slack on the M-matrix or the cone constraint, so
        # they are recorded in `relaxed_rows` and not counted as feasible.
        self._use_relaxed_fallback = bool(use_relaxed_fallback)
        self._lambda_M = float(lambda_M)
        self._lambda_C = float(lambda_C)
        # Enlargement of infeasible stencils, from the full cloud
        self._max_enlargements = int(max_stencil_enlargements)
        self._enlargement_step = int(enlargement_step)
        if self._max_enlargements > 0 and self._enlargement_step < 1:
            raise ValueError(f"enlargement_step must be >= 1 when enlargement is enabled, got {enlargement_step}")
        self._cloud: np.ndarray = self._points if cloud is None else cloud[0]
        self._cloud_indices: np.ndarray = np.arange(len(self._points)) if cloud is None else cloud[1]
        self._kdtree = cKDTree(self._cloud) if self._max_enlargements > 0 else None
        # The obstacle that filters the enlargement's candidates, as it filtered the neighborhoods
        self._obstacle_sdf = obstacle_sdf
        self._visibility_samples = visibility_samples
        self._visibility_margin = visibility_margin
        self._dimension = self._points.shape[1] if self._points.ndim == 2 else 1

        if self._dimension not in (1, 2):
            raise ValueError(f"Joint SOCP currently supports 1D or 2D, got dimension {self._dimension}")

        self.stencils: dict[int, JointSocpStencilData] = {}
        self.relaxed_rows: dict[int, float] = {}
        self.unplaced_rows: dict[int, str] = {}
        self.achieved_C: dict[int, float] = {}
        self.stats = {
            "n_interior": len(self._interior_indices),
            "n_feasible": 0,  # rows the exact joint SOCP placed; relaxed rows are counted apart
            "n_infeasible": 0,
            "n_fast_path": 0,
            "n_socp": 0,
            "n_relaxed_C": 0,
            "max_achieved_C": float(self._C),
            "n_relaxed_fallback": 0,  # stencils that needed slack
            "max_eps_M": 0.0,
            "max_eps_C": 0.0,
            "n_enlarged": 0,  # stencils that enlargement made feasible
            "max_enlargement_steps": 0,
            "time_ms": 0.0,
        }
        self._precompute()

    def _length(self, center_global: int) -> float:
        """The length of the kernel at a node."""
        return float(self._neighborhoods[center_global]["delta"]) if self._delta is None else self._delta

    def _build_stencil_arrays(
        self, center_global: int, nbr: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, int, float, np.ndarray]:
        """Build the Taylor matrix, center position, scale h_i, and Wendland
        weights for the stencil at ``center_global`` over neighbors ``nbr``, which lie at ``offsets`` from it.

        Returns ``(A, center_in_nbr, h_i, w_neighbor)``. The caller must ensure
        ``center_global`` is present in ``nbr``.
        """
        build_A = build_taylor_matrix_1d if self._dimension == 1 else build_taylor_matrix_2d
        delta = self._length(center_global)
        offsets_for_taylor = offsets.reshape(-1) if self._dimension == 1 and offsets.ndim == 2 else offsets
        A, _ = build_A(offsets_for_taylor)

        if self._dimension == 1:
            offsets_1d = offsets.reshape(-1)
            dists = np.abs(offsets_1d)
            w_neighbor = wendland_stencil_weights(offsets_1d, delta)
        else:
            dists = np.linalg.norm(offsets, axis=1)
            w_neighbor = wendland_stencil_weights(offsets, delta)

        nz = dists[dists > 1e-12]
        h_i = float(np.median(nz)) if len(nz) > 0 else delta
        # Its periodic images share its index, and at a periodic seam another node shares its place
        own = np.flatnonzero(nbr == center_global)
        center_in_nbr = int(own[np.argmin(dists[own])])
        return A, center_in_nbr, h_i, w_neighbor

    def _solve_with_bisection(
        self, A: np.ndarray, center_in_nbr: int, h_i: float, w_neighbor: np.ndarray
    ) -> tuple[dict, float]:
        """Solve the joint SOCP at one stencil, retrying with C-bisection
        (C *= growth up to C_max) while infeasible. Returns ``(res, C_used)``.
        """
        C_try = self._C
        res = solve_joint_socp_at_stencil(
            A, center_in_nbr, h_i, C_try, eps_pos=self._eps_pos, dimension=self._dimension, wendland_w=w_neighbor
        )
        while self._C_max is not None and res["status"] != "feasible" and C_try * self._C_growth <= self._C_max + 1e-12:
            C_try *= self._C_growth
            res = solve_joint_socp_at_stencil(
                A, center_in_nbr, h_i, C_try, eps_pos=self._eps_pos, dimension=self._dimension, wendland_w=w_neighbor
            )
        return res, C_try

    def _enlarge_stencil(
        self, center_global: int, cur_nbr: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Append up to ``enlargement_step`` next-nearest cloud points not already in the stencil.

        Returns the enlarged arrays of neighbor indices and of their offsets (the center keeps its position, and new
        neighbors are appended), or ``None`` where there is no point to add: the cloud holds no more, or
        ``obstacle_sdf`` hides every candidate from the center.
        """
        n_total = len(self._cloud)
        # The obstacle can hide many of the nearest points, so query more of them
        pool = self._ENLARGE_POOL * (4 if self._obstacle_sdf is not None else 1)
        k_query = min(n_total, len(cur_nbr) + self._enlargement_step + pool)
        _, idxs = self._kdtree.query(self._points[center_global], k=k_query)
        idxs = np.atleast_1d(np.asarray(idxs))
        # A point is in the stencil if one of its neighbors lies there: an image has its original's index
        nearest = cKDTree(offsets).query(self._cloud[idxs] - self._points[center_global])[0]
        new = [
            int(j) for j, distance in zip(idxs, nearest, strict=True) if distance > 1e-9 * self._length(center_global)
        ]
        if self._obstacle_sdf is not None and new:
            from mfgarchon.geometry.visibility import filter_visible_neighbors

            vis_mask = filter_visible_neighbors(
                self._points[center_global],
                self._cloud[new],
                self._obstacle_sdf,
                n_samples=self._visibility_samples,
                margin=self._visibility_margin,
            )
            new = [j for j, visible in zip(new, vis_mask, strict=True) if visible]
        if not new:
            return None
        add = new[: self._enlargement_step]
        return (
            np.concatenate([np.asarray(cur_nbr, dtype=int), self._cloud_indices[add]]),
            np.vstack([offsets, self._cloud[add] - self._points[center_global]]),
        )

    def _precompute(self) -> None:
        t0 = time.time()

        for i in self._interior_indices:
            i = int(i)
            # The center's own index is one of the entries
            nh = self._neighborhoods.get(int(i))
            if nh is None:
                self.unplaced_rows[i] = "no neighbourhood"
                continue
            nbr = np.asarray(nh["indices"])
            if not np.any(nbr == i):
                self.unplaced_rows[i] = "its neighbourhood does not contain it"
                continue

            offsets = np.asarray(nh["points"]) - self._points[i]
            A, center_in_nbr, h_i, w_neighbor = self._build_stencil_arrays(i, nbr, offsets)
            res, C_try = self._solve_with_bisection(A, center_in_nbr, h_i, w_neighbor)

            # Enlargement, where raising C did not help. The enlarged stencil is taken only where it is feasible;
            # otherwise the relaxed program below runs on the original one.
            n_steps_used = 0
            if res["status"] != "feasible" and self._max_enlargements > 0:
                cur_nbr, cur_offsets = nbr, offsets
                for step in range(1, self._max_enlargements + 1):
                    ext = self._enlarge_stencil(i, cur_nbr, cur_offsets)
                    if ext is None:
                        break  # no further points to add
                    cur_nbr, cur_offsets = ext
                    A_e, center_e, h_e, w_e = self._build_stencil_arrays(i, cur_nbr, cur_offsets)
                    res_e, C_e = self._solve_with_bisection(A_e, center_e, h_e, w_e)
                    if res_e["status"] == "feasible":
                        nbr, offsets = cur_nbr, cur_offsets
                        A, center_in_nbr, h_i, w_neighbor = A_e, center_e, h_e, w_e
                        res, C_try = res_e, C_e
                        n_steps_used = step
                        break

            if n_steps_used > 0:
                self.stats["n_enlarged"] += 1
                self.stats["max_enlargement_steps"] = max(self.stats["max_enlargement_steps"], n_steps_used)

            # The relaxed SOCP keeps the consistency equations and penalises slack on the M-matrix and cone constraints,
            # so its row is not monotone.
            if res["status"] != "feasible" and self._use_relaxed_fallback:
                C_relaxed = self._C if self._C_max is None else self._C_max
                res = solve_relaxed_joint_socp_at_stencil(
                    A,
                    center_in_nbr,
                    h_i,
                    C_relaxed,
                    eps_pos=self._eps_pos,
                    dimension=self._dimension,
                    wendland_w=w_neighbor,
                    lambda_M=self._lambda_M,
                    lambda_C=self._lambda_C,
                )

            if res["status"] != "feasible":
                self.stats["n_infeasible"] += 1
                tiers = [
                    name
                    for name, ran in (
                        ("C-bisection", self._C_max is not None and self._C * self._C_growth <= self._C_max + 1e-12),
                        ("enlargement", self._max_enlargements > 0),
                        ("the relaxed SOCP", self._use_relaxed_fallback),
                    )
                    if ran
                ]
                self.unplaced_rows[i] = f"SOCP-infeasible at C = {self._C:g}" + (
                    f", after {', '.join(tiers)}" if tiers else ""
                )
                continue

            self.stencils[i] = JointSocpStencilData(
                L=np.asarray(res["L"], dtype=float),
                D=np.asarray(res["D"], dtype=float),
                neighbor_indices=np.asarray(nbr),
                offsets=offsets,
                center_in_neighbors=int(center_in_nbr),
                kappa_max=float(res["kappa_max"]),
                via=res.get("via", "socp_clarabel"),
            )
            self.achieved_C[i] = C_try
            if res.get("via") != "relaxed_socp_clarabel":
                self.stats["n_feasible"] += 1
            if C_try > self._C + 1e-12:
                self.stats["n_relaxed_C"] += 1
                if C_try > self.stats["max_achieved_C"]:
                    self.stats["max_achieved_C"] = C_try
            if res.get("via") == "wendland_lsq_fast_path":
                self.stats["n_fast_path"] += 1
            elif res.get("via") == "relaxed_socp_clarabel":
                self.relaxed_rows[i] = float(res.get("eps_M_max", 0.0))
                self.stats["n_relaxed_fallback"] += 1
                self.stats["max_eps_M"] = max(self.stats["max_eps_M"], res.get("eps_M_max", 0.0))
                self.stats["max_eps_C"] = max(self.stats["max_eps_C"], res.get("eps_C_max", 0.0))
            else:
                self.stats["n_socp"] += 1

        self.stats["time_ms"] = (time.time() - t0) * 1000.0

    def has_stencil(self, point_idx: int) -> bool:
        """Whether weights were precomputed for this point: an exact joint-SOCP row, or, with
        ``use_relaxed_fallback``, a relaxed one (``relaxed_rows``)."""
        return point_idx in self.stencils

    def get_weights_dict(self, point_idx: int) -> dict | None:
        """Return weights in mfgarchon's `get_derivative_weights` format,
        or None if no stencil was placed at this point (``unplaced_rows``).

        Returned dict has keys: neighbor_indices, displacements (shape (n, d)), grad_weights (shape (d, n)),
        lap_weights (shape (n,)), center_idx_in_neighbors.
        """
        s = self.stencils.get(point_idx)
        if s is None:
            return None
        return {
            "neighbor_indices": s.neighbor_indices,
            "displacements": s.offsets,
            "grad_weights": s.D,
            "lap_weights": s.L,
            "center_idx_in_neighbors": s.center_in_neighbors,
            "weight_matrix": None,
        }
