"""Howard's policy iteration for the HJB steps on a collocation cloud.

It takes the place of `HJBGFDMSolver`'s Newton iteration (``inner_solver="howard"``) where H is convex in p, so
that the equation is a minimum over the control. One backward step from U_next iterates on the control alpha:

    1. A_adv(alpha), with A_adv @ u ≈ alpha · ∇u, by the chosen `discretisation`
    2. (I/dt - A_adv(alpha) - diag(sigma_i²/2) D_lap) U = U_next/dt + L(alpha) + running_cost, with the boundary
       rows
    3. alpha_new = argmin over a of a · ∇U + L(a)
    4. stop when alpha_new is within `tol` of alpha, relatively

The first alpha is the last one of the step before; at the first step, and at every step of ``"guarded_fan"``, it
is the control of U_next. There is no line search.

Convergence from any start is a theorem (Bokanowski, Maroso & Zidani) for controls in a compact set, under two
conditions on the discrete problem: the matrix of step 2 is monotone for every alpha, and step 3 minimises the same
discrete expression that step 2 solves. Convexity of H in p gives neither. Of the discretisations,
``"guarded_fan"`` is built to meet both at its interior points. ``"central"`` meets the second and not the first.
The two upwind ones have non-negative advection weights, so with a monotone D_lap their interior rows are monotone,
but step 3 reads the central gradient and not the upwind one.

References
----------
- Bokanowski, Maroso & Zidani (2009), "Some convergence results for Howard's algorithm", SIAM J. Numer. Anal.
  47(4), 3001-3026, doi:10.1137/08073041X
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from mfgarchon.alg.numerical.gfdm_components.positive_qp_fan import cone_policy
from mfgarchon.alg.numerical.hjb_solvers.base_hjb import (
    InnerSolveFailure,
    checked_inner_budget,
    density_the_hjb_step_reads,
    report_inner_solve_failure,
)
from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read
from mfgarchon.types.callable_protocols import (
    ALPHA_STAR_SLOTS,
    CONTROL_LAGRANGIAN_SLOTS,
    HOWARD_RUNNING_COST_SLOTS,
    bind_user_callable,
    coordinate_tuple,
)
from mfgarchon.utils.exceptions import INNER_FAILURE_POLICIES
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility
from mfgarchon.utils.pde_coefficients import resolve_volatility_override

if TYPE_CHECKING:
    from mfgarchon.alg.numerical.hjb_solvers.hjb_gfdm import HJBGFDMSolver
    from mfgarchon.core.hamiltonian import QuadraticControlCost
    from mfgarchon.core.mfg_problem import MFGProblem


AlphaStarFn = Callable[[int, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""The control update: `alpha_star(t_idx, x, p, m)` returns the `alpha` of shape (n, d) that minimises
`alpha · p + L(alpha)`.

`x` is the tuple of the d coordinates, each of shape (n,); `p = ∇U` has shape (n, d) and `m` shape (n,). For
`H = |p|²/(2c) + g(x, m)` it is `-p / c`.
"""

RunningCostFn = Callable[[int], np.ndarray]
# `control_lagrangian(alpha)`: L at the control `alpha` of shape (n, d), one value per point.
ControlLagrangianFn = Callable[..., np.ndarray]
"""`running_cost(t_idx)`: the part of the Lagrangian that does not depend on the control, such as a potential or a
coupling, one value per point, shape (n,). Where the control cost is 0 at no control, it is `-H(x, 0, m)`.

It enters the step from `t_idx + 1` to `t_idx`. One that depends on the density reads row `t_idx + 1` of it, the row that
`alpha_star` is given as `m`.
"""


# ---------------------------------------------------------------------------
# Stencil assembly
# ---------------------------------------------------------------------------


def _write_closed_row(A: lil_matrix, i: int, nbr_idx: np.ndarray, weights: np.ndarray) -> None:
    """Write row `i` from a stencil, closed so that it sums to zero.

    Two weight conventions reach this function. `JointSOCP`'s weights sum to zero, since its consistency constraint
    says so for the constant. `TaylorOperator`'s multiply the deviations `u_j - u_i` and do not.

    Subtracting the row sum is right for both, so there is no branch on where the weights came from.

    Entries add up, since `neighbor_indices` can name an index twice: a periodic geometry maps ghost images back to
    their originals, which have their own displacements and weights.
    """
    total = 0.0
    for j_local, j_global in enumerate(nbr_idx):
        j = int(j_global)
        if j < 0:  # ghost particle: no column to write
            continue
        w = float(weights[j_local])
        A[i, j] += w
        total += w
    # With the centre in the stencil the diagonal already holds its weight w_c, and w_c - sum(all) = -sum(j != c), the
    # value a stencil without its centre gets.
    A[i, i] += -total


def _build_dlap_from_weights(stencils: dict, n_total: int) -> csr_matrix:
    """Assemble the sparse Laplacian from per-point stencil weights, row-closed."""
    A = lil_matrix((n_total, n_total))
    for i, w_dict in stencils.items():
        _write_closed_row(A, i, np.asarray(w_dict["neighbor_indices"]), w_dict["lap_weights"])
    return A.tocsr()


def _build_dgrad_central_from_weights(stencils: dict, n_total: int, axis: int) -> csr_matrix:
    """Assemble the central gradient along `axis` from per-point stencil weights, row-closed."""
    A = lil_matrix((n_total, n_total))
    for i, w_dict in stencils.items():
        grad_w = w_dict["grad_weights"]
        grad_axis = grad_w[axis] if grad_w.ndim == 2 else grad_w
        _write_closed_row(A, i, np.asarray(w_dict["neighbor_indices"]), grad_axis)
    return A.tocsr()


def _build_per_axis_upwind_pair(
    points: np.ndarray, socp_data: dict, n_total: int, axis: int
) -> tuple[csr_matrix, csr_matrix]:
    """The two one-sided differences along `axis`, (Dpos, Dneg).

    Dpos uses neighbors with `(x_j - x_i)[axis] > 0` (forward stencil).
    Dneg uses neighbors with `(x_j - x_i)[axis] < 0` (backward stencil).

    Each fits `u_j - u_i` by a slope in that one coordinate, by least squares over the half-stencil. Taken by the
    sign of `alpha[axis]`, they give advection rows with non-negative weights. In one dimension they are of first
    order. In more, a half-stencil whose neighbours are not balanced in the other coordinates adds a multiple of
    `u`'s slope in those, which does not vanish as the cloud is refined.
    """
    Dpos = lil_matrix((n_total, n_total))
    Dneg = lil_matrix((n_total, n_total))
    for i, w_dict in socp_data.items():
        nbr_idx = np.asarray(w_dict["neighbor_indices"])
        rel = points[nbr_idx] - points[i]
        proj = rel[:, axis] if rel.ndim == 2 else rel  # 1D fallback
        # Forward half-stencil
        pos_mask = proj > 1e-12
        if pos_mask.sum() >= 1:
            sel = proj[pos_mask]
            denom = float(np.sum(sel * sel))
            if denom > 1e-14:
                per_w = sel / denom
                tot = 0.0
                for k_local, j_global in enumerate(nbr_idx[pos_mask]):
                    if j_global == i:
                        continue
                    w = float(per_w[k_local])
                    Dpos[i, int(j_global)] += w
                    tot += w
                Dpos[i, i] -= tot
        # Backward half-stencil
        neg_mask = proj < -1e-12
        if neg_mask.sum() >= 1:
            sel = -proj[neg_mask]  # flip to positive offsets
            denom = float(np.sum(sel * sel))
            if denom > 1e-14:
                per_w = sel / denom
                tot = 0.0
                for k_local, j_global in enumerate(nbr_idx[neg_mask]):
                    if j_global == i:
                        continue
                    w = -float(per_w[k_local])  # negate: Dneg @ u ≈ (u_i - u_left)/|Δx|
                    Dneg[i, int(j_global)] += w
                    tot += w
                Dneg[i, i] -= tot
    return Dpos.tocsr(), Dneg.tocsr()


def _build_upwind_projection(alpha: np.ndarray, points: np.ndarray, socp_data: dict, n_total: int) -> csr_matrix:
    """The advection operator from one one-sided difference along alpha: A_adv @ u ≈ alpha · ∇u.

    Row i takes the neighbours ahead of it along alpha, `proj_j = rel_j · alpha/|alpha| > 0`, with the weights
    `|alpha| proj_j / Σ proj_k²`, which are non-negative.

    Where the chosen neighbours are not balanced across alpha, the row adds a multiple of `u`'s slope across alpha,
    which does not vanish as the cloud is refined. That slope is zero where alpha is parallel to ∇u, as for a control
    cost that depends on |alpha| alone; for another `alpha_star` the scheme is not consistent on an irregular cloud.
    """
    A = lil_matrix((n_total, n_total))
    # points and alpha have shape (n, d), in one dimension too.
    for i, w_dict in socp_data.items():
        a = alpha[i]  # shape (d,)
        a_norm = float(np.linalg.norm(a))
        if a_norm < 1e-10:
            continue
        d_a = a / a_norm
        nbr_idx = np.asarray(w_dict["neighbor_indices"])
        rel = points[nbr_idx] - points[i]  # shape (k, d)
        proj = rel @ d_a  # shape (k,)
        mask = proj > 0
        if mask.sum() < 1:
            # No neighbour lies ahead along alpha, so this node has no one-sided difference with non-negative weights.
            # Its row is left without advection, as in `_build_per_axis_upwind_pair`: the matrix stays monotone, and the
            # advection is missing there.
            continue
        sel_proj = proj[mask]
        sel_nbrs = nbr_idx[mask]
        denom = float(np.sum(sel_proj * sel_proj))
        if denom < 1e-14:
            continue
        per_w = sel_proj / denom
        total_self = 0.0
        for k_local, j_global in enumerate(sel_nbrs):
            if j_global == i:
                continue
            w = a_norm * float(per_w[k_local])
            A[i, int(j_global)] += w
            total_self += w
        A[i, i] -= total_self
    return A.tocsr()


# ---------------------------------------------------------------------------
# HJBHowardSolver
# ---------------------------------------------------------------------------


class HJBHowardSolver:
    """Howard's policy iteration for the HJB steps on a collocation cloud. The module docstring has the iteration and
    what its convergence needs.

    Experimental: docs/user/numerical_methods.md has its known limits.

    Parameters
    ----------
    problem : MFGProblem
        Read for `Nt` and `T`. Its volatility is read through the `stencil_provider`. Its Hamiltonian is not read: a
        potential, a coupling or a `state_penalty` enters only through `running_cost`.
    stencil_provider : HJBGFDMSolver
        Gives the collocation points and the weights of D_lap and D_grad: `JointSOCP`'s, else those of its
        operator's `get_derivative_weights`. Under `discretisation="guarded_fan"` it gives the Laplacian and the
        fans of `stencil=PositiveQPFan()` and the check of the boundary types.
    alpha_star : Callable | None
        The control update, `alpha_star(t_idx, x, p, m)`, bound by these names; see `AlphaStarFn`. For
        `H = |p|²/(2c)` pass `lambda t_idx, x, p, m: -p / c`. It is unique where H is differentiable in p.
        Required, except under `"guarded_fan"`, which refuses it and takes its policy from `control_cost`.
    running_cost : Callable | None
        `running_cost(t_idx)`, the part of the Lagrangian that does not depend on the control; see `RunningCostFn`.
        None is 0.
    control_lagrangian : Callable | None
        `control_lagrangian(alpha)`, the control cost whose minimiser `alpha_star` gives, shape (n,). None is
        `|alpha|²/2`. Nothing checks that it and `alpha_star` belong to one Hamiltonian.
    discretisation : Literal["upwind_projection", "upwind_per_axis", "central", "guarded_fan"]
        How the advection is assembled:

        - `"upwind_projection"` (default): one one-sided difference along the control. First order where the
          control is parallel to ∇u, else not consistent on an irregular cloud (`_build_upwind_projection`).
        - `"upwind_per_axis"`: a one-sided difference along each axis, by the sign of that component of the
          control. In more than one dimension it is not consistent on an irregular cloud
          (`_build_per_axis_upwind_pair`).
        - `"central"`: the D_grad weights. Consistent, and not monotone where the advection dominates.
        - `"guarded_fan"`: the Laplacian and the fans of `HJBGFDMSolver(stencil=PositiveQPFan())`, in two
          dimensions. The policy is the exact minimiser over each node's fan sectors
          (`positive_qp_fan.cone_policy`), and every interior row of the policy-evaluation matrix is an M-matrix
          row. The boundary rows are the provider's: a Dirichlet point's value row and a reflecting point's
          value-copy row. Needs `control_cost` and `use_provider_bc_rows=True`.
    max_iter : int
        The most iterations of one backward step.
    tol : float
        The iteration stops when the control changes by less than this, relatively: the largest over the points of
        `Σ_axes |alpha_new - alpha|`, divided by the largest of `Σ_axes |alpha|`.
    volatility : float | np.ndarray | None
        σ, instead of the problem's: a number, or with `volatility_kind="field"` an array of shape `(n,)`, which
        scales row i of D_lap by σ_i²/2.
    use_provider_bc_rows : bool
        True takes the provider's boundary rows, which carry a Dirichlet value and the normal derivative's stencil.
        False (the default) is for homogeneous no-flux walls only, and no other condition is refused. Every boundary
        point takes the value of the nearest interior point, also under a uniform Dirichlet condition, which is then
        not imposed; a Dirichlet point of a mixed condition takes 0, whatever its value (#2625).
    volatility_kind : str | None
        "field" for an array volatility; a tensor is refused.
    control_cost : QuadraticControlCost | None
        The control cost `λ/2 |alpha|²` of `discretisation="guarded_fan"`: its minimiser over a fan sector is the
        policy and its Lagrangian the right-hand side. The other discretisations refuse it.
    on_inner_failure : str
        What a step whose iteration exhausts `max_iter` does: "raise" (default) or "record".

    Raises
    ------
    RuntimeError
        If the provider has neither `JointSOCP`'s stencils nor an operator with `get_derivative_weights`; under
        `"guarded_fan"`, if it has no positive-QP fan or no boundary type check. At a solve: when a point has
        neither a stencil nor a provider boundary row, and when policy evaluation returns a non-finite value.
    TypeError
        Without `alpha_star`, except under `"guarded_fan"`; for a callable with a parameter that names none of its
        slots; and at a solve, for a callable volatility.
    ValueError
        For an unknown `discretisation`; under `"guarded_fan"`, with `alpha_star` or `control_lagrangian`, without
        a `QuadraticControlCost`, or without `use_provider_bc_rows`; with `control_cost` under another
        discretisation; for a negative scalar volatility, an array volatility without `volatility_kind`, or
        `volatility_kind="field"` without a volatility. At a solve: under `"guarded_fan"`, when a boundary point
        has a condition the provider cannot close, or the BC reflects on other faces, or gives a value-copy row at
        other points, than its operator was built with; and when a volatility is neither a scalar nor a field of
        shape `(n,)`.
    NotImplementedError
        For a tensor volatility; and at a solve, for `cross_density`, `source_term` or `volatility` passed to
        `solve_hjb_system`, and for a Robin condition in the provider's boundary rows other than α = 0, β = 1.
    """

    def __init__(
        self,
        problem: MFGProblem,
        stencil_provider: HJBGFDMSolver,
        alpha_star: AlphaStarFn | None = None,
        running_cost: RunningCostFn | None = None,
        control_lagrangian: ControlLagrangianFn | None = None,
        discretisation: Literal["upwind_projection", "upwind_per_axis", "central", "guarded_fan"] = "upwind_projection",
        max_iter: int = 20,
        tol: float = 1e-4,
        volatility: float | np.ndarray | None = None,
        use_provider_bc_rows: bool = False,
        volatility_kind: str | None = None,
        control_cost: QuadraticControlCost | None = None,
        on_inner_failure: str = "raise",
    ):
        refuse_what_this_route_does_not_read(problem, type(self))  # no base class does it for this one
        if on_inner_failure not in INNER_FAILURE_POLICIES:
            raise ValueError(
                f"HJBHowardSolver: on_inner_failure is {on_inner_failure!r}; it takes {list(INNER_FAILURE_POLICIES)} "
                "(#2644)."
            )
        #: What a time step whose policy iteration exhausts ``max_iter`` does (#2644); see ``BaseHJBSolver``.
        self.on_inner_failure = on_inner_failure
        self._inner_solve_failures: list[InnerSolveFailure] | None = None
        if discretisation not in ("upwind_projection", "upwind_per_axis", "central", "guarded_fan"):
            raise ValueError(
                "discretisation must be one of {upwind_projection, upwind_per_axis, central, guarded_fan}, got "
                f"{discretisation!r}"
            )
        if discretisation == "guarded_fan":
            from mfgarchon.core.hamiltonian import QuadraticControlCost, _why_the_cost_is_not_as_it_ships

            # The policy is the exact argmin over each node's fan sectors, which for a quadratic cost is a projection of
            # control_cost.optimal_control, and the right-hand side is control_cost.lagrangian. An alpha_star or a
            # control_lagrangian would have no reader.
            if alpha_star is not None or control_lagrangian is not None:
                raise ValueError(
                    "HJBHowardSolver(discretisation='guarded_fan') takes its policy and its Lagrangian from "
                    "control_cost, so alpha_star and control_lagrangian would have no reader (#1689). Pass "
                    "control_cost only."
                )
            why = _why_the_cost_is_not_as_it_ships(control_cost, QuadraticControlCost)
            if why is not None:
                raise ValueError(
                    "HJBHowardSolver(discretisation='guarded_fan') needs control_cost=QuadraticControlCost(...) as the "
                    "library ships it: its exact argmin over a fan sector is the Euclidean projection that a quadratic "
                    f"cost makes it, and its policy and Lagrangian are read from the cost, which is not ({why}) (#1689, "
                    "#2901). What has run in its place, on #1689's frame cloud, with the cost's policy as alpha_star "
                    "and its Lagrangian as control_lagrangian: discretisation='central', for a QuadraticControlCost "
                    "subclass, a shipped L1ControlCost or BoundedControlCost, an L1 cost regularized, and a cost "
                    "instance holding its own method; 'upwind_projection' and 'upwind_per_axis' for the quadratic and "
                    "bounded costs, but not for an L1 cost's policy, regularized or not, where they did not converge; "
                    "and HJBGFDMSolver(stencil=JointSOCP())."
                )
            if getattr(stencil_provider, "_positive_qp_fan", None) is None or not callable(
                getattr(stencil_provider, "_positive_qp_fan_closure", None)
            ):
                raise RuntimeError(
                    "HJBHowardSolver(discretisation='guarded_fan') reads its Laplacian, its fans and its boundary type "
                    "check from a stencil_provider built with HJBGFDMSolver(stencil=PositiveQPFan()), "
                    "and this one does not carry them (#1689)."
                )
            if not use_provider_bc_rows:
                raise ValueError(
                    "HJBHowardSolver(discretisation='guarded_fan') needs use_provider_bc_rows=True: its boundary rows "
                    "are the provider's BC rows, which its boundary type check admits (#1689)."
                )
        else:
            if alpha_star is None:
                raise TypeError(
                    f"HJBHowardSolver(discretisation={discretisation!r}) needs alpha_star, its policy update."
                )
            if control_cost is not None:
                raise ValueError(
                    "HJBHowardSolver: control_cost is read only by discretisation='guarded_fan'; with "
                    f"{discretisation!r} the policy comes from alpha_star and the Lagrangian from control_lagrangian."
                )
            # Howard needs D_lap, D_grad and an interior/boundary split. `JointSOCP`'s stencils give the first two, and
            # so does `get_derivative_weights` on the provider's operator, with the same dict keys. Monotonicity is a
            # hypothesis of policy iteration's convergence (Bokanowski-Maroso-Zidani 2009, see the module docstring),
            # not of whether the solve can run, so a provider without `JointSOCP`'s stencils is warned about, not
            # refused.
            _socp = getattr(stencil_provider, "_joint_socp_stencils", None)
            _generic = getattr(stencil_provider, "_gfdm_operator", None)
            if _socp is None and getattr(_generic, "get_derivative_weights", None) is None:
                raise RuntimeError(
                    "HJBHowardSolver: stencil_provider offers neither `_joint_socp_stencils` nor a "
                    "`_gfdm_operator` exposing `get_derivative_weights`, so there is no source for "
                    "the D_lap/D_grad operators policy evaluation needs. Construct the provider with "
                    "HJBGFDMSolver(stencil=JointSOCP()) for monotone interior rows, or with stencil=None, whose "
                    "Taylor operator gives D_lap and D_grad that are not monotone (#2066)."
                )
            if _socp is None:
                warnings.warn(
                    "HJBHowardSolver: running on non-SOCP stencils. Policy iteration's global "
                    "convergence (Bokanowski-Maroso-Zidani 2009) assumes a MONOTONE scheme, and bare "
                    "Wendland-Taylor weights are not monotone in general. The solve will run; its "
                    "convergence is not covered by that hypothesis. HJBGFDMSolver(stencil=JointSOCP()) gives "
                    "monotone interior rows (#2066); a boundary row is its BC row, and a no-flux one is not an "
                    "M-matrix row (#1689 comment 6246936251).",
                    UserWarning,
                    stacklevel=2,
                )

        self.problem = problem
        self.stencil_provider = stencil_provider
        self.alpha_star = alpha_star
        # Bound once here and called by keyword
        self._alpha_star = (
            bind_user_callable(alpha_star, ALPHA_STAR_SLOTS, role="alpha_star") if alpha_star is not None else None
        )
        self.running_cost = running_cost
        self._running_cost = (
            bind_user_callable(running_cost, HOWARD_RUNNING_COST_SLOTS, role="running_cost")
            if running_cost is not None
            else None
        )

        def lagrangian_of_the_cost(alpha: np.ndarray) -> np.ndarray:
            return control_cost.lagrangian(alpha)

        lagrangian = lagrangian_of_the_cost if control_cost is not None else control_lagrangian
        self._control_lagrangian = (
            bind_user_callable(lagrangian, CONTROL_LAGRANGIAN_SLOTS, role="control_lagrangian")
            if lagrangian is not None
            else None
        )
        self.control_cost = control_cost
        self.discretisation = discretisation
        self.max_iter = checked_inner_budget(max_iter, "max_iter", "HJBHowardSolver")
        self.tol = float(tol)
        # The override, read by the one rule every solver uses. None stays None: the problem's volatility is read later,
        # as the stencil provider normalises it.
        if volatility is not None or volatility_kind is not None:
            volatility, volatility_kind = resolve_volatility_override(
                volatility, volatility_kind, problem=problem, consumer="HJBHowardSolver"
            )
            if volatility_kind == "tensor":
                raise NotImplementedError(
                    "HJBHowardSolver row-scales the Laplacian by a scalar D_i = sigma_i^2/2 and has no "
                    "cross-derivative term, so a volatility_kind='tensor' volatility is refused (#2378)."
                )
        self._volatility_override = volatility
        # True: the provider's boundary rows. False: the ones that `_howard_step` writes.
        self.use_provider_bc_rows = bool(use_provider_bc_rows)

        self._static: dict | None = None  # lazy-built on first solve

    # ---- Static precompute (lazy) -------------------------------------

    def _build_static(self) -> dict:
        """The operators and the boundary masks, which are the same at every step."""
        s = self.stencil_provider
        pts = np.asarray(s.collocation_points)
        if pts.ndim == 1:
            pts = pts.reshape(-1, 1)
        n = pts.shape[0]
        dimension = pts.shape[1]
        if self.discretisation == "guarded_fan":
            # The provider's certified operator (#1689): positive Laplacian rows and fan sectors on its interior
            # nodes; the boundary nodes are its boundary_indices, whose rows are the provider's BC rows.
            fan = s._positive_qp_fan
            return {
                "pts": pts,
                "n": n,
                "dimension": dimension,
                "D_lap": fan.laplacian,
                "sectors": fan.sectors,
                "boundary_idx": np.asarray(s.boundary_indices, dtype=int),
                "is_dirichlet": None,
                "nearest_int": None,
            }

        # `JointSOCP`'s weights where the provider has them, else its operator's: dicts with the same keys.
        socp_obj = getattr(s, "_joint_socp_stencils", None)
        if socp_obj is not None:
            socp_data = {i: socp_obj.get_weights_dict(i) for i in range(n) if socp_obj.has_stencil(i)}
        else:
            _op = s._gfdm_operator
            socp_data = {}
            for i in range(n):
                w = _op.get_derivative_weights(i)
                if w is not None:
                    socp_data[i] = w

        D_lap = _build_dlap_from_weights(socp_data, n)
        D_grad_central = [_build_dgrad_central_from_weights(socp_data, n, d) for d in range(dimension)]

        per_axis_upwind: list[tuple[csr_matrix, csr_matrix]] | None = None
        if self.discretisation == "upwind_per_axis":
            per_axis_upwind = [_build_per_axis_upwind_pair(pts, socp_data, n, d) for d in range(dimension)]

        # With `JointSOCP` the interior is every point with a stencil, so a point whose problem had no solution is
        # closed as a boundary point. Without it, the provider's `boundary_indices` are the boundary, and so is a point
        # without weights.
        _declared_boundary = getattr(s, "boundary_indices", None)
        if _declared_boundary is not None and socp_obj is None:
            interior_mask = np.ones(n, dtype=bool)
            interior_mask[np.asarray(_declared_boundary, dtype=int)] = False
            interior_mask &= np.array([i in socp_data for i in range(n)])
        else:
            interior_mask = np.zeros(n, dtype=bool)
            for i in socp_data:
                interior_mask[i] = True
        boundary_idx = np.where(~interior_mask)[0]

        # Dirichlet where the provider classified the point's segment as such, which it does under mixed conditions
        # only. Every other boundary point is closed by extension.
        is_dirichlet = np.zeros(n, dtype=bool)
        per_pt = getattr(s, "_bc_segment_per_point", None)
        if per_pt is not None:
            for i in boundary_idx:
                seg = per_pt.get(int(i))
                if seg is not None and "DIRICHLET" in str(getattr(seg, "bc_type", "")).upper():
                    is_dirichlet[i] = True

        # Nearest interior point for Neumann-by-extension BC rows.
        int_pts_idx = np.where(interior_mask)[0]
        nearest_int = np.zeros(n, dtype=int)
        if len(boundary_idx) > 0 and len(int_pts_idx) > 0:
            int_tree = cKDTree(pts[int_pts_idx])
            for i in boundary_idx:
                _, j_local = int_tree.query(pts[i], k=1)
                nearest_int[i] = int_pts_idx[j_local]

        return {
            "pts": pts,
            "n": n,
            "dimension": dimension,
            "socp_data": socp_data,
            "D_lap": D_lap,
            "D_grad_central": D_grad_central,
            "per_axis_upwind": per_axis_upwind,
            "boundary_idx": boundary_idx,
            "is_dirichlet": is_dirichlet,
            "nearest_int": nearest_int,
        }

    # ---- A_adv assembly -----------------------------------------------

    def _build_A_adv(self, alpha: np.ndarray, static: dict) -> csr_matrix:
        """Assemble the advection operator A_adv such that A_adv @ u ≈ α·∇u."""
        if self.discretisation == "central":
            n = static["n"]
            A = csr_matrix((n, n))
            for d in range(static["dimension"]):
                A = A + diags(alpha[:, d]) @ static["D_grad_central"][d]
            return A
        if self.discretisation == "upwind_per_axis":
            n = static["n"]
            A = csr_matrix((n, n))
            for d in range(static["dimension"]):
                Dpos, Dneg = static["per_axis_upwind"][d]
                pos_mask = (alpha[:, d] > 0).astype(float)
                D_sel = diags(pos_mask) @ Dpos + diags(1.0 - pos_mask) @ Dneg
                A = A + diags(alpha[:, d]) @ D_sel
            return A
        # upwind_projection
        return _build_upwind_projection(alpha, static["pts"], static["socp_data"], static["n"])

    # ---- One backward step --------------------------------------------

    def _howard_step(
        self,
        u_next: np.ndarray,
        m_n: np.ndarray,
        t_idx: int,
        volatility: float | np.ndarray,
        dt: float,
        static: dict,
        alpha_init: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One backward step: U_n and the last control."""
        n = static["n"]
        dimension = static["dimension"]
        pts = static["pts"]
        D_lap = static["D_lap"]
        boundary_idx = static["boundary_idx"]
        is_dirichlet = static["is_dirichlet"]
        nearest_int = static["nearest_int"]

        # The first control: the last one of the step before, or the one of u_next's central gradient. guarded_fan
        # starts from its exact policy at u_next.
        guarded = self.discretisation == "guarded_fan"
        if guarded:
            policy = cone_policy(u_next, static["sectors"], self.control_cost)
            alpha = policy.control
        elif alpha_init is not None:
            alpha = alpha_init.copy()
        else:
            p = np.zeros((n, dimension))
            for d in range(dimension):
                p[:, d] = static["D_grad_central"][d] @ u_next
            alpha = self._alpha_star(t_idx=t_idx, x=coordinate_tuple(pts, dimension), p=p, m=m_n)

        rc_t = self._running_cost(t_idx=t_idx) if self._running_cost is not None else None
        u_new = u_next.copy()

        # The provider's boundary rows, the same in every iteration of this step; None: the rows written below.
        if guarded:
            # The scheme's boundary rows are a Dirichlet point's value row and a reflecting point's value-copy row; the
            # provider's closure refuses what it cannot close, on the BC whose rows are read next, and a BC whose
            # reflecting faces or value-copy points are not the ones its operator was built with.
            self.stencil_provider._positive_qp_fan_closure()
            bc_rows = self.stencil_provider._positive_qp_fan_bc_rows(t_idx)
        else:
            bc_rows = self.stencil_provider._value_form_bc_rows(t_idx) if self.use_provider_bc_rows else None
        if isinstance(volatility, np.ndarray):
            diffusion_operator = diags(diffusion_from_volatility(volatility, kind="field")) @ D_lap
        else:
            diffusion_operator = diffusion_from_volatility(volatility) * D_lap

        for _iteration in range(self.max_iter):  # its number goes into the refusal below
            A_adv = policy.advection(n) if guarded else self._build_A_adv(alpha, static)
            A = eye(n, format="csr") / dt - A_adv - diffusion_operator

            # The right-hand side: u_next/dt + L(alpha) + running_cost, with L(alpha) = |alpha|²/2 where no Lagrangian
            # is given.
            if self._control_lagrangian is not None:
                L_alpha = self._control_lagrangian(alpha=alpha)
            else:
                L_alpha = 0.5 * np.sum(alpha * alpha, axis=1)
            b = u_next / dt + L_alpha
            if rc_t is not None:
                b = b + rc_t

            # Apply BC rows in-place on A.
            A_lil = A.tolil()
            if bc_rows is not None:
                # The rows that the Newton path writes too: a Dirichlet value, or the normal derivative's stencil.
                for i, (row, target) in bc_rows.items():
                    A_lil[i, :] = row
                    b[i] = target
                # A point of boundary_idx that the provider gives no row to is an interior point whose stencil could not
                # be built, or a wall point under the provider's ghost nodes. Its bare row A[i, i] = 1/dt would freeze
                # the value there.
                uncovered = [int(i) for i in boundary_idx if i not in bc_rows]
                if uncovered:
                    raise RuntimeError(
                        f"HJBHowardSolver (use_provider_bc_rows=True): "
                        f"{len(uncovered)} point(s) in boundary_idx have no SOCP stencil "
                        f"and no provider BC row (first few indices: {uncovered[:8]}). "
                        "A bare A[i,i]=1/dt row would silently freeze those nodes. "
                        "Howard has no Wendland-Taylor fallback; ensure the SOCP solve "
                        "succeeds for all interior points (Issue #1254)."
                    )
            else:
                # For homogeneous no-flux walls only: the value of the nearest interior point. A Dirichlet point of a
                # mixed condition takes 0, whatever its value, and a uniform Dirichlet condition is not seen (#2625).
                for i in boundary_idx:
                    A_lil[i, :] = 0
                    if is_dirichlet[i]:
                        A_lil[i, i] = 1.0
                        b[i] = 0.0
                    else:
                        A_lil[i, i] = -1.0
                        A_lil[i, int(nearest_int[i])] = 1.0
                        b[i] = 0.0

            u_new = spsolve(A_lil.tocsr(), b)
            if not np.all(np.isfinite(u_new)):
                # Going on from u_next would return a finite field that solves another problem. One way to get here is a
                # control that the iteration does not contract, such as one cubic in p: L(alpha) overflows.
                _bad = int(np.count_nonzero(~np.isfinite(u_new)))
                raise RuntimeError(
                    f"HJBHowardSolver: policy evaluation returned {_bad} non-finite value(s) of "
                    f"{u_new.size} at time index {t_idx}, Howard iteration {_iteration}. The linear solve "
                    f"did not produce a value function, and continuing would substitute the "
                    f"previous timestep and return a finite field that answers a different "
                    f"problem. Check the Hamiltonian's decomposition (inner_solver='howard' "
                    f"assumes a quadratic control cost) and the stencil conditioning; "
                    + ("stencil=JointSOCP() with inner_solver='newton'" if guarded else "inner_solver='newton'")
                    + " needs no decomposition. (Issue #2072)"
                )

            # Policy update.
            if guarded:
                policy = cone_policy(u_new, static["sectors"], self.control_cost)
                alpha_new = policy.control
            else:
                p_new = np.zeros((n, dimension))
                for d in range(dimension):
                    p_new[:, d] = static["D_grad_central"][d] @ u_new
                alpha_new = self._alpha_star(t_idx=t_idx, x=coordinate_tuple(pts, dimension), p=p_new, m=m_n)

            # Convergence on policy.
            denom = max(float(np.linalg.norm(alpha, ord=np.inf)), 1e-10)
            rel = float(np.linalg.norm(alpha_new - alpha, ord=np.inf)) / denom
            alpha = alpha_new
            if rel < self.tol:
                break
        else:
            # The policy did not settle within the budget, so the value is not the policy-iteration fixed point (#2644).
            report_inner_solve_failure(
                InnerSolveFailure(
                    t_idx=int(t_idx),
                    residual=rel,
                    tolerance=self.tol,
                    steps=self.max_iter,
                    reason="Howard policy iteration budget exhausted",
                    measure="the relative change of the last policy update, in the max norm",
                ),
                policy=self.on_inner_failure,
                record=self._inner_solve_failures,
                solver="HJBHowardSolver",
            )

        return u_new, alpha

    def inner_solve_failures(self) -> tuple[InnerSolveFailure, ...] | None:
        """The time steps of the latest ``solve_hjb_system`` whose policy iteration exhausted ``max_iter`` (#2644)."""
        return None if self._inner_solve_failures is None else tuple(self._inner_solve_failures)

    # ---- Public solve --------------------------------------------------

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None,
        U_terminal: np.ndarray,
        cross_density=None,
        *,
        volatility: float | np.ndarray | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """Solve the HJB equation backward in time, each step by policy iteration.

        Parameters
        ----------
        M_density : np.ndarray | None
            The density at every time level, shape `(Nt+1, n)`. The step to level n reads row n + 1, and only as the
            ``m`` of ``alpha_star(t_idx, x, p, m)``. When None, ``alpha_star`` receives ``m = 0``, which is no MFG
            coupling only for an ``alpha_star`` that does not depend on ``m``. Under ``"guarded_fan"``, which has no
            ``alpha_star``, it is not read: a coupling reaches that solve through ``running_cost``.
        U_terminal : np.ndarray
            Terminal condition `U(T, x)`, shape `(n,)`.
        volatility, volatility_kind, source_term
            Refused when not None. Both have one owner elsewhere: the volatility is a
            constructor argument, and a source reaches this solver through the constructor's
            `running_cost`, which
            `HJBGFDMSolver(..., inner_solver="howard").solve_hjb_system(..., source_term=...)`
            fills with the sign conversion that slot needs.

        Returns
        -------
        np.ndarray
            Value function `U(t, x)`, shape `(Nt+1, n)`. `U[Nt] == U_terminal`.
        """
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        # Named in the signature so that another population's density is refused: nothing here would read it.
        if cross_density is not None:
            raise NotImplementedError(
                "HJBHowardSolver does not support multi-population cross-density coupling "
                "(Issue #1071). Use HJBFDMSolver for multi-population MFG."
            )
        if source_term is not None:
            raise NotImplementedError(
                "HJBHowardSolver.solve_hjb_system does not accept source_term: a source enters "
                "through the constructor's running_cost, at the sign that slot needs. Use "
                "HJBGFDMSolver(..., inner_solver='howard').solve_hjb_system(..., source_term=...), which "
                "does that conversion (Issue #1991)."
            )
        if volatility is not None or volatility_kind is not None:
            raise NotImplementedError(
                "HJBHowardSolver.solve_hjb_system does not accept volatility: pass it to "
                "HJBHowardSolver(volatility=...), which owns it (Issue #1991)."
            )
        if self._static is None:
            self._static = self._build_static()
        static = self._static
        n = static["n"]

        Nt = int(self.problem.Nt)
        T_final = float(self.problem.T)
        dt = T_final / Nt

        # The override, or the volatility the stencil provider gives: the problem's, a scalar or one value per point.
        # After a solve of the provider's own with an override, it gives that override instead: an array's mean,
        # or a callable's value at the domain's centre.
        source = (
            self._volatility_override
            if self._volatility_override is not None
            else self.stencil_provider._get_volatility_value(None)
        )
        if np.isscalar(source):
            sigma = float(source)
        else:
            sigma = np.asarray(source, dtype=float)
            if sigma.ndim == 0:
                sigma = float(sigma)
            elif sigma.shape != (n,):
                raise ValueError(
                    "HJBHowardSolver volatility must be a scalar or a row-wise "
                    f"field with shape ({n},), got {sigma.shape}."
                )

        U = np.zeros((Nt + 1, n))
        U[Nt] = U_terminal.copy()

        alpha_carry: np.ndarray | None = None
        self._inner_solve_failures = []
        for nt in range(Nt - 1, -1, -1):
            m_n = np.asarray(density_the_hjb_step_reads(M_density, nt)) if M_density is not None else np.zeros(n)
            U[nt], alpha_carry = self._howard_step(U[nt + 1], m_n, nt, sigma, dt, static, alpha_carry)

        return U


__all__ = ["HJBHowardSolver", "AlphaStarFn", "RunningCostFn", "ControlLagrangianFn"]
