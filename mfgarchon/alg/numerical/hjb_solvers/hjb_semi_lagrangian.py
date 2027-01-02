#!/usr/bin/env python3
"""
Semi-Lagrangian solver for the HJB equation of a mean field game.

It solves, backward from u(T, x) = g(x),

    -∂u/∂t + H(x, ∇u, m) - σ²/2 Δu = 0    in [0, T) × Ω.

The default step from t_{n+1} to t_n splits the equation. The advection step takes p = ∇u^{n+1}(x) and m = m^{n+1}(x)
and computes

    u*(x) = u^{n+1}(x - Δt ∂_pH) + Δt (p·∂_pH - H),

with u^{n+1} interpolated at the foot x - Δt ∂_pH, and an implicit diffusion step takes u* to u^n.
The velocity -∂_pH and its cost, and the scheme of the diffusion, are parts of ``step`` that a caller can replace
(`SemiLagrangianStep`). ``diffusion_method`` selects other steps, and a non-smooth Hamiltonian takes its own.
"""

from __future__ import annotations

import logging
import warnings
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from mfgarchon.alg.numerical.hjb_solvers.h_eval import eval_dH_dp_batch, eval_H_batch
from mfgarchon.geometry.boundary.bc_utils import per_axis_diffusion_types, per_axis_operations
from mfgarchon.geometry.boundary.conditions import wrapped_axes
from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.geometry.grids.tensor_grid import geometry_grid_axes, periodic_axis_spans
from mfgarchon.operators.differential.constructors import require_uniform_grid
from mfgarchon.types.callable_protocols import evaluate_solver_source, point_tuple
from mfgarchon.utils.mfg_logging import get_logger
from mfgarchon.utils.pde_coefficients import (
    check_adi_compatibility,
    resolve_volatility_override,
    why_the_drift_is_not_the_control_costs,
)

from .base_hjb import BaseHJBSolver, density_the_hjb_step_reads
from .hjb_sl_adi import adi_diffusion_step
from .hjb_sl_characteristics import (
    CarriedField,
    NodeGradientFoot,
    SemiLagrangianStep,
    carried_value,
    node_gradient,
    step_named,
)
from .hjb_sl_interpolation import sl_backend

if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry.boundary.conditions import BoundaryConditions

from mfgarchon.alg.base_solver import refuse_another_number_of_levels
from mfgarchon.utils.non_finite_read import refuse_a_non_finite_read

logger = get_logger(__name__)


_DIFFUSION_METHODS = ("adi", "stochastic", "canonical_cs", "none")


def _constant_volatility(problem: Any) -> float | np.ndarray:
    """The problem's volatility as this solver consumes it: a scalar, or a constant (d, d) tensor.

    A constant tensor is what the ADI step discretises, cross term included; the one route to it is
    ``MFGProblem(volatility=S, volatility_kind="tensor")``. A per-point field, a spatially varying tensor or a
    callable is refused: every site here reads one constant value.
    """
    volatility = problem.volatility
    if isinstance(volatility, (int, float)):
        return float(volatility)
    if isinstance(volatility, np.ndarray) and problem.volatility_kind == "tensor" and volatility.ndim == 2:
        return volatility
    what = (
        "a callable"
        if callable(volatility)
        else f"an array of shape {np.shape(volatility)} ({problem.volatility_kind})"
    )
    raise NotImplementedError(
        "HJBSemiLagrangianSolver reads one constant volatility -- a scalar, or a constant (d, d) tensor "
        f"(volatility_kind='tensor') -- and this problem's is {what} (#2376). Use a solver that reads "
        "a per-point volatility, such as the FDM scheme."
    )


def _axis_operations(bc, dimension: int, geometry=None) -> tuple[str, ...]:
    """The fold's geometric operation on each axis, read face by face.

    Through :func:`per_axis_operations`, which refuses an axis whose two faces disagree; a different
    operation on each axis, such as no-flux walls in x and periodic in y, is honoured axis by axis.
    ``geometry`` is the grid solved on, which the face owner reads a ``region`` placement against.
    """
    return per_axis_operations(bc, dimension, consumer="HJBSemiLagrangianSolver", geometry=geometry)


class HJBSemiLagrangianSolver(BaseHJBSolver):
    """
    Semi-Lagrangian solver for the HJB equation, in any dimension.

    Experimental: docs/user/numerical_methods.md has its known limits.

    A step evaluates u^{n+1} at the foot of each node's characteristic, by interpolation, and adds the running cost.
    It is first order in time (#3199). The default step takes its foot from the gradient of u^{n+1} at the node, so it
    is explicit in the control and not monotone in general, even with linear interpolation; a step whose foot crosses
    more than max(1, cfl_target) cells is cut into sub-steps (`NodeGradientFoot`).

    What it solves on:
    - a `CartesianGrid` with uniform spacing (`TensorProductGrid`); any other geometry is refused at construction. On
      a periodic axis the last node repeats the first.
    - no-flux walls, with a zero Neumann value, and periodic axes; any other condition is refused
    - a constant volatility: a scalar, or on the default path a (d, d) tensor
    """

    from mfgarchon.alg.base_solver import SchemeFamily

    _scheme_family = SchemeFamily.SL

    # The diffusion step has a zero-flux wall and no other, so another condition would be solved as no-flux: it is
    # refused. A periodic axis is the geometry's, not a type here.
    _SUPPORTED_BC_TYPES: frozenset = frozenset({BCType.NO_FLUX, BCType.NEUMANN})

    #: Whether a Neumann value g reaches every place this solver touches a wall. On no path does it: the fold of the
    #: feet, the gradient at a wall node and the diffusion step carry none, and no step writes a wall value. So a
    #: non-zero g is refused. Set this to True in the change that makes every path carry g.
    honors_inhomogeneous_neumann: bool = False
    _inhomogeneous_neumann_gap: str = (
        "The semi-Lagrangian HJB solver carries a Neumann value on no path: its walls are of slope zero (#1936). "
        "Passing g = 0 (no_flux_bc()) solves a different problem wherever the value matters."
    )

    def __init__(
        self,
        problem: MFGProblem,
        interpolation_method: str = "linear",
        *,
        step: str | SemiLagrangianStep = "lie",
        diffusion_method: str = "adi",
        tolerance: float = 1e-8,
        check_cfl: bool = True,
        gradient_clip_threshold: float | None = None,
        enable_gradient_monitoring: bool = True,
    ):
        """
        Read the problem's volatility and grid, and refuse what this solver would not honour.

        Args:
            problem: The problem. Its volatility is read here, once.
            interpolation_method: The interpolant of u at a foot. One that this dimension does not implement, or that
                the grid has too few points for, is refused.
                - 'linear': the default
                - 'cubic': in 1D the monotone cubic Hermite interpolant (PCHIP), which is C¹ and less accurate on
                  smooth data than a cubic spline; in nD a cubic spline, which can overshoot
                - 'quintic', 'slinear', 'nearest': nD only
            step: The step: 'lie', the default, or a `SemiLagrangianStep`, whose foot, sub-steps and diffusion scheme a
                caller can choose or write. The pair factory hands it to the FP half.
            diffusion_method: How the second-order term is taken. A name not listed here is refused. 'adi', 'stochastic' and
                'none' move by ``step.foot`` and cut a step as its ``cfl_target`` and ``max_substeps`` say. Only 'adi' runs
                ``step.diffusion``, and 'canonical_cs' runs no part of ``step``. A part that is not run is refused unless it
                is the default.
                - 'adi': the default. An implicit step after the advection step, axis by axis in nD
                - 'stochastic': the diffusion is carried by 2d feet per node, around x - dt ∂_pH. It runs linear
                  interpolation or PCHIP only, and warns where that is not what ``interpolation_method`` names
                - 'canonical_cs': the same feet around x + dt α, with α minimising the step's cost at each node,
                  within a box (``_solve_timestep_canonical_cs``). Slower. It requires a SeparableHamiltonian with a
                  QuadraticControlCost, and refuses any other when built. Its stability is proved for
                  interpolation_method='linear' only, and another is taken with a warning
                - 'none': no diffusion, whatever the problem's volatility
            tolerance: Stopping tolerance of the minimisation at each node, on the 'canonical_cs' and DPP paths; no
                other path reads it
            check_cfl: Whether to log a warning when a step's foot crosses more than one cell (default: True), CFL =
                max|dH/dp| * dt / dx on the foot velocity. Which steps are checked depends on the path; ``_foot_cfl``
                lists them.
            gradient_clip_threshold: If given, ∇u is clipped to this size before the foot and H read it: by value in
                1D, by rescaling the vector in nD. Where it acts, the equation solved is no longer the problem's.
                Default None: no clipping.
            enable_gradient_monitoring: Whether to record where clipping occurs, for the summary logged after a solve
                (default: True).
        """
        super().__init__(problem)
        grid = require_uniform_grid(problem.geometry, "HJBSemiLagrangianSolver")
        # The interpolation at the characteristics' feet and the diffusion sweeps all take the last node of a periodic
        # axis as node 0 again. On an axis where it is a node of its own the solve would return a wrong value function
        # with no error.
        for axis, (n, span) in enumerate(
            zip(problem.geometry.get_grid_shape(), periodic_axis_spans(problem.geometry), strict=True)
        ):
            if span == n:
                raise NotImplementedError(
                    f"HJBSemiLagrangianSolver: axis {axis} of this {type(problem.geometry).__name__} is periodic and its "
                    f"last node, of {n}, is distinct from node 0 (the endpoint-exclusive layout), and this solver takes "
                    f"the last node as a repeat of node 0. Use a grid of {n + 1} nodes on axis {axis} whose last one "
                    "repeats node 0, as TensorProductGrid's default does, or HJBFDMSolver, which reads both layouts "
                    "(#2910)."
                )
        self.hjb_method_name = "Semi-Lagrangian"

        if diffusion_method not in _DIFFUSION_METHODS:
            raise ValueError(f"diffusion_method must be one of {_DIFFUSION_METHODS}, got {diffusion_method!r} (#3203)")
        self.interpolation_method = interpolation_method
        self.diffusion_method = diffusion_method
        self.step = step_named(step)
        self._refuse_a_part_that_is_not_run()
        self.tolerance = tolerance
        self.check_cfl = check_cfl
        self._warned_of: set[str] = set()  # what this solver has warned of, each once

        self.gradient_clip_threshold = gradient_clip_threshold
        self.enable_gradient_monitoring = enable_gradient_monitoring

        if diffusion_method == "canonical_cs" and interpolation_method != "linear":
            warnings.warn(
                f"diffusion_method='canonical_cs' with interpolation_method={interpolation_method!r}: the scheme is proved "
                "stable for linear interpolation, which is monotone (Carlini and Silva 2015). A cubic or a quintic can "
                "overshoot, and the solve can blow up on it.",
                UserWarning,
                stacklevel=2,
            )
        # Its objective writes out the quadratic running cost `0.5*lambda*|alpha|^2` from the control cost's lambda_,
        # which is the Hamiltonian's only for one as the library ships it: a subclass that redefines H would get the
        # cost's answer with no error. A problem with no Hamiltonian builds, and raises in the solve.
        if self.diffusion_method == "canonical_cs":
            hamiltonian = self.problem.hamiltonian_class
            why = None if hamiltonian is None else why_the_drift_is_not_the_control_costs(hamiltonian)
            if why is not None:
                raise NotImplementedError(
                    f"HJBSemiLagrangianSolver(diffusion_method='canonical_cs'), run on a {self.problem.dimension}-D "
                    f"problem: its objective hand-codes the quadratic running cost 0.5*lambda*|alpha|^2 from the "
                    f"control cost's lambda_, which is known to be the Hamiltonian's only for a SeparableHamiltonian or "
                    f"QuadraticMFGHamiltonian and a QuadraticControlCost as the library ships them, and this problem's "
                    f"{type(hamiltonian).__name__} is not ({why}) (#2901, #2914, #2866). Use HJBFDMSolver, or, where "
                    f"the Hamiltonian's is_smooth() is True, diffusion_method='adi' or 'stochastic', which read dH/dp."
                )
        # Under the library's foot a non-smooth separable Hamiltonian is solved on the DPP path (`_use_dpp`), which reads
        # the Lagrangian the derivation builds on its control cost, potential and coupling. The cost stands for the
        # Hamiltonian only as the library ships both, so the derivation builds none for one whose cost is not as shipped,
        # and that Hamiltonian is refused here.
        from mfgarchon.core.hamiltonian import SeparableHamiltonian, why_the_cost_is_not_the_hamiltonians

        hamiltonian = self.problem.hamiltonian_class
        why = (
            why_the_cost_is_not_the_hamiltonians(hamiltonian)
            if self.step.takes_the_nodes_gradient
            and isinstance(hamiltonian, SeparableHamiltonian)
            and not hamiltonian.is_smooth()
            else None
        )
        if why is not None:
            raise NotImplementedError(
                f"HJBSemiLagrangianSolver, run on a {self.problem.dimension}-D problem with a non-smooth "
                f"{type(hamiltonian).__name__}: it solves a non-smooth separable Hamiltonian on its DPP path, which "
                f"reads a Lagrangian built on the control cost, and that cost is known to describe the Hamiltonian only "
                f"for a SeparableHamiltonian or QuadraticMFGHamiltonian and a cost as the library ships them; this "
                f"problem's is not ({why}) (#2901). Use HJBFDMSolver, which reads the Hamiltonian's own __call__ and dp, or "
                f"step=SemiLagrangianStep(foot=...) with a foot of your own."
            )

        self._reset_gradient_stats()

        self.dimension = self._detect_dimension()

        # The one read of the problem's volatility: a scalar, or a constant (d, d) tensor. A per-point field or a
        # callable is refused here rather than averaged.
        self._volatility = _constant_volatility(problem)

        if self.dimension == 1:
            axes = geometry_grid_axes(problem.geometry)
            if axes is None:
                raise ValueError(
                    f"HJB semi-Lagrangian (1D): the problem's geometry ({type(problem.geometry).__name__}) has no "
                    "tensor grid to solve on (#2756)."
                )
            self.x_grid = axes[0]
            self.dt = problem.dt
            self.dx = problem.geometry.get_grid_spacing()[0]
            self.grid = None  # the 1D paths read x_grid and dx
        else:
            self.grid = grid
            self.dt = problem.dt
            self.dx = np.array(self.grid.get_grid_spacing())
            self.x_grid = None

            adi_ok, adi_msg = check_adi_compatibility(self._volatility)
            if not adi_ok:
                logger.warning(
                    f"Diffusion tensor not ADI-compatible: {adi_msg}. "
                    f"ADI scheme may be inaccurate. Consider using more timesteps "
                    f"or implementing Craig-Sneyd scheme for mixed derivatives."
                )
            else:
                logger.info(f"ADI diffusion enabled for nD solve: {adi_msg}")

        self._axes = (self.x_grid,) if self.dimension == 1 else tuple(self.grid.coordinates)
        self._grid_shape = tuple(len(axis) for axis in self._axes)
        self._nodes = np.stack([x.ravel() for x in np.meshgrid(*self._axes, indexing="ij")], axis=1)  # one row per node

        # After the branches above: the methods honoured and the fewest points per axis depend on the dimension and the
        # grid.
        self._validate_interpolation_method()
        self._disclose_monotone_override()

        # A condition this solver would solve as no-flux is refused here. A BC that is still None is resolved later, and
        # each step reads it again.
        self._validate_bc_support(self.get_boundary_conditions())

        # The fold and the diffusion take one geometric operation per axis. An axis whose two faces disagree is refused,
        # here and at every point of use, because the BC can be unset here and set later.
        _axis_operations(self.get_boundary_conditions(), self.dimension, self.problem.geometry)

    def _refuse_a_part_that_is_not_run(self) -> None:
        """Refuse a part of ``step`` that ``diffusion_method`` would not run, unless it is the default's."""
        if self.diffusion_method == "adi":
            return
        default = SemiLagrangianStep()
        parts = ("foot", "diffusion") if self.diffusion_method == "canonical_cs" else ("diffusion",)
        for part in parts:
            if getattr(self.step, part) != getattr(default, part):
                raise ValueError(
                    f"HJBSemiLagrangianSolver: diffusion_method={self.diffusion_method!r} does not run the step's {part}, "
                    f"and step.{part}={getattr(self.step, part)!r} was given. Take diffusion_method='adi', the default."
                )

    def _validate_interpolation_method(self) -> None:
        """Refuse an ``interpolation_method`` this solver would not run as named.

        - One that this dimension does not implement: the 1D path would return the linear value.
        - One the grid has too few points for: in nD the interpolant raises; in 1D PCHIP on two points is linear.
        """
        from mfgarchon.alg.numerical.hjb_solvers.hjb_sl_interpolation import (
            MIN_POINTS_PER_AXIS_ND,
            honoured_methods,
            min_points_per_axis,
        )

        method = self.interpolation_method
        allowed = honoured_methods(self.dimension)
        if method not in allowed:
            extra = (
                " It is honoured in higher dimensions but not at dimension 1, where this solver "
                f"implements only {sorted(honoured_methods(1))}."
                if method in MIN_POINTS_PER_AXIS_ND
                else ""
            )
            raise ValueError(
                f"HJBSemiLagrangianSolver: interpolation_method={method!r} is not honoured at "
                f"dimension {self.dimension}. Honoured here: {sorted(allowed)}.{extra}"
            )

        need = min_points_per_axis(method, self.dimension)
        shape = self._grid_shape
        short = [(ax, n) for ax, n in enumerate(shape) if n < need]
        if short:
            ax, n = short[0]
            consequence = "The interpolant raises on fewer." if self.dimension > 1 else "On fewer it is the linear one."
            raise ValueError(
                f"HJBSemiLagrangianSolver: interpolation_method={method!r} needs at least {need} "
                f"points per axis at dimension {self.dimension}, but axis {ax} has {n} "
                f"(grid shape {shape}). {consequence} Refine the grid on axis {ax}, or choose a "
                "method the grid supports."
            )

    def _disclose_monotone_override(self) -> None:
        """Warn when ``diffusion_method="stochastic"`` will not run the interpolant that was asked for, or runs PCHIP.

        That path averages u over feet and needs an interpolant that keeps the data's monotonicity, since a cubic
        spline can overshoot and blow up on it. So `sl_backend` gives it PCHIP for 'cubic' and 'quintic' and linear
        for every other method. Carlini & Silva's analysis takes linear interpolation, so PCHIP is warned about in
        1D too, where 'cubic' is PCHIP on every path.
        """
        if self.diffusion_method != "stochastic":
            return

        runs = sl_backend(self.interpolation_method, self.dimension, monotone_required=True)
        would_run = sl_backend(self.interpolation_method, self.dimension, monotone_required=False)
        if runs == would_run == "linear":  # linear was asked for, and linear runs
            return

        if runs != "linear":
            detail = (
                "Cubic/quintic can violate the monotone-scheme requirement of Barles-Souganidis "
                "and produce exponential blow-up on stiff problems. This path "
                "runs `PchipInterpolator` (monotonic Hermite), which is more stable than "
                "`CubicSpline` but still outside the formal proof."
            )
        else:
            detail = (
                f"This path runs {runs!r} instead of {would_run!r}, which IS covered by the proof "
                "but is not the interpolant you selected."
            )

        warnings.warn(
            f"diffusion_method='stochastic' with interpolation_method="
            f"'{self.interpolation_method}' is NOT covered by the Carlini-Silva 2014 stability "
            f"proof, which requires monotone (Q1/linear) interpolation. {detail} "
            "Recommended: interpolation_method='linear'.",
            UserWarning,
            stacklevel=3,
        )

    def _reset_gradient_stats(self):
        """Clear the clipping record, for a new solve."""
        self.gradient_stats = {
            "count": 0,  # points clipped, over every gradient read; the CFL measurement's reads count here only
            "max_gradient": 0.0,  # the largest |∇u| read, clipped or not
            "locations": [],  # [{t_idx, spatial_idx, gradient_value, density_value}], the first of them
            "by_timestep": {},  # {t_idx: points clipped}
        }

    def _log_gradient_clipping_summary(self):
        """Log what was clipped in a solve."""
        if self.gradient_stats["count"] == 0:
            if self.gradient_clip_threshold is not None:
                logger.info(
                    f"No gradient clipping required - all gradients remained below threshold "
                    f"({self.gradient_clip_threshold:.2e}). Max gradient: {self.gradient_stats['max_gradient']:.2e}"
                )
            return

        logger.warning("=" * 60)
        logger.warning("GRADIENT CLIPPING SUMMARY (Issue #583)")
        logger.warning("=" * 60)
        logger.warning(f"Total clipped points: {self.gradient_stats['count']}")
        logger.warning(f"Max gradient encountered: {self.gradient_stats['max_gradient']:.2e}")
        logger.warning(f"Clip threshold: {self.gradient_clip_threshold:.2e}")

        if self.gradient_stats["by_timestep"]:
            logger.warning("\nClipping by timestep (first 10):")
            sorted_timesteps = sorted(self.gradient_stats["by_timestep"].keys())[:10]
            for t_idx in sorted_timesteps:
                count = self.gradient_stats["by_timestep"][t_idx]
                logger.warning(f"  t={t_idx}: {count} points clipped")

            if len(self.gradient_stats["by_timestep"]) > 10:
                logger.warning(f"  ... and {len(self.gradient_stats['by_timestep']) - 10} more timesteps")

        if self.gradient_stats["locations"] and self.enable_gradient_monitoring:
            logger.warning("\nFirst few clipping locations:")
            for loc in self.gradient_stats["locations"][:5]:
                density_str = f"{loc['density_value']:.2e}" if loc["density_value"] is not None else "N/A"
                logger.warning(
                    f"  t={loc['t_idx']}, x_idx={loc['spatial_idx']}, "
                    f"||∇U||={loc['gradient_value']:.2e}, "
                    f"m={density_str}"
                )

            if len(self.gradient_stats["locations"]) > 5:
                logger.warning(f"  ... and {len(self.gradient_stats['locations']) - 5} more locations")

        logger.warning("=" * 60)
        logger.warning("Gradient clipping is a SAFETY NET, not a solution.")

    def _clip_gradient_with_monitoring(
        self, grad_u: np.ndarray, t_idx: int | None, m_density: np.ndarray
    ) -> np.ndarray:
        """``grad_u``, one row per node, each rescaled to ``gradient_clip_threshold`` where it is longer. Where it acted is
        recorded, by time step where ``t_idx`` is given."""
        if self.gradient_clip_threshold is None:
            return grad_u

        size = np.sqrt(np.sum(grad_u**2, axis=1))
        stats = self.gradient_stats
        stats["max_gradient"] = max(stats["max_gradient"], float(np.max(size)))
        clipped = np.flatnonzero(size > self.gradient_clip_threshold)
        if clipped.size == 0:
            return grad_u
        stats["count"] += len(clipped)

        if t_idx is not None and self.enable_gradient_monitoring:
            stats["by_timestep"][t_idx] = stats["by_timestep"].get(t_idx, 0) + len(clipped)
            if len(stats["locations"]) < 100:
                for node in clipped[:10]:
                    index = tuple(int(i) for i in np.unravel_index(node, self._grid_shape))
                    stats["locations"].append(
                        {
                            "t_idx": int(t_idx),
                            "spatial_idx": index[0] if self.dimension == 1 else index,
                            "gradient_value": float(size[node]),
                            "density_value": float(m_density[node]),
                        }
                    )
            get_logger(__name__).warning(
                f"Gradient clipped at t={t_idx}: {len(clipped)} points, max |grad u| = {np.max(size):.2e}, "
                f"first at x = {self._nodes[clipped[:5]].tolist()}"
            )

        grad_u = grad_u.copy()
        grad_u[clipped] *= self.gradient_clip_threshold / size[clipped, None]
        return grad_u

    def _compute_gradient(
        self,
        u_values: np.ndarray,
        m_density: np.ndarray,
        t_idx: int | None = None,
        *,
        time: float,
    ) -> np.ndarray:
        """
        The gradient ∇u that the foot's velocity and the value update read, one row per node.

        ``reflected_value_gradient`` computes it, for the FP half's drift too: central differences, wrapped on a
        periodic axis, and at a wall node the second-order one-sided difference of U, or 0 where staying at the wall is
        better than the control it gives. It is clipped where ``gradient_clip_threshold`` is set.

        Args:
            u_values: Value function, of the grid's shape
            t_idx: The step's index, for the clipping record
            m_density: The density at the nodes, a flat array. H is evaluated with it, in the comparison at a wall, and the
                clipping record holds it
            time: The step's time, at which H is evaluated and the operator's ghost cells read a time-dependent boundary
                value. On a non-periodic axis the wall values that those reads give are discarded.
        """

        problem = self.problem
        grad_u = node_gradient(problem.geometry, problem.hamiltonian_class, self._nodes, u_values, m_density, time)
        return self._clip_gradient_with_monitoring(grad_u, t_idx, m_density)

    def _on_grid(self, values: np.ndarray) -> np.ndarray:
        """``values`` in the grid's shape. The steps take a flat array of the grid's nodes too. No other shape is made to fit:
        a transposed field would."""
        return values.reshape(self._grid_shape) if values.ndim == 1 else values

    def solve_hjb_system(
        self,
        M_density: np.ndarray | None = None,
        U_terminal: np.ndarray | None = None,
        U_coupling_prev: np.ndarray | None = None,
        volatility: float | np.ndarray | None = None,
        source_term: Callable | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solve the HJB equation backward from ``U_terminal``.

        The equation is

            -∂u/∂t + H(x, ∇u, m) - σ²/2 Δu = S,    S = 0 without a ``source_term``.

        Step n takes u^{n+1} to u^n, reads the density at n + 1 and evaluates H at t_n. Its sub-steps keep that
        density and that time.

        Args:
            M_density: Density, shape (Nt + 1, *grid_shape)
            U_terminal: Terminal value u(T, x), shape grid_shape
            U_coupling_prev: Previous coupling iterate, shape (Nt + 1, *grid_shape). Required, but no step reads its
                values.
            volatility: Optional volatility override. Honoured only when it equals the volatility read at
                construction; any other value is refused.
            source_term: S(t, x), on the operator-splitting path; any other path refuses it
            volatility_kind: "field" or "tensor" for an array volatility

        Returns:
            u, shape (Nt + 1, *grid_shape)

        Raises:
            ValueError: If a step's result is not finite, or needs more sub-steps than the foot's ``max_substeps``
        """
        # The solution's row handed at the door, its terminal value or its initial density, is read before any work and
        # refused here if it is not finite; every other array is judged by the step that reads it.
        refuse_a_non_finite_read(
            f"{type(self).__name__}.solve_hjb_system",
            "its door",
            {"U_terminal": U_terminal},
        )
        # Ahead of the first gradient: a BC given late, through the components' boundary_conditions, would otherwise
        # meet `value_gradient`'s refusal, whose message is about an axis and not about which BC this solver can honour.
        _axis_operations(self.get_boundary_conditions(), self.dimension, self.problem.geometry)

        # The volatility was read at construction, and the splitting and its diffusion solves take that one. Another one
        # is refused, since HJB would then solve with one diffusion and FP with another. An override equal to it by
        # value and kind changes nothing.
        if volatility is not None or volatility_kind is not None:
            volatility, volatility_kind = resolve_volatility_override(
                volatility, volatility_kind, problem=self.problem, consumer="HJBSemiLagrangianSolver.solve_hjb_system"
            )
            constructed_is_tensor = isinstance(self._volatility, np.ndarray)
            same = (
                np.array_equal(volatility, self._volatility)
                if constructed_is_tensor
                else not callable(volatility) and np.ndim(volatility) == 0 and float(volatility) == self._volatility
            )
            if not same or (volatility_kind == "tensor") != constructed_is_tensor:
                raise NotImplementedError(
                    "HJBSemiLagrangianSolver cannot honor a volatility that differs from the "
                    "problem's volatility: it threads the problem's volatility, read once at construction, "
                    "through several sites (Issue #1316). A spatially-varying or mismatched field would "
                    "make HJB solve a different diffusion than FP, breaking the Picard fixed point. "
                    "Use HJBGFDMSolver (which consumes a volatility field), or build the problem with that "
                    "volatility."
                )

        # Only the operator-splitting path has a step for a source to enter. Where the forcing enters the other three
        # has not been derived, and a manufactured source in the wrong place would make a convergence study measure
        # another equation and still converge.
        if source_term is not None:
            unsupported = (
                "canonical_cs"
                if self.diffusion_method == "canonical_cs"
                else "the L-based DPP path"
                if self._use_dpp
                else "stochastic"
                if self.diffusion_method == "stochastic"
                else None
            )
            if unsupported is not None:
                raise NotImplementedError(
                    f"HJBSemiLagrangianSolver: source_term is threaded through the operator-"
                    f"splitting path only, and this solver is configured for {unsupported}, which "
                    f"replaces that path rather than adding to it (Issue #2198). Where the forcing "
                    f"enters an implicit-alpha* fixed point or a sampled characteristic has not "
                    f"been derived or measured here, and a manufactured source in the wrong place "
                    f"verifies a different equation while still converging. Use "
                    f"diffusion_method='adi' (the default, and the splitting path) for an MMS study, or "
                    f"extend this solver with the derivation and an order measurement."
                )

        if M_density is None:
            raise ValueError("M_density is required")
        if U_terminal is None:
            raise ValueError("U_terminal is required")
        if U_coupling_prev is None:
            raise ValueError("U_coupling_prev is required")

        # MFGProblem requires a Hamiltonian, so this meets only one removed later.
        if self.problem.hamiltonian_class is None:
            raise ValueError(
                "HJBSemiLagrangianSolver: problem.hamiltonian_class is None. Specify a Hamiltonian "
                "explicitly, e.g. MFGComponents(hamiltonian=SeparableHamiltonian(...)). The solver "
                "will not silently substitute the LQ default H=0.5*|p|^2 (Issue #1071, fail-fast)."
            )

        # The forcing of ``-u_t + H(x, m, grad u) - tr(D . Hess u) = S``, the convention of
        # `mfgarchon.utils.manufactured` and of the other HJB solvers. It enters as a rate, times the length of the
        # sub-step, at the time the sub-step starts from: (n + 1) * dt, decreasing by each sub-step. The points are the
        # geometry's, as (N, d), so that one manufactured source runs on every solver.
        source_points = self.problem.geometry.get_spatial_grid() if source_term is not None else None

        self._reset_gradient_stats()

        refuse_another_number_of_levels(self, "M_density", M_density, self.problem.Nt)
        shape = M_density.shape
        Nt_points = shape[0]  # Nt + 1
        grid_shape = shape[1:]

        U_solution = np.zeros((Nt_points, *grid_shape))

        U_solution[-1] = U_terminal

        total_points = np.prod(grid_shape)
        if logger.isEnabledFor(logging.INFO):
            logger.info(
                f"Starting semi-Lagrangian HJB solve: {Nt_points} time points, {total_points} spatial points ({grid_shape})"
            )
            if self.gradient_clip_threshold is not None:
                logger.info(f"Gradient clipping enabled: threshold = {self.gradient_clip_threshold:.2e}")

        total_substeps_used = 0
        for n in range(Nt_points - 2, -1, -1):
            m_step = density_the_hjb_step_reads(M_density, n)

            # The CFL number is measured on the velocity that the foot moves at and not on the gradient, which is that
            # velocity only at lambda = 1.
            n_substeps = 1
            if self.substeps_characteristics:
                cfl = self._foot_cfl(self._carried(U_solution[n + 1], m_step, n, self.dt))
                n_substeps = self.step.foot.substeps(cfl)
                logger.debug(f"Time step {n}/{Nt_points - 2}: CFL={cfl:.2f}, {n_substeps} sub-steps")
            total_substeps_used += n_substeps

            dt = self.dt / n_substeps
            U_current = U_solution[n + 1]
            for substep in range(n_substeps):
                U_current = self._step(U_current, m_step, n, dt)
                if source_term is not None:
                    # The time the sub-step starts from, decreasing from the later endpoint
                    U_current = U_current + dt * self._source_increment(
                        source_term, source_points, (n + 1) * self.dt - substep * dt, grid_shape, n
                    )
                if not np.all(np.isfinite(U_current)):
                    part = f", substep {substep + 1}/{n_substeps}" if n_substeps > 1 else ""
                    error_msg = (
                        f"Semi-Lagrangian solver failed at time step {n}/{Nt_points - 2}{part} with NaN/Inf values. "
                        "Possible causes:\n"
                        "  1. The foot crosses too many cells (a larger Nt, or a NodeGradientFoot with a cfl_target)\n"
                        "  2. Grid too coarse for solution features\n"
                        "  3. Hamiltonian evaluation issues\n"
                        "  4. Interpolation errors near boundaries"
                    )
                    logger.error(error_msg)
                    raise ValueError(error_msg)
            U_solution[n] = U_current

        if logger.isEnabledFor(logging.INFO):
            final_residual = np.linalg.norm(U_solution[1] - U_solution[0])
            logger.info(f"Semi-Lagrangian HJB solve completed. Final residual: {final_residual:.2e}")
            if total_substeps_used > Nt_points:
                logger.info(
                    f"Adaptive substepping used {total_substeps_used} total substeps for {Nt_points} time points"
                )

        if self.gradient_clip_threshold is not None or self.gradient_stats["count"] > 0:
            self._log_gradient_clipping_summary()

        return U_solution

    def _step(self, U_next: np.ndarray, M_next: np.ndarray, time_idx: int, dt: float) -> np.ndarray:
        """From u at the later end of a step of length ``dt`` to u at its earlier end.

        A sub-step takes the density ``M_next`` and the time of the whole step ``time_idx``.
        """
        # First, so that a request for canonical_cs is honoured where the DPP path would also apply
        if self.diffusion_method == "canonical_cs":
            return self._solve_timestep_canonical_cs(U_next, M_next, time_idx, dt)
        if self._use_dpp:
            return self._solve_timestep_dpp(U_next, M_next, time_idx, dt)
        U_star = self._advected(self._on_grid(U_next), np.ravel(M_next), time_idx, dt)
        if self.diffusion_method != "stochastic":  # there the feet have carried the diffusion
            U_star = self._apply_diffusion(U_star, dt)
        return U_star.reshape(U_next.shape)

    def _carried(
        self, U: np.ndarray, M: np.ndarray, time_idx: int, dt: float, *, in_a_step: bool = False
    ) -> CarriedField:
        """What a foot reads of ``U``, at the later end of a step of length ``dt``. Within a step the clipping of its gradient
        is recorded and its CFL number warned of; the measurement before a step leaves that to the step."""
        t, m = time_idx * self.dt, np.ravel(M)
        stochastic = self.diffusion_method == "stochastic"

        @cache
        def gradient() -> np.ndarray:
            return self._compute_gradient(self._on_grid(U), m, t_idx=time_idx if in_a_step else None, time=t)

        at = CarriedField(
            points=self._nodes,
            density=m,
            time=t,
            dt=dt,
            hamiltonian=self.problem.hamiltonian_class,
            value=self._value(U, monotone_required=stochastic),
            gradient=gradient,
        )
        # A step that is cut is whole only where its CFL number is at most max(1, cfl_target), so it skips the warning;
        # above 1 the foot's constructor warned. A foot of the caller's own may cross any number of cells.
        if in_a_step and self.check_cfl and self.step.takes_the_nodes_gradient and (stochastic or not self.step.cuts):
            cfl = self._foot_cfl(at)
            if cfl > 1.0:
                logger.warning(
                    f"CFL condition violated: max|dH/dp|*dt/dx = {cfl:.3f} > 1.0 (the foot of one step crosses more than one "
                    "cell). Consider reducing dt, or a NodeGradientFoot with a cfl_target."
                )
        return at

    def _value(self, U: np.ndarray, *, monotone_required: bool = False) -> Callable[[np.ndarray], np.ndarray]:
        """The function that gives ``U`` at any points, by the interpolation asked for. Under ``monotone_required``, where an
        average over feet is read, a cubic spline can overshoot and the solve blow up on it."""
        method = sl_backend(self.interpolation_method, self.dimension, monotone_required=monotone_required)
        operations = _axis_operations(self.get_boundary_conditions(), self.dimension, self.problem.geometry)
        return carried_value(self._axes, self._on_grid(U), method, operations)

    def _advected(self, U: np.ndarray, m: np.ndarray, time_idx: int, dt: float) -> np.ndarray:
        """u at the feet of the characteristics and the running cost at the control, at every node at once.

        For the backward HJB ``-∂_t u + H(x, ∇u, m) = 0`` and the foot of the gradient at the node it is

            u^n(x) = u^{n+1}(x - dt·∂_pH) + dt·(p·∂_pH - H(p)),    p = ∇u^{n+1}(x).

        To first order the foot gives ``u^{n+1}(x) - dt·p·∂_pH``, so the step is ``u^{n+1}(x) - dt·H``: the equation, for
        any ``H``. A form without ``∂_pH``, such as ``u_at_foot + dt·(H(p) - 2·H(0))``, holds only where H's control part is
        2-homogeneous in ``p``, and elsewhere leaves an error that does not refine away.

        Under ``diffusion_method="stochastic"`` the feet carry the diffusion: each node has 2d of them,
        ``x + dt·velocity ± c_k e_k`` (``_brownian_foot_offset``), and reads their mean. The scheme of Carlini & Silva (2015)
        minimises over the control instead (``_solve_timestep_canonical_cs``), so what they prove is not about this step.

        Args:
            U: Value function at the later end of the step, of the grid's shape
            m: Density the step reads, at the nodes
            time_idx: The whole step's index; H is evaluated at its time
            dt: Length of the step
        """
        at = self._carried(U, m, time_idx, dt, in_a_step=True)
        velocity, cost = self.step.moved(at)
        feet = (self._nodes + dt * velocity)[None]
        if self.diffusion_method == "stochastic":
            offsets = np.diag(self._brownian_foot_offset(float(np.sqrt(dt))))
            feet = feet + np.concatenate([offsets, -offsets])[:, None]
        at_feet = at.value(feet.reshape(-1, self.dimension)).reshape(len(feet), -1).mean(axis=0)
        rest = np.ravel(eval_H_batch(at.hamiltonian, self._nodes, m, np.zeros_like(self._nodes), at.time))
        return (at_feet + dt * (cost - rest)).reshape(U.shape)

    def _brownian_foot_offset(self, sqrt_dt: float) -> np.ndarray:
        """The offset ``c_ax = √d·σ_ax·√dt`` of the ``2d`` feet ``x ± c_ax·e_ax`` around a node's drift foot.

        The 'stochastic' and 'canonical_cs' steps average u over these feet with weight ``1/(2d)``. By Taylor the
        average is

            u + (1/2d)·Σ_ax c_ax²·∂²u/∂x_ax² + O(c⁴) = u + dt·Σ_ax (σ_ax²/2)·∂²u/∂x_ax² + O(c⁴).

        Without the ``√d`` the diffusion would be ``1/d`` of the problem's. A full (d, d) tensor is refused.
        """
        d = self.dimension
        sigma = self._volatility
        if isinstance(sigma, np.ndarray):
            sigma_diag = np.asarray(sigma, dtype=float).ravel()
            if sigma_diag.size != d:
                raise ValueError(
                    f"Diagonal sigma must have {d} entries, got {sigma_diag.size}. "
                    "Full-tensor sigma not supported by semi-Lagrangian SL."
                )
        else:
            sigma_diag = np.full(d, float(sigma))
        return np.sqrt(d) * sigma_diag * sqrt_dt

    def _solve_timestep_canonical_cs(
        self,
        U_next: np.ndarray,
        M_next: np.ndarray,
        time_idx: int,
        dt: float | None = None,
    ) -> np.ndarray:
        r"""One step of the scheme of Carlini & Silva (2015), whose control minimises the step's cost at each node.

        For $H(x, p, m) = |p|^2/(2\lambda) + h(x, m)$, with $h$ read as $H$ at $p = 0$, the step is $u^n(x_i) =
        \min_\alpha \varphi(\alpha)$ with

        .. math::
            \varphi(\alpha) = \tfrac{\lambda\,\mathrm{d}t}{2}\,|\alpha|^2 - \mathrm{d}t\, h(x_i, m_i)
              + \frac{1}{2d} \sum_{k=1}^{d}
                \bigl[ I_h u^{n+1}(y_k^+) + I_h u^{n+1}(y_k^-) \bigr],

        where $y_k^\pm = x_i + \alpha\,\mathrm{d}t \pm \sqrt{d}\,\sigma_k\sqrt{\mathrm{d}t}\,e_k$, folded into the
        domain, and $I_h$ is the interpolation asked for. The feet carry the diffusion and the fold is the wall: neither a
        diffusion step nor a wall value follows. ``diffusion_method="stochastic"`` takes the same feet around the
        control of the gradient at the node.

        At the exact minimum, and with linear interpolation, the step is monotone and non-expansive in the sup norm for any
        dt. What is returned is
        the lowest value found by a search in the box $|\alpha_k| \le 4 L_k/(\lambda T)$, with $L_k$ the domain's
        length on axis $k$: a golden section in 1D, which can end at a local minimum (#3097), and L-BFGS-B from
        $\alpha = 0$ in nD. No control outside the box is looked at, and nothing reports a minimum on its edge.

        References:
            Carlini, E., & Silva, F. J. (2015). A semi-Lagrangian scheme for a degenerate second order mean field
            game system. Discrete and Continuous Dynamical Systems, 35(9), 4269-4292.
            doi:10.3934/dcds.2015.35.4269. For given densities, on the whole space, with $\lambda = 1$ and linear
            interpolation on simplices, they prove the scheme monotone and, where dx² = o(dt), convergent.

        Args:
            U_next: Value function at the later end of the step (shape ``(Nx,)`` for 1D, grid shape or flattened
                for nD).
            M_next: Density the step reads (matching shape).
            time_idx: Index of the whole step; H is evaluated at its time.
            dt: Length of the step. Defaults to ``self.dt``.

        Returns:
            Value function at the earlier end of the step, same shape as ``U_next``.
        """
        if dt is None:
            dt = self.dt
        return self._canonical_cs_step(U_next, M_next, time_idx, dt)

    def _canonical_cs_step(
        self,
        U_next: np.ndarray,
        M_next: np.ndarray,
        time_idx: int,
        dt: float,
    ) -> np.ndarray:
        """The search of ``_solve_timestep_canonical_cs``: 1D a golden section on every node at once, nD L-BFGS-B node
        by node.
        """
        d = self.dimension
        sqrt_dt = float(np.sqrt(dt))
        t_n = time_idx * self.dt  # the whole step's time

        low, high = self.problem.geometry.get_bounds()
        span = np.asarray(high, dtype=float) - np.asarray(low, dtype=float)
        value = self._value(U_next)

        foot_offset = self._brownian_foot_offset(sqrt_dt)

        H_class = self.problem.hamiltonian_class
        lam = self._control_cost_lambda()
        # A heuristic box: four times the speed that crosses the domain in the horizon, over lambda, as the optimal
        # control alpha* = -grad(u)/lambda scales
        alpha_bound = 4.0 * span / float(self.problem.T) / lam

        if d == 1:
            Nx = len(U_next)
            diff_off = float(foot_offset[0])
            bound = float(alpha_bound[0])

            # h_i = H(x_i, m_i, p=0, t_n)
            if H_class is not None:
                x_batch = self.x_grid.reshape(-1, 1)
                p_zero = np.zeros((Nx, 1))
                h = eval_H_batch(H_class, x_batch, M_next, p_zero, t_n).ravel()
            else:
                h = np.zeros(Nx)

            # phi differs between nodes only through (x_i, h_i), so the golden section runs on all nodes at once, one
            # batched interpolation per iteration. It finds the minimum where phi is unimodal; where it is not, a local
            # one (#3097).
            def phi_vec(alpha: np.ndarray) -> np.ndarray:
                """phi at every node, for one control per node, shape (Nx,)."""
                y_drift = self.x_grid + alpha * dt
                u_pm = 0.5 * (value((y_drift + diff_off)[:, None]) + value((y_drift - diff_off)[:, None]))
                return 0.5 * lam * dt * alpha * alpha - dt * h + u_pm

            invphi = (np.sqrt(5.0) - 1.0) / 2.0
            invphi2 = 1.0 - invphi
            a = np.full(Nx, -bound)
            b = np.full(Nx, bound)
            # Iterations that shrink the bracket to self.tolerance
            width0 = 2.0 * bound
            n_iter = max(1, int(np.ceil(np.log(self.tolerance / width0) / np.log(invphi))))
            x1 = a + invphi2 * (b - a)
            x2 = a + invphi * (b - a)
            f1 = phi_vec(x1)
            f2 = phi_vec(x2)
            for _ in range(n_iter):
                mask = f1 < f2  # min in [a, x2]; else min in [x1, b]
                new_a = np.where(mask, a, x1)
                new_b = np.where(mask, x2, b)
                new_x1 = np.where(mask, new_a + invphi2 * (new_b - new_a), x2)
                new_x2 = np.where(mask, x1, new_a + invphi * (new_b - new_a))
                eval_point = np.where(mask, new_x1, new_x2)
                f_eval = phi_vec(eval_point)
                new_f1 = np.where(mask, f_eval, f2)
                new_f2 = np.where(mask, f1, f_eval)
                a, b, x1, x2, f1, f2 = new_a, new_b, new_x1, new_x2, new_f1, new_f2

            return np.minimum(f1, f2)

        U_shaped = self._on_grid(U_next)
        M_shaped = self._on_grid(M_next)
        grid_shape = U_shaped.shape

        grid_coords = tuple(self.grid.coordinates)

        # +/- the offset along each axis, (2d, d)
        axis_offsets = np.diag(foot_offset)
        depart_offsets = np.concatenate([axis_offsets, -axis_offsets], axis=0)

        # h(x_i, m_i) = H(x_i, m_i, p=0, t_n)
        mesh = np.meshgrid(*grid_coords, indexing="ij")
        x_flat = np.stack([mesh[ax].ravel() for ax in range(d)], axis=1)  # (n_total, d)
        if H_class is not None:
            p_zero = np.zeros((x_flat.shape[0], d))
            h_flat = eval_H_batch(H_class, x_flat, M_shaped.ravel(), p_zero, t_n).ravel()
        else:
            h_flat = np.zeros(x_flat.shape[0])

        box = [(-float(alpha_bound[ax]), float(alpha_bound[ax])) for ax in range(d)]
        U_current = np.empty(grid_shape)
        for flat_i, multi_idx in enumerate(np.ndindex(grid_shape)):
            x_i = x_flat[flat_i]
            h_i = float(h_flat[flat_i])

            def phi_nd(alpha_vec: np.ndarray, _xi: np.ndarray = x_i, _hi: float = h_i) -> float:
                drift = _xi + np.asarray(alpha_vec) * dt
                u_pm = value(drift[None, :] + depart_offsets)  # (2d,)
                return 0.5 * lam * dt * float(np.dot(alpha_vec, alpha_vec)) - dt * _hi + float(u_pm.mean())

            res = minimize(
                phi_nd,
                np.zeros(d),
                bounds=box,
                method="L-BFGS-B",
                options={"ftol": self.tolerance, "maxiter": 100},
            )
            U_current[multi_idx] = float(res.fun)

        return U_current.reshape(U_next.shape)

    def _solve_timestep_dpp(
        self,
        U_next: np.ndarray,
        M_next: np.ndarray,
        time_idx: int,
        dt: float | None = None,
    ) -> np.ndarray:
        """One step by the dynamic programming principle on the Lagrangian, for a non-smooth Hamiltonian.

            u*(x_i) = min_alpha { dt * L(x_i, alpha, m, t) + u^{n+1}(x_i + alpha*dt) },

        then the diffusion step. No gradient of u is taken. The minimum is searched over the control set, by a
        bounded scalar search in 1-D and L-BFGS-B from alpha = 0 in n-D. Both are local searches, and the n-D one
        can miss the minimum (#2501).

        Parameters
        ----------
        U_next : np.ndarray
            Value function at the later end of the step. Shape (Nx,) for 1D, grid_shape for nD.
        M_next : np.ndarray
            Density the step reads (same shape).
        time_idx : int
            Index of the step.
        dt : float or None
            Length of the step. If None, uses self.dt.

        Returns
        -------
        np.ndarray
            Value function at the earlier end of the step.
        """
        if dt is None:
            dt = self.dt

        from mfgarchon.core.hamiltonian import SeparableLagrangian, search_box

        L_class = self.problem.lagrangian_class
        t_value = time_idx * self.problem.T / self.problem.Nt

        # The box of controls: for a SeparableLagrangian, which the derivation builds on the Hamiltonian's own objects,
        # its control cost's effective_domain(); for another Lagrangian its `_resolve_search_bounds()`; the fallback box
        # where the set is None. Nothing here checks whether a minimum sits on the fallback box's edge (#3092). The
        # constructor compares the cost with the Hamiltonian once, so an effective_domain assigned on the cost
        # afterwards is read here and not by the Hamiltonian.
        if isinstance(L_class, SeparableLagrangian):
            bounds, _used_fallback = search_box(L_class.control_cost.effective_domain())
        else:
            bounds, _used_fallback = L_class._resolve_search_bounds()

        value = self._value(U_next)
        if self.dimension == 1:
            Nx = len(U_next)
            U_star = np.zeros(Nx)

            for i in range(Nx):
                x_arr = self._nodes[i]
                m_i = M_next[i]

                def dpp_cost(alpha, _xa=x_arr, _mi=m_i):
                    L_val = float(L_class(x=point_tuple(_xa), alpha=np.array([alpha]), m=_mi, t=t_value))
                    return dt * L_val + float(value((_xa + alpha * dt)[None])[0])

                result = minimize_scalar(dpp_cost, bounds=bounds, method="bounded", options={"xatol": self.tolerance})
                U_star[i] = result.fun

            return self._apply_diffusion(U_star, dt)

        else:
            U_next_shaped = self._on_grid(U_next)
            M_next_shaped = self._on_grid(M_next)
            grid_shape = U_next_shaped.shape

            U_star = np.zeros_like(U_next_shaped)

            for multi_idx in np.ndindex(grid_shape):
                x_current = np.array([self.grid.coordinates[d][multi_idx[d]] for d in range(self.dimension)])
                m_current = M_next_shaped[multi_idx]

                def dpp_cost_nd(alpha_vec, _xc=x_current, _mc=m_current):
                    L_val = float(L_class(x=point_tuple(_xc), alpha=alpha_vec, m=_mc, t=t_value))
                    return dt * L_val + float(value((_xc + alpha_vec * dt)[None])[0])

                alpha0 = np.zeros(self.dimension)
                result = minimize(
                    dpp_cost_nd,
                    alpha0,
                    bounds=[bounds] * self.dimension,
                    method="L-BFGS-B",
                    options={"ftol": self.tolerance, "maxiter": 100},
                )

                # The cost of the control the minimiser returns, evaluated here, whatever `success` says. L-BFGS-B
                # starts at alpha = 0, the kink of a non-smooth L, and its line search there often ends ABNORMAL. On
                # that exit result.fun need not be the cost at result.x, so it is not read. Whether the minimiser
                # reaches the minimum is #2501.
                U_star[multi_idx] = float(dpp_cost_nd(result.x))

            U_current_shaped = self._apply_diffusion(U_star, dt)

            return U_current_shaped.ravel() if U_next.ndim == 1 else U_current_shaped

    @property
    def traces_characteristics(self) -> bool:
        """Whether this solver's step traces explicit characteristics.

        Not on the DPP and canonical-CS paths, which minimise over the control at each node and never sub-step.
        """
        return not (self._use_dpp or self.diffusion_method == "canonical_cs")

    @property
    def substeps_characteristics(self) -> bool:
        """Whether this solver cuts a step that is long for its velocity into sub-steps: on a path that traces
        characteristics, where the step's foot says so (`SemiLagrangianStep.cuts`). The paired ``FPSLSolver`` must match it."""
        return self.step.cuts and self.traces_characteristics

    @property
    def _use_dpp(self) -> bool:
        """Whether a step takes the DPP path, which reads the Lagrangian, instead of tracing characteristics.

        It does when the problem has a Lagrangian and either no Hamiltonian or a non-smooth one, whose dH/dp jumps
        at the kink, unless the step has a foot of the caller's own.
        """
        if not self.step.takes_the_nodes_gradient:
            return False
        L_class = self.problem.lagrangian_class
        if L_class is None:
            return False

        H_class = self.problem.hamiltonian_class
        if H_class is None:
            return True

        is_smooth = getattr(H_class, "is_smooth", lambda: True)
        return bool(callable(is_smooth) and not is_smooth())

    def _foot_cfl(self, at: CarriedField) -> float:
        """Cells that a step of the library's foot crosses: ``max|dH/dp| * dt / dx``, the one CFL measure, with the Euclidean
        length of the velocity and the smallest spacing. The sub-step schedule and the CFL warning both read it. The step is
        warned of:
        - on the operator-splitting paths (adi / none) only when the step is not cut, by `_carried`;
        - on the stochastic path at every (sub-)step, with its own ``dt``;
        - on the canonical-CS and DPP paths never."""
        p = at.gradient()
        velocity = NodeGradientFoot.slope(at, p)
        if not np.all(np.isfinite(velocity)):
            self._name_a_non_finite_foot_velocity(self._nodes, at.density, p, velocity, at.time)
        return float(np.max(np.linalg.norm(velocity, axis=1))) * at.dt / float(np.min(self.dx))

    def _name_a_non_finite_foot_velocity(
        self, x: np.ndarray, m: np.ndarray, p: np.ndarray, velocity: np.ndarray, t: float
    ) -> None:
        """The foot velocity's naming where the CFL number reads it, ahead of the sub-step count it decides.

        ``x``, ``m``, ``p`` and ``velocity`` are the nodes' rows, as `NodeGradientFoot.slope` took and returned them. At the first node whose velocity is non-finite, the read behind it is named: the density where it entered
        ``dp`` (`_a_handed_density_that_entered`), then H's ``dp``. A velocity non-finite with ``dp`` finite cannot
        arise, since the velocity is ``dp`` as `checked_control` handed it."""
        from mfgarchon.alg.numerical.hjb_solvers.base_hjb import _a_handed_density_that_entered

        n = np.shape(m)[0]
        rows = np.flatnonzero(~np.all(np.isfinite(np.asarray(velocity, dtype=float).reshape(n, -1)), axis=1))
        if rows.size == 0:
            return
        H = self.problem.hamiltonian_class
        named: dict[str, object] = dict(
            _a_handed_density_that_entered(
                lambda m_given, _c: eval_dH_dp_batch(H, x[rows], m_given, p[rows], t), m[rows], None
            )
        )
        named[f"{type(H).__name__}'s dp, the foot velocity"] = np.asarray(velocity, dtype=float).reshape(n, -1)[rows]
        for name, values in named.items():
            per_row = np.all(np.isfinite(np.asarray(values, dtype=float).reshape(rows.size, -1)), axis=1)
            if np.all(per_row):
                continue
            k = int(rows[np.flatnonzero(~per_row)[0]])
            refuse_a_non_finite_read(
                "HJBSemiLagrangianSolver's CFL number",
                f"t={t:g}, x={x[k].tolist()}, p={p[k].tolist()}, m={float(m[k]):.6g} "
                f"(the first of {rows.size} node(s) whose foot velocity is non-finite)",
                {name: values},
            )

    def _source_increment(self, source_term, points, t: float, grid_shape, step: int) -> np.ndarray:
        """The forcing ``S(t, x)`` on the grid, read in HJB step ``step``, in the shape of the value array.

        Another number of values is refused: an ``(N, 1)`` where an ``(N,)`` is expected would broadcast to
        ``(N, N)`` with no error.
        """
        values = np.asarray(
            evaluate_solver_source(source_term, t=t, x=points, dimension=self.problem.dimension, hjb_step=step),
            dtype=float,
        ).ravel()
        expected = int(np.prod(grid_shape))
        if values.size != expected:
            raise ValueError(
                f"HJBSemiLagrangianSolver: source_term returned {values.size} values at t={t:.6g} "
                f"for a grid of {expected} points {tuple(grid_shape)}. The contract is "
                f"source_term(t, x) -> (N,) with x a coordinate tuple of geometry.get_spatial_grid()'s points."
            )
        return values.reshape(grid_shape)

    def _get_diffusion_bc_types(self) -> tuple[str, ...]:
        """The diffusion step's boundary on each axis, 'neumann' or 'periodic'."""
        return per_axis_diffusion_types(
            _axis_operations(self.get_boundary_conditions(), self.dimension, self.problem.geometry)
        )

    def _apply_diffusion(self, U_star: np.ndarray, dt: float) -> np.ndarray:
        """The diffusion step, by ``diffusion_method``, after an advection step or after a search for the control."""
        if self.diffusion_method == "none":
            return U_star
        if self.diffusion_method != "adi":
            raise NotImplementedError(
                f"HJBSemiLagrangianSolver: diffusion_method={self.diffusion_method!r} carries the diffusion on the feet of "
                "the characteristics, and a Hamiltonian that is not smooth is solved by a search for the control at each "
                "node, which traces none. Use 'adi'."
            )
        return adi_diffusion_step(
            U_star,
            dt,
            self._volatility,
            np.atleast_1d(self.dx),
            self._get_diffusion_bc_types(),
            self.step.diffusion,
            self._warned_of,
        )

    def get_boundary_indices(self) -> np.ndarray:
        """
        The flat indices of the boundary nodes: the first and last node in 1D, every node on a face of the grid in nD.

        A periodic axis's end nodes are among them.
        """
        if self.dimension == 1:
            Nx = len(self.x_grid)
            return np.array([0, Nx - 1], dtype=np.int64)
        else:
            boundary_mask = np.zeros(self._grid_shape, dtype=bool)

            for d in range(self.dimension):
                slices_lower = [slice(None)] * self.dimension
                slices_lower[d] = 0
                boundary_mask[tuple(slices_lower)] = True

                slices_upper = [slice(None)] * self.dimension
                slices_upper[d] = -1
                boundary_mask[tuple(slices_upper)] = True

            return np.flatnonzero(boundary_mask.ravel())

    def apply_boundary_conditions(
        self,
        values: np.ndarray,
        bc: BoundaryConditions,
        time: float = 0.0,
    ) -> np.ndarray:
        """
        Return ``values`` unchanged.

        The BoundaryHandler protocol asks for this method. This solver's steps hold the walls themselves: they fold the
        feet into the domain, and the implicit diffusion step mirrors its walls. No step writes a wall value.
        """
        return values

    def get_bc_type_for_point(self, point_idx: int) -> str:
        """
        The type of the condition that governs a grid point.

        Args:
            point_idx: Flat index of a grid point, as :meth:`get_boundary_indices` gives it

        Returns:
            The value of the BCType of the segment governing the point's face, or at a corner of
            :meth:`BoundaryConditions.segment_for_corner`, such as "no_flux"; "none" for an interior point and for one
            on a periodic axis's ends only. A problem with no BC is refused.
        """
        from mfgarchon.geometry.boundary.types import BoundaryFace

        bc = self.get_boundary_conditions()
        shape = self._grid_shape
        index = np.unravel_index(int(point_idx), shape)
        geometry = self.problem.geometry
        periodic = wrapped_axes(bc, geometry)
        faces = [
            BoundaryFace(axis, side)
            for axis, (i, n) in enumerate(zip(index, shape, strict=True))
            if axis not in periodic
            for side, edge in (("min", 0), ("max", n - 1))
            if i == edge
        ]
        if not faces:
            return "none"
        if len(faces) == 1:
            return bc.segment_for_face(faces[0], geometry).bc_type.value
        return bc.segment_for_corner(faces, geometry).bc_type.value

    def get_solver_info(self) -> dict[str, Any]:
        """The solver's settings, by name."""
        return {
            "method": "Semi-Lagrangian",
            "interpolation": self.interpolation_method,
            "tolerance": self.tolerance,
            "step": self.step,
        }
