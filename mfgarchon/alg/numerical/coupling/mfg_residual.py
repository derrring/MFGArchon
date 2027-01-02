"""
The residual of the coupled HJB-FP system, whose root `NewtonMFGSolver` looks for.

    F_HJB(U, M) = HJB_solve(M) - U
    F_FP(U, M)  = FP_solve(U) - M

F(U, M) = 0 at an equilibrium.

References:
    - Achdou & Capuzzo-Dolcetta (2010): Mean field games: Numerical methods
    - Nocedal & Wright (2006): Numerical Optimization
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept
from mfgarchon.core.route_inputs import refuse_what_this_route_does_not_read
from mfgarchon.utils.mfg_logging import get_logger

from .base_mfg import (
    assert_paired_solver_geometry,
    call_handed,
    discount_kwarg,
    hjb_terminal_binding,
    refuse_a_capped_exit_in_a_coupled_solve,
    resolve_source_kwarg,
    resolve_volatility_kwarg,
    solver_signature,
)
from .fixed_point_utils import resolve_fp_drift_kwargs
from .iteration_state import IterationState
from .source_composition import compose_fp_source, compose_hjb_source

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver, DriftConvention
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem

logger = get_logger(__name__)


class MFGResidual:
    """
    The residual F(U, M) = [HJB_solve(M) - U, FP_solve(U) - M] of a problem with a pair of solvers.

    The problem's sources are composed as every coupled route composes them (`source_composition`), from the
    ``(U, M)`` at which the residual is evaluated. A finite-difference Jacobian therefore differentiates through them,
    and a root of F is a Picard fixed point with the sources included.

    Attributes:
        problem: The problem
        hjb_solver: The HJB solver
        fp_solver: The FP solver
        state: The iterate's owner (`IterationState`): its layout, m(0), u(T) and packing
        M_initial: The initial density, read from the owner when this is built

    Example:
        >>> residual_computer = MFGResidual(problem, hjb_solver, fp_solver)
        >>> F = residual_computer.compute_residual(U, M)
        >>> print(f"Residual norm: {np.linalg.norm(F):.2e}")
    """

    def __init__(
        self,
        problem: MFGProblem,
        hjb_solver: BaseHJBSolver,
        fp_solver: BaseFPSolver,
        *,
        volatility: float | NDArray | Any | None = None,
        volatility_kind: str | None = None,
        drift_field: NDArray | Any | None = None,
    ):
        """
        Args:
            problem: The problem
            hjb_solver: The HJB solver
            fp_solver: The FP solver
            volatility: The SDE volatility for both solvers, instead of the problem's
            volatility_kind: 'field' or 'tensor' for an array override
            drift_field: The drift for the FP solver, instead of the one that U gives
        """
        refuse_what_this_route_does_not_read(problem, type(self))  # it reaches no base
        self.problem = problem
        self.hjb_solver = hjb_solver
        self.fp_solver = fp_solver
        assert_paired_solver_geometry(hjb_solver, fp_solver, "MFGResidual", problem=problem)
        refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solver, fp_solver, "MFGResidual")
        self.volatility = volatility
        self.volatility_kind = volatility_kind
        self.drift_field = drift_field

        # The iterate's layout, m(0), u(T) and packing, from its one owner
        self.state = IterationState(
            problem,
            hjb_solver,
            fp_solver,
            reader="MFGResidual",
            terminal_binding=hjb_terminal_binding(hjb_solver),
            unstructured_mesh=True,
        )
        self.num_time_steps = problem.Nt + 1
        self.spatial_shape = self.state.shape
        self.solution_shape = self.state.solution_shape
        self.M_initial: NDArray = self.state.initial_density()

        # The FP solver's declared reading of its drift input, a velocity or a potential
        self._fp_drift_convention: DriftConvention | None = None
        # The solvers' signatures; one that cannot be read is refused
        self._hjb_sig_params = solver_signature(self.hjb_solver, "HJB")
        self._fp_sig_params = solver_signature(self.fp_solver, "FP")
        self._fp_drift_convention = getattr(self.fp_solver, "_drift_convention", None)

        self.residual_evaluations = 0

    def terminal_at(self, M: NDArray) -> NDArray:
        """u(T) for the density trajectory ``M``: the owner's terminal value at ``M[-1]``."""
        return self.state.terminal_at(M[-1])

    def compute_hjb_output(self, M: NDArray, U_prev: NDArray) -> NDArray:
        """
        The HJB solve at a given density.

        Args:
            M: The density, shape (Nt+1, *spatial_shape)
            U_prev: The value function that the problem's source is composed from, and that the solver is handed as its
                previous iterate

        Returns:
            The value function, of the same shape
        """
        kwargs: dict[str, Any] = {}

        if "show_progress" in self._hjb_sig_params:
            kwargs["show_progress"] = False
        kwargs.update(
            resolve_volatility_kwarg(
                self._hjb_sig_params,
                self.volatility,
                self.volatility_kind,
                self.problem,
                type(self.hjb_solver).__name__,
                "solve_hjb_system",
                "HJB",
            )
        )
        kwargs.update(discount_kwarg(self.problem))
        # A problem with a source is refused if the solver's signature does not take one.
        hjb_source = compose_hjb_source(self.problem, M, U_prev, reader="MFGResidual")
        kwargs.update(
            resolve_source_kwarg(
                self._hjb_sig_params,
                hjb_source,
                type(self.hjb_solver).__name__,
                "solve_hjb_system",
                "HJB",
            )
        )

        return call_handed(self.hjb_solver.solve_hjb_system, M, self.terminal_at(M), U_prev, **kwargs)

    def compute_fp_output(self, U: NDArray, M: NDArray | None = None) -> NDArray:
        """
        The FP solve at a given value function, handed over as the potential or the velocity that the solver declares
        it reads (`resolve_fp_drift_kwargs`).

        Args:
            U: The value function, shape (Nt+1, *spatial_shape)
            M: The density, of the same shape, at which a density-dependent velocity and the problem's FP source are
                evaluated. None is the initial density at every time

        Returns:
            The density, of the same shape
        """
        refuse_a_capped_exit_in_a_coupled_solve([self.fp_solver], "MFGResidual.compute_fp_output")
        params = self._fp_sig_params
        kwargs: dict[str, Any] = {}
        if "show_progress" in params:
            kwargs["show_progress"] = False
        kwargs.update(
            resolve_volatility_kwarg(
                params,
                self.volatility,
                self.volatility_kind,
                self.problem,
                type(self.fp_solver).__name__,
                "solve_fp_system",
                "FP",
            )
        )

        if M is None:
            M = np.broadcast_to(self.M_initial, self.solution_shape)

        # As for the HJB source: refused if the solver's signature does not take one.
        fp_source = compose_fp_source(self.problem, M, U)
        kwargs.update(resolve_source_kwarg(params, fp_source, type(self.fp_solver).__name__, "solve_fp_system", "FP"))

        drift_kwargs = resolve_fp_drift_kwargs(
            self.problem,
            params,
            self.drift_field,
            U,
            M,
            drift_convention=self._fp_drift_convention,
            fp_solver=self.fp_solver,
        )
        kwargs.update(drift_kwargs)

        return call_handed(self.fp_solver.solve_fp_system, self.M_initial, **kwargs)

    def compute_residual(
        self,
        U: NDArray,
        M: NDArray,
        *,
        return_components: bool = False,
    ) -> NDArray | tuple[NDArray, NDArray, NDArray]:
        """
        F(U, M) as one vector, in the packing of `IterationState.pack`.

        Args:
            U: The value function, shape (Nt+1, *spatial_shape)
            M: The density, of the same shape
            return_components: True returns ``(F, F_HJB, F_FP)``, the last two of the arguments' shape

        Returns:
            F, or the three of them
        """
        self.residual_evaluations += 1

        U_new = self.compute_hjb_output(M, U)
        M_new = self.compute_fp_output(U, M)

        F_HJB = U_new - U
        F_FP = M_new - M

        F = self.state.pack(F_HJB, F_FP)

        if return_components:
            return F, F_HJB, F_FP
        return F

    def compute_residual_norm(
        self,
        U: NDArray,
        M: NDArray,
        *,
        norm_type: str = "l2",
    ) -> float:
        """
        A norm of F(U, M).

        Args:
            U: The value function
            M: The density
            norm_type: 'l2', the Euclidean norm of the packed vector; 'linf', its largest entry; 'relative', the first
                divided by the Euclidean norm of the packed (U, M)

        Returns:
            The norm
        """
        F = self.compute_residual(U, M)

        if norm_type == "l2":
            return float(np.linalg.norm(F))
        elif norm_type == "linf":
            return float(np.max(np.abs(F)))
        elif norm_type == "relative":
            state_norm = np.linalg.norm(self.state.pack(U, M))
            return float(np.linalg.norm(F) / (state_norm + 1e-10))
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

    def pack_state(self, U: NDArray, M: NDArray) -> NDArray:
        """``(U, M)`` as one vector, by the owner's packing (`IterationState.pack`)."""
        return self.state.pack(U, M)

    def unpack_state(self, x: NDArray) -> tuple[NDArray, NDArray]:
        """The inverse of `pack_state` (`IterationState.unpack`)."""
        return self.state.unpack(x)

    def residual_function(self, x: NDArray) -> NDArray:
        """
        F of the packed state ``x``, for the Newton solver.
        """
        U, M = self.unpack_state(x)
        return self.compute_residual(U, M)

    def reset_evaluation_count(self) -> None:
        """Set ``residual_evaluations`` to 0."""
        self.residual_evaluations = 0
