from __future__ import annotations

from abc import abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from mfgarchon.alg.base_solver import BaseNumericalSolver, SchemeFamily
from mfgarchon.utils.validation.functions import compares_the_ends_of_a_periodic_axis

#: A BC passes through the FP's owners with its type unchanged.
_BC = TypeVar("_BC")


class DriftConvention(Enum):
    """What a coupling hands an FP solver.

    The FP equation reads the drift ``b`` of ``dX = b dt + Σ dW``, in ``div(b m)``. Some solvers are handed that drift;
    the others the value function ``U``, and form ``b`` from it on their own nodes or basis. It does not say what
    ``drift_field`` means, which is the drift in every solver that has it.
    """

    VELOCITY = "velocity"  # the drift at the optimum, -∂_p H, as ``drift_field``
    VALUE_FUNCTION = "value_function"  # U, as ``potential_field``; the solver forms the drift itself


if TYPE_CHECKING:
    from collections.abc import Callable

    from mfgarchon.config import BaseConfig
    from mfgarchon.core.mfg_problem import MFGProblem


def drift_at_the_nodes(solver: BaseFPSolver, drift_field: np.ndarray, grid_shape: tuple[int, ...]) -> np.ndarray:
    """A ``drift_field`` of the caller's given as an array: a vector for each time level and node, its components on the
    last axis, in 1-D too. So an array of a value function's shape is refused, and never read as a drift."""
    field = np.asarray(drift_field, dtype=float)
    expected = (solver.problem.Nt + 1, *grid_shape, len(grid_shape))
    if field.shape != expected:
        in_1d = " A drift b of this shape is b[..., None]." if len(grid_shape) == 1 and field.ndim == 2 else ""
        raise ValueError(
            f"{type(solver).__name__}.solve_fp_system: drift_field has shape {field.shape}, and a drift at the nodes has "
            f"{expected}, its components on the last axis. A value function is potential_field=.{in_1d}"
        )
    return field


class BaseFPSolver(BaseNumericalSolver):
    """
    Abstract Base Class for Fokker-Planck (FP) equation solvers.

    The FP equation describes density evolution:
        ∂m/∂t + ∇·(α m) = ∂ᵢ∂ⱼ(Dᵢⱼ m)
    in Itô form, Δ(D m) for a field and D Δm only for a constant D (CONVENTIONS § 5).

    where:
        m(t,x): probability density
        α(t,x,m): the drift, b of dX = b dt + Σ dW (from various sources)
        D(t,x,m): diffusion tensor (isotropic, anisotropic, or state-dependent)

    Drift Sources (controlled by drift_field parameter):
        - Zero: α = 0 (pure diffusion)
        - Optimal control (MFG): α = -∇U (most common)
        - Prescribed field: α = v(t,x) (wind, currents)
        - Custom/state-dependent: α = f(t,x,m)

    Diffusion Types (controlled by the volatility parameter; an array declares volatility_kind):
        - Constant isotropic: D = σ²/2 (scalar, same in all directions)
        - Anisotropic: D = diag(σ₁², σ₂², ...)/2 (different per direction)
        - Spatially varying: D(t,x) (depends on location)
        - State-dependent: D(t,x,m) (nonlinear, depends on density)
        - Zero: D = 0 (pure advection)
    """

    # --- Signature gate --------------------------------------------------------------------
    #
    # Python does not hold an override to the abstract method's signature: one with `(*args, **kwargs)` drops a
    # parameter it does not name, where a narrower signature raises TypeError. So `solve_fp_system` with `**kwargs` must
    # name the parameters below, checked where the class is defined. A solver that cannot support one still names it,
    # and raises inside. Implementations may differ in their other optional parameters, so only these are held.
    _GUARDED_PARAMETERS = ("source_term", "volatility")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        import inspect as _inspect

        own = cls.__dict__.get("solve_fp_system")
        if own is None:
            return
        if _inspect.isfunction(own):  # a staticmethod is handed no solver
            type.__setattr__(cls, "solve_fp_system", compares_the_ends_of_a_periodic_axis(own))
        params = _inspect.signature(own).parameters
        if not any(p.kind is _inspect.Parameter.VAR_KEYWORD for p in params.values()):
            # No **kwargs: an unnamed parameter raises TypeError at the call site.
            return
        missing = [p for p in cls._GUARDED_PARAMETERS if p not in params]
        if missing:
            raise TypeError(
                f"{cls.__name__}.solve_fp_system accepts **kwargs but does not name {missing}. "
                f"**kwargs would swallow {'them' if len(missing) > 1 else 'it'} silently -- no "
                f"error, no warning, and a solve that quietly ignores what the caller asked for "
                f"(#2020). Name the parameter and either honour it or raise NotImplementedError "
                f"inside; refusing is a behaviour, an absent signature is not."
            )

    # Scheme family trait for duality validation
    _scheme_family = SchemeFamily.GENERIC

    # A solver that a coupling is to hand the value function U sets VALUE_FUNCTION.
    _drift_convention: DriftConvention = DriftConvention.VELOCITY

    # What `solve` tells the caller to call where the problem's density is no use to it
    _with_data_of_its_own = "solve_fp_system(M_initial), with m_initial evaluated at the solver's points"

    # Whether this solver, handed the value function, forms the FP drift from it itself, as -c*grad(U) from
    # `fp_drift_coefficient`, rather than from the Hamiltonian's `optimal_control`. The router reads it, and only it, to
    # decide whether a Hamiltonian that serves an optimal control of its own is sent to this solver as a velocity or
    # refused, rather than handed U.
    _forms_its_drift_from_u: bool = False

    def mass_conservation_error_override(self) -> float | None:
        """This solver's own account of mass conservation, where the grid density cannot give it.

        `FixedPointIterator` measures mass conservation by integrating `self.M`, the grid density.
        `FPParticleSolver`'s `M` is a kernel-density reconstruction scaled by N_t/N_0, whose integral carries the
        KDE's wall bias, so that solver overrides this and reads its particle count.

        `None`, the default, means the generic grid-density measurement.
        """
        return None

    def __init__(self, problem: MFGProblem, config: BaseConfig | None = None) -> None:
        """
        Initializes the FP solver with the MFG problem definition.

        Args:
            problem: An instance of an MFGProblem (or its subclass)
                    containing all problem-specific parameters and functions.
            config: Optional solver configuration. If None, a minimal config is created.

        Note:
            See BaseMFGSolver.get_boundary_conditions() for BC resolution hierarchy.
        """
        # No config given: a minimal one
        if config is None:
            config = type("MinimalFPConfig", (), {})()

        super().__init__(problem, config)
        self.fp_method_name: str = "BaseFP"  # Concrete solvers should override this
        self.backend = None  # Backend for array operations (NumPy, PyTorch, JAX)

        self._validate_problem_compatibility()

    def _validate_bc_support(self, bc: Any) -> None:
        """The base support check, and any segment carrying a ``flux_capacity`` refused.

        Every FP solver that takes a segment BC reaches this on the BC it will solve with, through its own call or
        through ``get_boundary_conditions()``; a network problem carries no segment BC. The HJB side is not refused:
        on a shared exit it reads u = g. FP-FDM honours a cap on its own BC's exit and calls this for the cases it
        refuses.
        """
        super()._validate_bc_support(bc)
        capped = [
            seg.name for seg in getattr(bc, "segments", None) or () if getattr(seg, "flux_capacity", None) is not None
        ]
        if capped:
            raise NotImplementedError(
                f"{type(self).__name__}: segment(s) {capped} carry a flux_capacity, which this solver does not honour "
                "on this BC: the solve would ignore the cap (#2575). In a standalone FP solve, FPFDMSolver honours it on a "
                "tensor-product grid, "
                "on a DIRICHLET(0) exit of the FP's own BC, FPFDMSolver(problem, boundary_conditions=...), with advection_scheme="
                "'divergence_upwind' (#2581)."
            )

    def _fp_view_of_shared(self, bc: _BC) -> _BC:
        """The FP reading of a BC this solver read from the shared problem or geometry.

        The one route for every FP solver: ``get_boundary_conditions()`` ends in it, and a solver that
        resolves the shared BC through its own chain passes the result here. A Dirichlet comes back
        absorbing, a Neumann with g = 0 as zero flux, and a Neumann with g != 0 or any Robin is refused
        (`fp_view_of_shared_bc`).
        """
        from mfgarchon.geometry.boundary.bc_utils import fp_view_of_shared_bc

        return fp_view_of_shared_bc(bc, consumer=type(self).__name__)

    def _fp_own_bc(self, bc: _BC) -> _BC:
        """A BC handed to this solver, which is the FP's own: a NEUMANN in it is refused, and it is bound to the
        problem's geometry, as the shared BC is by its grid, so a reader that asks the owner without a geometry
        decides on the grid: a ``region_name`` is read on the grid that marks it. ``bind_geometry`` returns a copy,
        so the caller's BC is not written into, and refuses a BC of another dimension than the geometry."""
        from mfgarchon.geometry.boundary import BoundaryConditions
        from mfgarchon.geometry.boundary.bc_utils import refuse_explicit_fp_neumann

        bc = refuse_explicit_fp_neumann(bc, type(self).__name__)
        if isinstance(bc, BoundaryConditions):
            # A BoundaryConditions in, a BoundaryConditions out: mypy does not carry the isinstance into _BC.
            return cast("_BC", bc.bind_geometry(self.problem.geometry))
        return bc

    def _lookup_boundary_conditions(self) -> Any:
        """The base chain, read as an FP solver reads it: its own BC refused if NEUMANN, the shared one translated."""
        bc = super()._lookup_boundary_conditions()
        if getattr(self, "_boundary_conditions", None) is not None:
            return self._fp_own_bc(bc)
        return self._fp_view_of_shared(bc)

    def _validate_problem_compatibility(self) -> None:
        """
        Validate that this solver is compatible with the problem.

        It asks the problem's `validate_solver_type`, and does nothing for a problem that has none.
        """
        try:
            # Get solver type identifier from subclass
            solver_type = self._get_solver_type_id()
            if solver_type is not None:
                self.problem.validate_solver_type(solver_type)
        except AttributeError:
            # The problem has no validate_solver_type
            return
        except ValueError as e:
            # Re-raise validation errors with solver class information
            raise ValueError(f"Cannot use {self.__class__.__name__} with this problem.\n\n{e!s}") from e

    def _get_solver_type_id(self) -> str | None:
        """
        Get solver type identifier for compatibility checking.

        Subclasses should override this to return their type identifier.
        Returns None if solver type cannot be determined (skips validation).
        """
        # Map class names to solver type IDs
        class_name = self.__class__.__name__
        type_mapping = {
            "FPFDMSolver": "fdm",
            "FPParticleSolver": "particle",
            "FPNetworkSolver": "network_solver",
        }
        return type_mapping.get(class_name)

    def discretize(self) -> None:
        """
        Set up spatial and temporal discretization.

        For FP solvers, discretization is typically handled in subclass __init__
        or solve_fp_system methods. This default implementation does nothing.
        Subclasses may override for explicit discretization setup.
        """

    def solve(self) -> np.ndarray:
        """
        Solve the FP equation alone: ``solve_fp_system`` from the problem's initial density, handed nothing else.

        That is a solve without a drift, and a solver that cannot do without the value function raises. Call
        ``solve_fp_system`` to hand it a drift, a volatility or a source.

        Returns:
            The density m(t, x), of shape (Nt+1, *spatial_shape)

        Raises:
            NotImplementedError: The problem declares a ``source_term_fp``, which this entry does not hand over. Or its
                domain is an implicit one, and m_initial a function, which was read at random points.
        """
        self._refuse_data_at_random_points("m_initial", self._with_data_of_its_own)
        if self.problem.source_term_fp is not None:
            name = type(self).__name__
            raise NotImplementedError(
                f"{name}.solve() hands the problem's source_term_fp to no one, so it would return the density of a problem "
                "without it. problem.solve() hands it on, and solve_fp_system(m0, source_term=...) takes one in a solver "
                "that applies sources."
            )
        return self.solve_fp_system(self.problem.get_m_initial())

    def prescribed_density(self, level: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The density this solver's step holds at time level ``level`` (1, ..., Nt) whatever it is handed: the flat
        indices into one level's array, and the values there. None when the step prescribes no value, which is this
        default: a solver that imposes a boundary weakly (meshless Galerkin's Nitsche terms) or not at all prescribes
        none. A coupled route's cold start asks this, so its later levels hold what the step will hold rather than
        the caller's initial density. A solver that prescribes a value returns the read its own step makes, never a
        second derivation of it."""
        return None

    def validate_solution(self) -> dict[str, float]:
        """
        Validate the computed solution.

        Returns:
            Dictionary with validation metrics (mass conservation, etc.)
        """
        return {"mass_conservation_error": 0.0}

    @abstractmethod
    def solve_fp_system(
        self,
        M_initial: np.ndarray,
        drift_field: np.ndarray | Callable | None = None,
        volatility: float | np.ndarray | Callable | None = None,
        show_progress: bool | None = None,
        progress_callback: Callable[[int], None] | None = None,
        # MMS verification support
        source_term: Callable[..., np.ndarray] | None = None,
        volatility_kind: str | None = None,
    ) -> np.ndarray:
        """
        Solves the full Fokker-Planck (FP) system forward in time.

        This method computes density evolution M(t,x) from t=0 to t=T under
        the specified drift and diffusion.

        General FP Equation:
            ∂m/∂t + ∇·(α m) = ∂ᵢ∂ⱼ(Dᵢⱼ m) (Itô; Δ(D m) for a field)

            where:
            - α(t,x,m): drift field (controlled by drift_field)
            - D(t,x,m): diffusion tensor, D = ΣΣᵀ/2 (controlled by volatility)

        Equation Types Supported:
            1. Advection-diffusion (D>0, α≠0): Standard MFG, transport with diffusion
            2. Pure diffusion (D>0, α=0): Heat equation
            3. Pure advection (D=0, α≠0): Transport equation
            4. Anisotropic diffusion (D is tensor): Different diffusion in each direction
            5. State-dependent (D or α depend on m): Nonlinear PDEs

        Drift Specification:
            drift_field can be:
            - None: Zero drift α = 0 (pure diffusion)
            - np.ndarray: Precomputed drift field α(t,x)
              Shape: (Nt+1, Nx) in 1-D; in n-D the solver's own (CONVENTIONS § 8)
            - Callable: Function α(t, x, m) -> drift

        Volatility Specification (the problem's own rule):
            volatility can be:
            - None: Use problem.volatility, with the kind declared on the problem
            - float: Constant isotropic volatility σ → D = σ²/2 (no kind)
            - array with volatility_kind="field": one σ per grid point, spatial or (Nt+1, *grid)
            - array with volatility_kind="tensor": a (d, k) noise matrix Σ → D = ΣΣᵀ/2, constant
              or per point (*grid, d, k). A per-axis (σ₀, σ₁, ...) is np.diag of it, as a tensor.
            - Callable σ(t, x, m), read per point; volatility_kind="tensor" for Σ(t, x, m)

            An array without volatility_kind is refused: a (d, d) tensor and a d x d field have the
            same shape. volatility is the SDE noise coefficient σ or Σ, converted internally to the
            diffusion D.

        Args:
            M_initial: Initial density M(0,x) at t=0
                Shape: (Nx,) for 1D, (Nx, Ny) for 2D, etc.

            drift_field: Drift field specification (optional):
                - None: Zero drift
                - np.ndarray: Precomputed drift α(t,x)
                - Callable: Function α(t, x, m) -> drift
                Default: None

            volatility: Volatility override (optional); see Volatility Specification above.
                Default: None (the problem's own)

            volatility_kind: "field" or "tensor" for an array volatility, optionally "tensor" for
                a callable. Default: None

            source_term: Source term for MMS verification (optional):
                - None: No source term (default, standard PDE)
                - Callable: Function S(t, x_grid) -> np.ndarray
                  Evaluated analytically at each timestep.
                  Used for Method of Manufactured Solutions verification.
                Default: None

            show_progress: Display progress bar for timesteps
                Default: True

        Returns:
            Density evolution M(t,x) over time
            Shape: (Nt+1, Nx) or (Nt+1, Nx, Ny) etc.

        Examples:
            # Pure diffusion (heat equation, D>0, α=0)
            >>> M = solver.solve_fp_system(m0)

            # MFG optimal control (isotropic diffusion)
            >>> drift = -problem.compute_gradient(U_hjb) / problem.control_cost
            >>> M = solver.solve_fp_system(m0, drift_field=drift)

            # Anisotropic diffusion: a diagonal noise matrix, D = ΣΣᵀ/2
            >>> Sigma = np.diag([0.3, 0.7])  # Different in x,y directions
            >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=Sigma, volatility_kind="tensor")

            # State-dependent volatility
            >>> sigma = lambda t, x, m: 0.1 * (1 + m)  # Increases with density
            >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=sigma)

            # Pure advection (D=0, α≠0)
            >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=0.0)

            # Spatially varying volatility, one value per point and time
            >>> sigma_field = create_spatially_varying_volatility(...)  # (Nt+1, Nx)
            >>> M = solver.solve_fp_system(m0, drift_field=drift, volatility=sigma_field, volatility_kind="field")

        Note:
            For MFG problems:
            - drift = -∇U / λ (user computes externally)
            - volatility = problem.volatility (default) or the override
            This gives full control over both drift and diffusion.

        Drift helpers:

            >>> from mfgarchon.utils.drift_helpers import (
            ...     zero_drift,
            ...     prescribed_drift,
            ...     density_dependent_drift,
            ...     composite_drift,
            ... )

            They return callables, which FPFDMSolver and FPParticleSolver take.
        """
