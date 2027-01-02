"""
Implicit solver for the heat equation using theta method.

Solves: ∂T/∂t = α ∂²T/∂x² (1D) or ∂T/∂t = α ∇²T (nD)

Uses theta-method time discretization:
    (I - θ·α·dt·L)·T^{n+1} = (I + (1-θ)·α·dt·L)·T^n + dt·α·b + dt·f

Where L·T + b is the discrete Laplacian, b coming from the walls' values, f is the forcing at t = 0, and:
    - θ = 0.5: Crank-Nicolson (2nd-order accurate, unconditionally stable)
    - θ = 1.0: Backward Euler (1st-order accurate, damps the highest modes)
    - θ = 0.0: Forward Euler (explicit, CFL-limited)

The step is unconditionally stable for θ >= 1/2; below that it has a CFL limit.
"""

import warnings
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.base import CartesianGrid
from mfgarchon.geometry.boundary import BoundaryConditions
from mfgarchon.operators.differential.constructors import laplacian_operator
from mfgarchon.types.callable_protocols import SOLVER_SOURCE_SLOTS, bind_user_callable
from mfgarchon.utils.pde_coefficients import points_of
from mfgarchon.utils.validation.functions import LIBRARY


class ImplicitHeatSolver:
    """
    Implicit solver for heat equation using theta-method.

    Unconditionally stable for ``theta >= 1/2``.

    Examples
    --------
    >>> from mfgarchon.geometry import TensorProductGrid
    >>> from mfgarchon.geometry.boundary import neumann_bc
    >>> bc = neumann_bc(dimension=1)
    >>> grid = TensorProductGrid(bounds=[(0, 1)], Nx=[100], boundary_conditions=bc)
    >>> solver = ImplicitHeatSolver(grid, alpha=0.01, bc=bc, theta=0.5)
    >>>
    >>> # Initial condition
    >>> T0 = np.exp(-50 * (grid.coordinates[0] - 0.5)**2)
    >>>
    >>> # Solve with large timestep (CFL = 10)
    >>> dt = 10 * grid.spacing[0]**2 / solver.alpha  # CFL = 10
    >>> T = solver.solve_step(T0, dt)
    """

    def __init__(
        self,
        grid: TensorProductGrid,
        alpha: float,
        bc: BoundaryConditions,
        theta: float = 0.5,
        forcing: Callable | None = None,
    ):
        """
        Initialize implicit heat solver.

        Parameters
        ----------
        grid : TensorProductGrid
            Spatial grid for discretization.
        alpha : float
            Thermal diffusivity (m²/s). For heat equation: α = k/(ρ·c_p).
        bc : BoundaryConditions
            Boundary conditions for heat equation.
        theta : float, default=0.5
            Theta-method parameter:
                - 0.5: Crank-Nicolson (2nd-order, unconditionally stable)
                - 1.0: Backward Euler (1st-order, more stable for rough data)
                - 0.0: Forward Euler (explicit)
            Below 1/2 a step is stable up to a limit, past which the solver warns.
        forcing : callable, optional
            Source term f(x, t). If None, assumes f = 0. Every step evaluates it at t = 0, so a forcing that depends
            on time is not followed (#2615).

        Notes
        -----
        The first step at a given ``dt`` factors the system matrix by sparse LU, and later steps at the same ``dt``
        reuse the factors.
        """
        # The forcing is evaluated on the grid's node axes, which only CartesianGrid declares.
        if not isinstance(grid, CartesianGrid):
            raise TypeError(
                f"ImplicitHeatSolver solves on a CartesianGrid, the type that declares node coordinates and their "
                f"order; got a {type(grid).__name__} (#2490)."
            )
        self.grid = grid
        self.alpha = alpha
        self.bc = bc
        self.theta = theta
        self.forcing = forcing
        self._forcing = (
            bind_user_callable(forcing, SOLVER_SOURCE_SLOTS, role="forcing") if forcing is not None else None
        )

        # Validate theta
        if not 0.0 <= theta <= 1.0:
            raise ValueError(f"theta must be in [0, 1], got {theta}")

        self.laplacian_op = laplacian_operator(grid, bc=bc)

        self.laplacian_matrix = self.laplacian_op.as_scipy_sparse()
        self.boundary_term = alpha * self.laplacian_op.boundary_term  # what the walls' values add to dT/dt

        # Precompute system matrices
        self._build_system_matrices()

    def _build_system_matrices(self):
        """
        Build and factor the system matrices for theta-method.

        Constructs:
            A_lhs = I - θ·α·dt·L   (implicit term)
            A_rhs = I + (1-θ)·α·dt·L   (explicit term)

        Note: We don't know dt yet, so we store the pattern and will
        scale by dt in solve_step().
        """
        N = self.grid.num_spatial_points
        identity_matrix = sp.eye(N, format="csr")

        # Store base matrices (without dt scaling)
        # A_lhs = I - θ·α·dt·L => I + θ·α·(-dt·L)
        # A_rhs = I + (1-θ)·α·dt·L

        # We'll construct: A_lhs_base = I, A_rhs_base = I
        # and L_scaled = α·L, then apply dt·theta in solve_step()

        self.identity_matrix = identity_matrix
        self.L = self.laplacian_matrix  # Sparse matrix with BC incorporated

        # For efficiency: precompute α·L
        self.alpha_L = self.alpha * self.L

        # We'll build the actual system matrix in solve_step() based on dt
        self._solver = None  # Will be created on first solve_step call
        self._last_dt = None  # Track if dt changes (requires refactorization)

    def solve_step(self, T_prev: np.ndarray, dt: float) -> np.ndarray:
        """
        Solve one timestep: T^{n+1} = solve((I - θ·α·dt·L), rhs).

        Parameters
        ----------
        T_prev : np.ndarray
            Temperature field at previous timestep, shape (Nx,) or (Nx, Ny, ...).
        dt : float
            Timestep size. Where ``theta < 1/2``, one past the limit of stability is taken with a warning.

        Returns
        -------
        T_next : np.ndarray
            Temperature field at next timestep, same shape as T_prev.
        """
        # Flatten if multidimensional
        original_shape = T_prev.shape
        T_flat = T_prev.ravel()

        # Build system matrix if dt changed or first call
        if self._solver is None or self._last_dt != dt:
            self._build_solver_for_dt(dt)
            self._last_dt = dt

        # Right-hand side: (I + (1-θ)·α·dt·L)·T^n + dt·α·b, with b the boundary term
        rhs = (
            self.identity_matrix @ T_flat + (1.0 - self.theta) * dt * (self.alpha_L @ T_flat) + dt * self.boundary_term
        )

        # The forcing, evaluated at t = 0 at every step (#2615)
        if self.forcing is not None:
            f_values = np.asarray(self._forcing(t=0.0, x=points_of(self.grid.coordinates, self.grid.dimension)))
            rhs += dt * f_values.ravel()

        # Solve: (I - θ·α·dt·L)·T^{n+1} = rhs
        T_next_flat = self._solver(rhs)

        # Reshape back to original shape
        T_next = T_next_flat.reshape(original_shape)

        return T_next

    def _build_solver_for_dt(self, dt: float):
        """
        Build and factor the linear system for given timestep dt.

        Constructs: A = I - θ·α·dt·L
        Factorizes using sparse LU decomposition.
        """
        # Left-hand side: A = I - θ·α·dt·L
        A_lhs = self.identity_matrix - self.theta * dt * self.alpha_L

        # The step multiplies a mode of -L's eigenvalue s by (1 - (1 - theta) alpha dt s) / (1 + theta alpha dt s), which stays
        # above -1 up to alpha dt s (1 - 2 theta) = 2. No eigenvalue exceeds the largest row sum of |L| (Gershgorin).
        growth = (1.0 - 2.0 * self.theta) * abs(self.alpha_L).sum(axis=1).max() / 2.0
        if dt * growth > 1.0 + 1e-12:
            warnings.warn(
                f"ImplicitHeatSolver: dt={dt:.6g} is past {1.0 / growth:.6g}, up to which the step is sure to be stable at "
                f"theta={self.theta:.6g}. Past it an error may grow from one step to the next.",
                UserWarning,
                skip_file_prefixes=(LIBRARY,),
            )

        try:
            lu = spla.splu(A_lhs.tocsc())  # LU decomposition
            self._solver = lambda rhs: lu.solve(rhs)
        except RuntimeError as e:
            # Fallback to iterative solver if direct solver fails
            print(f"Warning: Direct solver failed ({e}), using iterative GMRES")
            self._solver = lambda rhs: spla.gmres(A_lhs, rhs, atol=1e-8)[0]

    def solve_multiple_steps(self, T_initial: np.ndarray, dt: float, num_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Solve multiple timesteps with fixed dt.

        Parameters
        ----------
        T_initial : np.ndarray
            Initial temperature field.
        dt : float
            Timestep size (fixed for all steps).
        num_steps : int
            Number of timesteps to solve.

        Returns
        -------
        T_history : np.ndarray
            Temperature field history, shape (num_steps+1, *T_initial.shape).
        times : np.ndarray
            Time points, shape (num_steps+1,).

        Examples
        --------
        >>> solver = ImplicitHeatSolver(grid, alpha=0.01, bc=neumann_bc(1))
        >>> T0 = initial_condition(grid)
        >>> T_history, times = solver.solve_multiple_steps(T0, dt=0.01, num_steps=100)
        >>> T_final = T_history[-1]  # Final temperature
        """
        # Allocate storage
        T_history = np.zeros((num_steps + 1, *T_initial.shape))
        T_history[0] = T_initial

        times = np.arange(num_steps + 1) * dt

        # Time stepping
        T_current = T_initial.copy()
        for n in range(num_steps):
            T_current = self.solve_step(T_current, dt)
            T_history[n + 1] = T_current

        return T_history, times

    def get_cfl_number(self, dt: float) -> float:
        """
        Compute CFL number for given timestep.

        CFL = α·dt / (dx_min)²

        Stability asks for a bound on it only where theta < 1/2: in d dimensions on an isotropic grid, CFL <= 1 / (2 d
        (1 - 2 theta)).

        Parameters
        ----------
        dt : float
            Timestep size.

        Returns
        -------
        cfl : float
            CFL number.
        """
        dx_min = min(self.grid.spacing)
        cfl = self.alpha * dt / dx_min**2
        return cfl

    def __repr__(self):
        """String representation."""
        scheme_name = {0.5: "Crank-Nicolson", 1.0: "Backward Euler", 0.0: "Forward Euler"}.get(
            self.theta, f"Theta-method (θ={self.theta})"
        )

        return (
            f"ImplicitHeatSolver(\n"
            f"  scheme={scheme_name},\n"
            f"  alpha={self.alpha},\n"
            f"  grid=({self.grid.dimension}D, {self.grid.num_spatial_points} points),\n"
            f"  bc={self.bc.uniform_segment.bc_type if self.bc.is_uniform else 'mixed'}\n"
            f")"
        )
