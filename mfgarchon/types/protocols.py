"""
Structural protocols of a problem, a solver, a result and a configuration, for a type checker. The library's own
classes do not derive from them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from numpy.typing import NDArray


@runtime_checkable
class MFGProblem(Protocol):
    """
    A problem read through methods.
    """

    def get_domain_bounds(self) -> tuple[float, float]:
        """Get spatial domain bounds (xmin, xmax)."""
        ...

    def get_time_horizon(self) -> float:
        """Get time horizon T."""
        ...

    def evaluate_hamiltonian(self, x: float, p: float, m: float, t: float) -> float:
        """Evaluate Hamiltonian H(x, p, m, t)."""
        ...

    def get_m_initial(self) -> NDArray:
        """Get initial density m_0(x), the problem's one source of it."""
        ...

    def get_initial_value_function(self) -> NDArray:
        """Get initial value function u_0(x) (or terminal condition)."""
        ...


@runtime_checkable
class MFGSolver(Protocol):
    """
    An object with ``solve(problem)``.
    """

    def solve(self, problem: MFGProblem, **kwargs) -> MFGResult:
        """
        The solution of ``problem``.
        """
        ...


@runtime_checkable
class MFGResult(Protocol):
    """
    A solution: u, m, whether it converged and in how many iterations.
    """

    @property
    def u(self) -> NDArray:
        """Value function u(t, x)."""
        ...

    @property
    def m(self) -> NDArray:
        """Density function m(t, x)."""
        ...

    @property
    def converged(self) -> bool:
        """Whether the solver converged."""
        ...

    @property
    def iterations(self) -> int:
        """Number of iterations performed."""
        ...

    def plot_solution(self, **kwargs) -> None:
        """Plot the solution (u and m)."""
        ...

    def export_data(self, filename: str) -> None:
        """Export solution data to file."""
        ...


@runtime_checkable
class SolverConfig(Protocol):
    """
    A solver's parameters: an iteration cap, a tolerance, and others by name.
    """

    @property
    def max_iterations(self) -> int:
        """Maximum number of iterations."""
        ...

    @property
    def tolerance(self) -> float:
        """Convergence tolerance."""
        ...

    def get_parameter(self, name: str, default: Any = None) -> Any:
        """Get a configuration parameter."""
        ...


# === The two half-solvers ===


@runtime_checkable
class HJBSolverProtocol(Protocol):
    """
    An HJB solver with a ``solve`` of its own. A coupling loop does not call it: it calls ``solve_hjb_system``, which
    this protocol does not declare.

    A solver handed to a coupling loop also carries ``problem``, the problem it was built for: the loop compares its
    geometry, T and Nt with those of the problem it solves, and refuses a solver without one by name. A solver whose
    DOFs sit at points of its own, not its geometry's, declares them as ``dof_points``, an (N, d) array in the DOFs'
    order, and the loop requires them to equal the points of the problem it solves, bit for bit; on an implicit domain,
    whose data have no fixed points (#2778), it refuses them. A solver that reads a discount names
    ``discount_rate=None`` among the parameters of its ``solve_hjb_system``. A loop hands it over where the problem has
    one, refuses a solver that does not name it there, and refuses one whose own problem has another rate, or has one where
    the other has none.
    """

    def solve(
        self,
        m: NDArray,
        dt: float | None = None,
        **kwargs,
    ) -> NDArray:
        """
        The value function u(t, x) at every time step, for a density m given at every time step.

        Args:
            m: Density field m(t, x) at all time steps
            dt: Time step (optional, can be inferred from problem)
            **kwargs: Additional solver parameters
        """
        ...


@runtime_checkable
class FPSolverProtocol(Protocol):
    """
    An FP solver with a ``solve`` of its own. A coupling loop does not call it: it calls ``solve_fp_system``, which
    this protocol does not declare.

    A solver handed to a coupling loop also carries ``problem``, the problem it was built for: the loop compares its
    geometry, T and Nt with those of the problem it solves, and refuses a solver without one by name. A solver whose
    DOFs sit at points of its own, not its geometry's, declares them as ``dof_points``, an (N, d) array in the DOFs'
    order, and the loop requires them to equal the points of the problem it solves, bit for bit; on an implicit domain,
    whose data have no fixed points (#2778), it refuses them.
    """

    def solve(
        self,
        u: NDArray,
        dt: float | None = None,
        **kwargs,
    ) -> NDArray:
        """
        The density m(t, x) at every time step, for a value function u given at every time step.

        Args:
            u: Value function u(t, x) at all time steps
            dt: Time step (optional, can be inferred from problem)
            **kwargs: Additional solver parameters
        """
        ...
