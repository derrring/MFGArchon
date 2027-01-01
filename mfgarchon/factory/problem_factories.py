"""The classic LQ-MFG conditions: a terminal cost and an initial density. They are data for a problem, and the module
builds none: `MFGProblem` is the constructor (#1920).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "lq_mfg_initial_density",
    "lq_mfg_terminal_cost",
]


def lq_mfg_terminal_cost(Lx: float = 1.0) -> Callable[[tuple], float]:
    """Classic LQ-MFG terminal cost: g(x) = 5*(cos(2πx/L) + 0.4*sin(4πx/L)).

    Args:
        Lx: Domain length (default 1.0)

    Returns:
        Callable that computes terminal cost at position x

    Example:
        >>> problem = MFGProblem(
        ...     model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0))),
        ...     domain=grid,
        ...     conditions=Conditions(u_terminal=lq_mfg_terminal_cost(Lx=1.0), m_initial=lq_mfg_initial_density(), T=1.0),
        ...     Nt=50,
        ... )
    """
    import numpy as np

    def u_terminal(x: tuple) -> float:
        return 5 * (np.cos(x[0] * 2 * np.pi / Lx) + 0.4 * np.sin(x[0] * 4 * np.pi / Lx))

    return u_terminal


def lq_mfg_initial_density() -> Callable[[tuple], float]:
    """Classic LQ-MFG initial density: m_0(x) = 2 exp(-200 (x - 0.2)^2) + exp(-200 (x - 0.8)^2), for [0, 1].

    Returns:
        Callable that computes initial density at position x

    Note:
        Its mass on [0, 1] is about 3 sqrt(π/200) = 0.376, not 1. `MFGProblem` warns of it and does not normalise it.
        For a probability density divide by the mass; that changes the problem, since the coupling f(m) is then read
        at 2.66 times these values.

    Example:
        >>> problem = MFGProblem(
        ...     model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0))),
        ...     domain=grid,
        ...     conditions=Conditions(u_terminal=lq_mfg_terminal_cost(Lx=1.0), m_initial=lq_mfg_initial_density(), T=1.0),
        ...     Nt=50,
        ... )
    """
    import numpy as np

    def m_initial(x: tuple) -> float:
        return 2 * np.exp(-200 * (x[0] - 0.2) ** 2) + np.exp(-200 * (x[0] - 0.8) ** 2)

    return m_initial
