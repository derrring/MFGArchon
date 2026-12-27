"""
Factories: the HJB-FP solver pair of a scheme, a computational backend, and the classic LQ-MFG conditions.

To solve a problem, call ``problem.solve()``.
"""

from .backend_factory import BackendFactory, create_backend_for_problem, print_backend_info
from .problem_factories import (
    lq_mfg_initial_density,
    lq_mfg_terminal_cost,
)
from .scheme_factory import create_paired_solvers, get_recommended_scheme

__all__ = [
    "lq_mfg_initial_density",
    "lq_mfg_terminal_cost",
    "create_paired_solvers",
    "get_recommended_scheme",
    "BackendFactory",
    "create_backend_for_problem",
    "print_backend_info",
]
