"""
Framework extensions for MFG problems.

Extensions provide optional problem formulations beyond the core MFGProblem:
- Network MFG: `NetworkHamiltonian` (`extensions.topology`), the Hamiltonian of a problem on a network geometry
- Multi-population MFG: Heterogeneous K-population games

Import from here for extended functionality:
    from mfgarchon.extensions import MultiPopulationMFGProblem

Note: Variational MFG lives in mfgarchon.alg.optimization.variational_problem
(VariationalMFGProblem, VariationalMFGComponents). Its solver stack is
experimental and blocked by Issue #1342.
"""

from .multi_population import MultiPopulationMFGProblem, MultiPopulationMFGProtocol

__all__ = [
    # Multi-population MFG
    "MultiPopulationMFGProblem",
    "MultiPopulationMFGProtocol",
]
