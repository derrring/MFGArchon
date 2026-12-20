"""
Framework extensions for MFG problems.

Extensions provide optional problem formulations beyond the core MFGProblem:
- Network MFG: `NetworkHamiltonian` (`extensions.topology`), the Hamiltonian of a problem on a network geometry

Note: Variational MFG lives in mfgarchon.alg.optimization.variational_problem
(VariationalMFGProblem, VariationalMFGComponents). Its solver stack is
experimental and blocked by Issue #1342.
"""

__all__: list[str] = []
