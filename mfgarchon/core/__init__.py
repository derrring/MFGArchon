"""
The description of an MFG problem: the problem and its components, the Hamiltonians and Lagrangians, and what the
solvers read of them.
"""

from mfgarchon.geometry import BoundaryConditions

from .base_problem import CartesianGridMFGProtocol, MFGProblemProtocol
from .derivatives import (
    DerivativeTensors,
    from_multi_index_dict,
    to_multi_index_dict,
)
from .hamiltonian import (
    BoundedControlCost,
    BoundedHamiltonian,
    CongestionHamiltonian,
    ControlCostBase,
    DualHamiltonian,
    DualLagrangian,
    HamiltonianBase,
    HamiltonianValues,
    HEvalState,
    L1ControlCost,
    L1Hamiltonian,
    LagrangianBase,
    MFGOperatorBase,
    QuadraticControlCost,
    QuadraticHamiltonian,
    QuadraticMFGHamiltonian,
    Regularizer,
    SeparableHamiltonian,
    create_hamiltonian,
)
from .mfg_components import (
    ConditionsMixin,
    HamiltonianMixin,
    MFGComponents,
)
from .mfg_problem import MFGProblem
from .model import Conditions, Model

__all__ = [
    "BoundaryConditions",
    "MFGProblemProtocol",
    "CartesianGridMFGProtocol",
    "DerivativeTensors",
    "from_multi_index_dict",
    "to_multi_index_dict",
    "MFGProblem",
    "MFGComponents",
    "Model",
    "Conditions",
    "HamiltonianMixin",
    "ConditionsMixin",
    "MFGOperatorBase",
    "ControlCostBase",
    "QuadraticControlCost",
    "QuadraticHamiltonian",
    "L1ControlCost",
    "L1Hamiltonian",
    "BoundedControlCost",
    "BoundedHamiltonian",
    "HamiltonianBase",
    "HEvalState",
    "HamiltonianValues",
    "Regularizer",
    "SeparableHamiltonian",
    "CongestionHamiltonian",
    "QuadraticMFGHamiltonian",
    "create_hamiltonian",
    "LagrangianBase",
    "DualHamiltonian",
    "DualLagrangian",
]
