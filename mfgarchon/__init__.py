from .utils.version import MFGARCHON_VERSION as _MFGARCHON_VERSION

__version__ = _MFGARCHON_VERSION

from .alg.numerical.fp_solvers.fp_particle import KDENormalization
from .alg.optimization.variational_problem import (
    VariationalMFGComponents,
    VariationalMFGProblem,
)
from .config import MFGSolverConfig
from .core.hamiltonian import (
    # Control cost classes (original)
    ControlCostBase,
    # Dual classes (Legendre transform)
    DualHamiltonian,
    DualLagrangian,
    # Full MFG Hamiltonian classes (Issue #673)
    HamiltonianBase,
    # Lagrangian classes (Issue #651, #904)
    LagrangianBase,
    QuadraticControlCost,
    QuadraticMFGHamiltonian,
    SeparableHamiltonian,
    SeparableLagrangian,
)
from .core.mfg_problem import (
    MFGComponents,
    MFGProblem,
)
from .core.model import Conditions, Model
from .geometry import (
    BoundaryConditions,
    GridNetwork,
    NetworkBackendType,
    NetworkData,
    NetworkType,
    OperationType,
    RandomNetwork,
    ScaleFreeNetwork,
    compute_network_statistics,
    create_network,
    get_backend_manager,
    set_preferred_backend,
)
from .types import NumericalScheme

# Always False, and not about what `MFGProblem` solves: it takes a domain of any dimension.
HIGHDIM_MFG_AVAILABLE = False

# Interactive research reporting
from .utils.notebooks.reporting import (  # noqa: E402, F401
    MFGNotebookReporter,
    create_comparative_analysis,
    create_mfg_research_report,
)


# Optional dependency utilities
def show_optional_features() -> None:
    """
    Print each optional package: its version, or the command that installs it, and what the library uses it for.
    """
    from .utils.dependencies import show_optional_features as _show_features

    _show_features()


# Public API exports
__all__ = [
    # Geometry
    "BoundaryConditions",
    # General MFG factory
    # Network geometry
    "GridNetwork",
    # Solver enums and configuration
    "KDENormalization",
    "MFGComponents",
    "MFGProblem",
    # The model/domain/conditions form (Issue #875)
    "Model",
    "Conditions",
    # Hamiltonian/Lagrangian classes (Issues #651, #667, #673)
    "ControlCostBase",
    "QuadraticControlCost",
    "HamiltonianBase",
    "SeparableHamiltonian",
    "QuadraticMFGHamiltonian",
    "LagrangianBase",
    "SeparableLagrangian",
    "DualHamiltonian",
    "DualLagrangian",
    # Configuration
    "MFGSolverConfig",
    # Numerical schemes (Issue #580)
    "NumericalScheme",
    # Network backend
    "NetworkBackendType",
    "NetworkData",
    # Network MFG
    "NetworkType",
    "OperationType",
    "RandomNetwork",
    "ScaleFreeNetwork",
    # Variational MFG
    "VariationalMFGComponents",
    "VariationalMFGProblem",
    "compute_network_statistics",
    "create_network",
    "get_backend_manager",
    "set_preferred_backend",
    "show_optional_features",
]

__all__.extend(
    [
        "MFGNotebookReporter",
        "create_comparative_analysis",
        "create_mfg_research_report",
    ]
)
