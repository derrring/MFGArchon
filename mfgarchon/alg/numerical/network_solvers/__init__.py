"""
Network MFG Solvers.

Solvers for Mean Field Games on graph/network domains.

Solvers:
- HJBNetworkSolver: HJB solver for network/graph domains
- FPNetworkSolver: Fokker-Planck solver for network/graph domains
"""

from .fp_network import FPNetworkSolver
from .hjb_network import NetworkHJBSolver

# Alias for consistent naming convention
HJBNetworkSolver = NetworkHJBSolver

__all__ = [
    "FPNetworkSolver",
    "HJBNetworkSolver",  # Alias
    "NetworkHJBSolver",  # Original name
]
