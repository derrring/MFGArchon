"""
Continuation methods for tracking MFG equilibrium branches.

- HomotopyContinuation: Predictor-corrector for equilibrium branches
- BifurcationPoint: Detected bifurcation metadata
"""

from .homotopy import BifurcationPoint, ContinuationResult, HomotopyContinuation

__all__ = [
    "HomotopyContinuation",
    "ContinuationResult",
    "BifurcationPoint",
]
