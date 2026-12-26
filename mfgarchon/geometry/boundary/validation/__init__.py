"""
Boundary Condition Validation Tools.

Developer tools for validating BC implementations, not user-facing runtime checks.

``spectral_diagnostics`` reports measured spectral quantities of a discretized operator and returns **no stability
verdict**. See ``spectral.py`` for what the reported quantities do and do not prove.

Boundary-condition correctness is validated in this repository by exactness against an external field, discrete
conservation, and measured order of accuracy under refinement.
"""

from mfgarchon.geometry.boundary.validation.spectral import (
    SpectralDiagnostics,
    spectral_diagnostics,
)

__all__ = [
    "SpectralDiagnostics",
    "spectral_diagnostics",
]
