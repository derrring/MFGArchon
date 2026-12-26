"""Finite Element Exterior Calculus (FEEC) — mixed structure-preserving discretization scaffold.

See ``discretization.py`` for the scope: the building blocks are provided; the coupled saddle-point solve,
positivity, the nonlinear-Hamiltonian coupling and a symplectic time step are not.
"""

from __future__ import annotations

from mfgarchon.alg.numerical.feec.discretization import (
    MixedWeakFormDiscretization,
    RaviartThomasDiscretization,
)

__all__ = ["MixedWeakFormDiscretization", "RaviartThomasDiscretization"]
