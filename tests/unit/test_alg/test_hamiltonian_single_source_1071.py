"""`HamiltonianBase.evaluate` and the volatility it is handed (#1071)."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.core.hamiltonian import (
    HEvalState,
    QuadraticControlCost,
    SeparableHamiltonian,
)


def _batch():
    rng = np.random.default_rng(1)
    return np.linspace(0.0, 1.0, 9)[:, None], rng.uniform(0.1, 1.0, size=9), rng.uniform(-1.0, 1.0, size=(9, 1))


def test_evaluate_hands_back_the_volatility_it_is_given():
    """Class 1. Regression: evaluate() ignores the volatility its caller hands it. A scalar sigma is broadcast to one
    value per point of the state, the contract its docstring states."""
    H = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.5), coupling=lambda m: m**2)
    x, m, p = _batch()
    hv = H.evaluate(HEvalState(x=x, p=p, m=m, t=0.2), 0.7)
    np.testing.assert_array_equal(hv.volatility, np.full(x.shape[0], 0.7))


def test_evaluate_refuses_a_volatility_that_is_not_finite():
    """Class 1. Regression: a volatility of ``None`` is read as numpy reads it, a NaN, and handed back with no error.
    The refusal is a ``ValueError`` naming the argument."""
    H = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))
    x, m, p = _batch()
    with pytest.raises(ValueError, match="volatility"):
        H.evaluate(HEvalState(x=x, p=p, m=m, t=0.0), None)
