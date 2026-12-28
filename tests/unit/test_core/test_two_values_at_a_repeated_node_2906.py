"""#2906: the two ends of a periodic axis are one point, and an array of the problem with two values there is refused where
the problem is built. Without the refusal the solve uses one of the two values, or both, and reports convergence."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

N, NT = 9, 4
X = np.linspace(0.0, 1.0, N)


def _build(d=1, length=1.0, m_initial=None, u_terminal=None, volatility=0.3, kind=None):
    return MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)),
            volatility=volatility,
            **({} if kind is None else {"volatility_kind": kind}),
        ),
        domain=TensorProductGrid(bounds=[(0.0, length)] * d, Nx_points=[N] * d, periodic_dims=tuple(range(d))),
        conditions=Conditions(
            m_initial=m_initial or (lambda x: 1.0 + 0.0 * x[0]), u_terminal=u_terminal or (lambda x: 0.0 * x[0]), T=0.4
        ),
        Nt=NT,
    )


#: Each array that the check reads, as (the name it is refused under, the problem that holds f there).
INPUTS = [
    ("u_terminal", lambda f: _build(u_terminal=lambda x: f(x[0]))),
    ("m_initial", lambda f: _build(d=2, m_initial=lambda x: 1.0 + 0.5 * f(x[0]))),
    ("volatility", lambda f: _build(volatility=0.3 + 0.1 * f(X), kind="field")),
    ("volatility", lambda f: _build(volatility=np.array([0.3 + 0.1 * n * f(X) for n in range(NT + 1)]), kind="field")),
    (
        "volatility",
        lambda f: _build(d=2, volatility=np.array([[np.diag([0.3, 0.3 + 0.1 * v]) for v in f(X)]] * N), kind="tensor"),
    ),
]


def _wave(x):
    return np.sin(2 * np.pi * np.asarray(x))


def _single_precision(x):
    return np.sin(np.asarray(2 * np.pi * np.asarray(x) - 0.4, dtype=np.float32))


def _zero(x):
    z = 2 * np.pi * np.asarray(x) - 1.6
    return np.sin(z) ** 2 + np.cos(z) ** 2 - 1.0


def test_an_array_with_two_values_at_a_repeated_node_is_refused_by_name():
    """Each array holds x where a function of x modulo the period belongs. The control gives each a wave whose two values
    differ by rounding, in double precision and in single, and ``u_terminal`` a value that is zero up to the rounding of its
    terms: of size 1 on a short box, and of size L^2/T on a long one."""
    for name, build in INPUTS:
        with pytest.raises(ValidationError, match=rf"\({name}\)"):
            build(lambda x: np.asarray(x) * 1.0)
    for f in (_wave, _single_precision):
        assert f(0.0) != f(1.0)
        for _, build in INPUTS:
            build(f)
    assert _zero(0.0) != _zero(1.0)
    _build(length=1e-3, u_terminal=lambda x: _zero(x[0] / 1e-3))
    _build(length=1e5, u_terminal=lambda x: 1e10 * _zero(x[0] / 1e5))
