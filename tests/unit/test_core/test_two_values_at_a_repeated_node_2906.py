"""#2906: the two ends of a periodic axis are one point, and an input with two values there is refused where the problem is
built. Without the refusal the solve uses one of the two values, or both, and reports convergence."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.coupling_costs import PotentialCost
from mfgarchon.core.hamiltonian import HamiltonianBase, QuadraticControlCost, SeparableHamiltonian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.types.callable_protocols import ReadsDisagreeError
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore:initial density mass")

N, NT = 9, 4
X = np.linspace(0.0, 1.0, N)


def _build(d=1, length=1.0, m_initial=None, u_terminal=None, potential=None, hamiltonian=None, model=None, **sources):
    return MFGProblem(
        model=Model(
            hamiltonian=hamiltonian or SeparableHamiltonian(QuadraticControlCost(1.0), potential=potential),
            **{"volatility": 0.3, **(model or {})},
        ),
        domain=TensorProductGrid(bounds=[(0.0, length)] * d, Nx_points=[N] * d, periodic_dims=tuple(range(d))),
        conditions=Conditions(
            m_initial=m_initial or (lambda x: 1.0 + 0.0 * x[0]), u_terminal=u_terminal or (lambda x: 0.0 * x[0]), T=0.4
        ),
        Nt=NT,
        **sources,
    )


def _kinetic(f):
    class _Own(HamiltonianBase):
        def __call__(self, t, x, p, m):
            return 0.5 * (1.0 + 0.5 * f(np.asarray(x[0]))) * np.sum(np.asarray(p) ** 2, axis=-1)

    return _Own()


#: Each input of a problem that is read at x, as (the name it is refused under, the problem that holds f there). One row
#: for each read of the check: a read that raises is left to the solve, so one that always raises would show nowhere else.
INPUTS = [
    ("u_terminal", lambda f: _build(u_terminal=lambda x: f(x[0]))),
    ("m_initial", lambda f: _build(m_initial=lambda x: 1.0 + 0.5 * f(x[0]))),
    ("m_initial", lambda f: _build(length=1e13, m_initial=lambda x: (1.0 + 0.5 * f(x[0] / 1e13)) / 1e13)),
    ("volatility", lambda f: _build(model={"volatility": lambda t, x, m: 0.3 + 0.1 * t * f(x[0])})),
    ("volatility", lambda f: _build(model={"volatility": 0.3 + 0.1 * f(X), "volatility_kind": "field"})),
    (
        "volatility",
        lambda f: _build(
            model={
                "volatility": np.array([0.3 + 0.1 * n * f(X) for n in range(NT + 1)]),
                "volatility_kind": "field",
            }
        ),
    ),
    (
        "volatility",
        lambda f: _build(
            d=2,
            model={
                "volatility": lambda t, x, m: np.diag([0.3, 0.3 + 0.1 * t * f(x[1])]),
                "volatility_kind": "tensor",
            },
        ),
    ),
    ("hamiltonian", lambda f: _build(potential=lambda t, x: t * f(x[0]))),
    ("hamiltonian", lambda f: _build(d=2, potential=lambda t, x: f(x[1]))),
    ("hamiltonian", lambda f: _build(hamiltonian=_kinetic(f))),
    ("hamiltonian", lambda f: _build(state_penalty=lambda x: 1.0 + f(x[0]))),
    ("source_term_hjb", lambda f: _build(source_term_hjb=lambda t, x: t * f(x[0]))),
    ("source_term_hjb", lambda f: _build(source_term_hjb=lambda t, x: f(X))),
    ("source_term_fp", lambda f: _build(source_term_fp=lambda t, x: 0.1 * t * f(x[0]))),
    ("coupling_cost", lambda f: _build(model={"coupling_cost": PotentialCost(lambda x: f(x[0]))})),
    ("terminal_coupling", lambda f: _build(model={"terminal_coupling": PotentialCost(lambda x: f(x[0]))})),
]


def _wave(x):
    return np.sin(2 * np.pi * np.asarray(x))


def _single_precision(x):
    return np.sin(np.asarray(2 * np.pi * np.asarray(x) - 0.4, dtype=np.float32))


def _zero(x):
    z = 2 * np.pi * np.asarray(x) - 1.6
    return np.sin(z) ** 2 + np.cos(z) ** 2 - 1.0


def test_an_input_with_two_values_at_a_repeated_node_is_refused_by_name():
    """Each input holds x where a function of x modulo the period belongs. The control hands each input a function whose
    two reads differ by rounding, which is no second value: a wave that is zero at the ends, one in single precision, and
    a function that is zero up to rounding everywhere. The rest: a large wave that is zero at the ends and at some
    t_n, so only its values elsewhere show that its gap is small; a value of u whose terms cancel, of size L^2/T on a long
    box and of size 1 on a short one; and a penalty on v, which is zero up to rounding at v = u_terminal."""
    for name, build in INPUTS:
        with pytest.raises(ValidationError, match=rf"\({name}\)"):
            build(lambda x: np.asarray(x) * 1.0)
    for f in (_wave, _single_precision, _zero):
        assert f(0.0) != f(1.0)
        for _, build in INPUTS:
            build(f)
    _build(potential=lambda t, x: 1e6 * np.cos(np.pi * t / 0.4) * _wave(x[0]))
    _build(length=1e5, u_terminal=lambda x: 1e10 * _zero(x[0] / 1e5))
    _build(length=1e-3, u_terminal=lambda x: _zero(x[0] / 1e-3))
    _build(
        u_terminal=lambda x: np.sin(2 * np.pi * x[0] - 0.4),
        source_term_hjb=lambda t, x, v: 1e3 * np.maximum(_single_precision(x[0]) - v, 0.0),
    )


def test_the_check_does_not_stand_for_the_solves_own_comparison_of_reads():
    """A body that takes the mean of m near one point, and the mean over the whole grid on a batch. At the check's uniform
    density the two agree. A record of that read would let the solve use the wrong mean without an error."""

    def local_mean(x, m):
        return np.average(m, weights=np.exp(-50.0 * np.sin(np.pi * (X - x[0])) ** 2))

    problem = _build(m_initial=lambda x: 1.0 + 0.5 * _wave(x[0]), source_term_hjb=local_mean)
    with pytest.raises(ReadsDisagreeError, match="local_mean"):
        problem.solve(verbose=False)
