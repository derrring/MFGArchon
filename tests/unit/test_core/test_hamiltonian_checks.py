"""What building a problem refuses in a Hamiltonian (docs/user/CONVENTIONS.md, "What construction compares").

The HJB solvers read a Hamiltonian's value and its `dp`, and the FP solvers its control. Where they are not one
Hamiltonian's, a solve returns the answer to no problem, and no error. Each row below is one way to go wrong.
"""

from __future__ import annotations

import functools

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.alg.numerical.fp_solvers.fp_fvm import FPFVMSolver
from mfgarchon.alg.numerical.gfdm_components import PositiveQPFan
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver, HJBGFDMSolver, HJBSemiLagrangianSolver
from mfgarchon.alg.numerical.hjb_solvers.hjb_howard import HJBHowardSolver
from mfgarchon.core import hamiltonian as hm
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.implicit import Hyperrectangle
from mfgarchon.types.callable_protocols import ReadsDisagreeError
from mfgarchon.utils.pde_coefficients import fp_drift_coefficient
from mfgarchon.utils.validation import ValidationError

pytestmark = pytest.mark.filterwarnings("ignore")

T = 0.7


def _build(hamiltonian, d=1, **terms):
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0)] * d, Nx_points=[11, 7][:d], boundary_conditions=no_flux_bc(dimension=d)
    )
    return MFGProblem(
        model=Model(hamiltonian=hamiltonian, volatility=0.3),
        domain=grid,
        conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
        Nt=4,
        **terms,
    )


TERMS = {"potential": lambda t, x: np.cos(x[0]), "coupling": lambda m: m**2, "coupling_dm": lambda m: 2.0 * m}


def _altered(method, change, where=lambda t, x, p, m: True, **more):
    """The library's Hamiltonian, with ``change(value, p)`` for what one method returns where it is asked."""

    def altered(self, t, x, p, m):
        value = getattr(hm.SeparableHamiltonian, method)(self, t=t, x=x, p=p, m=m)
        return change(np.asarray(value, dtype=float), np.asarray(p)) if where(t, x, p, m) else value

    return type("Altered", (hm.SeparableHamiltonian,), {method: altered, **more})(hm.QuadraticControlCost(), **TERMS)


def _door(name, change, where=lambda state: True):
    """The same, for the method that a solver calls."""

    def door(self, state):
        value = getattr(hm.SeparableHamiltonian, name)(self, state)
        return change(value) if where(state) else value

    return type("Altered", (hm.SeparableHamiltonian,), {name: door})(hm.QuadraticControlCost(), **TERMS)


def _off(value, p=None):
    return 1.02 * value


def _slightly_off(value):
    return (1 + 1e-4) * value


def _second(value, p):
    return value * np.array([1.0, 1.02])


def _batch(t, x, p, m):
    return np.ndim(p) == 2


def _point(t, x, p, m):
    return np.ndim(p) == 1


def _where(condition):
    """At one point, where the condition holds."""
    return lambda t, x, p, m: np.ndim(p) == 1 and condition(t, x[0], p[0], m)


def _raises(self, t, x, p, m):
    raise NotImplementedError


def _raising(**methods):
    return type("Altered", (hm.SeparableHamiltonian,), dict.fromkeys(methods, _raises))(hm.QuadraticControlCost())


def _undefined(name, where, **more):
    """A method that raises at one point, where the condition holds."""

    def method(self, t, x, p, m):
        if _where(where)(t, x, p, m):
            raise ValueError
        return getattr(hm.SeparableHamiltonian, name)(self, t=t, x=x, p=p, m=m)

    return {name: method, **more}


def _at_rest(t, x, p, m):
    return p == 0


def _louder(self, t, x, p, m):
    """A value that no control nor dp of the library follows."""
    return hm.SeparableHamiltonian.__call__(self, t=t, x=x, p=p, m=m) + 0.01 * np.sum(np.asarray(p) ** 2, axis=-1)


def _of(methods):
    return type("Altered", (hm.SeparableHamiltonian,), methods)(hm.QuadraticControlCost(), **TERMS)


def _on_a_part(self, t, x, p, m):
    if np.any(np.asarray(x[0]) <= 0.65):
        raise ValueError
    return 0.5 * np.asarray(p)[0] ** 2 - 0.0 * m


def _large_at_the_wall(size):
    """A value with ``size`` added at x = 0, for the methods of `_of`."""

    def value(self, t, x, p, m):
        return hm.SeparableHamiltonian.__call__(self, t=t, x=x, p=p, m=m) + np.where(np.asarray(x[0]) == 0, size, 0.0)

    return {"__call__": value}


def _first_row(value, p):
    return np.broadcast_to(value[:1], value.shape)


#: name: (the Hamiltonian, the dimension, what the refusal names)
TWO_HAMILTONIANS = {
    "a control of the other sign": (_altered("optimal_control", lambda a, p: -a), 1, r"optimal_control\[0\]"),
    "a control's second component": (_altered("optimal_control", _second), 2, r"optimal_control\[1\]"),
    "a control of the two components, exchanged": (
        _altered("optimal_control", lambda a, p: -a[::-1], _point),
        2,
        r"optimal_control\[0\]",
    ),
    "a dp's second component": (_altered("dp", _second), 2, r"dH_dp\[1\]"),
    "a dm": (_altered("dm", _off), 1, "dH_dm"),
    "a dm that is right at m = 1": (_altered("dm", lambda value, p: -2.0 + 0.0 * value), 1, "dH_dm"),
    "a dm that is right at m = 0.5": (_altered("dm", lambda value, p: -1.0 + 0.0 * value), 1, "dH_dm"),
    "a control where the components have both signs": (
        _altered("optimal_control", _off, lambda t, x, p, m: np.ndim(p) == 1 and p[0] * p[-1] < 0),
        2,
        r"optimal_control\[0\]",
    ),
    "a control at an end of the second axis": (
        _altered("optimal_control", _off, lambda t, x, p, m: np.ndim(p) == 1 and x[1] == 1 and x[0] == 0.5),
        2,
        "optimal_control",
    ),
    "a value that dp does not follow": (
        _altered("__call__", lambda h, p: h + 0.5 * np.sum(p**2, axis=-1)),
        1,
        r"dH_dp\[0\]",
    ),
    "a dp beside a raising dm": (_altered("dp", _off, dm=_raises), 1, r"dH_dp\[0\]"),
    "a control beside a dm that raises": (_altered("optimal_control", _off, dm=_raises), 1, "optimal_control"),
    "a control that is undefined at p = 0": (
        _of(_undefined("optimal_control", _at_rest) | {"__call__": _louder}),
        1,
        "optimal_control",
    ),
    "a control where dp is undefined": (
        _altered("optimal_control", lambda a, p: a + 0.3, _where(_at_rest), **_undefined("dp", _at_rest)),
        1,
        "optimal_control",
    ),
    "a dp where the control is undefined": (
        _altered("dp", lambda g, p: g + 0.3, _where(_at_rest), **_undefined("optimal_control", _at_rest)),
        1,
        "dH_dp",
    ),
    "a control that raises wherever the value can be read": (
        _of(_undefined("__call__", lambda t, x, p, m: x == 0, optimal_control=_raises)),
        1,
        "optimal_control",
    ),
    **{
        f"a {called} where {name}": (_altered(method, _off, _where(condition)), 1, named)
        for called, method, named in (("control", "optimal_control", "optimal_control"), ("dp", "dp", "dH_dp"))
        for name, condition in {
            "p < 0": lambda t, x, p, m: p < 0,
            "p > 0": lambda t, x, p, m: p > 0,
            "t = 0": lambda t, x, p, m: t == 0,
            "t = T / 2": lambda t, x, p, m: 0 < t < T,
            "t = T": lambda t, x, p, m: t == T,
            "x is at the left wall": lambda t, x, p, m: x == 0,
            "x is at the right wall": lambda t, x, p, m: x == 1,
            "x is at the centre": lambda t, x, p, m: x == 0.5,
            "x is between them": lambda t, x, p, m: x not in (0, 0.5, 1),
            "m < 1": lambda t, x, p, m: m < 1,
            "m = 1": lambda t, x, p, m: m == 1,
        }.items()
    },
}


@pytest.mark.parametrize("name", list(TWO_HAMILTONIANS))
def test_methods_that_are_not_one_hamiltonians_are_refused(name):
    hamiltonian, d, named = TWO_HAMILTONIANS[name]
    with pytest.raises(ValidationError, match=named):
        _build(hamiltonian, d)


#: name: (the Hamiltonian, the dimension, the refusal, what it names)
MISREAD = {
    "a value of the first row's momentum": (
        _altered("__call__", lambda h, p: h + 0.5 * np.sum(p[0] ** 2) - 0.5 * np.sum(p**2, axis=-1), _batch),
        1,
        ReadsDisagreeError,
        "evaluate_H",
    ),
    "a dp of the first row's": (_altered("dp", _first_row, _batch), 1, ReadsDisagreeError, "evaluate_dp"),
    "a control of the first row's": (
        _altered("optimal_control", _first_row, _batch),
        1,
        ReadsDisagreeError,
        "evaluate_optimal_control",
    ),
    "a value a solver reads otherwise by 1e-8": (
        _door("evaluate_H", lambda h: h * (1 + 1e-8)),
        1,
        ReadsDisagreeError,
        "evaluate_H",
    ),
    "a value a solver reads otherwise at one point": (
        _door("evaluate_H", lambda h: h + 1e-3, lambda state: np.ndim(state.p) == 1),
        1,
        ReadsDisagreeError,
        "evaluate_H",
    ),
    "a value of the first row's momentum, after t = 0": (
        _altered("__call__", _first_row, lambda t, x, p, m: np.ndim(p) == 2 and t > 0),
        1,
        ReadsDisagreeError,
        "evaluate_H",
    ),
    "a dp of the first row's, beside a value of 1e6 at one node": (
        _of(_large_at_the_wall(1e6) | {"dp": lambda self, t, x, p, m: np.asarray(p)[0] * np.ones_like(p)}),
        1,
        ReadsDisagreeError,
        "evaluate_dp",
    ),
    "a dp a solver reads otherwise where the value is infinite": (
        _of(
            _large_at_the_wall(np.inf)
            | {
                "evaluate_dp": lambda self, state: (
                    hm.SeparableHamiltonian.evaluate_dp(self, state) * (1 + (np.asarray(state.x)[..., :1] == 0))
                )
            }
        ),
        1,
        ReadsDisagreeError,
        "evaluate_dp",
    ),
    "a dp a solver reads otherwise at t = T": (
        _door("evaluate_dp", _slightly_off, lambda state: state.t == T),
        1,
        ReadsDisagreeError,
        "evaluate_dp",
    ),
    "a dp a solver reads otherwise at one point": (
        _door("evaluate_dp", _slightly_off, lambda state: np.ndim(state.p) == 1),
        1,
        ReadsDisagreeError,
        "evaluate_dp",
    ),
    "a dp a solver reads otherwise after t = 0": (
        _door("evaluate_dp", _slightly_off, lambda state: state.t > 0),
        1,
        ReadsDisagreeError,
        "evaluate_dp",
    ),
    "a control a solver reads otherwise": (
        _door("evaluate_optimal_control", _slightly_off),
        1,
        ReadsDisagreeError,
        "evaluate_optimal_control",
    ),
    "a value of the first row's momentum, defined on a part of the axis": (
        type("Altered", (hm.SeparableHamiltonian,), {"__call__": _on_a_part})(hm.QuadraticControlCost()),
        1,
        ReadsDisagreeError,
        "evaluate_H",
    ),
    "a value that raises on a batch": (
        _altered("__call__", lambda h, p: h[()].item(), _batch),
        1,
        ValueError,
        "evaluate_H",
    ),
    "a dp in another shape at a point": (
        _altered("dp", lambda v, p: v[None], _point),
        1,
        ValidationError,
        r"Altered\.dp was handed",
    ),
    "a dp without its axis at a point": (
        _altered("dp", lambda v, p: v[0], _point),
        1,
        ValidationError,
        r"Altered\.dp was handed",
    ),
    "a dp without its axis on a batch": (_altered("dp", lambda v, p: v[:, 0], _batch), 1, ValueError, "evaluate_dp"),
    "a dp transposed on a batch": (_altered("dp", lambda v, p: v.T, _batch), 2, ValueError, "evaluate_dp"),
    "a control in another shape at one node": (
        _altered("optimal_control", lambda v, p: v[None], _where(lambda t, x, p, m: x == 1)),
        1,
        ValidationError,
        r"Altered\.optimal_control was handed",
    ),
    "a control transposed on a batch": (
        _altered("optimal_control", lambda v, p: v.T, _batch),
        2,
        ValueError,
        "evaluate_optimal_control",
    ),
    "a value for each component": (
        _altered("__call__", lambda h, p: h + 0.0 * p, _point),
        2,
        ValidationError,
        r"Altered\.__call__ was handed",
    ),
    "a value with an axis on a batch": (
        _altered("__call__", lambda h, p: h[:, None], _batch),
        1,
        ValueError,
        "evaluate_H",
    ),
    "a control that is None": (_of({"optimal_control": lambda self, t, x, p, m: None}), 1, ValidationError, "NoneType"),
    "a value of NaN": (_altered("__call__", lambda h, p: h * np.nan), 1, ValidationError, "NaN"),
    "no value": (_raising(__call__=1), 1, ValidationError, "Hamiltonian"),
    "no dp": (_raising(dp=1), 1, ValidationError, "dH_dp"),
    "no control": (_raising(optimal_control=1), 1, ValidationError, "optimal_control"),
}


@pytest.mark.parametrize("name", list(MISREAD))
def test_a_read_that_is_not_the_methods_own_is_refused(name):
    """A solver reads a batch, or one point, through `evaluate_H`, `evaluate_dp` and `evaluate_optimal_control`."""
    hamiltonian, d, error, named = MISREAD[name]
    with pytest.raises(error, match=named) as refusal:
        _build(hamiltonian, d)
    assert refusal.type is error


def test_a_domain_of_scattered_nodes_is_checked_too():
    box = Hyperrectangle(np.array([[0.0, 1.0], [0.0, 1.0]]))
    for hamiltonian, _d, error, named in (
        (*TWO_HAMILTONIANS["a control's second component"][:2], ValidationError, "optimal_control"),
        MISREAD["a control transposed on a batch"],
    ):
        with pytest.raises(error, match=named):
            MFGProblem(
                model=Model(hamiltonian=hamiltonian, volatility=0.3),
                domain=box,
                conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=T),
                Nt=4,
            )


class _KeepsTheAxis(hm.SeparableHamiltonian):
    """Its control sums the last axis and keeps it: p's shape at a point and on an (N, 1) batch, which a problem reads,
    and one value for the (N,) momenta of a line of faces or particles."""

    def optimal_control(self, t, x, p, m):
        return -np.sum(np.asarray(p), axis=-1, keepdims=True)


@pytest.mark.parametrize(
    "solver", [FPFVMSolver, functools.partial(FPParticleSolver, num_particles=50)], ids=["FVM", "particles"]
)
def test_a_solver_refuses_a_control_in_another_shape_than_the_momenta_it_handed(solver):
    """The construction of the problem accepts it, and one value would move every face or particle alike."""
    u = np.tile(np.linspace(0.0, 1.0, 11) ** 2, (5, 1))
    with pytest.raises(ValueError, match=r"_KeepsTheAxis\.optimal_control was handed"):
        solver(_build(_KeepsTheAxis(hm.QuadraticControlCost()))).solve_fp_system(
            np.ones(11), potential_field=u, show_progress=False
        )


def _near(x, at):
    return np.isclose(np.asarray(x[0], dtype=float), at).astype(float)


class _DropsTheWall(hm.SeparableHamiltonian):
    """A value written out without its potential."""

    def __call__(self, t, x, p, m):
        return self.control_cost.evaluate(np.asarray(p)) - np.asarray(m) ** 2


class _DropsTheWallOnABatch(hm.SeparableHamiltonian):
    def evaluate_H(self, state):
        if np.ndim(state.p) == 1:
            return super().evaluate_H(state)
        return self.control_cost.evaluate(np.asarray(state.p)) - np.asarray(state.m) ** 2


@pytest.mark.parametrize(
    ("kind", "at", "error"),
    [
        (_DropsTheWall, 0.0, ValidationError),
        (_DropsTheWall, 0.7, ValidationError),
        (_DropsTheWallOnABatch, 0.7, ReadsDisagreeError),
    ],
    ids=[
        "a value that drops it",
        "a value that drops it at a node that no other check reads",
        "a batch that drops it, at a node that no other check reads",
    ],
)
def test_a_soft_wall_that_a_hamiltonian_does_not_read_is_refused(kind, at, error):
    """`state_penalty` goes into the Hamiltonian's potential, which a value written out by its user need not read (#2002)."""
    with pytest.raises(error, match=kind.__name__):
        _build(kind(hm.QuadraticControlCost(), coupling=lambda m: m**2), state_penalty=lambda x: _near(x, at))


class _Kinked(hm.HamiltonianBase):
    """H = |p - k|, whose kink is at a momentum that the check reads."""

    def __call__(self, t, x, p, m):
        return np.sum(np.abs(np.asarray(p) - 0.4157), axis=-1)

    def dp(self, t, x, p, m):
        return np.where(np.asarray(p) >= 0.4157, 1.0, -1.0)


class _OnePoint(hm.SeparableHamiltonian):
    """It says that it reads one point, and raises on a batch."""

    reads_a_batch = False

    def __call__(self, t, x, p, m):
        return float(np.asarray(super().__call__(t=t, x=x, p=p, m=m)).item())


class _OnePointWrong(_OnePoint):
    """It says so, and answers a batch."""

    def __call__(self, t, x, p, m):
        return super(_OnePoint, self).__call__(t=t, x=x, p=p, m=m) + (np.ndim(p) == 2)


ACCEPTED = {
    "a kink where the check reads it": _Kinked,
    "a value whose rounding hides its derivatives": lambda: hm.SeparableHamiltonian(
        hm.QuadraticControlCost(), potential=lambda t, x: 1e14, coupling=lambda m: m**2, coupling_dm=lambda m: 2.0 * m
    ),
    "large terms that cancel, which H does not show": lambda: hm.SeparableHamiltonian(
        hm.QuadraticControlCost(10.0),
        potential=lambda t, x: -1e7,
        coupling=lambda m: 1e7 * m,
        coupling_dm=lambda m: 1e7,
    ),
    "a dm that raises, which no solver reads": lambda: _raising(dm=1),
    "a control undefined at p = 0": lambda: _of(_undefined("optimal_control", _at_rest)),
    "one point, as it says": lambda: _OnePoint(hm.QuadraticControlCost()),
}


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_a_hamiltonian_with_nothing_wrong_is_accepted(name):
    _build(ACCEPTED[name]())


def test_a_derivative_that_is_a_little_off_is_warned_about():
    """Too close to the finite difference to refuse, and too far from it to say nothing (#2913)."""
    slightly = _altered("dp", lambda value, p: 1.005 * value)
    with pytest.warns(UserWarning, match=r"dH_dp\[0\] may be inconsistent with H"):
        _build(slightly)


def test_a_hamiltonian_that_says_it_reads_one_point_answers_a_batch_right_or_not_at_all():
    with pytest.raises(ReadsDisagreeError, match="_OnePointWrong"):
        _build(_OnePointWrong(hm.QuadraticControlCost()))


# --- Where a cost stands for its Hamiltonian ------------------------------------------------------------------------


class _Plain(hm.SeparableHamiltonian):
    """It changes nothing, which the library cannot know."""


class _PlainCost(hm.QuadraticControlCost):
    pass


class _PlainL1(hm.L1ControlCost):
    pass


class _Carries(hm.HamiltonianBase):
    """A user's Hamiltonian that holds a library cost, and another value."""

    def __init__(self):
        super().__init__()
        self.control_cost = hm.QuadraticControlCost()

    def __call__(self, t, x, p, m):
        return np.sum(np.asarray(p) ** 2, axis=-1)


def _with_its_own(name, method):
    cost = hm.QuadraticControlCost()
    setattr(cost, name, method)
    return cost


NOT_AS_SHIPPED = {
    "a subclass": lambda: _Plain(hm.QuadraticControlCost()),
    "a cost's subclass": lambda: hm.SeparableHamiltonian(_PlainCost()),
    "a cost with a method of its own": lambda: hm.SeparableHamiltonian(
        _with_its_own("lagrangian", lambda alpha: np.sum(np.asarray(alpha) ** 2, axis=-1))
    ),
    "a cost with a control set of its own": lambda: hm.SeparableHamiltonian(
        _with_its_own("effective_domain", lambda: (-0.25, 0.25))
    ),
    "a Hamiltonian that a crowd divides": lambda: hm.CongestionHamiltonian(
        hm.QuadraticControlCost(), congestion_factor=lambda m: 1.0 + m
    ),
    "a Hamiltonian that holds a cost": _Carries,
}


@pytest.mark.parametrize("name", list(NOT_AS_SHIPPED))
def test_a_cost_does_not_stand_for_a_hamiltonian_that_is_not_as_shipped(name):
    """No drift coefficient and no Lagrangian is taken from it."""
    problem = _build(NOT_AS_SHIPPED[name]())
    with pytest.raises(NotImplementedError):
        fp_drift_coefficient(problem)
    assert problem.lagrangian_class is None


def test_what_the_library_ships_stands_for_itself():
    """The class with a coefficient c is a separable one, and a drift coefficient is a quadratic cost's alone."""
    shipped = _build(hm.QuadraticMFGHamiltonian(2.0))
    assert isinstance(shipped.lagrangian_class, hm.SeparableLagrangian)
    assert fp_drift_coefficient(shipped) == 2.0
    with pytest.raises(NotImplementedError, match="L1ControlCost"):
        fp_drift_coefficient(_build(hm.SeparableHamiltonian(hm.L1ControlCost())))


def test_a_smoothed_cost_is_judged_by_the_cost_inside():
    shipped = _build(hm.SeparableHamiltonian(hm.L1ControlCost(), **TERMS).regularize(0.1))
    assert isinstance(shipped.lagrangian_class, hm.SeparableLagrangian)
    assert _build(hm.SeparableHamiltonian(_PlainL1(), **TERMS).regularize(0.1)).lagrangian_class is None


def _howard(problem):
    x = np.linspace(0.0, 1.0, 11)[:, None]
    solver = HJBGFDMSolver(problem, collocation_points=x, delta=0.35, inner_solver="howard")
    return solver.solve_hjb_system(np.ones((5, 11)), np.zeros(11), np.zeros((5, 11)))


READERS = {
    "canonical_cs": lambda: HJBSemiLagrangianSolver(
        _build(_Plain(hm.QuadraticControlCost())), diffusion_method="canonical_cs"
    ),
    "the semi-Lagrangian path of a non-smooth cost": lambda: HJBSemiLagrangianSolver(
        _build(_Plain(hm.L1ControlCost()))
    ),
    "Howard's iteration": lambda: _howard(_build(_Plain(hm.QuadraticControlCost()))),
    "Howard's iteration on a fan": lambda: HJBGFDMSolver(
        _build(_Plain(hm.QuadraticControlCost()), 2),
        collocation_points=np.random.default_rng(0).uniform(size=(40, 2)),
        delta=0.4,
        inner_solver="howard",
        stencil=PositiveQPFan(),
    ),
    "a solver that reads the weight": lambda: HJBFDMSolver(
        _build(_Plain(hm.QuadraticControlCost()))
    )._control_cost_lambda(),
    "a fan, given an l1 cost": lambda: HJBGFDMSolver(
        _build(hm.SeparableHamiltonian(hm.L1ControlCost()), 2),
        collocation_points=np.random.default_rng(0).uniform(size=(40, 2)),
        delta=0.4,
        inner_solver="howard",
        stencil=PositiveQPFan(),
    ),
    "the guarded fan, given an l1 cost": lambda: HJBHowardSolver(
        _build(hm.SeparableHamiltonian(hm.QuadraticControlCost())),
        stencil_provider=None,
        discretisation="guarded_fan",
        control_cost=hm.L1ControlCost(),
    ),
    "the guarded fan": lambda: HJBHowardSolver(
        _build(hm.SeparableHamiltonian(hm.QuadraticControlCost())),
        stencil_provider=None,
        discretisation="guarded_fan",
        control_cost=_PlainCost(),
    ),
}


@pytest.mark.parametrize("name", list(READERS))
def test_a_solver_that_reads_the_cost_refuses_one_that_does_not_stand_for_the_hamiltonian(name):
    with pytest.raises((NotImplementedError, ValueError), match=r"_Plain|a L1ControlCost"):
        READERS[name]()
