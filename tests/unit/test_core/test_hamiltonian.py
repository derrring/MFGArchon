"""A Hamiltonian is the supremum of what its Lagrangian leaves (docs/user/CONVENTIONS.md, "The Hamiltonian").

    H(t, x, p, m) = sup over alpha in A of { -p.alpha - L(t, x, alpha, m) },   attained at alpha* = -dH/dp.

Each running cost and its control set A are written here, and what the library returns is compared with them. A control
is the maximiser when H is -p.alpha* - L(alpha*), and every other admissible alpha gives less by at least what the
convexity of L leaves.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core import hamiltonian as hm
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.utils.exceptions import ConvergenceError

if TYPE_CHECKING:
    from collections.abc import Callable

LAM, EPS, CAP = 0.7, 0.3, 1.2


def sq(v):
    return np.sum(np.asarray(v, dtype=float) ** 2, axis=-1)


# --- The control costs ----------------------------------------------------------------------------------------------


def onto_box(r):
    return lambda a: np.clip(a, -r, r)


def onto_disc(a):
    return a * CAP / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), CAP)


class Disc(hm.ControlCostBase):
    """A user's cost: the quadratic one on the disc |alpha| <= CAP. It does not say whether it is smooth."""

    def optimal_control(self, p):
        return onto_disc(-np.asarray(p, dtype=float) / self.lambda_)

    def dp(self, p):
        return -self.optimal_control(p)

    def lagrangian(self, alpha):
        return 0.5 * self.lambda_ * sq(alpha)

    def evaluate(self, p):
        a = self.optimal_control(p)
        return -np.sum(p * a, axis=-1) - self.lagrangian(a)

    def proximal(self, tau, z):
        return onto_disc(np.asarray(z, dtype=float) / (1 + tau * self.lambda_))

    def effective_domain(self):
        return (-CAP, CAP)


class NoProximal(hm.ControlCostBase):
    """A user's cost that writes no `proximal`: the quadratic one."""

    def optimal_control(self, p):
        return -np.asarray(p, dtype=float) / self.lambda_

    def dp(self, p):
        return np.asarray(p, dtype=float) / self.lambda_

    def lagrangian(self, alpha):
        return 0.5 * self.lambda_ * sq(alpha)

    def evaluate(self, p):
        return 0.5 * sq(p) / self.lambda_


@dataclass(frozen=True)
class Running:
    """A library cost, and what it stands for: the running cost, the control set and the convexity of the first."""

    make: Callable
    running: Callable
    convexity: float
    onto: Callable = lambda a: a
    interval: tuple[float, float] | None = None
    dims: tuple[int, ...] = (1, 2, 3)
    tol: float = 1e-12


def quadratic(lam):
    return lambda a: 0.5 * lam * sq(a)


def l1(a):
    return LAM * np.sum(np.abs(a), axis=-1)


def l1_smoothed(a):
    return l1(a) + 0.5 * EPS * sq(a)


COSTS = {
    "quadratic": Running(lambda: hm.QuadraticControlCost(LAM), quadratic(LAM), LAM),
    "bounded": Running(
        lambda: hm.BoundedControlCost(LAM, max_control=CAP), quadratic(LAM), LAM, onto_box(CAP), (-CAP, CAP)
    ),
    "l1": Running(lambda: hm.L1ControlCost(LAM), l1, 0.0, onto_box(1.0), (-1.0, 1.0)),
    "bounded, smoothed": Running(
        lambda: hm.BoundedControlCost(LAM, max_control=CAP).regularize(EPS),
        quadratic(LAM + EPS),
        LAM + EPS,
        onto_box(CAP),
        (-CAP, CAP),
    ),
    "l1, smoothed": Running(
        lambda: hm.L1ControlCost(LAM).regularize(EPS), l1_smoothed, EPS, onto_box(1.0), (-1.0, 1.0)
    ),
    "l1, smoothed twice": Running(
        lambda: hm.L1ControlCost(LAM).regularize(5.0).regularize(EPS), l1_smoothed, EPS, onto_box(1.0), (-1.0, 1.0)
    ),
    "a user's on a disc, smoothed": Running(
        lambda: Disc(LAM).regularize(EPS), quadratic(LAM + EPS), LAM + EPS, onto_disc, (-CAP, CAP)
    ),
    "a user's with no proximal, smoothed": Running(
        lambda: NoProximal(LAM).regularize(EPS), quadratic(LAM + EPS), LAM + EPS, dims=(1,), tol=1e-7
    ),
}
CASES = [pytest.param(cost, d, id=f"{name}-{d}") for name, cost in COSTS.items() for d in cost.dims]


def momenta(d):
    """Momenta past the walls of every control set above, inside the l1 cost's dead zone, on its edge, and 0."""
    p = np.random.default_rng(d).uniform(-3.0, 3.0, (12, d))
    p[0], p[1], p[2] = 0.0, 0.2, LAM
    return p


def admissible(a, onto, d):
    """Controls of the set, one row of them for each row of ``a``: 0, some at random, and a's neighbours."""
    rng = np.random.default_rng(10 + d)
    steps = 1e-2 * np.concatenate([np.eye(d), -np.eye(d), rng.uniform(-1.0, 1.0, (6, d))])
    near = a[:, None, :] + steps[None]
    far = np.broadcast_to(np.concatenate([np.zeros((1, d)), rng.uniform(-2.0, 2.0, (20, d))]), (a.shape[0], 21, d))
    return onto(np.concatenate([near, far], axis=1))


@pytest.mark.parametrize(("cost", "d"), CASES)
def test_a_costs_hamiltonian_is_the_supremum_over_its_controls(cost, d):
    held, p = cost.make(), momenta(d)
    h, a = held.evaluate(p), held.optimal_control(p)
    assert (h.shape, a.shape) == ((len(p),), p.shape)
    others = admissible(a, cost.onto, d)
    np.testing.assert_allclose(held.lagrangian(others[0]), cost.running(others[0]), rtol=0, atol=1e-14)
    np.testing.assert_allclose(cost.onto(a), a, rtol=0, atol=1e-14)
    np.testing.assert_allclose(h, -np.sum(p * a, axis=-1) - cost.running(a), rtol=0, atol=cost.tol)
    np.testing.assert_allclose(held.dp(p), -a, rtol=0, atol=1e-14)
    less = h[:, None] + np.einsum("nd,nkd->nk", p, others) + cost.running(others)
    assert np.all(less >= 0.5 * cost.convexity * sq(others - a[:, None]) - cost.tol)
    for row in range(len(p)):  # one point at a time
        assert np.shape(held.evaluate(p[row])) == ()
        np.testing.assert_allclose(held.evaluate(p[row]), h[row], rtol=0, atol=1e-14)
        np.testing.assert_allclose(held.optimal_control(p[row]), a[row], rtol=0, atol=1e-14)
        np.testing.assert_allclose(held.dp(p[row]), -a[row], rtol=0, atol=1e-14)
    assert held.effective_domain() == cost.interval


@pytest.mark.parametrize(("cost", "d"), [case for case in CASES if "no proximal" not in case.id])
def test_a_costs_proximal_is_the_nearest_cheap_control(cost, d):
    """prox(z) minimises L(alpha) + |alpha - z|^2 / (2 tau) over the control set."""
    held, z, tau = cost.make(), momenta(d), 0.6
    a = held.proximal(tau, z)
    np.testing.assert_allclose(cost.onto(a), a, rtol=0, atol=1e-14)

    def price(alpha, at):
        return cost.running(alpha) + sq(alpha - at) / (2 * tau)

    others = admissible(a, cost.onto, d)
    more = price(others, z[:, None]) - price(a, z)[:, None]
    assert np.all(more >= 0.5 * (cost.convexity + 1 / tau) * sq(others - a[:, None]) - 1e-12)


def test_a_cost_that_is_smooth_is_its_own_smoothing():
    cost = hm.QuadraticControlCost(LAM)
    assert cost.regularize(EPS) is cost
    hamiltonian = hm.SeparableHamiltonian(cost)
    assert hamiltonian.regularize(EPS) is hamiltonian


@pytest.mark.parametrize(
    "make", [hm.SeparableHamiltonian, functools.partial(hm.CongestionHamiltonian, congestion_factor=lambda m: 1.0 + m)]
)
def test_a_smoothed_hamiltonian_is_a_copy_with_another_cost(make):
    """The class, a term it adds and its population stay, and the Hamiltonian that was smoothed keeps its own cost."""
    kind = getattr(make, "func", make)
    dearer = type("Dearer", (kind,), {"__call__": lambda self, t, x, p, m: kind.__call__(self, t, x, p, m) + 5.0})
    make = functools.partial(dearer, **getattr(make, "keywords", {}))
    h, p, at = make(L1, population_index=1), np.array([1.1]), {"t": 0.0, "x": (0.2,), "m": 0.8}
    smoothed = h.regularize(EPS)
    assert h.control_cost is L1
    assert smoothed.population_index == 1
    assert smoothed(p=p, **at) == pytest.approx(
        h(p=p, **at)
        + (smoothed.control_cost.evaluate(p) - L1.evaluate(p)) / (1.8 if kind is hm.CongestionHamiltonian else 1.0),
        abs=1e-14,
    )


# --- The Hamiltonians -----------------------------------------------------------------------------------------------


def potential(t, x):
    return (1.0 + t) * np.cos(2.0 * x[0]) + 0.5 * x[-1] ** 2


def potential_slope(t, x):
    slope = np.zeros((*np.shape(x[0]), len(x)))
    slope[..., 0] = -2.0 * (1.0 + t) * np.sin(2.0 * x[0])
    slope[..., -1] += x[-1]
    return slope


def coupling(m):
    return m**2


def coupling_dm(m):
    return 2.0 * m


def crowding(m):
    return 1.0 + 0.8 * m


def crowding_dm(m):
    return 0.8 + 0.0 * m


class Written(hm.HamiltonianBase):
    """A user's Hamiltonian that writes its value alone."""

    def __call__(self, t, x, p, m):
        return 0.5 * sq(p) / LAM / crowding(m) - potential(t, x) - coupling(m)


class WrittenForOnePoint(hm.HamiltonianBase):
    """The same, which cannot be read on a batch."""

    def __call__(self, t, x, p, m):
        return float(0.5 * sq(p) / LAM / crowding(m) - potential(t, x) - coupling(m))


class SaysItReadsOnePoint(hm.HamiltonianBase):
    """The same, by the components of p, which are the rows of a batch."""

    reads_a_batch = False

    def __call__(self, t, x, p, m):
        return 0.5 * sum(component**2 for component in p) / LAM / crowding(m) - potential(t, x) - coupling(m)


def separable(cost, **terms):
    return hm.SeparableHamiltonian(cost, **terms)


def congested(cost, **terms):
    return hm.CongestionHamiltonian(cost, congestion_factor=crowding, **terms)


QUADRATIC, L1 = hm.QuadraticControlCost(LAM), hm.L1ControlCost(LAM)
BOTH = {"potential": potential, "coupling": coupling}
#: name: (the Hamiltonian, its control cost, whether the crowd divides it, whether it holds V and f)
HAMILTONIANS = {
    "a cost alone": (lambda: separable(L1), L1, False, False),
    "separable": (lambda: separable(L1, **BOTH, coupling_dm=coupling_dm), L1, False, True),
    "separable, no f'": (lambda: separable(QUADRATIC, **BOTH), QUADRATIC, False, True),
    "separable, smoothed": (lambda: separable(L1, **BOTH).regularize(EPS), L1.regularize(EPS), False, True),
    "quadratic": (lambda: hm.QuadraticMFGHamiltonian(1.0 / LAM, potential=potential), QUADRATIC, False, True),
    "congestion": (
        lambda: congested(L1, **BOTH, coupling_dm=coupling_dm, congestion_factor_dm=crowding_dm),
        L1,
        True,
        True,
    ),
    "congestion, no f'": (
        lambda: congested(QUADRATIC, **BOTH, congestion_factor_dm=crowding_dm),
        QUADRATIC,
        True,
        True,
    ),
    "congestion, no c'": (lambda: congested(QUADRATIC, **BOTH, coupling_dm=coupling_dm), QUADRATIC, True, True),
    "congestion alone": (lambda: congested(QUADRATIC, congestion_factor_dm=crowding_dm), QUADRATIC, True, False),
    "congestion, smoothed": (lambda: congested(L1, **BOTH).regularize(EPS), L1.regularize(EPS), True, True),
    "a user's": (Written, QUADRATIC, True, True),
    "a user's at one point": (WrittenForOnePoint, QUADRATIC, True, True),
    "a user's at one point, as it says": (SaysItReadsOnePoint, QUADRATIC, True, True),
}


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("name", list(HAMILTONIANS))
def test_a_hamiltonian_is_its_cost_less_v_and_f(name, d):
    """H = h(p) / c(m) - V(t, x) - f(m), with its three gradients and its control, on a batch and at one point. What a
    class is not given a derivative of, it differences."""
    make, cost, divided, holds = HAMILTONIANS[name]
    h, t = make(), 0.4
    p = momenta(d)[3:]  # l1 has a kink on the edge of its dead zone
    rng = np.random.default_rng(d)
    points, m = rng.uniform(-1.0, 1.0, p.shape), rng.uniform(0.2, 1.5, len(p))
    x = tuple(points.T)
    c, slope = (crowding(m), crowding_dm(m)) if divided else (np.ones_like(m), np.zeros_like(m))
    value = cost.evaluate(p) / c - holds * (potential(t, x) + coupling(m))
    expected = {
        "dp": cost.dp(p) / c[:, None],
        "dm": -slope * cost.evaluate(p) / c**2 - holds * coupling_dm(m),
        "dx": -holds * potential_slope(t, x),
        "optimal_control": -cost.dp(p) / c[:, None],
    }
    if not name.startswith("a user's at one point"):
        np.testing.assert_allclose(h(t=t, x=x, p=p, m=m), value, rtol=0, atol=1e-14, strict=True)
    for method, answer in expected.items():
        read = getattr(h, method)
        np.testing.assert_allclose(read(t=t, x=x, p=p, m=m), answer, rtol=0, atol=2e-8, strict=True, err_msg=method)
    for i in range(len(p)):
        at = {"t": t, "x": tuple(float(v) for v in points[i]), "p": p[i], "m": float(m[i])}
        assert np.shape(h(**at)) == ()
        assert h(**at) == pytest.approx(value[i], abs=1e-14)
        for method, answer in expected.items():
            np.testing.assert_allclose(getattr(h, method)(**at), answer[i], rtol=0, atol=2e-8, err_msg=method)


@pytest.mark.parametrize("make", [separable, congested])
def test_a_term_that_returns_one_number_holds_at_every_point(make):
    terms = {"potential": lambda t, x: 0.3, "coupling": lambda m: 0.5, "coupling_dm": lambda m: 0.0}
    p, m = momenta(2), np.linspace(0.2, 1.5, 12)
    h = make(QUADRATIC, **terms)
    value = QUADRATIC.evaluate(p) / (crowding(m) if make is congested else 1.0) - 0.8
    np.testing.assert_allclose(h(t=0.4, x=tuple(p.T), p=p, m=m), value, rtol=0, atol=1e-14, strict=True)


def test_a_solvers_read_is_the_methods_own():
    """`evaluate_H`, `evaluate_dp`, `evaluate_optimal_control` and `evaluate` read the three methods, in the order
    (t, x, p, m) and with x one column per coordinate."""
    h, t = Written(), 0.4
    p = momenta(2)
    points, m = np.random.default_rng(5).uniform(-1.0, 1.0, p.shape), np.linspace(0.2, 1.5, len(p))
    state, read = hm.HEvalState(t=t, x=points, p=p, m=m), {"t": t, "x": tuple(points.T), "p": p, "m": m}
    np.testing.assert_array_equal(h.evaluate_H(state), h(**read))
    np.testing.assert_array_equal(h.evaluate_dp(state), h.dp(**read))
    np.testing.assert_array_equal(h.evaluate_optimal_control(state), h.optimal_control(**read))
    whole = h.evaluate(state, volatility=0.3)
    np.testing.assert_array_equal(whole.H, h(**read))
    np.testing.assert_array_equal(whole.dH_dp, h.dp(**read))
    np.testing.assert_array_equal(whole.volatility, np.full(len(p), 0.3), strict=True)


def test_a_method_set_on_one_hamiltonian_is_what_a_solver_reads():
    """Beside a second population too, whose density the library reads on a path of its own."""
    p = momenta(2)
    m = np.ones(len(p))
    state = hm.HEvalState(t=0.0, x=p, p=p, m=m, cross_density=np.stack([m, m]))
    for method, read in (("dp", "evaluate_dp"), ("optimal_control", "evaluate_optimal_control")):
        h = congested(QUADRATIC)
        setattr(h, method, lambda t, x, p, m: 2.0 * p)
        np.testing.assert_array_equal(getattr(h, read)(state), 2.0 * p)


@pytest.mark.parametrize(
    ("scheme", "gradient"),
    [
        ("central", lambda u, dx: (u[2] - u[0]) / (2 * dx)),
        ("upwind_forward", lambda u, dx: (u[2] - u[1]) / dx),
        ("upwind_backward", lambda u, dx: (u[1] - u[0]) / dx),
    ],
    ids=["central", "forward", "backward"],
)
def test_the_jacobian_at_a_node_is_the_chain_rule(scheme, gradient):
    h, dx, step = Written(), 0.1, 1e-6
    u = np.array([0.3, 0.1, 0.45])

    def value(u):
        return h(t=0.4, x=(0.2,), p=np.array([gradient(u, dx)]), m=0.8)

    rows = [(value(u + step * e) - value(u - step * e)) / (2 * step) for e in np.eye(3)]
    entries = h.jacobian_fd(t=0.4, x=(0.2,), p=np.array([gradient(u, dx)]), m=0.8, dx=dx, scheme=scheme)
    np.testing.assert_allclose([entries.lower[0], entries.diagonal[0], entries.upper[0]], rows, rtol=0, atol=1e-6)


# --- The Lagrangians ------------------------------------------------------------------------------------------------

SHIFT = np.array([0.4, -0.3])
BOX = (-0.5, 0.6)
AT = {"t": 0.4, "x": (0.2, -0.6), "m": 0.8}
HELD = potential(AT["t"], AT["x"]) + coupling(AT["m"])


class Drifting(hm.LagrangianBase):
    """L = LAM |alpha - b|^2 / 2 + V + f. It is not even in alpha, so a sign lost in the pairing shows."""

    convex_in_alpha = True

    def __init__(self, bounds=None):
        super().__init__()
        self.bounds = bounds

    def __call__(self, t, x, alpha, m):
        alpha = np.asarray(alpha, dtype=float)
        return float(0.5 * LAM * sq(alpha - SHIFT[: alpha.size]) + potential(t, x) + coupling(m))

    def control_bounds(self):
        return self.bounds


class DriftingHamiltonian(hm.HamiltonianBase):
    """The Hamiltonian of `Drifting`: |p|^2 / (2 LAM) - p.b - V - f."""

    def __call__(self, t, x, p, m):
        p = np.asarray(p, dtype=float)
        return 0.5 * sq(p) / LAM - np.sum(p * SHIFT[: p.shape[-1]], axis=-1) - potential(t, x) - coupling(m)


@pytest.mark.parametrize("bounds", [None, BOX], ids=["any control", "a box"])
@pytest.mark.parametrize("d", [1, 2])
def test_a_lagrangians_hamiltonian_is_the_supremum_over_its_controls(d, bounds):
    """The numerical Legendre step of a Lagrangian that a user declares convex."""
    lagrangian, b = Drifting(bounds), SHIFT[:d]
    h = hm.DualHamiltonian(lagrangian)
    for p in momenta(d)[:6]:
        a = b - p / LAM
        if bounds is not None:
            a = np.clip(a, *bounds)
        np.testing.assert_allclose(lagrangian.optimal_control(p=p, **AT), a, rtol=0, atol=2e-5)
        np.testing.assert_allclose(h.optimal_control(p=p, **AT), a, rtol=0, atol=2e-5)
        np.testing.assert_allclose(h.dp(p=p, **AT), -a, rtol=0, atol=2e-5)
        assert h(p=p, **AT) == pytest.approx(-p @ a - 0.5 * LAM * sq(a - b) - HELD, abs=5e-5)
        nearest = (LAM * b + p / 0.6) / (LAM + 1 / 0.6)
        if bounds is not None:
            nearest = np.clip(nearest, *bounds)
        np.testing.assert_allclose(lagrangian.proximal(0.6, p, **AT), nearest, rtol=0, atol=2e-5)


@pytest.mark.parametrize("name", ["quadratic", "bounded", "l1", "l1, smoothed"])
def test_a_separable_lagrangian_is_its_cost_and_v_and_f(name):
    """Its own Hamiltonian, and the one it is turned into, are the separable one."""
    held = COSTS[name].make()
    lagrangian = hm.SeparableLagrangian(held, potential=potential, coupling=coupling)
    made = lagrangian.legendre_transform()
    assert lagrangian.control_bounds() == held.effective_domain()
    for p in momenta(2):
        a = held.optimal_control(p)
        assert lagrangian(alpha=a, **AT) == pytest.approx(held.lagrangian(a) + HELD, abs=1e-14)
        np.testing.assert_array_equal(lagrangian.optimal_control(p=p, **AT), a)
        np.testing.assert_array_equal(lagrangian.conjugate_argmax(p=p, **AT), -a)
        np.testing.assert_array_equal(lagrangian.proximal(0.6, p), held.proximal(0.6, p))
        for value in (lagrangian.evaluate_hamiltonian(p=p, **AT), made(p=p, **AT)):
            assert value == pytest.approx(held.evaluate(p) - HELD, abs=1e-14)
        np.testing.assert_array_equal(made.optimal_control(p=p, **AT), a)


@pytest.mark.parametrize("d", [1, 2])
def test_a_hamiltonians_lagrangian_is_the_one_it_came_from(d):
    """And the Hamiltonian and the proximal step of that Lagrangian are right, though the searches over alpha pass controls
    whose momentum is outside ``p_bounds``."""
    hamiltonian = DriftingHamiltonian()
    lagrangian = hamiltonian.legendre_transform(p_bounds=(-3.0, 0.45))
    for best in (np.array([0.3, -1.1]), np.array([-2.5, 0.0])):
        p, b = best[:d], SHIFT[:d]
        a = b - p / LAM
        assert lagrangian(alpha=a, **AT) == pytest.approx(0.5 * LAM * sq(a - b) + HELD, abs=1e-8)
        np.testing.assert_allclose(lagrangian.d_alpha(alpha=a, **AT), LAM * (a - b), rtol=0, atol=2e-5)
        assert lagrangian.dm(alpha=a, **AT) == pytest.approx(coupling_dm(AT["m"]), abs=1e-6)
        assert lagrangian.legendre_transform()(p=p, **AT) == pytest.approx(hamiltonian(p=p, **AT), abs=1e-8)
        np.testing.assert_allclose(lagrangian.proximal(3.0, a + 3.0 * LAM * (a - b), **AT), a, rtol=0, atol=1e-4)


# --- What is refused ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("far", [[20.0], [-20.0], [20.0, 0.1], [0.1, -20.0]], ids=str)
@pytest.mark.parametrize("method", ["optimal_control", "proximal"])
def test_a_search_that_stops_at_the_stand_in_box_is_refused(method, far):
    """With no control set declared the search runs in a stand-in box. A maximiser on its edge is the box's, in one
    component as in both; the same box, declared, is the control set."""
    far = np.array(far)
    k = int(np.argmax(np.abs(far)))
    find = {
        "optimal_control": lambda lagrangian: lagrangian.optimal_control(p=far, **AT),
        "proximal": lambda lagrangian: lagrangian.proximal(0.6, -far, **AT),
    }[method]
    with pytest.raises(ValueError, match="control_bounds"):
        find(Drifting())
    assert find(Drifting((-10.0, 10.0)))[k] == pytest.approx(-10.0 * np.sign(far[k]), abs=1e-4)


@pytest.mark.parametrize("far", [[30.0], [-30.0], [30.0, 0.1], [0.1, -30.0]], ids=str)
def test_a_lagrangian_whose_momentum_is_past_the_box_is_refused(far):
    """The value at the box's edge is below the supremum (#1644). Along a ray of maximisers that leaves the box it is
    the supremum: |p| > 0.5 for the control 1 of an L1 cost of weight 0.5 on [-1, 1]."""
    lagrangian, ray = (hm.DualLagrangian(h) for h in (DriftingHamiltonian(), separable(hm.L1ControlCost(0.5))))
    far = np.array(far)
    for read in (lagrangian, lagrangian.d_alpha):
        with pytest.raises(ValueError, match="p_bounds"):
            read(alpha=far, **AT)
    k = int(np.argmax(np.abs(far)))
    at_the_end = np.where(np.arange(far.size) == k, np.sign(far), 0.0)
    assert ray(alpha=at_the_end, **AT) == pytest.approx(0.5, abs=1e-9)


class Undeclared(Drifting):
    convex_in_alpha = False


class Undecided(Drifting):
    convex_in_alpha = "yes"


@pytest.mark.parametrize("kind", [Undeclared, Undecided])
def test_a_search_over_a_lagrangian_not_declared_convex_is_refused(kind):
    lagrangian, p = kind(), np.array([0.3])
    for search in (
        lambda: hm.DualHamiltonian(lagrangian),
        lambda: lagrangian.conjugate_argmax(p=p, **AT),
        lambda: lagrangian.proximal(0.6, p, **AT),
    ):
        with pytest.raises(TypeError, match="convex_in_alpha"):
            search()


class ClosedForm(Drifting):
    """Its Legendre step in closed form, which it need not declare convex and which reads a batch."""

    convex_in_alpha = False

    def conjugate_argmax(self, t, x, p, m):
        p = np.asarray(p, dtype=float)
        return p / LAM - SHIFT[: p.shape[-1]]


def test_a_lagrangian_that_reads_one_point_refuses_a_batch():
    p = momenta(1)[:4]
    assert hm.DualHamiltonian(ClosedForm())(p=p[1], **AT) == pytest.approx(
        0.5 * sq(p[1]) / LAM - p[1, 0] * SHIFT[0] - HELD, abs=1e-14
    )
    for read in (
        lambda: Drifting().conjugate_argmax(p=p, **AT),
        lambda: Drifting().proximal(0.6, p, **AT),
        lambda: ClosedForm().evaluate_hamiltonian(p=p, **AT),
    ):
        with pytest.raises(ValueError, match=r"\(4, 1\)"):
            read()


def valley(v):
    """-log(1 - |v|^2), NaN outside the unit ball."""
    return -np.log(1.0 - sq(v))


class ValleyCost(NoProximal):
    def evaluate(self, p):
        return valley(p)


class HalfLine(NoProximal):
    """NaN below -1: the search for its proximal finds no bracket at p = 0, and one at p = 2."""

    def evaluate(self, p):
        p = np.asarray(p, dtype=float)
        return np.sum(np.where(p >= -1.0, 0.5 * p**2, np.nan), axis=-1)


class Valley(hm.LagrangianBase):
    convex_in_alpha = True

    def __call__(self, t, x, alpha, m):
        return float(valley(alpha))

    def control_bounds(self):
        return (-2.0, 2.0)


class Vee(hm.LagrangianBase):
    """|alpha - 0.3| on a control set so wide that the search spends its budget."""

    convex_in_alpha = True

    def __call__(self, t, x, alpha, m):
        return float(np.sum(np.abs(np.asarray(alpha, dtype=float) - 0.3)))

    def control_bounds(self):
        return (-1e150, 1e150)


OUTSIDE = np.array([1.5, 0.5])  # where each search in 2-D starts, and where `valley` is NaN
FAILING = {
    "a cost's smoothing": lambda: HalfLine().regularize(0.5).dp(np.array([[2.0], [0.0], [2.0]])),
    "a control": lambda: Vee().optimal_control(p=np.array([0.0]), **AT),
    "a control in 2-D": lambda: Valley().optimal_control(p=-OUTSIDE, **AT),
    "a proximal": lambda: Vee().proximal(1e300, np.array([0.3]), **AT),
    "a proximal in 2-D": lambda: Valley().proximal(1.0, OUTSIDE, **AT),
    "a Lagrangian's value": lambda: hm.DualLagrangian(separable(ValleyCost()), (-2.0, 2.0))(alpha=-OUTSIDE, **AT),
    "a Lagrangian's gradient": lambda: hm.DualLagrangian(separable(ValleyCost()), (-2.0, 2.0)).d_alpha(
        alpha=-OUTSIDE, **AT
    ),
}


@pytest.mark.parametrize("search", list(FAILING))
def test_a_search_that_fails_is_an_error(search):
    """What scipy last read is not the optimum (#2644)."""
    with np.errstate(all="ignore"), pytest.raises(ConvergenceError):
        FAILING[search]()


@pytest.mark.xfail(strict=True, raises=ConvergenceError, reason="#2644: L-BFGS-B stops at a kink of a convex L")
def test_a_lagrangian_with_a_kink_has_its_hamiltonian_there():
    class Kink(hm.LagrangianBase):
        convex_in_alpha = True

        def __call__(self, t, x, alpha, m):
            return float(np.sum(np.abs(alpha)))

    assert hm.DualHamiltonian(Kink())(p=np.zeros(2), **AT) == pytest.approx(0.0, abs=1e-6)


class Wide(Disc):
    """Its proximal leaves the set that its `effective_domain` states."""

    def proximal(self, tau, z):
        return np.asarray(z, dtype=float) / (1 + tau * self.lambda_)


class SaysNothing(Written):
    """It does not say that it is smooth, and defines no smoothing."""


REFUSED = {
    **{
        f"a weight of {value!r}": (lambda v=value: hm.QuadraticControlCost(v), error, "control cost weight|lambda_")
        for value, error in [
            (True, TypeError),
            ("1", TypeError),
            (0.0, ValueError),
            (-1.0, ValueError),
            (np.nan, ValueError),
            (np.inf, ValueError),
        ]
    },
    "two weights": (lambda: hm.QuadraticControlCost(1.0, lambda_=2.0), ValueError, "lambda_"),
    "a bound of 0": (lambda: hm.BoundedControlCost(1.0, max_control=0.0), ValueError, "max_control"),
    "a bound of -1": (lambda: hm.BoundedControlCost(1.0, max_control=-1.0), ValueError, "max_control"),
    "a bound of NaN": (lambda: hm.BoundedControlCost(1.0, max_control=np.nan), ValueError, "max_control"),
    "c = 0": (lambda: hm.QuadraticMFGHamiltonian(0.0), ValueError, "coupling_coefficient"),
    "c = -1": (lambda: hm.QuadraticMFGHamiltonian(-1.0), ValueError, "coupling_coefficient"),
    "c = NaN": (lambda: hm.QuadraticMFGHamiltonian(np.nan), ValueError, "coupling_coefficient"),
    "c infinite": (lambda: hm.QuadraticMFGHamiltonian(np.inf), ValueError, "coupling_coefficient"),
    "population True": (lambda: hm.SeparableHamiltonian(L1, population_index=True), TypeError, "population_index"),
    "population 1.0": (lambda: hm.SeparableHamiltonian(L1, population_index=1.0), TypeError, "population_index"),
    "population -1": (lambda: hm.SeparableHamiltonian(L1, population_index=-1), ValueError, "population_index"),
    "smoothing by 0": (lambda: L1.regularize(0.0), ValueError, "epsilon"),
    "smoothing by -0.3": (lambda: L1.regularize(-EPS), ValueError, "epsilon"),
    "a smoothing with no name": (lambda: L1.regularize(EPS, method="huber"), ValueError, "huber"),
    "a smoothing in 2-D with no proximal": (
        lambda: NoProximal().regularize(EPS).dp(np.ones((3, 2))),
        NotImplementedError,
        "NoProximal",
    ),
    "a proximal below its set": (lambda: Wide().regularize(EPS).dp(np.full((3, 2), 9.0)), ValueError, "Wide"),
    "a proximal above its set": (lambda: Wide().regularize(EPS).dp(np.full((3, 2), -9.0)), ValueError, "Wide"),
    "a Hamiltonian that defines no smoothing": (
        lambda: SaysNothing().regularize(EPS),
        NotImplementedError,
        "SaysNothing",
    ),
    "a scheme with no name": (
        lambda: Written().jacobian_fd(p=np.array([1.0]), dx=0.1, scheme="weno", **AT),
        ValueError,
        "weno",
    ),
    "a volatility of NaN": (
        lambda: Written().evaluate(hm.HEvalState(t=0.0, x=np.zeros((2, 1)), p=np.ones((2, 1)), m=np.ones(2)), np.nan),
        ValueError,
        "volatility",
    ),
    "no Lagrangian": (lambda: hm.DualHamiltonian(L1), TypeError, "L1ControlCost"),
    "two densities at one point": (
        lambda: Written().dm(0.0, (0.5,), np.array([1.0]), np.array([1.0, 3.0])),
        ValueError,
        "Written.dm",
    ),
    "a crowd that pays for speed where it is dense": (
        lambda: MFGProblem(
            model=Model(hamiltonian=hm.CongestionHamiltonian(QUADRATIC, lambda m: 1.2 - m), volatility=0.3),
            domain=TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[5], boundary_conditions=no_flux_bc(dimension=1)),
            conditions=Conditions(m_initial=lambda x: 2.0 * x[0], u_terminal=lambda x: 0.0, T=1.0),
            Nt=2,
        ),
        ValueError,
        "congestion_factor",
    ),
    **{
        f"a complex {name}": (
            lambda name=name, f=f: hm.SeparableHamiltonian(L1, **{name: f})(
                0.0, (np.zeros(3),), np.ones((3, 1)), np.array([0.5, -0.1, 0.2])
            ),
            CallableRefusedError,
            name,
        )
        for name, f in [
            ("coupling", lambda m: np.emath.sqrt(m)),
            ("potential", lambda x: np.emath.sqrt(x[0] - 0.5)),
        ]
    },
}


@pytest.mark.filterwarnings("ignore::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize("name", list(REFUSED))
def test_what_would_be_read_as_another_game_is_refused(name):
    build, error, named = REFUSED[name]
    with pytest.raises(error, match=named) as refusal:
        build()
    assert refusal.type is error


def test_numpys_numbers_are_numbers():
    assert hm.QuadraticControlCost(np.float32(0.5)).lambda_ == 0.5
    assert hm.SeparableHamiltonian(L1, population_index=np.int64(2)).population_index == 2
    assert hm.SeparableHamiltonian(L1, potential=lambda x: 2.0 * x[0] + 0j)(0.0, (1.0,), np.zeros(1), 0.5) == -2.0


def frozen(base, **values):
    return functools.partialmethod(base, **values)


CLASSES = {
    "x before t in a Hamiltonian": (hm.HamiltonianBase, {"__call__": lambda self, x, t, p, m: 0.0}, "__call__"),
    "p before x in a dp": (hm.SeparableHamiltonian, {"dp": lambda self, t, p, x, m: p}, "dp"),
    "alpha before t in a Lagrangian": (hm.LagrangianBase, {"__call__": lambda self, alpha, t, x, m: 0.0}, "__call__"),
    "a method that reads every population": (
        hm.HamiltonianBase,
        {"__call__": lambda self, t, x, p, m, cross_density: 0.0},
        "cross_density",
    ),
    "a method with its m frozen": (Written, {"__call__": frozen(Written.__call__, m=2.0)}, "freezes m"),
    "a separable Lagrangian of its own": (
        hm.SeparableLagrangian,
        {"__call__": lambda self, t, x, alpha, m: 0.0},
        "Own",
    ),
    "a legendre_transform of its own": (hm.LagrangianBase, {"legendre_transform": lambda self: None}, "Own"),
}


@pytest.mark.parametrize("name", list(CLASSES))
def test_a_class_whose_method_would_be_read_otherwise_is_refused_where_it_is_defined(name):
    """Every number is read as some argument, so a method in another order returns a value and no error (#2378)."""
    base, methods, named = CLASSES[name]
    with pytest.raises(TypeError, match=named):
        type("Own", (base,), methods)


@pytest.mark.parametrize(
    ("holder", "names"),
    [
        (Written(), ("dp", "dm", "dx", "optimal_control")),
        (Drifting(), ("conjugate_argmax", "optimal_control", "evaluate_hamiltonian")),
        (hm.DualLagrangian(DriftingHamiltonian()), ("d_alpha", "dm")),
    ],
    ids=["a Hamiltonian", "a Lagrangian", "a Hamiltonian's Lagrangian"],
)
def test_the_order_by_position_is_t_x_p_m(holder, names):
    """The library calls these by keyword, so another order would hand a wrong number to a user alone."""
    t, x, p, m = 0.4, (0.2,), np.array([1.1]), 0.8
    for name in names:
        method = getattr(holder, name)
        named = {"alpha" if isinstance(holder, hm.DualLagrangian) else "p": p}
        np.testing.assert_array_equal(method(t, x, p, m), method(t=t, x=x, m=m, **named), err_msg=name)
