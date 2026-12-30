"""#2376: a non-scalar volatility is never collapsed to a representative scalar.

``MFGProblem`` once reduced an array volatility to its mean and a callable one to the literal
``1.0`` (a factor of 400 in ``D`` for ``sigma = 0.05``), and every reader of that scalar solved a
different problem without a word. There is no such scalar any more: ``problem.volatility`` is held
as supplied, and each consumer either reads it or refuses it by name.

ADMISSION (#2227). Class 3, a pin of the fix: each test below reddens when the refusal or the read
it names is taken out, which is the measurement its assertion is. The fixture is 1-D where the
property is a scalar contract, and 2-D only for the tensor rows, which have no 1-D reader.
"""

from __future__ import annotations

import warnings

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.model import Conditions, Model
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

N = 11
RAMP = np.linspace(0.2, 0.6, N)  # mean 0.4: a consumer averaging it would look plausible


def _hamiltonian():
    return SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))


def _v1_problem(bounds, nx_points, **volatility):
    """The model/domain/conditions form: the volatility and its kind sit on the Model (#2375 ruling 6)."""
    dim = len(bounds)
    if dim == 1:
        conditions = Conditions(
            m_initial=lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2),
            u_terminal=lambda x: 0.0 * np.asarray(x[0]),
            T=0.2,
        )
    else:
        conditions = Conditions(
            m_initial=lambda x: np.exp(-10 * sum((xi - 0.5) ** 2 for xi in x)),
            u_terminal=lambda x: np.zeros(np.shape(x[0])),
            T=0.2,
        )
    grid = TensorProductGrid(bounds=bounds, Nx_points=nx_points, boundary_conditions=no_flux_bc(dimension=dim))
    with warnings.catch_warnings():
        # The fixture's density is not normalised, and no pin here turns on its mass.
        warnings.filterwarnings("ignore", message="initial density mass", category=UserWarning)
        return MFGProblem(
            model=Model(hamiltonian=_hamiltonian(), **volatility), domain=grid, conditions=conditions, Nt=4
        )


def _problem(**volatility):
    return _v1_problem([(0.0, 1.0)], [N], **volatility)


def _problem_2d(**volatility):
    return _v1_problem([(0.0, 1.0), (0.0, 1.0)], [6, 5], **volatility)


FIELD = {"volatility": RAMP, "volatility_kind": "field"}
CALLABLE = {"volatility": lambda t, x, m: 0.05}


@pytest.mark.parametrize("volatility", [FIELD, CALLABLE], ids=["field", "callable"])
def test_the_scalar_only_hjb_solver_refuses_by_name(volatility):
    """SL reads one constant volatility; a field or callable is refused, naming the solver."""
    from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver

    problem = _problem(**volatility)
    with pytest.raises(NotImplementedError, match="HJBSemiLagrangianSolver reads one constant volatility"):
        HJBSemiLagrangianSolver(problem)


def test_gfdm_falls_back_to_the_field_not_to_one():
    """HJBGFDMSolver's pre-solve volatility is the field at the collocation points, never 1.0.

    Before #2376 ``_get_volatility_value(None)`` returned ``float(getattr(problem, "sigma", 1.0))``: the
    mean for an array, and 1.0 for a callable problem -- reached by a standalone Howard solve and by
    the construction-time LLF base.
    """
    from mfgarchon.alg.numerical.hjb_solvers import HJBGFDMSolver

    points = np.linspace(0.0, 1.0, N).reshape(-1, 1)
    solver = HJBGFDMSolver(_problem(**FIELD), collocation_points=points)
    np.testing.assert_allclose(solver._get_volatility_value(None), RAMP, rtol=0, atol=1e-15)
    assert solver._get_volatility_value(3) == pytest.approx(RAMP[3], abs=1e-15)
    with pytest.raises(NotImplementedError, match="space-only volatility callable"):
        HJBGFDMSolver(_problem(**CALLABLE), collocation_points=points)._get_volatility_value(None)
    # A first-order fit has no second derivative, so the diffusion term would be 0
    with pytest.raises(ValueError, match="taylor_order"):
        HJBGFDMSolver(_problem(**FIELD), collocation_points=points, taylor_order=1)


def test_fvm_refuses_the_problems_tensor_even_when_its_entries_are_equal():
    """An all-equal matrix passes FVM's constancy check and would be read as the scalar s."""
    from mfgarchon.alg.numerical.fp_solvers import FPFVMSolver

    problem = _problem_2d(volatility=np.full((2, 2), 0.3), volatility_kind="tensor")
    with pytest.raises(NotImplementedError, match=r"this one is a tensor \(volatility_kind='tensor'\)"):
        FPFVMSolver(problem)._scalar_diffusion(None)


def test_the_pairing_guard_compares_arrays_by_content():
    """Two problems whose array volatilities share a mean are different problems.

    Before #2376 the guard compared each problem's collapsed mean, so this pair passed.
    """
    from mfgarchon.alg.numerical.coupling.base_mfg import assert_paired_solver_sigma

    class _Solver:
        def __init__(self, problem):
            self.problem = problem

    a = _problem(**FIELD)
    b = _problem(volatility=RAMP[::-1].copy(), volatility_kind="field")  # same mean, other field
    assert float(np.mean(a.volatility)) == pytest.approx(float(np.mean(b.volatility)))
    with pytest.raises(ValueError, match="different volatility"):
        assert_paired_solver_sigma(_Solver(a), _Solver(b), "test")
    assert_paired_solver_sigma(_Solver(a), _Solver(a), "test")  # control: the same problem passes


# --- The #2378 review round: the None paths, a declared kind, and refusals by name. -------------


# The problem's own volatility reaches a solver as the None default, and a caller can pass it back as a
# per-solve override. Until #2378 part 2a MFGProblem.solve() did the second, and an identity arm read the
# forwarded object by the problem's kind. The override now declares its kind like any other and goes
# through the same dispatch, so every kind-dispatch pin below runs on both. The override is a COPY: the
# problem's own object would let a dispatch keyed on identity with problem.volatility pass these pins,
# which is the shape the identity arms had (#2420 review: 112 and 94 tests green with one reinstated).
ROUTES = pytest.mark.parametrize("route", ["none", "same-object"])


def _route(problem, route):
    if route == "none":
        return {}
    volatility = problem.volatility
    if isinstance(volatility, np.ndarray):
        volatility = volatility.copy()
    kind = {"volatility_kind": problem.volatility_kind} if problem.volatility_kind is not None else {}
    return {"volatility": volatility, **kind}


def _problem_2x2(**volatility):
    """A 2 x 2 grid, where a (d, d) field and a (d, d) tensor have the same shape."""
    return _v1_problem([(0.0, 1.0), (0.0, 1.0)], [2, 2], **volatility)


def _fp_fdm_reads_a_declared_field_on_a_d_by_d_grid(route):
    """FP-FDM dispatched the problem's array by shape, so a declared 2 x 2 field was solved as Sigma.

    A constant field is the scalar exactly; the same array declared a tensor is a different
    diffusion, A = 1/2 Sigma Sigma^T, which is the control that the fixture can tell them apart.
    """
    from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver

    m0 = np.array([[2.0, 0.5], [1.0, 0.5]])  # non-uniform: a uniform density is invariant under any diffusion
    scalar = FPFDMSolver(_problem_2x2(volatility=0.3)).solve_fp_system(m0)
    declared_field = _problem_2x2(volatility=np.full((2, 2), 0.3), volatility_kind="field")
    field = FPFDMSolver(declared_field).solve_fp_system(m0, **_route(declared_field, route))
    declared_tensor = _problem_2x2(volatility=np.full((2, 2), 0.3), volatility_kind="tensor")
    tensor = FPFDMSolver(declared_tensor).solve_fp_system(m0, **_route(declared_tensor, route))

    np.testing.assert_array_equal(field, scalar)
    assert not np.allclose(tensor, scalar)


def test_fp_fdm_reads_a_declared_field_as_a_field_on_a_d_by_d_grid():
    _fp_fdm_reads_a_declared_field_on_a_d_by_d_grid("none")


def test_fp_fdm_reads_a_declared_field_on_a_d_by_d_grid_on_the_same_object_route():
    _fp_fdm_reads_a_declared_field_on_a_d_by_d_grid("same-object")


def _fp_fdm_callable_drift_reads_the_problems_tensor(route):
    """The callable-drift route passed None through as a field, so the problem's tensor was misread.

    With a zero drift it is the pure-diffusion route, which reads the tensor by kind.
    """
    from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver

    problem = _problem_2d(volatility=np.array([[0.3, 0.1], [0.1, 0.2]]), volatility_kind="tensor")
    x, y = np.meshgrid(np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 5), indexing="ij")
    m0 = np.exp(-10 * ((x - 0.5) ** 2 + (y - 0.3) ** 2))

    np.testing.assert_array_equal(
        FPFDMSolver(problem).solve_fp_system(m0, drift_field=lambda t, x, m: 0.0, **_route(problem, route)),
        FPFDMSolver(problem).solve_fp_system(m0),
    )


def test_a_constant_diagonal_tensor_follows_the_heat_equation_past_the_forward_euler_limit():
    """The density under ``diag(1, 0.5)`` and no drift is the closed form of ``m_t = D1 m_xx + D2 m_yy``.

    The time step is 1.3 times ``1 / (2 (D1 + D2) / h^2)``, and ``m_0`` holds the grid's checkerboard, which the equation
    damps and a forward Euler step amplifies there. The bound is the scheme's error: backward Euler's leading term is
    ``0.3 exp(-r T) r T r dt / 2 = 1.4e-3``, with ``r = pi^2 (D1 + 4 D2)`` the smooth mode's rate. Exchanging the two
    axes' diffusions moves the closed form by 6.6e-2.
    """
    n, steps, sigma = 17, 8, np.array([1.0, 0.5])
    D = sigma**2 / 2
    dt = 1.3 / (2 * D.sum() * (n - 1) ** 2)

    def exact(x, t):
        smooth = np.exp(-(np.pi**2) * (D[0] + 4 * D[1]) * t) * np.cos(np.pi * x[0]) * np.cos(2 * np.pi * x[1])
        checkerboard = (
            np.exp(-((16 * np.pi) ** 2) * D.sum() * t) * np.cos(16 * np.pi * x[0]) * np.cos(16 * np.pi * x[1])
        )
        return 1.0 + 0.3 * smooth + 0.01 * checkerboard

    grid = TensorProductGrid(bounds=[(0.0, 1.0)] * 2, Nx_points=[n, n], boundary_conditions=no_flux_bc(dimension=2))
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(1.0)),
            volatility=np.diag(sigma),
            volatility_kind="tensor",
        ),
        domain=grid,
        Nt=steps,
        conditions=Conditions(
            m_initial=lambda x: exact(x, 0.0), u_terminal=lambda x: np.zeros_like(x[0]), T=steps * dt
        ),
    )
    density = problem.solve(verbose=False).M[-1]
    np.testing.assert_allclose(density, exact(grid.meshgrid(), steps * dt), rtol=0, atol=5e-3)


def test_fp_fdm_callable_drift_reads_the_problems_tensor():
    _fp_fdm_callable_drift_reads_the_problems_tensor("none")


def test_fp_fdm_callable_drift_reads_the_problems_tensor_on_the_same_object_route():
    _fp_fdm_callable_drift_reads_the_problems_tensor("same-object")


@ROUTES
def test_the_particle_callable_drift_path_reads_a_declared_field_on_a_d_by_d_grid(route):
    """Read by shape, a declared 2 x 2 field full of sigma became the noise matrix Sigma = sigma 1 1^T.

    That matrix drives both axes with one Brownian increment, so every particle's dx and dy are equal;
    a field draws them independently. Started at the centre, where one step reaches no wall, the
    increments' correlation separates the two readings (1.0 against measured 0.013), and their
    spread is the field's sigma sqrt(dt).
    """
    from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver

    problem = _problem_2x2(volatility=np.full((2, 2), 0.3), volatility_kind="field")
    solver = FPParticleSolver(problem, num_particles=2000, density_mode="hybrid", seed=3)
    solver.solve_fp_system(
        np.ones((2, 2)),
        drift_field=lambda t, x, m: np.zeros_like(x[0]),
        initial_particles=np.full((2000, 2), 0.5),
        **_route(problem, route),
    )
    step = np.asarray(solver._particle_history[1]) - np.asarray(solver._particle_history[0])

    assert abs(np.corrcoef(step[:, 0], step[:, 1])[0, 1]) < 0.2
    np.testing.assert_allclose(step.std(axis=0), 0.3 * np.sqrt(problem.dt), rtol=0.1)


def test_the_particle_grid_drift_path_refuses_the_problems_field():
    """With an ndarray drift, the path consumes one scalar, so a field cannot be read there."""
    from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver

    U = np.tile(0.3 * (np.linspace(0.0, 1.0, N) - 0.5) ** 2, (5, 1))
    with pytest.raises(NotImplementedError, match="FPParticleSolver's grid-drift path"):
        FPParticleSolver(_problem(**FIELD), num_particles=100).solve_fp_system(np.ones(N), drift_field=U)


def test_the_particle_callable_drift_path_refuses_a_callable_tensor():
    """It evaluates a callable as one sigma per particle, and a (d, d) output would be raveled into it."""
    from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver

    problem = _problem_2d(volatility=lambda t, x, m: np.diag([0.3, 0.2]), volatility_kind="tensor")
    with pytest.raises(NotImplementedError, match=r"one sigma per particle.*volatility_kind='tensor'"):
        FPParticleSolver(problem, num_particles=100).solve_fp_system(np.ones((6, 5)), drift_field=lambda t, x, m: 0.0)


@ROUTES
def test_the_particle_callable_drift_path_reads_a_declared_tensor_on_a_d_by_d_grid(route):
    """The other half of the same grid: a declared full-rank 2 x 2 tensor is the noise matrix.

    Sigma = [[0.3, 0.15], [0.15, 0.3]] gives Sigma Sigma^T = [[0.1125, 0.09], [0.09, 0.1125]], so the
    increments correlate at 0.8 (measured 0.797) with spread sqrt(0.1125 dt). Read as a field on
    this grid -- which a shape-keyed field branch ahead of the matrix branches did, had it not been
    shadowed -- they would be independent (#2378 re-review, D1).
    """
    from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver

    problem = _problem_2x2(volatility=np.array([[0.3, 0.15], [0.15, 0.3]]), volatility_kind="tensor")
    solver = FPParticleSolver(problem, num_particles=4000, density_mode="hybrid", seed=5)
    solver.solve_fp_system(
        np.ones((2, 2)),
        drift_field=lambda t, x, m: np.zeros_like(x[0]),
        initial_particles=np.full((4000, 2), 0.5),
        **_route(problem, route),
    )
    step = np.asarray(solver._particle_history[1]) - np.asarray(solver._particle_history[0])

    assert np.corrcoef(step[:, 0], step[:, 1])[0, 1] == pytest.approx(0.8, abs=0.05)
    np.testing.assert_allclose(step.std(axis=0), np.sqrt(0.1125 * problem.dt), rtol=0.05)


@pytest.mark.parametrize(
    ("hjb", "hjb_kind", "fp", "fp_kind", "differ"),
    [
        (0.3, None, lambda t, x, m: 0.3, None, True),
        (RAMP, "field", lambda t, x, m: 0.3, None, True),
        (lambda t, x, m: 0.3, None, lambda t, x, m: 0.3, None, False),
        (0.3, None, np.full(N, 0.3), "field", False),
        (0.3, None, np.full(N, 0.4), "field", True),
        (0.3, None, np.full((2, 2), 0.3), "tensor", True),
        (np.full((2, 2), 0.3), "field", np.full((2, 2), 0.3), "tensor", True),
    ],
    ids=[
        "scalar-vs-callable",
        "field-vs-callable",
        "two-callables",
        "scalar-vs-equal-constant",
        "scalar-vs-other-constant",
        "scalar-vs-all-equal-tensor",
        "field-vs-tensor-same-entries",
    ],
)
def test_the_pairing_guard_on_mixed_kinds(hjb, hjb_kind, fp, fp_kind, differ):
    """Exactly one callable against a value differs: no evaluation can show them equal (#1316).

    At 0f937601 these pairs were refused only because the callable collapsed to 1.0; 23bbb9e5 let
    them through. Two callables are not compared -- the 'two-callables' case is two distinct ones,
    and they pass -- which is what keeps Mock doubles passing (#1489). A scalar and a constant FIELD
    equal to it are one problem; an all-equal tensor is not, since its A = 1/2 Sigma Sigma^T is not
    sigma^2/2 I, and 928bfa8d let that pair through too.
    """
    from types import SimpleNamespace

    from mfgarchon.alg.numerical.coupling.base_mfg import assert_paired_solver_sigma

    pair = (
        SimpleNamespace(problem=SimpleNamespace(volatility=hjb, volatility_kind=hjb_kind)),
        SimpleNamespace(problem=SimpleNamespace(volatility=fp, volatility_kind=fp_kind)),
    )
    if differ:
        with pytest.raises(ValueError, match="different volatility"):
            assert_paired_solver_sigma(*pair, "test")
    else:
        assert_paired_solver_sigma(*pair, "test")


def test_save_experiment_data_stores_a_callable_volatility_by_tag(tmp_path):
    """np.savez pickles the parameter dict, and a callable would fail the whole save (#2378 review)."""
    from mfgarchon.utils.experiment_manager import load_experiment_data, save_experiment_data

    problem = _problem(**CALLABLE)
    zeros = np.zeros((problem.Nt + 1, N))
    path = save_experiment_data(
        problem, zeros, zeros, "test", 1, np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), 0.0, str(tmp_path)
    )

    assert path, "the save failed"
    params = load_experiment_data(path)["problem_params"]
    assert params["volatility"] == "callable"
    assert params["volatility_kind"] is None

    # An array is tagged in the file name by its kind: a tensor is not a field.
    tensor = _problem_2d(volatility=np.diag([0.3, 0.2]), volatility_kind="tensor")
    zeros = np.zeros((tensor.Nt + 1, 6, 5))
    path = save_experiment_data(
        tensor, zeros, zeros, "test", 1, np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), 0.0, str(tmp_path)
    )
    assert "_sigtensor_" in path
