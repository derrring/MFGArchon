"""What a coupling hands an FP solver, by the solver's ``_drift_convention`` (`resolve_fp_drift_kwargs`), and what the
solver takes under each name.

(a) VALUE_FUNCTION and a non-smooth H: refused, since U does not give the drift.
(b) VELOCITY and a non-smooth H: ``drift_field=``, the drift computed from U.
(c) either and a smooth separable H: ``potential_field=U``.
(d) ``drift_convention=None``: the parameters' presence decides.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.alg.numerical.coupling import FixedPointIterator
from mfgarchon.alg.numerical.coupling.fixed_point_utils import resolve_fp_drift_kwargs
from mfgarchon.alg.numerical.fp_solvers import FPParticleSolver
from mfgarchon.alg.numerical.fp_solvers.base_fp import DriftConvention
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.alg.numerical.meshless_galerkin import MeshlessGalerkinFPSolver
from mfgarchon.core.hamiltonian import (
    L1ControlCost,
    QuadraticControlCost,
    SeparableHamiltonian,
)
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.core.mfg_problem import MFGProblem
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc

# Solver signatures, reduced to the two params resolve_fp_drift_kwargs actually inspects.
# A solver that is handed U and has both names, as the particle solver.
_VALUE_FUNCTION_SIG = {"m_initial_condition", "potential_field", "drift_field"}
# meshfree velocity-only family (e.g. the withdrawn FP-GFDM): drift_field is a true velocity alpha*.
_VELOCITY_ONLY_SIG = {"m_initial_condition", "drift_field"}
# FDM reference solver: exposes both, drift_field is a true velocity alpha*.
_VELOCITY_BOTH_SIG = {"m_initial_condition", "potential_field", "drift_field"}


def _problem(control_cost) -> MFGProblem:
    """1D LQ-style MFG problem with the given control cost (smooth or non-smooth)."""
    geometry = TensorProductGrid(
        bounds=[(0.0, 1.0)],
        Nx_points=[21],
        boundary_conditions=no_flux_bc(dimension=1),
    )
    components = MFGComponents(
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),
        u_terminal=lambda x: (x[0] - 0.8) ** 2,
        hamiltonian=SeparableHamiltonian(
            control_cost=control_cost,
            coupling=lambda m: m,
            coupling_dm=lambda m: 1.0,
        ),
    )
    return MFGProblem(geometry=geometry, T=0.3, Nt=6, volatility=0.2, components=components)


def _state(problem: MFGProblem) -> tuple[np.ndarray, np.ndarray]:
    """Return (U, M) with real spatial gradients so alpha* is non-trivial."""
    nt = problem.Nt + 1
    x = np.linspace(0.0, 1.0, 21)
    U = np.tile((x - 0.8) ** 2, (nt, 1))
    M = np.tile(np.exp(-10 * (x - 0.5) ** 2), (nt, 1))
    return U, M


def test_l1_control_cost_is_non_smooth():
    """Guard the disambiguator's premise: L1 (bang-bang) cost is non-smooth."""
    assert L1ControlCost(lambda_=1.0).is_smooth() is False
    assert QuadraticControlCost(control_cost=1.0).is_smooth() is True


# (a) VALUE_FUNCTION + non-smooth H -> raise (the S1 fix).
def test_value_function_solver_nonsmooth_h_raises():
    problem = _problem(L1ControlCost(lambda_=1.0))
    U, M = _state(problem)
    with pytest.raises(ValueError, match="1489"):
        resolve_fp_drift_kwargs(
            problem,
            _VALUE_FUNCTION_SIG,
            None,
            U,
            M,
            drift_convention=DriftConvention.VALUE_FUNCTION,
        )


# (b) VELOCITY + non-smooth H -> route drift_field = alpha* (computed velocity, not U).
def test_velocity_solver_nonsmooth_h_routes_drift_field():
    problem = _problem(L1ControlCost(lambda_=1.0))
    U, M = _state(problem)
    drift_kwargs = resolve_fp_drift_kwargs(
        problem,
        _VELOCITY_ONLY_SIG,
        None,
        U,
        M,
        drift_convention=DriftConvention.VELOCITY,
    )
    assert "drift_field" in drift_kwargs
    assert "potential_field" not in drift_kwargs
    alpha_star = drift_kwargs["drift_field"]
    assert alpha_star is not U, "must be a computed alpha*, not U passed through"
    assert np.all(np.isfinite(alpha_star))


# (c) smooth quadratic H -> potential_field = U (UNCHANGED), for either declared convention.
@pytest.mark.parametrize(
    "convention",
    [DriftConvention.VALUE_FUNCTION, DriftConvention.VELOCITY],
)
def test_smooth_h_routes_potential_field_unchanged(convention):
    problem = _problem(QuadraticControlCost(control_cost=1.0))
    U, M = _state(problem)
    sig = _VALUE_FUNCTION_SIG if convention is DriftConvention.VALUE_FUNCTION else _VELOCITY_BOTH_SIG
    drift_kwargs = resolve_fp_drift_kwargs(
        problem,
        sig,
        None,
        U,
        M,
        drift_convention=convention,
    )
    assert "potential_field" in drift_kwargs
    assert "drift_field" not in drift_kwargs
    assert drift_kwargs["potential_field"] is U


# (d) drift_convention=None -> pre-#1489 behavior preserved (byte-identical fallback).
def test_none_convention_preserves_legacy_behavior():
    """Same inputs as case (a): with None the OLD param-presence gate fires (drift_field=alpha*,
    the pre-#1489 buggy-but-byte-identical path); declaring VALUE_FUNCTION instead raises."""
    problem = _problem(L1ControlCost(lambda_=1.0))
    U, M = _state(problem)

    # None -> old behavior: non-smooth H + drift_field in params -> use_velocity -> drift_field.
    drift_kwargs = resolve_fp_drift_kwargs(problem, _VALUE_FUNCTION_SIG, None, U, M, drift_convention=None)
    assert "drift_field" in drift_kwargs
    assert "potential_field" not in drift_kwargs

    # Smooth H + None -> potential_field=U (unchanged legacy path).
    smooth_problem = _problem(QuadraticControlCost(control_cost=1.0))
    Us, Ms = _state(smooth_problem)
    dk_smooth = resolve_fp_drift_kwargs(smooth_problem, _VALUE_FUNCTION_SIG, None, Us, Ms, drift_convention=None)
    assert dk_smooth["potential_field"] is Us


def test_declared_conventions_match_solver_traits():
    """The disambiguator's source of truth: solver-declared _drift_convention. If any of these
    flip, resolve_fp_drift_kwargs silently reroutes drift, so pin them."""
    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.fp_solvers.fp_fvm import FPFVMSolver
    from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
    from mfgarchon.alg.numerical.weak_form_fp_solver import WeakFormFPSolver

    assert BaseFPSolver._drift_convention is DriftConvention.VELOCITY
    assert FPFVMSolver._drift_convention is DriftConvention.VELOCITY
    assert WeakFormFPSolver._drift_convention is DriftConvention.VALUE_FUNCTION
    assert FPParticleSolver._drift_convention is DriftConvention.VALUE_FUNCTION


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_resolver_emits_only_kwargs_the_receiving_solver_takes():
    """The kwarg ``resolve_fp_drift_kwargs`` emits must be live on the receiving solver.

    Issue #919 attached a deprecation to ``potential_field`` on ``FPFDMSolver`` — the
    *destination* of the v0.18.6 rename — pointing users back at ``drift_field``, whose
    meaning had just been changed to the velocity. Two failures followed, and this test
    pins both: the advice was wrong (obeying it advects ``U`` as if it were alpha*), and
    the deprecation was un-completable, because the resolver emits ``potential_field=U``
    on the default smooth-separable path that both Picard and Newton take. Removing it
    at the scheduled v0.25.0 would have broken the library's own primary path. With no deprecation left in the
    library (the removal before 1.0), the property is that every emitted kwarg is a parameter of the solver.
    """
    import inspect

    from mfgarchon.alg.numerical.coupling.fixed_point_utils import resolve_fp_drift_kwargs
    from mfgarchon.alg.numerical.fp_solvers.fp_fdm import FPFDMSolver
    from mfgarchon.alg.numerical.fp_solvers.fp_fvm import FPFVMSolver
    from mfgarchon.alg.numerical.fp_solvers.fp_particle import FPParticleSolver
    from mfgarchon.alg.numerical.fp_solvers.fp_semi_lagrangian_adjoint import FPSLSolver

    problem = _problem(QuadraticControlCost(control_cost=1.0))
    U, M = _state(problem)

    for solver_cls in (FPFDMSolver, FPFVMSolver, FPParticleSolver, FPSLSolver):
        method = solver_cls.solve_fp_system
        sig_params = set(inspect.signature(method).parameters)
        emitted = resolve_fp_drift_kwargs(
            problem, sig_params, None, U, M, drift_convention=solver_cls._drift_convention
        )
        unknown = set(emitted) - sig_params
        assert not unknown, (
            f"{solver_cls.__name__}: resolve_fp_drift_kwargs emits {sorted(emitted)}, but "
            f"{sorted(unknown)} is not a parameter of this solver."
        )


def _meshless(problem):
    return MeshlessGalerkinFPSolver(problem, problem.geometry.get_spatial_grid(), delta=0.3)


def test_a_drift_the_solver_cannot_take_is_refused():
    """The meshless solver has no such parameter, and the density moved with no drift."""
    problem = _problem(QuadraticControlCost(control_cost=1.0))
    pair = HJBFDMSolver(problem), _meshless(problem)
    with pytest.raises(ValueError, match="drift_field= was given"):
        FixedPointIterator(problem, *pair, drift_field=np.ones((7, 21)))


def test_the_particle_solver_reads_no_value_function_as_a_drift_and_no_drift_as_a_value_function():
    """In 1-D a value function and a drift without its component axis have one shape, so that shape is a value function's
    alone."""
    solver = FPParticleSolver(_problem(QuadraticControlCost(control_cost=1.0)), num_particles=50)
    with pytest.raises(ValueError, match="potential_field="):
        solver.solve_fp_system(np.ones(21), drift_field=np.ones((7, 21)))
    with pytest.raises(TypeError, match="drift_field="):
        solver.solve_fp_system(np.ones(21), potential_field=lambda t, x, m: 0.0 * x[0])
