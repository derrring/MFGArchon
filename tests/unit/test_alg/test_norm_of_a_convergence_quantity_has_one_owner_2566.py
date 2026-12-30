"""A convergence quantity is a norm in the problem's own spatial measure (#2566; docs/user/CONVENTIONS.md § *What a
tolerance bounds*). The norms are `SpatialMeasure`'s. `test_coupling_change_is_measured_once_2555.py` has which pair a sweep
compares, and `test_outer_iteration.py` that each component is measured in its own measure."""

from __future__ import annotations

import logging
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.config import DampingPolicy, MFGSolverConfig, PicardConfig
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from tests.conftest import NETWORK_VOLATILITY, network_model_form


@pytest.fixture(autouse=True)
def _quiet():
    """The initial masses are not 1, and the solves stop after one sweep."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            yield
        finally:
            logging.disable(logging.NOTSET)


#: Weights that are not uniform, in 1-D and in 2-D.
MEASURES = [SpatialMeasure(np.random.default_rng(1).uniform(0.01, 0.2, shape), "grid") for shape in ((13,), (7, 9))]


@pytest.mark.parametrize("measure", MEASURES, ids=["1d", "2d"])
def test_a_norm_of_a_history_is_the_weights_sum_at_each_time(measure):
    f = np.random.default_rng(2).normal(size=(6, *measure.weights.shape))
    rows = tuple(range(1, f.ndim))
    np.testing.assert_allclose(measure.l1_norm(f), np.sum(measure.weights * np.abs(f), axis=rows), rtol=1e-13)
    np.testing.assert_allclose(measure.l2_norm(f), np.sqrt(np.sum(measure.weights * f**2, axis=rows)), rtol=1e-13)
    np.testing.assert_array_equal(measure.linf_norm(f), np.max(np.abs(f), axis=rows))


@pytest.mark.parametrize("measure", MEASURES, ids=["1d", "2d"])
@pytest.mark.parametrize("norm", ["integrate", "l1_norm", "l2_norm", "linf_norm"])
def test_a_field_of_another_shape_that_numpy_would_broadcast_is_refused(measure, norm):
    with pytest.raises(ValueError, match="do not match the grid measure's weights"):
        getattr(measure, norm)(np.ones((4, *measure.weights.shape[:-1], 1)))


def _mesh_2d():
    skfem = pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_sqsymmetric().refined(2))
    mesh.boundary_conditions = no_flux_bc(dimension=2)
    return mesh


def _grid_2d():
    return TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[7, 9], boundary_conditions=no_flux_bc(dimension=2)
    )


@pytest.mark.parametrize("domain", [_grid_2d, _mesh_2d])
def test_a_solves_relative_change_is_in_the_l2_of_its_weights(domain):
    """After one undamped sweep the solve returns the map's output, and it started from u(T) and m(0) at every time. A
    node on a wall has less weight than one inside. Mutant: a sum over the nodes."""
    problem = MFGProblem(
        model=Model(
            hamiltonian=SeparableHamiltonian(QuadraticControlCost(control_cost=1.0), coupling=lambda m: m),
            volatility=0.3,
        ),
        domain=domain(),
        conditions=Conditions(
            m_initial=lambda x: np.exp(-10 * ((x[0] - 0.3) ** 2 + (x[1] - 0.3) ** 2)),
            u_terminal=lambda x: (x[0] - 0.7) ** 2 + (x[1] - 0.7) ** 2,
            T=0.2,
        ),
        Nt=5,
    )
    picard = PicardConfig(max_iterations=1, tolerance=1e-12, damping=DampingPolicy.constant(1.0), verbose=False)
    result = problem.solve(config=MFGSolverConfig(picard=picard))
    weights = problem.spatial_measure().weights
    for key, new, old in (("l2distu_rel", result.U, result.U[-1]), ("l2distm_rel", result.M, result.M[0])):
        expected = np.sqrt(np.sum(weights * (new - old) ** 2) / np.sum(weights * new**2))
        assert result.metadata[key][0] == pytest.approx(expected, rel=1e-12)


def test_the_measure_of_a_network_is_the_sum_over_its_nodes():
    network = GridNetwork(width=3, height=3)
    network.create_network()
    measure = network_model_form(
        network, T=0.2, Nt=5, volatility=NETWORK_VOLATILITY, m_initial=lambda x: 1.0
    ).spatial_measure()
    f = np.random.default_rng(3).normal(size=(4, 9))
    np.testing.assert_allclose(measure.l1_norm(f), np.abs(f).sum(axis=1), rtol=1e-13)
    np.testing.assert_allclose(measure.l2_norm(f), np.linalg.norm(f, axis=1), rtol=1e-13)
