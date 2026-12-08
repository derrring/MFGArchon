"""The norm of a convergence quantity has one owner: `SpatialMeasure`'s `l1`, `l2` and `linf` (#2566).

CONVENTIONS.md § *What a tolerance bounds*. #2566's plan v2.1, section 6, approved in 7506272267, sets this check.

- **Every norm under `mfgarchon/` is classified.**
  - A candidate is a node that `tests/structural_guard.py`'s `norm_shape` matches, the predicate #2566's census read.
  - Its place is its file and the qualified name of the defs and classes around it (``<module>`` at top level).
  - Each place is one of three things: the owner (`OWNER`); a member a later stage removes (`ALLOWED`, naming the
    issue that holds it); or excluded with a reason class (`EXCLUDED`). Each entry also holds the shapes its place
    holds, so a norm added inside a classified function fails: an entry covers the norms it was made for.
  - Exclusions are by qualified name only, never by file or directory. An exclusion of a whole directory hid
    `extract_mass_history` from #2566's first census.
  - A place no entry names fails, and so does an entry that names no place.
- **Only the owner defines `l1`, `l2` or `linf`.**
- **Planted cases,** each of which fails:
  - a norm in a new solver function;
  - a new norm in a file whose other places are excluded;
  - a norm compared with a tolerance inside an excluded place, and a second norm inside an allowed one;
  - an allowance whose place is gone;
  - a second `l2` that delegates, which no shape matches;
  - `FPOutputRule._level_masses` as it read at 03b003eb6, ``integrate(np.abs(M))``, which the census found (N9's
    control);
  - one function holding each shape.
- **The owner, called directly,** on a measure of each name `spatial_measure()` gives, with random weights:
  - `l1`, `l2` and `linf` of a ``(time, *spatial)`` history give one value per time row, each equal to the weights'
    sum of |f|, the root of their sum of f², and max |f| over the row's nodes;
  - each refuses a field whose trailing axes are not the weights' shape, with the measure's own message, whether or
    not numpy could broadcast it, and so does `integrate_on_weights` itself.
- **The pins.** The coupled routes take the norms as capabilities, which the finder cannot follow.
  - Four problems run through `problem.solve()`'s Auto Mode pairing: a 1-D grid and a 2-D grid (FDM_UPWIND), and a
    `Mesh1D` and a `Mesh2D` (FEM_P1).
  - `GraphMFGSolver` and `RegimeSwitchingIterator` run on two components on [0, 1] and [0, 2], and
    `MultiPopulationIterator`, which refuses populations off one grid, on two on [0, 1] whose data differ and whose
    measures differ: population 1's weights are doubled on its own geometry. Each component test asserts that a route
    handing every component component 0's measure would miss each value a pin reads by more than its bound.
  - On each, every absolute change `sweep_change` returned equals sqrt(dt Σ_n Σ_i w_i d_{n,i}²) on its component's
    weights w, and every `FPOutputRule` figure equals max_n Σ_i w_i |M_{n,i}|, per component under ``EACH`` and of
    the sum over components under ``TOTAL``. The same rule's figure on that output with every other node's sign
    flipped must equal it too, which an integral of M in place of the L1 norm would not, nor its absolute value.
  - Each expected value is computed from the weights, never through `l1` or `l2`, so a mutant of the owner moves one
    side only. A ratio must be 1 within n·ε for a sum of n terms (`_assert_within_reordering`).
  - Two mutants run in the suite: the owner's `l2` scaled by 1.1, and the route handing `measure.l2` to
    `FPOutputRule` in place of `l1`.
- **The network.** No coupled route accepts a network: the iterators refuse it by name (#2923), and `problem.solve()`
  has no FDM route there. So its pins hold the owner on the node-sum branch, called directly, and not a route.
- **The blow-up stop.** On all five problems, the rule is handed m(0) at every t, then a spike on one node scaled so
  that its figure is 10, 100, 1e3, 5e3, 2e4 and 1e6 times the first. It stops at 2e4, the first output whose L1
  figure passes `FP_MASS_BLOWUP_FACTOR` (1e4) times the first output's, and at every output after it. The spike's L2
  passes that factor at an earlier output, which the test asserts, so a rule reading L2 fails it.
"""

from __future__ import annotations

import ast
import functools
import logging
import warnings

import pytest

import numpy as np

import mfgarchon.alg.numerical.coupling.coupled_driver as coupled_driver
import mfgarchon.alg.numerical.coupling.graph_mfg_solver as graph_mfg_solver
import mfgarchon.alg.numerical.coupling.regime_switching_iterator as regime_switching_iterator
import mfgarchon.utils.convergence as convergence
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.coupled_result import MassInvariant
from mfgarchon.alg.numerical.coupling.fixed_point_utils import FP_MASS_BLOWUP_FACTOR, FPOutputRule
from mfgarchon.alg.numerical.coupling.graph_coupling import AdjacencyCoupling
from mfgarchon.alg.numerical.coupling.multi_population_iterator import MultiPopulationIterator
from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.core.multi_population import MultiPopulationProblem
from mfgarchon.core.regime_switching import RegimeSwitchingConfig
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.utils.convergence import sweep_change
from mfgarchon.utils.numerical.quadrature import integrate_on_weights
from tests.conftest import NETWORK_VOLATILITY, network_model_form
from tests.structural_guard import REPO, norm_shape

# --- The classification ---------------------------------------------------------------------------------------------

#: The owner: `SpatialMeasure`'s norms, and `l2_change`, which composes the space-time L2 from the ``l2`` it is handed.
OWNER = {
    "mfgarchon/core/mfg_problem.py": {
        "SpatialMeasure.l1": ("the L1 norm, integrate(|f|)", ("integral of abs or square",)),
        "SpatialMeasure.l2": ("the L2 norm, sqrt(integrate(f**2))", ("integral of abs or square",)),
        "SpatialMeasure.linf": ("the L-infinity norm on the measure's nodes", ("max-abs",)),
    },
    "mfgarchon/utils/convergence/convergence_metrics.py": {
        "l2_change": (
            "the space-time L2: dt times the sum over t of the owner's l2 squared",
            (
                "sum of squares",
                "sum of squares",
            ),
        ),
    },
}

#: The issue that holds each remaining member.
STAGE_2 = "#1885"  # #2566's stage 2: the inner Newton and fixed-point stops
STAGES_3_AND_4 = "#3067"  # the other iterations' stops, the reports, the public utilities, W1 and the oracles
MESH_MEASURE = "#3065"  # the measure on a mesh, which also decides `_mass_history`'s source, `geometry.integrate`

#: The reason classes an exclusion names.
GEOMETRY = "geometry: a point set, a normal, a distance or a mesh, not u, m or a residual of them"
OPERATOR = "an operator or a matrix check: a property of an operator, not a field's norm"
INPUT = "an input check: a pointwise equality or membership at a relative scale"
STEP = "a step size, a CFL number, a clip, or a time-stepping increment"
OBJECTIVE = "an objective or a model term, not a criterion"
DENSITY = "a density's construction: a mass normalisation or a deposit, not compared as a convergence quantity"
PRIMITIVE = "a quadrature or norm primitive with no criterion of its own"
REPORT = "a reported mass or statistic, not an error"

#: The members later stages remove, by qualified name, each with the issue that holds it.
ALLOWED = {
    "mfgarchon/alg/numerical/adjoint/verification.py": {
        "verify_discrete_adjoint": (
            STAGES_3_AND_4,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "verify_duality": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "sum times a spacing",
                "sum times a spacing",
            ),
        ),
    },
    "mfgarchon/alg/numerical/continuation/homotopy.py": {
        "HomotopyContinuation._corrector": (STAGES_3_AND_4, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/coupling/anderson_acceleration.py": {
        "AndersonAccelerator.update": (
            STAGES_3_AND_4,
            (
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/coupling/coupled_result.py": {
        "_drift": (MESH_MEASURE, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/coupling/mfg_residual.py": {
        "MFGResidual.compute_residual_norm": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle.py": {
        "FPParticleSolver._estimate_density_from_particles_nd": (STAGES_3_AND_4, ("sum times a spacing",)),
        "FPParticleSolver._solve_fp_system_cpu": (STAGES_3_AND_4, ("sum times a spacing",)),
        "FPParticleSolver.mass_conservation_error_override": (STAGES_3_AND_4, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/hjb_solvers/base_hjb.py": {
        "hjb_residual_norm": (STAGE_2, ("norm",)),
        "newton_hjb_step": (
            STAGE_2,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_gfdm.py": {
        "HJBGFDMSolver._solve_backward_howard": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
                "max-abs",
                "norm",
                "norm",
            ),
        ),
        "HJBGFDMSolver._solve_timestep._residual": (STAGE_2, ("norm",)),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_howard.py": {
        "HJBHowardSolver._howard_step": (
            STAGES_3_AND_4,
            (
                "norm",
                "norm",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_semi_lagrangian.py": {
        "HJBSemiLagrangianSolver.solve_hjb_system": (STAGES_3_AND_4, ("norm",)),
    },
    "mfgarchon/alg/numerical/weak_form_hjb_solver.py": {
        "WeakFormHJBSolver._solve_timestep_newton": (STAGE_2, ("sqrt",)),
    },
    "mfgarchon/alg/optimization/optimal_transport/sinkhorn_solver.py": {
        "SinkhornMFGSolver._check_mfg_convergence": (STAGES_3_AND_4, ("norm",)),
        "SinkhornMFGSolver._sinkhorn_log_domain": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
            ),
        ),
        "SinkhornMFGSolver._sinkhorn_standard": (STAGES_3_AND_4, ("max-abs",)),
    },
    "mfgarchon/alg/optimization/optimal_transport/wasserstein_solver.py": {
        "WassersteinMFGSolver._compute_wasserstein_distance": (STAGES_3_AND_4, ("transport distance",)),
    },
    "mfgarchon/alg/optimization/variational_solvers/base_variational.py": {
        "BaseVariationalSolver.check_continuity_equation": (STAGES_3_AND_4, ("norm",)),
    },
    "mfgarchon/alg/optimization/variational_solvers/primal_dual_solver.py": {
        "PrimalDualMFGSolver._evaluate_all_constraints": (STAGES_3_AND_4, ("quadrature",)),
        "PrimalDualMFGSolver.solve": (
            STAGES_3_AND_4,
            (
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/optimization/variational_solvers/variational_mfg_solver.py": {
        "VariationalMFGSolver.solve": (STAGES_3_AND_4, ("norm",)),
    },
    "mfgarchon/config/array_validation.py": {
        "MFGArrays.validate_M_solution": (STAGES_3_AND_4, ("quadrature",)),
        "MFGArrays.validate_all_arrays": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
                "quadrature",
            ),
        ),
    },
    "mfgarchon/core/measure.py": {
        "ParticleMeasure._sinkhorn_distance": (STAGES_3_AND_4, ("max-abs",)),
        "ParticleMeasure._wasserstein_1d_weighted": (STAGES_3_AND_4, ("weighted accumulation",)),
        "ParticleMeasure.wasserstein_distance": (
            STAGES_3_AND_4,
            (
                "sum of abs",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/core/measure_field.py": {
        "GridMeasureField.lions_derivative_fd": (STAGES_3_AND_4, ("sum of squares",)),
        "GridMeasureField.wasserstein_continuity_estimate": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/geometry/boundary/invariants.py": {
        "bc_residual": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
            ),
        ),
        "mass_drift": (
            STAGES_3_AND_4,
            (
                "quadrature",
                "quadrature",
            ),
        ),
        "seam": (STAGES_3_AND_4, ("max-abs",)),
    },
    "mfgarchon/geometry/boundary/nitsche_1d.py": {
        "Nitsche1DPoissonSolver.compute_l2_error": (STAGES_3_AND_4, ("quadrature",)),
    },
    "mfgarchon/utils/acceleration/jax_utils.py": {
        "compute_convergence_error": (
            STAGES_3_AND_4,
            (
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/utils/convergence/convergence_metrics.py": {
        "DistributionComparator.statistical_moments": (STAGES_3_AND_4, ("sum of squares",)),
        "DistributionComparator.wasserstein_1d": (STAGES_3_AND_4, ("sum times a spacing",)),
        "MomentConvergenceMonitor.add_iteration": (
            STAGES_3_AND_4,
            (
                "sum of squares",
                "sum of squares",
                "sum of squares",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
            ),
        ),
    },
    "mfgarchon/utils/convergence/convergence_monitors.py": {
        "DistributionConvergenceMonitor.update": (
            STAGES_3_AND_4,
            (
                "norm",
                "transport distance",
            ),
        ),
    },
    "mfgarchon/utils/functional_calculus.py": {
        "verify_functional_derivative_accuracy": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
                "norm",
                "sum of abs",
            ),
        ),
    },
    "mfgarchon/utils/manufactured.py": {
        "_relative": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
            ),
        ),
    },
    "mfgarchon/utils/numerical/flux_diagnostics.py": {
        "FluxDiagnostics._compute_flux_nd": (
            STAGES_3_AND_4,
            (
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
                "sum times a spacing",
            ),
        ),
        "FluxDiagnostics.get_summary": (STAGES_3_AND_4, ("max-abs",)),
    },
    "mfgarchon/utils/numerical/hjb_policy_iteration.py": {
        "policy_iteration_hjb": (STAGES_3_AND_4, ("norm",)),
    },
    "mfgarchon/utils/numerical/nonlinear_solvers.py": {
        "FixedPointSolver.solve": (
            STAGE_2,
            (
                "norm",
                "norm",
            ),
        ),
        "NewtonRun.accept": (STAGE_2, ("norm",)),
        "NewtonRun.exhausted": (STAGE_2, ("norm",)),
        "NewtonSolver._backtracking_line_search": (
            STAGE_2,
            (
                "norm",
                "norm",
            ),
        ),
        "PolicyIterationSolver.solve": (STAGES_3_AND_4, ("norm",)),
    },
    "mfgarchon/utils/solver_result.py": {
        "ComparisonReport.from_solver_results": (
            STAGES_3_AND_4,
            (
                "max-abs",
                "max-abs",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/utils/validation/components.py": {
        "_compute_mass_cartesian": (STAGES_3_AND_4, ("quadrature",)),
    },
    "mfgarchon/visualization/extract.py": {
        "extract_mass_history": (STAGES_3_AND_4, ("quadrature",)),
    },
}
#: The places that are not a convergence quantity's norm, by qualified name, each with its reason class.
EXCLUDED = {
    "mfgarchon/alg/numerical/adjoint/diagnostics.py": {
        "diagnose_adjoint_error": (
            OPERATOR,
            (
                "norm",
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/adjoint/operators.py": {
        "check_operator_adjoint": (
            OPERATOR,
            (
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/adjoint/verification.py": {
        "compute_adjoint_error_profile": (OPERATOR, ("norm",)),
    },
    "mfgarchon/alg/numerical/coupling/fixed_point_utils.py": {
        "compute_fp_velocity_field": (OPERATOR, ("weighted accumulation",)),
    },
    "mfgarchon/alg/numerical/coupling/multi_population_iterator.py": {
        "refuse_what_the_doors_cannot_pair": (GEOMETRY, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/fem/bc_adapter.py": {
        "_read_boundary_facets": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py": {
        "_build_diffusion_matrix_with_bc": (
            STEP,
            (
                "weighted accumulation",
                "weighted accumulation",
            ),
        ),
        "solve_timestep_explicit_with_drift": (STEP, ("weighted accumulation",)),
        "solve_timestep_tensor_explicit": (STEP, ("weighted accumulation",)),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_fvm.py": {
        "FPFVMSolver._strang_step": (STEP, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle.py": {
        "FPParticleSolver._refuse_what_the_obstacle_placement_cannot_do": (GEOMETRY, ("norm",)),
        "_same_box": (GEOMETRY, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle_bc.py": {
        "_offset_landings": (GEOMETRY, ("norm",)),
        "_offset_restarts": (GEOMETRY, ("norm",)),
        "reflect_at_first_contacts": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle_density.py": {
        "normalize_density": (DENSITY, ("sum times a spacing",)),
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_semi_lagrangian_adjoint.py": {
        "FPSLSolver.solve_fp_system": (
            STEP,
            (
                "max-abs",
                "max-abs",
                "weighted accumulation",
                "weighted accumulation",
            ),
        ),
    },
    "mfgarchon/alg/numerical/fp_solvers/particle_density_query.py": {
        "ParticleDensityQuery._query_kernel": (DENSITY, ("norm",)),
    },
    "mfgarchon/alg/numerical/gfdm_components/boundary_handler.py": {
        "BoundaryHandler.apply_ghost_nodes_to_neighborhoods": (OPERATOR, ("norm",)),
        "BoundaryHandler.apply_local_coordinate_rotation": (OPERATOR, ("norm",)),
        "BoundaryHandler.build_neumann_bc_weights": (OPERATOR, ("weighted accumulation",)),
        "BoundaryHandler.build_rotation_matrix": (
            OPERATOR,
            (
                "inner product",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/gfdm_components/gfdm_strategies.py": {
        "LocalRBFOperator._build_neighborhoods": (
            OPERATOR,
            (
                "norm",
                "norm",
            ),
        ),
        "LocalRBFOperator._build_rbf_matrix": (OPERATOR, ("norm",)),
        "TaylorOperator._build_neighborhoods": (
            OPERATOR,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "UpwindOperator._build_neighborhoods": (
            OPERATOR,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/alg/numerical/gfdm_components/joint_socp.py": {
        "PrecomputedJointSocpStencils._build_stencil_arrays": (OPERATOR, ("norm",)),
        "solve_joint_socp_at_stencil": (
            OPERATOR,
            (
                "norm",
                "norm",
                "norm",
                "sum of squares",
            ),
        ),
        "solve_relaxed_joint_socp_at_stencil": (
            OPERATOR,
            (
                "norm",
                "norm",
                "sum of squares",
            ),
        ),
        "wendland_stencil_weights": (OPERATOR, ("norm",)),
    },
    "mfgarchon/alg/numerical/gfdm_components/monotonicity_enforcer.py": {
        "critical_drift_for_dmp": (OPERATOR, ("sqrt",)),
        "verify_assembled_m_matrix": (OPERATOR, ("sum of abs",)),
    },
    "mfgarchon/alg/numerical/gfdm_components/neighborhood_builder.py": {
        "NeighborhoodBuilder._count_deep_neighbors_fallback": (OPERATOR, ("norm",)),
    },
    "mfgarchon/alg/numerical/gfdm_components/positive_qp_fan.py": {
        "PositiveQPFan.__init__": (
            OPERATOR,
            (
                "norm",
                "norm",
            ),
        ),
        "PositiveQPFan._mirror": (OPERATOR, ("norm",)),
        "_mirror_row": (
            OPERATOR,
            (
                "max-abs",
                "sum of abs",
            ),
        ),
        "_positive_laplacian_row": (OPERATOR, ("max-abs",)),
        "_positive_laplacian_row.relative_residual": (OPERATOR, ("sum of abs",)),
        "select_guarded_rays": (OPERATOR, ("norm",)),
    },
    "mfgarchon/alg/numerical/hjb_solvers/base_hjb.py": {
        "_advection_bands": (OPERATOR, ("max-abs",)),
        "_extract_bands": (
            OPERATOR,
            (
                "max-abs",
                "max-abs",
            ),
        ),
        "_extract_bands.pack": (OPERATOR, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py": {
        "HJBFDMSolver.solve_hjb_system": (
            INPUT,
            (
                "max-abs",
                "max-abs",
            ),
        ),
        "is_diagonal_tensor": (
            OPERATOR,
            (
                "norm",
                "norm",
                "sum of abs",
                "sum of abs",
                "sum of abs",
            ),
        ),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_gfdm.py": {
        "HJBGFDMSolver._maybe_warn_dmp": (OPERATOR, ("norm",)),
        "HJBGFDMSolver._solve_backward_howard._kinetic_ref": (OBJECTIVE, ("inner product",)),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_howard.py": {
        "_build_per_axis_upwind_pair": (
            OPERATOR,
            (
                "sum of squares",
                "sum of squares",
            ),
        ),
        "_build_upwind_projection": (
            OPERATOR,
            (
                "norm",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_semi_lagrangian.py": {
        "HJBSemiLagrangianSolver._canonical_cs_step.phi_nd": (OBJECTIVE, ("inner product",)),
        "HJBSemiLagrangianSolver._clip_gradient_with_monitoring": (STEP, ("sum of squares",)),
        "HJBSemiLagrangianSolver._foot_cfl": (
            STEP,
            (
                "max-abs",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_sl_adi.py": {
        "_implicit_diffusion_periodic_1d": (INPUT, ("max-abs",)),
        "apply_cross_diffusion_explicit": (STEP, ("weighted accumulation",)),
        "solve_1d_diffusion_along_axis": (
            INPUT,
            (
                "max-abs",
                "max-abs",
            ),
        ),
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_weno.py": {
        "HJBWENOSolver._compute_dt_stable_1d": (STEP, ("max-abs",)),
        "HJBWENOSolver._compute_dt_stable_nd": (STEP, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/meshless_galerkin/discretization.py": {
        "MeshlessGalerkinDiscretization.streamline_diffusion": (OPERATOR, ("sum of squares",)),
    },
    "mfgarchon/alg/numerical/meshless_galerkin/mls_basis.py": {
        "shape_functions_and_grads_jax.phi_at": (
            OPERATOR,
            (
                "sum of squares",
                "sum times a spacing",
            ),
        ),
        "shape_functions_and_grads_numpy": (OPERATOR, ("norm",)),
    },
    "mfgarchon/alg/numerical/meshless_galerkin/scni_discretization.py": {
        "MeshlessSCNIDiscretization._build_smoothed_gradients": (OPERATOR, ("norm",)),
    },
    "mfgarchon/alg/numerical/meshless_galerkin/voronoi_cells.py": {
        "_cell_edges": (OPERATOR, ("norm",)),
        "clipped_voronoi_cells": (OPERATOR, ("max-abs",)),
    },
    "mfgarchon/alg/numerical/network_solvers/fp_network.py": {
        "FPNetworkSolver._explicit_step": (STEP, ("weighted accumulation",)),
        "FPNetworkSolver._implicit_step": (STEP, ("weighted accumulation",)),
    },
    "mfgarchon/alg/numerical/pde_solvers/implicit_heat.py": {
        "ImplicitHeatSolver.solve_step": (
            OBJECTIVE,
            (
                "sum times a spacing",
                "weighted accumulation",
            ),
        ),
    },
    "mfgarchon/alg/optimization/optimal_transport/sinkhorn_solver.py": {
        "SinkhornMFGSolver._compute_entropic_cost": (OBJECTIVE, ("sum times a spacing",)),
        "SinkhornMFGSolver._compute_mfg_cost": (
            OBJECTIVE,
            (
                "sum times a spacing",
                "weighted accumulation",
            ),
        ),
    },
    "mfgarchon/alg/optimization/optimal_transport/wasserstein_solver.py": {
        "WassersteinMFGSolver._compute_total_cost": (
            OBJECTIVE,
            (
                "sum times a spacing",
                "weighted accumulation",
                "weighted accumulation",
            ),
        ),
        "WassersteinMFGSolver._compute_transport_sequence": (OBJECTIVE, ("transport distance",)),
    },
    "mfgarchon/alg/optimization/variational_solvers/base_variational.py": {
        "BaseVariationalSolver.create_initial_guess": (
            DENSITY,
            (
                "quadrature",
                "quadrature",
            ),
        ),
        "BaseVariationalSolver.evaluate_cost_functional": (
            OBJECTIVE,
            (
                "weighted accumulation",
                "weighted accumulation",
            ),
        ),
    },
    "mfgarchon/alg/optimization/variational_solvers/variational_mfg_solver.py": {
        "VariationalMFGSolver._compute_penalty_terms": (
            OBJECTIVE,
            (
                "quadrature",
                "sum of squares",
                "weighted accumulation",
                "weighted accumulation",
                "weighted accumulation",
            ),
        ),
        "VariationalMFGSolver._compute_representative_trajectory": (
            OBJECTIVE,
            (
                "quadrature",
                "quadrature",
            ),
        ),
        "VariationalMFGSolver._evaluate_constraints": (REPORT, ("quadrature",)),
    },
    "mfgarchon/backends/numpy_backend.py": {
        "NumPyBackend.trapezoid": (PRIMITIVE, ("quadrature",)),
    },
    "mfgarchon/backends/torch_backend.py": {
        "TorchBackend.trapezoid": (
            PRIMITIVE,
            (
                "quadrature",
                "quadrature",
            ),
        ),
    },
    "mfgarchon/config/array_validation.py": {
        "MFGArrays.get_solution_statistics": (REPORT, ("quadrature",)),
        "MFGArrays.validate_U_solution": (
            INPUT,
            (
                "max-abs",
                "max-abs",
            ),
        ),
    },
    "mfgarchon/core/derivatives.py": {
        "DerivativeTensors.grad_norm_squared": (OBJECTIVE, ("sum of squares",)),
    },
    "mfgarchon/core/hamiltonian.py": {
        "BoundedControlCost.lagrangian": (OBJECTIVE, ("sum of squares",)),
        "L1ControlCost.lagrangian": (OBJECTIVE, ("sum of abs",)),
        "LagrangianBase.proximal.objective_nd": (OBJECTIVE, ("sum of squares",)),
        "QuadraticControlCost.evaluate": (OBJECTIVE, ("sum of squares",)),
        "QuadraticControlCost.lagrangian": (OBJECTIVE, ("sum of squares",)),
        "_MoreauYosidaControlCost.evaluate": (OBJECTIVE, ("sum of squares",)),
        "_MoreauYosidaControlCost.lagrangian": (OBJECTIVE, ("sum of squares",)),
        "refuse_a_hamiltonian_whose_reads_disagree": (INPUT, ("max-abs",)),
    },
    "mfgarchon/core/measure.py": {
        "ParticleMeasure._kde_nd": (
            DENSITY,
            (
                "sum of squares",
                "weighted accumulation",
            ),
        ),
    },
    "mfgarchon/core/measure_field.py": {
        "GridMeasureField._find_nearest_snapshot": (GEOMETRY, ("sum of squares",)),
    },
    "mfgarchon/core/mfg_problem.py": {
        "_apart": (
            GEOMETRY,
            (
                "max-abs",
                "max-abs",
            ),
        ),
    },
    "mfgarchon/extensions/multi_population.py": {
        "MultiPopulationMFGProblem.hamiltonian_k": (OBJECTIVE, ("sum of squares",)),
    },
    "mfgarchon/extensions/topology.py": {
        "NetworkHamiltonian._default_hamiltonian": (OBJECTIVE, ("weighted accumulation",)),
    },
    "mfgarchon/factory/backend_factory.py": {
        "BackendFactory.benchmark_backends": (PRIMITIVE, ("quadrature",)),
    },
    "mfgarchon/geometry/base.py": {
        "Geometry.get_boundary_normal": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "GraphGeometry.get_interpolator.interpolate_nearest_neighbor": (GEOMETRY, ("norm",)),
        "UnstructuredMesh._compute_triangle_quality": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "UnstructuredMesh.get_interpolator.interpolate_nearest": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/applicator_meshfree.py": {
        "SDFParticleBCHandler._compute_normal": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/applicator_particle.py": {
        "ParticleApplicator.refuse_segments_it_would_drop": (
            GEOMETRY,
            (
                "max-abs",
                "norm",
            ),
        ),
    },
    "mfgarchon/geometry/boundary/conditions.py": {
        "BoundaryConditions.get_outward_normal": (GEOMETRY, ("norm",)),
        "BoundaryConditions.identify_boundary_face": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/corner/velocity.py": {
        "_get_boundary_normal": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "reflect_velocity": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/ghost.py": {
        "compute_normal_from_bounds": (GEOMETRY, ("norm",)),
        "compute_normal_from_sdf": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/periodic.py": {
        "periodic_distance": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/types.py": {
        "BCSegment.matches_point": (
            GEOMETRY,
            (
                "norm",
                "norm",
            ),
        ),
        "_compute_sdf_gradient": (GEOMETRY, ("norm",)),
        "normal_holds": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/boundary/validation/spectral.py": {
        "spectral_diagnostics": (GEOMETRY, ("max-abs",)),
    },
    "mfgarchon/geometry/collocation.py": {
        "CartesianGridCollocation._compute_corner_normals": (GEOMETRY, ("norm",)),
        "CartesianGridCollocation._refine_lloyd_cartesian": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "ImplicitDomainCollocation._compute_normals": (GEOMETRY, ("norm",)),
        "ImplicitDomainCollocation._project_to_boundary": (
            GEOMETRY,
            (
                "max-abs",
                "sum of squares",
            ),
        ),
        "ImplicitDomainCollocation._refine_boundary_repulsion": (
            GEOMETRY,
            (
                "norm",
                "norm",
            ),
        ),
        "ImplicitDomainCollocation._refine_lloyd_cvt": (
            GEOMETRY,
            (
                "max-abs",
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
        "ImplicitDomainCollocation._refine_particle_repulsion": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
            ),
        ),
        "_lloyd_relaxation_interior_only": (
            GEOMETRY,
            (
                "max-abs",
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
        "_lloyd_relaxation_pass": (
            GEOMETRY,
            (
                "max-abs",
                "norm",
                "norm",
                "norm",
                "norm",
            ),
        ),
        "_optimize_mesh_ratio_interior": (
            GEOMETRY,
            (
                "norm",
                "norm",
                "norm",
                "weighted accumulation",
            ),
        ),
    },
    "mfgarchon/geometry/graph/network_geometry.py": {
        "NetworkGeometry.get_euclidean_distance": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/grids/tensor_grid.py": {
        "TensorProductGrid.get_outward_normal": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/implicit/hyperrectangle.py": {
        "Hyperrectangle.get_boundary_normals": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/implicit/hypersphere.py": {
        "Hypersphere._face_normal": (GEOMETRY, ("norm",)),
        "Hypersphere._line_sets": (GEOMETRY, ("norm",)),
        "Hypersphere.sample_surface": (GEOMETRY, ("norm",)),
        "Hypersphere.signed_distance": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/implicit/implicit_domain.py": {
        "ImplicitDomain._join_seams": (GEOMETRY, ("max-abs",)),
    },
    "mfgarchon/geometry/level_set/core.py": {
        "LevelSetEvolver.evolve_step": (GEOMETRY, ("max-abs",)),
        "LevelSetFunction.get_normal": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/level_set/curvature.py": {
        "compute_curvature": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/level_set/reinitialization.py": {
        "_reinitialize_pde": (
            GEOMETRY,
            (
                "max-abs",
                "max-abs",
            ),
        ),
    },
    "mfgarchon/geometry/meshes/mesh_3d.py": {
        "Mesh3D._compute_circumradius": (GEOMETRY, ("norm",)),
        "Mesh3D._compute_inradius": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/geometry/predicates.py": {
        "sphere_region.predicate": (GEOMETRY, ("norm",)),
    },
    "mfgarchon/operators/differential/diffusion.py": {
        "DiffusionOperator._process_coefficient": (OPERATOR, ("max-abs",)),
    },
    "mfgarchon/operators/differential/directional.py": {
        "NormalDerivOperator._validate_unit_normal": (
            OPERATOR,
            (
                "max-abs",
                "norm",
                "norm",
            ),
        ),
        "NormalDerivOperator.from_sdf": (OPERATOR, ("norm",)),
    },
    "mfgarchon/operators/differential/function_gradient.py": {
        "_unit_normal": (
            OPERATOR,
            (
                "norm",
                "norm",
            ),
        ),
    },
    "mfgarchon/operators/differential/gradient.py": {
        "GradientOperator.magnitude": (OPERATOR, ("norm",)),
    },
    "mfgarchon/operators/interaction/convolution.py": {
        "ConvolutionCouplingOperator._build_kernel_samples": (OPERATOR, ("sqrt",)),
    },
    "mfgarchon/operators/interpolation/projection.py": {
        "GeometryProjector._project_particles_to_grid_kde": (DENSITY, ("sum times a spacing",)),
    },
    "mfgarchon/utils/acceleration/jax_utils.py": {
        "mass_conservation_constraint": (OBJECTIVE, ("sum times a spacing",)),
    },
    "mfgarchon/utils/data/polars_integration.py": {
        "MFGTimeSeriesAnalyzer.analyze_convergence_rate": (
            REPORT,
            (
                "sum of squares",
                "sum of squares",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/utils/exceptions.py": {
        "check_numerical_stability": (INPUT, ("max-abs",)),
    },
    "mfgarchon/utils/experiment_manager.py": {
        "calculate_total_mass": (REPORT, ("sum times a spacing",)),
    },
    "mfgarchon/utils/manufactured.py": {
        "_drift_coefficient": (INPUT, ("max-abs",)),
    },
    "mfgarchon/utils/numerical/particle/density_estimation.py": {
        "gaussian_kde_gpu_nd": (
            DENSITY,
            (
                "sum of squares",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/utils/numerical/particle/interpolation.py": {
        "_lattice_spacings": (GEOMETRY, ("max-abs",)),
        "interpolate_particles_to_grid": (DENSITY, ("sum times a spacing",)),
    },
    "mfgarchon/utils/numerical/particle/kde_boundary.py": {
        "reflection_kde": (DENSITY, ("sum times a spacing",)),
        "renormalization_kde": (DENSITY, ("sum times a spacing",)),
    },
    "mfgarchon/utils/numerical/particle/mcmc.py": {
        "LangevinDynamics.sample": (STEP, ("norm",)),
        "bayesian_neural_network_sampling.log_posterior": (
            OBJECTIVE,
            (
                "sum of squares",
                "sum of squares",
            ),
        ),
    },
    "mfgarchon/utils/numerical/particle/sampling.py": {
        "PoissonDiskSampler._generate_annulus_point": (GEOMETRY, ("norm",)),
        "PoissonDiskSampler._is_valid_point": (GEOMETRY, ("sum of squares",)),
        "integrate_gaussian_quadrature_mc": (PRIMITIVE, ("sum of squares",)),
    },
    "mfgarchon/utils/numerical/volatility.py": {
        "validate_symmetric_psd": (OPERATOR, ("max-abs",)),
    },
    "mfgarchon/utils/numpy_compat.py": {
        "numpy_trapezoid": (PRIMITIVE, ("quadrature",)),
        "trapezoid": (
            PRIMITIVE,
            (
                "quadrature",
                "quadrature",
            ),
        ),
    },
    "mfgarchon/utils/particle_utils.py": {
        "sample_from_density_gpu": (DENSITY, ("sum times a spacing",)),
        "sample_from_density_numpy": (DENSITY, ("sum times a spacing",)),
    },
    "mfgarchon/utils/pde_coefficients.py": {
        "CoefficientField._tensor_has_off_diagonal": (OPERATOR, ("max-abs",)),
        "check_adi_compatibility": (
            OPERATOR,
            (
                "max-abs",
                "max-abs",
            ),
        ),
    },
    "mfgarchon/utils/performance/optimization.py": {
        "AdvancedSparseOperations.fast_matrix_powers": (OPERATOR, ("inner product",)),
        "AdvancedSparseOperations.matrix_exponential_sparse": (OPERATOR, ("max-abs",)),
    },
    "mfgarchon/utils/sparse_operations.py": {
        "estimate_sparsity": (OPERATOR, ("max-abs",)),
    },
    "mfgarchon/utils/validation/functions.py": {
        "_FDComparison.is_inconsistent": (INPUT, ("max-abs",)),
        "_FDComparison.is_witness": (INPUT, ("max-abs",)),
        "_compare_derivative": (
            INPUT,
            (
                "max-abs",
                "max-abs",
            ),
        ),
        "_probe_nodes": (
            GEOMETRY,
            (
                "sum of squares",
                "sum of squares",
            ),
        ),
        "_report_control": (INPUT, ("max-abs",)),
        "validate_composed_wall": (INPUT, ("max-abs",)),
    },
}

# --- The scan -------------------------------------------------------------------------------------------------------

#: The norm methods only the owner defines.
NORMS = frozenset({"l1", "l2", "linf"})
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _qualname(parents: dict[ast.AST, ast.AST], node: ast.AST) -> str:
    parts, parent = [], parents.get(node)
    while parent is not None:
        if isinstance(parent, SCOPES):
            parts.append(parent.name)
        parent = parents.get(parent)
    return ".".join(reversed(parts)) or "<module>"


def _read(rel: str, text: str) -> tuple[dict[tuple[str, str], list[str]], list[tuple[str, str]]]:
    """One file's candidates, ``{(file, qualname): ["line: shape", ...]}``, and its defs named in `NORMS`."""
    tree = ast.parse(text, filename=rel)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    places: dict[tuple[str, str], list[str]] = {}
    definitions = []
    for node in ast.walk(tree):
        shape = norm_shape(node)
        if shape is not None:
            places.setdefault((rel, _qualname(parents, node)), []).append(f"{node.lineno}: {shape}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in NORMS:
            definitions.append((rel, _qualname(parents, node.body[0])))
    return places, definitions


@functools.cache
def _sources() -> dict[str, str]:
    return {path.relative_to(REPO).as_posix(): path.read_text() for path in sorted((REPO / "mfgarchon").rglob("*.py"))}


@functools.cache
def _read_all() -> dict[str, tuple[dict[tuple[str, str], list[str]], list[tuple[str, str]]]]:
    return {rel: _read(rel, text) for rel, text in _sources().items()}


def _classes() -> dict[tuple[str, str], str]:
    """Each named place, and the table that names it; a place two tables name is named twice."""
    named: dict[tuple[str, str], str] = {}
    for table, entries in (("OWNER", OWNER), ("ALLOWED", ALLOWED), ("EXCLUDED", EXCLUDED)):
        for rel, places in entries.items():
            for qualname in places:
                named[(rel, qualname)] = f"{named[(rel, qualname)]} and {table}" if (rel, qualname) in named else table
    return named


def _held() -> dict[tuple[str, str], tuple[str, ...]]:
    """Each named place, and the shapes its entry says it holds."""
    return {
        (rel, q): tuple(sorted(v[1]))
        for t in (OWNER, ALLOWED, EXCLUDED)
        for rel, ps in t.items()
        for q, v in ps.items()
    }


def _scan(planted: dict[str, str] | None = None) -> tuple[dict, list, list, dict]:
    """The places none names, the entries that name no place, the norm defs outside the owner, and the named places
    whose norms are not the shapes their entry holds; ``planted`` maps a file to the text that replaces it."""
    read = dict(_read_all())
    for rel, text in (planted or {}).items():
        read[rel] = _read(rel, text)
    places = {place: sites for found, _ in read.values() for place, sites in found.items()}
    named = _classes()
    unnamed = {place: sites for place, sites in places.items() if place not in named}
    stale = sorted(place for place in named if place not in places)
    owner = {(rel, qualname) for rel, entries in OWNER.items() for qualname in entries}
    rivals = sorted(d for _, definitions in read.values() for d in definitions if d not in owner)
    held = _held()
    found = {place: tuple(sorted(site.split(": ", 1)[1] for site in sites)) for place, sites in places.items()}
    changed = {place: (held[place], found[place]) for place in held if place in found and found[place] != held[place]}
    return unnamed, stale, rivals, changed


def _plant(rel: str, planted: str, anchor: str | None = None) -> dict[str, str]:
    text = _sources()[rel]
    if anchor is None:
        return {rel: text + "\n\n" + planted}
    assert text.count(anchor) == 1, anchor
    return {rel: text.replace(anchor, planted)}


# --- The structural check -------------------------------------------------------------------------------------------


def test_every_norm_under_mfgarchon_is_the_owner_a_remaining_member_or_excluded():
    unnamed, stale, rivals, changed = _scan()
    assert not unnamed, f"a norm no entry names; classify it, or read it through the owner: {unnamed}"
    assert not stale, f"an entry whose place has no norm left; delete it: {stale}"
    assert not rivals, f"only the owner defines l1, l2 or linf: {rivals}"
    assert not changed, (
        f"a named place holds other norms than its entry, (held, found); classify the new one: {changed}"
    )


def test_each_place_is_named_once_by_qualified_name():
    named = _classes()
    assert not [place for place, tables in named.items() if " and " in tables], named
    for entries in (OWNER, ALLOWED, EXCLUDED):
        for rel, places in entries.items():
            assert rel.startswith("mfgarchon/"), rel
            assert rel.endswith(".py"), rel
            assert places, rel
            assert all(places), rel
            for label, shapes in places.values():
                assert label, rel
                assert shapes, rel
    issues = {STAGE_2, STAGES_3_AND_4, MESH_MEASURE}
    assert {issue for places in ALLOWED.values() for issue, _ in places.values()} == issues
    reasons = {GEOMETRY, OPERATOR, INPUT, STEP, OBJECTIVE, DENSITY, PRIMITIVE, REPORT}
    assert {reason for places in EXCLUDED.values() for reason, _ in places.values()} <= reasons


_SOLVER = "mfgarchon/alg/numerical/coupling/fixed_point_iterator.py"
_EXCLUDED_FILE = "mfgarchon/core/hamiltonian.py"
_RULE = "mfgarchon/alg/numerical/coupling/fixed_point_utils.py"


@pytest.mark.parametrize(
    ("rel", "planted", "anchor", "qualname"),
    [
        pytest.param(
            _SOLVER,
            "def _rival_change(new, old, dx):\n    return float(np.sqrt(np.sum((new - old) ** 2) * dx))\n",
            None,
            "_rival_change",
            id="a norm in a new solver function",
        ),
        pytest.param(
            _EXCLUDED_FILE,
            "def _rival_residual(residual):\n    return float(np.max(np.abs(residual)))\n",
            None,
            "_rival_residual",
            id="a new norm in a file whose other places are excluded",
        ),
        pytest.param(
            _RULE,
            "np.asarray(integrate(np.abs(M)), dtype=float)",
            "np.asarray(l1(M), dtype=float)",
            "FPOutputRule._level_masses",
            id="the rule's level masses as at 03b003eb6",
        ),
    ],
)
def test_a_planted_norm_no_entry_names_fails(rel, planted, anchor, qualname):
    if rel == _EXCLUDED_FILE:
        assert rel in EXCLUDED
        assert rel not in ALLOWED
        assert rel not in OWNER
    unnamed, stale, rivals, changed = _scan(_plant(rel, planted, anchor))
    assert list(unnamed) == [(rel, qualname)], unnamed
    assert stale == []
    assert rivals == []
    assert changed == {}


@pytest.mark.parametrize(
    ("rel", "qualname", "anchor", "planted"),
    [
        pytest.param(
            "mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py",
            "HJBFDMSolver.solve_hjb_system",
            "u_terminal = np.asarray(U_terminal, dtype=float)\n",
            "u_terminal = np.asarray(U_terminal, dtype=float)\n"
            "            _changed = np.linalg.norm(u_terminal - U_terminal) < self.newton_tolerance\n",
            id="a norm compared with a tolerance inside an excluded place",
        ),
        pytest.param(
            "mfgarchon/utils/acceleration/jax_utils.py",
            "compute_convergence_error",
            None,
            None,
            id="a second norm inside an allowed place",
        ),
    ],
)
def test_a_norm_planted_inside_a_classified_place_fails(rel, qualname, anchor, planted):
    """An entry holds its place's shapes, so a norm added inside an excluded or allowed function fails as an unnamed
    place would: the exclusion covers the norms it was made for, not the function's later ones."""
    held = _held()[(rel, qualname)]
    if anchor is None:
        text = _sources()[rel]
        body = text[text.index(f"def {qualname}(") :]
        last = body.index("\n    return ")
        anchor = body[last : body.index("\n", last + 1)]
        planted = "\n    _second = float(np.max(np.abs(error)))" + anchor
    unnamed, stale, rivals, changed = _scan(_plant(rel, planted, anchor))
    assert list(changed) == [(rel, qualname)], changed
    assert len(changed[(rel, qualname)][1]) == len(held) + 1, changed
    assert unnamed == {}
    assert stale == []
    assert rivals == []


def test_an_allowance_whose_place_is_gone_fails():
    rel = "mfgarchon/utils/acceleration/jax_utils.py"
    assert ALLOWED[rel]["compute_convergence_error"][0] == STAGES_3_AND_4
    unnamed, stale, rivals, _ = _scan({rel: ""})
    assert (rel, "compute_convergence_error") in stale, stale
    assert {place[0] for place in stale} == {rel}, stale
    assert unnamed == {}
    assert rivals == []


def test_a_second_definition_of_l2_fails_though_it_computes_nothing():
    rel = "mfgarchon/utils/convergence/convergence_metrics.py"
    rival = (
        "class _RivalMeasure:\n"
        "    def __init__(self, measure):\n"
        "        self._measure = measure\n\n"
        "    def l2(self, field):\n"
        "        return self._measure.l2(field)\n"
    )
    unnamed, stale, rivals, changed = _scan(_plant(rel, rival))
    assert rivals == [(rel, "_RivalMeasure.l2")], rivals
    assert unnamed == {}
    assert stale == []
    assert changed == {}


#: One line per shape `norm_shape` lists, in its order, and the label each is found under.
_EACH_SHAPE = [
    ("x = np.linalg.norm(f)", "norm"),
    ("x = np.abs(f).max()", "max-abs"),
    ("x = np.sum(w * f**2)", "sum of squares"),
    ("x = np.sum(np.abs(f))", "sum of abs"),
    ("x = np.vdot(f, f)", "inner product"),
    ("x = np.sqrt(np.sum(f * g))", "sqrt"),
    ("x = np.sum(f) * dx", "sum times a spacing"),
    ("x = np.trapezoid(f, dx=dx)", "quadrature"),
    ("x = ot.wasserstein_1d(f, g)", "transport distance"),
    ("x += f * dx", "weighted accumulation"),
    ("x = self.integrate(np.square(f))", "integral of abs or square"),
]


def test_a_function_holding_each_shape_is_one_place_with_every_shape():
    body = "def _rival(self, f, g, w, dx, x):\n" + "".join(f"    {line}\n" for line, _ in _EACH_SHAPE)
    unnamed, _, _, _ = _scan(_plant(_SOLVER, body))
    first = _sources()[_SOLVER].count("\n") + 4  # the plant follows two blank lines and its def line
    assert list(unnamed) == [(_SOLVER, "_rival")], unnamed
    expected = {f"{first + k}: {shape}" for k, (_, shape) in enumerate(_EACH_SHAPE)}
    assert sorted(unnamed[(_SOLVER, "_rival")]) == sorted(expected)


@pytest.mark.parametrize(
    ("line", "shape"),
    [
        *_EACH_SHAPE,
        ("x = np.max(np.abs(f))", "max-abs"),
        ("x = (f * f).sum()", "sum of squares"),
        ("x = f @ f", "inner product"),
        ("x = np.sum(f * dx)", "sum times a spacing"),
        ("x = integrate(np.abs(f))", "integral of abs or square"),
        ("x = integrates[k](f**2)", "integral of abs or square"),
        ("x = np.sum(f)", None),
        ("x = np.max(f)", None),
        ("x = np.abs(f)", None),
        ("x = f @ g", None),
        ("x = np.dot(f, g)", None),
        ("x = np.sqrt(f)", None),
        ("x = np.sqrt(np.sum(f**2))", None),
        ("x = integrate(f)", None),
        ("x += f * g", None),
        ("x = np.sum(f - g) * scale", None),
    ],
)
def test_each_shape_and_its_near_misses(line, shape):
    """The statement's outermost expression; ``np.sqrt(np.sum(f**2))`` is found once, at its sum."""
    statement = ast.parse(line).body[0]
    node = statement if isinstance(statement, ast.AugAssign) else statement.value
    assert norm_shape(node) == shape


# --- The pins -------------------------------------------------------------------------------------------------------


def _model() -> Model:
    return Model(
        hamiltonian=SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=1.0), coupling=lambda m: m, coupling_dm=lambda m: 1.0
        ),
        volatility=0.3,
    )


def _coordinates(x) -> list[np.ndarray]:
    return [np.asarray(c, dtype=float) for c in (x if isinstance(x, (tuple, list)) else [x])]


def _mesh_1d():
    pytest.importorskip("skfem")  # FEM_P1's modules import it
    mesh = Mesh1D(bounds=(0.0, 1.0), num_elements=12)
    mesh.generate_mesh()
    mesh.boundary_conditions = no_flux_bc(dimension=1)
    return mesh


def _mesh_2d():
    skfem = pytest.importorskip("skfem")
    from mfgarchon.alg.numerical.fem.mesh_adapter import skfem_to_meshdata
    from mfgarchon.geometry.meshes.mesh_2d import Mesh2D

    mesh = Mesh2D(domain_type="rectangle", bounds=(0.0, 1.0, 0.0, 1.0))
    mesh.mesh_data = skfem_to_meshdata(skfem.MeshTri.init_sqsymmetric().refined(2))
    mesh.boundary_conditions = no_flux_bc(dimension=2)
    return mesh


#: Each route's geometry: the 2-D grid's extent is [0, 1] x [0, 2], so a first axis's spacing alone is not its cell.
ROUTES = {
    "1-D grid": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0)], Nx_points=[13], boundary_conditions=no_flux_bc(dimension=1)
    ),
    "2-D grid": lambda: TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 2.0)], Nx_points=[7, 9], boundary_conditions=no_flux_bc(dimension=2)
    ),
    "Mesh1D": _mesh_1d,
    "Mesh2D": _mesh_2d,
}


def _built(name: str) -> MFGProblem:
    if name == "network":
        network = GridNetwork(width=3, height=3)
        network.create_network()
        return network_model_form(
            network,
            T=0.2,
            Nt=5,
            volatility=NETWORK_VOLATILITY,
            m_initial=lambda x: 1.0 + 0.1 * float(np.sum(np.asarray(x, dtype=float))),
        )
    return MFGProblem(
        model=_model(),
        domain=ROUTES[name](),
        conditions=Conditions(
            m_initial=lambda x: np.exp(-10 * sum((c - 0.3) ** 2 for c in _coordinates(x))),
            u_terminal=lambda x: sum((c - 0.7) ** 2 for c in _coordinates(x)),
            T=0.2,
        ),
        Nt=5,
    )


def _problem(name: str) -> MFGProblem:
    """``name``'s problem, built with its warnings off: its initial mass is not 1, which these pins do not read."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            return _built(name)
        finally:
            logging.disable(logging.NOTSET)


def _weights(problem: MFGProblem) -> np.ndarray:
    return np.asarray(problem.spatial_measure().weights, dtype=float)


def _space_time_l2(w: np.ndarray, d: np.ndarray, dt: float) -> float:
    return float(np.sqrt(dt * np.sum(w * d**2)))


def _largest_level_mass(w: np.ndarray, M: np.ndarray) -> float:
    return float(np.max(np.sum(w * np.abs(M), axis=tuple(range(1, M.ndim)))))


def _signed(M: np.ndarray) -> np.ndarray:
    """``M`` with every other node's sign flipped: its level masses of |M| are ``M``'s, and its signed integral is not."""
    M = np.asarray(M, dtype=float)
    return M * np.where(np.arange(M[0].size) % 2, -1.0, 1.0).reshape(M.shape[1:])


def _flipped_margins(w: list[np.ndarray], M_new: list[np.ndarray], total: bool) -> list[tuple[float, float]]:
    """The signed fixture's premise, per figure the rule reads: `_signed` leaves |M| as it was, and the figure a rule
    integrating M itself would read, the max over t of the weights' sum of the signed field, misses the expected figure
    by more than the pin's bound, n·ε, and so does the figure a rule reading that sum's absolute value would read.
    Returns each figure's smaller relative miss beside that bound."""
    for M in M_new:
        assert np.array_equal(np.abs(_signed(M)), np.abs(M)), "flipping signs changed |M|"
    absolute = [np.sum(wk * np.abs(M), axis=tuple(range(1, M.ndim))) for wk, M in zip(w, M_new, strict=True)]
    signed = [np.sum(wk * _signed(M), axis=tuple(range(1, M.ndim))) for wk, M in zip(w, M_new, strict=True)]
    if total:
        read = [(np.sum(signed, axis=0), np.sum(np.abs(signed), axis=0))]
        absolute, terms = [np.sum(absolute, axis=0)], [sum(M[0].size for M in M_new)]
    else:
        read, terms = [(s, np.abs(s)) for s in signed], [M[0].size for M in M_new]
    margins = [
        (float(min(abs(np.max(s) / np.max(a) - 1.0), abs(np.max(r) / np.max(a) - 1.0))), n * float(np.finfo(float).eps))
        for (s, r), a, n in zip(read, absolute, terms, strict=True)
    ]
    assert all(miss > bound for miss, bound in margins), f"the signed fixture does not discriminate: {margins}"
    return margins


def _solve(name: str, monkeypatch) -> tuple[MFGProblem, list, list]:
    """Three sweeps of ``name``'s problem through `problem.solve()`: each sweep's `sweep_change` arguments and result,
    and each FP output `FPOutputRule` read with the figures it read, and the figures the same rule gives on that output
    with every other node's sign flipped (`_signed`), where an integral of M and the L1 norm differ."""
    sweeps, outputs = [], []
    measured, figures = coupled_driver.sweep_change, FPOutputRule._figures

    def recording_change(U_map, U_old, M_map, M_old, dt, *, l2):
        got = measured(U_map, U_old, M_map, M_old, dt, l2=l2)
        sweeps.append(([np.array(a, copy=True) for a in (U_map, U_old, M_map, M_old)], dt, got))
        return got

    def recording_figures(self, M_new):
        got = figures(self, M_new)
        outputs.append(([np.array(M, copy=True) for M in M_new], got, figures(self, [_signed(M) for M in M_new])))
        return got

    monkeypatch.setattr(coupled_driver, "sweep_change", recording_change)
    monkeypatch.setattr(FPOutputRule, "_figures", recording_figures)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            problem = _problem(name)
            problem.solve(max_iterations=3, tolerance=1e-12, verbose=False)
        finally:
            logging.disable(logging.NOTSET)
    assert len(sweeps) == 3
    assert len(outputs) == 3
    return problem, sweeps, outputs


def _change_ratios(problem: MFGProblem, sweeps: list) -> tuple[np.ndarray, np.ndarray]:
    """Each sweep's absolute change in u and in m, as `sweep_change` returned it, over the weights' space-time L2; and
    the number of terms each change sums, every time row's nodes."""
    w = _weights(problem)
    ratios, terms = [], []
    for (U_map, U_old, M_map, M_old), dt, got in sweeps:
        ratios.append(got["l2distu_abs"] / _space_time_l2(w, U_map - U_old, dt))
        ratios.append(got["l2distm_abs"] / _space_time_l2(w, M_map - M_old, dt))
        terms += [np.size(U_map), np.size(M_map)]
    return np.asarray(ratios), np.asarray(terms)


def _figure_ratios(problem: MFGProblem, outputs: list) -> tuple[np.ndarray, np.ndarray]:
    """Each figure `FPOutputRule` read, and the same rule's on that output signed, over the weights' largest level mass
    of |M|; and the number of terms one level's mass sums, its nodes. The max over levels adds no rounding."""
    w = _weights(problem)
    for M_new, *_ in outputs:
        _flipped_margins([w], M_new, total=False)
    ratios = [figures[0] / _largest_level_mass(w, M_new[0]) for M_new, *pair in outputs for figures in pair]
    return np.asarray(ratios), np.asarray([np.size(M_new[0][0]) for M_new, *pair in outputs for _ in pair])


def _assert_within_reordering(ratios, target: float, terms) -> None:
    """Each ratio equals ``target`` up to the rounding of its sums, n·ε for a sum of n terms (#2566).

    The two sides sum the same n nonnegative terms in different orders, which differ by at most about (n − 1)·ε; the
    products, ``dt`` and the square root add a few ε more, and the root halves the L2 value's relative error.
    """
    ratios, terms = np.asarray(ratios, dtype=float), np.asarray(terms, dtype=float)
    bound = terms * np.finfo(float).eps
    assert np.all(np.abs(ratios / target - 1.0) <= bound), (ratios / target - 1.0, bound)


def _owner_l2_times_1_1(monkeypatch) -> None:
    l2 = SpatialMeasure.l2
    monkeypatch.setattr(SpatialMeasure, "l2", lambda self, field: 1.1 * l2(self, field))


def _rule_handed_l2(monkeypatch) -> None:
    init = FPOutputRule.__init__

    def handed_l2(self, l1s, invariant):
        init(self, [l1.__self__.l2 for l1 in l1s], invariant)

    monkeypatch.setattr(FPOutputRule, "__init__", handed_l2)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_outer_change_is_the_owners_space_time_l2(name, monkeypatch):
    problem, sweeps, _ = _solve(name, monkeypatch)
    ratios, terms = _change_ratios(problem, sweeps)
    _assert_within_reordering(ratios, 1.0, terms)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_owners_l2_scaled_by_1_1_moves_the_outer_change(name, monkeypatch):
    _owner_l2_times_1_1(monkeypatch)
    problem, sweeps, _ = _solve(name, monkeypatch)
    ratios, terms = _change_ratios(problem, sweeps)
    _assert_within_reordering(ratios, 1.1, terms)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_fp_output_rules_figure_is_the_owners_l1(name, monkeypatch):
    problem, _, outputs = _solve(name, monkeypatch)
    ratios, terms = _figure_ratios(problem, outputs)
    _assert_within_reordering(ratios, 1.0, terms)


@pytest.mark.parametrize("name", list(ROUTES))
def test_a_route_handing_the_rule_l2_moves_its_figure(name, monkeypatch):
    _rule_handed_l2(monkeypatch)
    problem, _, outputs = _solve(name, monkeypatch)
    ratios, _ = _figure_ratios(problem, outputs)
    assert np.all(np.abs(ratios - 1.0) > 1e-3), ratios


def _network_fields(problem: MFGProblem) -> list[np.ndarray]:
    rng = np.random.default_rng(2566)
    shape = (problem.Nt + 1, len(_weights(problem)))
    return [rng.uniform(0.5, 1.5, shape) for _ in range(4)]


def test_on_a_network_the_owners_node_sum_norms_are_the_weights(monkeypatch):
    """The owner on the node-sum branch, called directly: no coupled route accepts a network (#2923)."""
    problem = _problem("network")
    measure = problem.spatial_measure()
    assert measure.name == "node-sum"
    w = _weights(problem)
    U_map, U_old, M_map, M_old = _network_fields(problem)

    def ratios():
        got = sweep_change(U_map, U_old, M_map, M_old, problem.dt, l2=problem.spatial_measure().l2)
        figure = FPOutputRule([problem.spatial_measure().l1], MassInvariant.EACH)._figures([M_map])[0]
        return (
            got["l2distu_abs"] / _space_time_l2(w, U_map - U_old, problem.dt),
            got["l2distm_abs"] / _space_time_l2(w, M_map - M_old, problem.dt),
            figure / _largest_level_mass(w, M_map),
        )

    terms = (np.size(U_map), np.size(M_map), np.size(M_map[0]))
    _assert_within_reordering(ratios(), 1.0, terms)
    with monkeypatch.context() as mutant:
        _owner_l2_times_1_1(mutant)
        _assert_within_reordering(ratios()[:2], 1.1, terms[:2])
    with monkeypatch.context() as mutant:
        _rule_handed_l2(mutant)
        assert abs(ratios()[2] - 1.0) > 1e-3


#: Each component route, the module whose `sweep_change` it calls, its two components' grid extents, and the factor on
#: component 1's measure weights. The two components' measures differ on every route, so a route that measured one
#: component with the other's measure is seen: by their extents on Graph and RegimeSwitching, and on MultiPopulation,
#: which refuses populations off one grid, by component 1's weights doubled on its own geometry.
COMPONENT_ROUTES = {
    "GraphMFGSolver": (graph_mfg_solver, (1.0, 2.0), 1.0),
    "RegimeSwitchingIterator": (regime_switching_iterator, (1.0, 2.0), 1.0),
    "MultiPopulationIterator": (convergence, (1.0, 1.0), 2.0),
}


def _component_problem(right: float, centre: float) -> MFGProblem:
    """A bump at ``centre`` of [0, ``right``] on 13 nodes, built with its warnings off as `_problem` is."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            return MFGProblem(
                model=_model(),
                domain=TensorProductGrid(
                    bounds=[(0.0, right)], Nx_points=[13], boundary_conditions=no_flux_bc(dimension=1)
                ),
                conditions=Conditions(
                    m_initial=lambda x: np.exp(-10 * (_coordinates(x)[0] / right - centre) ** 2),
                    u_terminal=lambda x: (_coordinates(x)[0] / right - 0.7) ** 2,
                    T=0.2,
                ),
                Nt=5,
            )
        finally:
            logging.disable(logging.NOTSET)


def _component_solve(route: str, monkeypatch) -> tuple[list[MFGProblem], list, list]:
    """Three sweeps of ``route`` on two components: each `sweep_change` call's arguments and result, in the order the
    route makes them (every component, in order, per sweep), and each FP output `FPOutputRule` read, with the figures
    it read and those the same rule gives on that output signed (`_signed`)."""
    module, (right_0, right_1), scale = COMPONENT_ROUTES[route]
    problems = [_component_problem(right_0, 0.3), _component_problem(right_1, 0.6)]
    if scale != 1.0:
        scaled = scale * _weights(problems[1])
        monkeypatch.setattr(problems[1].geometry, "measure_weights", lambda: scaled)
    sweeps, outputs = [], []
    measured, figures = module.sweep_change, FPOutputRule._figures

    def recording_change(U_map, U_old, M_map, M_old, dt, *, l2):
        got = measured(U_map, U_old, M_map, M_old, dt, l2=l2)
        sweeps.append(([np.array(a, copy=True) for a in (U_map, U_old, M_map, M_old)], dt, got))
        return got

    def recording_figures(self, M_new):
        got = figures(self, M_new)
        outputs.append(([np.array(M, copy=True) for M in M_new], got, figures(self, [_signed(M) for M in M_new])))
        return got

    monkeypatch.setattr(module, "sweep_change", recording_change)
    monkeypatch.setattr(FPOutputRule, "_figures", recording_figures)
    hjbs, fps = [HJBFDMSolver(p) for p in problems], [FPFDMSolver(p) for p in problems]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            if route == "GraphMFGSolver":
                coupling = AdjacencyCoupling(np.ones((2, 2)) - np.eye(2), alpha=0.05, beta=0.02)
                graph_mfg_solver.GraphMFGSolver(
                    problems, coupling, hjbs, fps, max_iterations=3, tolerance=1e-12
                ).solve()
            elif route == "RegimeSwitchingIterator":
                config = RegimeSwitchingConfig(transition_matrix=np.array([[-0.6, 0.6], [0.4, -0.4]]))
                regime_switching_iterator.RegimeSwitchingIterator(
                    problems, config, hjbs, fps, max_iterations=3, tolerance=1e-12
                ).solve()
            else:
                populations = MultiPopulationProblem(populations=problems, population_names=["a", "b"])
                MultiPopulationIterator(populations, hjbs, fps).solve(max_iterations=3, tolerance=1e-12)
        finally:
            logging.disable(logging.NOTSET)
    assert len(sweeps) == 3 * len(problems)
    assert len(outputs) == 3
    return problems, sweeps, outputs


def _component_zero_change_margins(w: list[np.ndarray], sweeps: list) -> list[tuple[float, float]]:
    """The component change pin's premise: on each change a component k ≥ 1 reads, the space-time L2 on component 0's
    weights misses the one on k's own by more than the pin's bound, n·ε, so a route measuring every component on
    component 0's measure is seen. Returns each change's relative miss beside that bound."""
    margins = []
    for i, ((U_map, U_old, M_map, M_old), dt, _) in enumerate(sweeps):
        if i % len(w):
            for change in (U_map - U_old, M_map - M_old):
                own = _space_time_l2(w[i % len(w)], change, dt)
                miss = abs(_space_time_l2(w[0], change, dt) / own - 1.0)
                margins.append((float(miss), np.size(change) * float(np.finfo(float).eps)))
    assert margins, "no component k ≥ 1 was read"
    assert all(m > b for m, b in margins), f"the components' measures do not discriminate: {margins}"
    return margins


def _component_zero_figure_margins(
    w: list[np.ndarray], M_new: list[np.ndarray], total: bool
) -> list[tuple[float, float]]:
    """The component figure pin's premise: the figure a rule handed component 0's L1 for every component would read
    misses each expected figure by more than the pin's bound, n·ε: under ``EACH`` each component k ≥ 1's, under
    ``TOTAL`` the sum's. Returns each figure's relative miss beside that bound."""
    own = [np.sum(wk * np.abs(M), axis=tuple(range(1, M.ndim))) for wk, M in zip(w, M_new, strict=True)]
    zero = [np.sum(w[0] * np.abs(M), axis=tuple(range(1, M.ndim))) for M in M_new]
    if total:
        figures = [(np.sum(zero, axis=0), np.sum(own, axis=0), sum(M[0].size for M in M_new))]
    else:
        figures = list(zip(zero[1:], own[1:], [M[0].size for M in M_new[1:]], strict=True))
    margins = [(float(abs(np.max(z) / np.max(o) - 1.0)), n * float(np.finfo(float).eps)) for z, o, n in figures]
    assert margins, "no component k ≥ 1 was read"
    assert all(m > b for m, b in margins), f"the components' measures do not discriminate: {margins}"
    return margins


@pytest.mark.parametrize("route", list(COMPONENT_ROUTES))
def test_each_component_routes_change_is_its_own_measures_space_time_l2(route, monkeypatch):
    """Each component's absolute change in u and in m, as its route's `sweep_change` returned it, equals the space-time
    L2 on that component's own weights, computed here from the weights alone."""
    problems, sweeps, _ = _component_solve(route, monkeypatch)
    w = [_weights(p) for p in problems]
    _component_zero_change_margins(w, sweeps)
    ratios, terms = [], []
    for i, ((U_map, U_old, M_map, M_old), dt, got) in enumerate(sweeps):
        k = i % len(problems)
        ratios += [
            got["l2distu_abs"] / _space_time_l2(w[k], U_map - U_old, dt),
            got["l2distm_abs"] / _space_time_l2(w[k], M_map - M_old, dt),
        ]
        terms += [np.size(U_map), np.size(M_map)]
    _assert_within_reordering(ratios, 1.0, terms)


@pytest.mark.parametrize("route", list(COMPONENT_ROUTES))
def test_each_component_routes_blow_up_figure_is_the_weights_level_mass(route, monkeypatch):
    """`FPOutputRule`'s figures on each component route: each component's largest level mass of |M| on its own weights
    under EACH (MultiPopulation), and the largest over t of their sum under TOTAL (Graph, RegimeSwitching), each
    computed here from the weights alone; on each output the route handed the rule, and on that output signed."""
    problems, _, outputs = _component_solve(route, monkeypatch)
    w = [_weights(p) for p in problems]
    ratios, terms = [], []
    for M_new, *pair in outputs:
        _flipped_margins(w, M_new, total=len(pair[0]) != len(problems))
        _component_zero_figure_margins(w, M_new, total=len(pair[0]) != len(problems))
        levels = [np.sum(w[k] * np.abs(M), axis=tuple(range(1, M.ndim))) for k, M in enumerate(M_new)]
        for figures in pair:
            if len(figures) == len(problems):
                ratios += [g / float(np.max(level)) for g, level in zip(figures, levels, strict=True)]
                terms += [np.size(M[0]) for M in M_new]
            else:
                ratios.append(figures[0] / float(np.max(np.sum(levels, axis=0))))
                terms.append(sum(np.size(M[0]) for M in M_new))
    assert len(ratios) == 2 * 3 * (len(problems) if route == "MultiPopulationIterator" else 1), ratios
    _assert_within_reordering(ratios, 1.0, terms)


#: A measure of each name `spatial_measure()` gives, on 1-D and on 2-D weights that are not uniform.
_MEASURES = [
    SpatialMeasure(np.random.default_rng(1).uniform(0.01, 0.2, shape), name)
    for shape in ((13,), (7, 9))
    for name in ("grid", "uniform-cell", "point-average", "node-sum")
]


@pytest.mark.parametrize("measure", _MEASURES, ids=lambda m: f"{m.name}-{m.weights.ndim}d")
def test_the_owners_norms_of_a_history_are_its_weights_per_time_row(measure):
    """`l1`, `l2` and `linf` of a ``(time, *spatial)`` history give one value per time row: the weights' sum of |f| and
    the root of their sum of f², and max |f| over the row's nodes, each computed here from the weights alone."""
    w = measure.weights
    f = np.random.default_rng(2).normal(size=(6, *w.shape))
    rows = tuple(range(1, f.ndim))
    nodes = np.full(f.shape[0], w.size)
    _assert_within_reordering(measure.l1(f) / np.sum(w * np.abs(f), axis=rows), 1.0, nodes)
    _assert_within_reordering(measure.l2(f) / np.sqrt(np.sum(w * f**2, axis=rows)), 1.0, nodes)
    np.testing.assert_array_equal(measure.linf(f), np.max(np.abs(f), axis=rows))


@pytest.mark.parametrize("measure", _MEASURES[::4], ids=lambda m: f"{m.weights.ndim}d")
@pytest.mark.parametrize("how", ["broadcasts", "does not broadcast"])
@pytest.mark.parametrize("norm", ["integrate", "l1", "l2", "linf"])
def test_each_owner_norm_refuses_a_field_not_shaped_like_its_weights(measure, how, norm):
    """A field whose trailing axes are not the weights' shape is refused with the measure's own message, whether or
    not numpy could broadcast it against the weights. A ``(4, *shape[:-1], 1)`` field broadcasts; one with the trailing
    axes one node longer does not."""
    shape = measure.weights.shape
    field = np.ones((4, *shape[:-1], 1) if how == "broadcasts" else (4, *shape[:-1], shape[-1] + 1))
    try:
        np.broadcast_shapes(field.shape, shape)
        broadcasts = True
    except ValueError:
        broadcasts = False
    assert broadcasts == (how == "broadcasts"), (
        f"numpy's broadcasting of {field.shape} against {shape} is not the case's"
    )
    with pytest.raises(ValueError, match="do not match the grid measure's weights"):
        getattr(measure, norm)(field)


@pytest.mark.parametrize("shape", [(6, 14), (14,), (9, 7)])
def test_integrate_on_weights_refuses_before_it_multiplies(shape):
    """Every caller of `integrate_on_weights` (a grid's ``integrate``, the flux diagnostics, the mass checks) gets its
    refusal, not numpy's broadcast error, for a field numpy cannot broadcast against the weights."""
    weights = np.ones((13,)) if len(shape) < 2 or shape[-1] != 7 else np.ones((7, 9))
    with pytest.raises(ValueError, match="shape mismatch"):
        np.broadcast_shapes(shape, weights.shape)
    with pytest.raises(ValueError, match="do not match the weights"):
        integrate_on_weights(np.ones(shape), weights)


#: Each output's figure as a multiple of the first's; 5e3 and 2e4 sit either side of `FP_MASS_BLOWUP_FACTOR`, 1e4.
_SCALES = (1.0, 10.0, 100.0, 1e3, 5e3, 2e4, 1e6)


def _largest_level_l2(w: np.ndarray, M: np.ndarray) -> float:
    return float(np.max(np.sqrt(np.sum(w * M**2, axis=tuple(range(1, M.ndim))))))


def _first_past_the_factor(figures: list[float]) -> int:
    return next(k for k in range(1, len(figures)) if figures[k] > FP_MASS_BLOWUP_FACTOR * figures[0])


@pytest.mark.parametrize("name", [*ROUTES, "network"])
def test_the_blow_up_stop_fires_where_the_weights_l1_passes_its_factor(name):
    """External oracle: the first output is m(0) at every t; each later one is a spike on the node of least weight,
    scaled so that its largest level mass of |M| on the weights is `_SCALES` times the first output's. A spike's L2
    grows against a spread density's faster than its L1 does, so the outputs pass the factor at different indices by
    the two norms, both computed here from the weights alone; the stop fires where the L1 passes it."""
    problem = _problem(name)
    w = _weights(problem)
    first = np.broadcast_to(np.asarray(problem.m_initial, dtype=float), (problem.Nt + 1, *w.shape)).copy()
    spike = np.zeros_like(first)
    spike[(slice(None), *np.unravel_index(np.argmin(w), w.shape))] = 1.0
    unit = _largest_level_mass(w, first) / _largest_level_mass(w, spike)
    outputs = [first] + [scale * unit * spike for scale in _SCALES[1:]]
    expected = _first_past_the_factor([_largest_level_mass(w, M) for M in outputs])
    assert expected == 5
    assert _first_past_the_factor([_largest_level_l2(w, M) for M in outputs]) < expected
    rule = FPOutputRule([problem.spatial_measure().l1], MassInvariant.EACH)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            stops = [rule.stop([M], [first], site="test", iteration=k) for k, M in enumerate(outputs)]
        finally:
            logging.disable(logging.NOTSET)
    assert stops == [None] * expected + ["diverged_mass_blowup"] * (len(outputs) - expected), stops
