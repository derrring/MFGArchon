"""The norm of a convergence quantity has one owner: `SpatialMeasure`'s `l1`, `l2` and `linf` (#2566).

CONVENTIONS.md § *What a tolerance bounds*. #2566's plan v2.1, section 6, approved in 7506272267, sets this check.

- **Every norm under `mfgarchon/` is classified.**
  - A candidate is a node that `tests/structural_guard.py`'s `norm_shape` matches, the predicate #2566's census read.
  - Its place is its file and the qualified name of the defs and classes around it (``<module>`` at top level).
  - Each place is one of three things: the owner (`OWNER`); a member a later stage removes (`ALLOWED`, naming the
    issue that holds it); or excluded with a reason class (`EXCLUDED`).
  - Exclusions are by qualified name only, never by file or directory. An exclusion of a whole directory hid
    `extract_mass_history` from #2566's first census.
  - A place no entry names fails, and so does an entry that names no place.
- **Only the owner defines `l1`, `l2` or `linf`.**
- **Planted cases,** each of which fails:
  - a norm in a new solver function;
  - a new norm in a file whose other places are excluded;
  - an allowance whose place is gone;
  - a second `l2` that delegates, which no shape matches;
  - `FPOutputRule._level_masses` as it read at 03b003eb6, ``integrate(np.abs(M))``, which the census found (N9's
    control);
  - one function holding each shape.
- **The pins.** The outer loop and `FPOutputRule` take their norms as capabilities, which the finder cannot follow.
  Four problems run through `problem.solve()`'s Auto Mode pairing: a 1-D grid and a 2-D grid (FDM_UPWIND), and a
  `Mesh1D` and a `Mesh2D` (FEM_P1). On each:
  - each sweep's absolute change, as `sweep_change` returned it, equals sqrt(dt Σ_n Σ_i w_i d_{n,i}²) on the measure's
    weights w;
  - `FPOutputRule`'s figure equals max_n Σ_i w_i |M_{n,i}|.

  Each expected value is computed from the weights, never through `l1` or `l2`, so a mutant of the owner moves one
  side only. Two mutants turn the pins red:
  - the owner's `l2` scaled by 1.1;
  - the route handing `measure.l2` to `FPOutputRule` in place of `l1`, the error the second draw named.
- **The network.** No coupled route accepts a network: the iterators refuse it by name (#2923), and `problem.solve()`
  has no FDM route there. So its pins hold the owner on the node-sum branch, called directly, and not a route.
- **The blow-up stop.** On all five problems, the rule is handed outputs 10, 100, 1e3, 5e3, 2e4 and 1e6 times the
  first. It stops at 2e4, the first output whose figure passes `FP_MASS_BLOWUP_FACTOR` (1e4) times the first output's,
  and at every output after it. That figure is read by the weights, as 03b003eb6's ``integrate(np.abs(M))`` read it.
"""

from __future__ import annotations

import ast
import functools
import logging
import warnings

import pytest

import numpy as np

import mfgarchon.alg.numerical.coupling.coupled_driver as coupled_driver
from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.alg.numerical.coupling.coupled_result import MassInvariant
from mfgarchon.alg.numerical.coupling.fixed_point_utils import FP_MASS_BLOWUP_FACTOR, FPOutputRule
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_problem import SpatialMeasure
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc
from mfgarchon.geometry.graph.network_geometry import GridNetwork
from mfgarchon.geometry.meshes.mesh_1d import Mesh1D
from mfgarchon.utils.convergence import sweep_change
from tests.conftest import NETWORK_VOLATILITY, network_model_form
from tests.structural_guard import REPO, norm_shape

# --- The classification ---------------------------------------------------------------------------------------------

#: The owner: `SpatialMeasure`'s norms, and `l2_change`, which composes the space-time L2 from the ``l2`` it is handed.
OWNER = {
    "mfgarchon/core/mfg_problem.py": {
        "SpatialMeasure.l1": "the L1 norm, integrate(|f|)",
        "SpatialMeasure.l2": "the L2 norm, sqrt(integrate(f**2))",
        "SpatialMeasure.linf": "the L-infinity norm on the measure's nodes",
    },
    "mfgarchon/utils/convergence/convergence_metrics.py": {
        "l2_change": "the space-time L2: dt times the sum over t of the owner's l2 squared",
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
        "verify_duality": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/continuation/homotopy.py": {
        "HomotopyContinuation._corrector": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/coupling/anderson_acceleration.py": {
        "AndersonAccelerator.update": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/coupling/coupled_result.py": {
        "_drift": MESH_MEASURE,
    },
    "mfgarchon/alg/numerical/coupling/mfg_residual.py": {
        "MFGResidual.compute_residual_norm": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle.py": {
        "FPParticleSolver._estimate_density_from_particles_nd": STAGES_3_AND_4,
        "FPParticleSolver._solve_fp_system_cpu": STAGES_3_AND_4,
        "FPParticleSolver.mass_conservation_error_override": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/hjb_solvers/base_hjb.py": {
        "hjb_residual_norm": STAGE_2,
        "newton_hjb_step": STAGE_2,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_gfdm.py": {
        "HJBGFDMSolver._solve_backward_howard": STAGES_3_AND_4,
        "HJBGFDMSolver._solve_timestep._residual": STAGE_2,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_howard.py": {
        "HJBHowardSolver._howard_step": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_semi_lagrangian.py": {
        "HJBSemiLagrangianSolver.solve_hjb_system": STAGES_3_AND_4,
    },
    "mfgarchon/alg/numerical/weak_form_hjb_solver.py": {
        "WeakFormHJBSolver._solve_timestep_newton": STAGE_2,
    },
    "mfgarchon/alg/optimization/optimal_transport/sinkhorn_solver.py": {
        "SinkhornMFGSolver._check_mfg_convergence": STAGES_3_AND_4,
        "SinkhornMFGSolver._sinkhorn_log_domain": STAGES_3_AND_4,
        "SinkhornMFGSolver._sinkhorn_standard": STAGES_3_AND_4,
    },
    "mfgarchon/alg/optimization/optimal_transport/wasserstein_solver.py": {
        "WassersteinMFGSolver._compute_wasserstein_distance": STAGES_3_AND_4,
    },
    "mfgarchon/alg/optimization/variational_solvers/base_variational.py": {
        "BaseVariationalSolver.check_continuity_equation": STAGES_3_AND_4,
    },
    "mfgarchon/alg/optimization/variational_solvers/primal_dual_solver.py": {
        "PrimalDualMFGSolver.solve": STAGES_3_AND_4,
    },
    "mfgarchon/alg/optimization/variational_solvers/variational_mfg_solver.py": {
        "VariationalMFGSolver.solve": STAGES_3_AND_4,
    },
    "mfgarchon/config/array_validation.py": {
        "MFGArrays.validate_M_solution": STAGES_3_AND_4,
    },
    "mfgarchon/core/measure.py": {
        "ParticleMeasure._sinkhorn_distance": STAGES_3_AND_4,
        "ParticleMeasure._wasserstein_1d_weighted": STAGES_3_AND_4,
        "ParticleMeasure.wasserstein_distance": STAGES_3_AND_4,
    },
    "mfgarchon/core/measure_field.py": {
        "GridMeasureField.lions_derivative_fd": STAGES_3_AND_4,
        "GridMeasureField.wasserstein_continuity_estimate": STAGES_3_AND_4,
    },
    "mfgarchon/geometry/boundary/invariants.py": {
        "bc_residual": STAGES_3_AND_4,
        "mass_drift": STAGES_3_AND_4,
        "seam": STAGES_3_AND_4,
    },
    "mfgarchon/geometry/boundary/nitsche_1d.py": {
        "Nitsche1DPoissonSolver.compute_l2_error": STAGES_3_AND_4,
    },
    "mfgarchon/utils/acceleration/jax_utils.py": {
        "compute_convergence_error": STAGES_3_AND_4,
    },
    "mfgarchon/utils/convergence/convergence_metrics.py": {
        "DistributionComparator.statistical_moments": STAGES_3_AND_4,
        "DistributionComparator.wasserstein_1d": STAGES_3_AND_4,
        "MomentConvergenceMonitor.add_iteration": STAGES_3_AND_4,
    },
    "mfgarchon/utils/convergence/convergence_monitors.py": {
        "DistributionConvergenceMonitor.update": STAGES_3_AND_4,
    },
    "mfgarchon/utils/functional_calculus.py": {
        "verify_functional_derivative_accuracy": STAGES_3_AND_4,
    },
    "mfgarchon/utils/manufactured.py": {
        "_relative": STAGES_3_AND_4,
    },
    "mfgarchon/utils/numerical/flux_diagnostics.py": {
        "FluxDiagnostics._compute_flux_nd": STAGES_3_AND_4,
    },
    "mfgarchon/utils/numerical/hjb_policy_iteration.py": {
        "policy_iteration_hjb": STAGES_3_AND_4,
    },
    "mfgarchon/utils/numerical/nonlinear_solvers.py": {
        "FixedPointSolver.solve": STAGE_2,
        "NewtonRun.accept": STAGE_2,
        "NewtonRun.exhausted": STAGE_2,
        "NewtonSolver._backtracking_line_search": STAGE_2,
        "PolicyIterationSolver.solve": STAGES_3_AND_4,
    },
    "mfgarchon/utils/solver_result.py": {
        "ComparisonReport.from_solver_results": STAGES_3_AND_4,
    },
    "mfgarchon/visualization/extract.py": {
        "extract_mass_history": STAGES_3_AND_4,
    },
}
#: The places that are not a convergence quantity's norm, by qualified name, each with its reason class.
EXCLUDED = {
    "mfgarchon/alg/numerical/adjoint/diagnostics.py": {
        "diagnose_adjoint_error": OPERATOR,
    },
    "mfgarchon/alg/numerical/adjoint/operators.py": {
        "check_operator_adjoint": OPERATOR,
    },
    "mfgarchon/alg/numerical/adjoint/verification.py": {
        "compute_adjoint_error_profile": OPERATOR,
        "verify_discrete_adjoint": OPERATOR,
    },
    "mfgarchon/alg/numerical/coupling/fixed_point_utils.py": {
        "compute_fp_velocity_field": OPERATOR,
    },
    "mfgarchon/alg/numerical/coupling/multi_population_iterator.py": {
        "refuse_what_the_doors_cannot_pair": GEOMETRY,
    },
    "mfgarchon/alg/numerical/fem/bc_adapter.py": {
        "_read_boundary_facets": GEOMETRY,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_fdm_time_stepping.py": {
        "_build_diffusion_matrix_with_bc": STEP,
        "solve_timestep_explicit_with_drift": STEP,
        "solve_timestep_tensor_explicit": STEP,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_fvm.py": {
        "FPFVMSolver._strang_step": STEP,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle.py": {
        "FPParticleSolver._refuse_what_the_obstacle_placement_cannot_do": GEOMETRY,
        "_same_box": GEOMETRY,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle_bc.py": {
        "_offset_landings": GEOMETRY,
        "_offset_restarts": GEOMETRY,
        "reflect_at_first_contacts": GEOMETRY,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_particle_density.py": {
        "normalize_density": DENSITY,
    },
    "mfgarchon/alg/numerical/fp_solvers/fp_semi_lagrangian_adjoint.py": {
        "FPSLSolver.solve_fp_system": STEP,
    },
    "mfgarchon/alg/numerical/fp_solvers/particle_density_query.py": {
        "ParticleDensityQuery._query_kernel": DENSITY,
    },
    "mfgarchon/alg/numerical/gfdm_components/boundary_handler.py": {
        "BoundaryHandler.apply_ghost_nodes_to_neighborhoods": OPERATOR,
        "BoundaryHandler.apply_local_coordinate_rotation": OPERATOR,
        "BoundaryHandler.build_neumann_bc_weights": OPERATOR,
        "BoundaryHandler.build_rotation_matrix": OPERATOR,
    },
    "mfgarchon/alg/numerical/gfdm_components/gfdm_strategies.py": {
        "LocalRBFOperator._build_neighborhoods": OPERATOR,
        "LocalRBFOperator._build_rbf_matrix": OPERATOR,
        "TaylorOperator._build_neighborhoods": OPERATOR,
        "UpwindOperator._build_neighborhoods": OPERATOR,
    },
    "mfgarchon/alg/numerical/gfdm_components/joint_socp.py": {
        "PrecomputedJointSocpStencils._build_stencil_arrays": OPERATOR,
        "solve_joint_socp_at_stencil": OPERATOR,
        "solve_relaxed_joint_socp_at_stencil": OPERATOR,
        "wendland_stencil_weights": OPERATOR,
    },
    "mfgarchon/alg/numerical/gfdm_components/monotonicity_enforcer.py": {
        "critical_drift_for_dmp": OPERATOR,
        "verify_assembled_m_matrix": OPERATOR,
    },
    "mfgarchon/alg/numerical/gfdm_components/neighborhood_builder.py": {
        "NeighborhoodBuilder._count_deep_neighbors_fallback": OPERATOR,
    },
    "mfgarchon/alg/numerical/gfdm_components/positive_qp_fan.py": {
        "PositiveQPFan.__init__": OPERATOR,
        "PositiveQPFan._mirror": OPERATOR,
        "_mirror_row": OPERATOR,
        "_positive_laplacian_row": OPERATOR,
        "_positive_laplacian_row.relative_residual": OPERATOR,
        "select_guarded_rays": OPERATOR,
    },
    "mfgarchon/alg/numerical/hjb_solvers/base_hjb.py": {
        "_advection_bands": OPERATOR,
        "_extract_bands": OPERATOR,
        "_extract_bands.pack": OPERATOR,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_fdm.py": {
        "HJBFDMSolver.solve_hjb_system": INPUT,
        "is_diagonal_tensor": OPERATOR,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_gfdm.py": {
        "HJBGFDMSolver._maybe_warn_dmp": OPERATOR,
        "HJBGFDMSolver._solve_backward_howard._kinetic_ref": OBJECTIVE,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_howard.py": {
        "_build_per_axis_upwind_pair": OPERATOR,
        "_build_upwind_projection": OPERATOR,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_semi_lagrangian.py": {
        "HJBSemiLagrangianSolver._canonical_cs_step.phi_nd": OBJECTIVE,
        "HJBSemiLagrangianSolver._clip_gradient_with_monitoring": STEP,
        "HJBSemiLagrangianSolver._foot_cfl": STEP,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_sl_adi.py": {
        "_implicit_diffusion_periodic_1d": INPUT,
        "apply_cross_diffusion_explicit": STEP,
        "solve_1d_diffusion_along_axis": INPUT,
    },
    "mfgarchon/alg/numerical/hjb_solvers/hjb_weno.py": {
        "HJBWENOSolver._compute_dt_stable_1d": STEP,
        "HJBWENOSolver._compute_dt_stable_nd": STEP,
    },
    "mfgarchon/alg/numerical/meshless_galerkin/discretization.py": {
        "MeshlessGalerkinDiscretization.streamline_diffusion": OPERATOR,
    },
    "mfgarchon/alg/numerical/meshless_galerkin/mls_basis.py": {
        "shape_functions_and_grads_jax.phi_at": OPERATOR,
        "shape_functions_and_grads_numpy": OPERATOR,
    },
    "mfgarchon/alg/numerical/meshless_galerkin/scni_discretization.py": {
        "MeshlessSCNIDiscretization._build_smoothed_gradients": OPERATOR,
    },
    "mfgarchon/alg/numerical/meshless_galerkin/voronoi_cells.py": {
        "_cell_edges": OPERATOR,
        "clipped_voronoi_cells": OPERATOR,
    },
    "mfgarchon/alg/numerical/network_solvers/fp_network.py": {
        "FPNetworkSolver._explicit_step": STEP,
        "FPNetworkSolver._implicit_step": STEP,
    },
    "mfgarchon/alg/numerical/pde_solvers/implicit_heat.py": {
        "ImplicitHeatSolver.solve_step": OBJECTIVE,
    },
    "mfgarchon/alg/optimization/optimal_transport/sinkhorn_solver.py": {
        "SinkhornMFGSolver._compute_entropic_cost": OBJECTIVE,
        "SinkhornMFGSolver._compute_mfg_cost": OBJECTIVE,
    },
    "mfgarchon/alg/optimization/optimal_transport/wasserstein_solver.py": {
        "WassersteinMFGSolver._compute_total_cost": OBJECTIVE,
        "WassersteinMFGSolver._compute_transport_sequence": OBJECTIVE,
    },
    "mfgarchon/alg/optimization/variational_solvers/base_variational.py": {
        "BaseVariationalSolver.create_initial_guess": DENSITY,
        "BaseVariationalSolver.evaluate_cost_functional": OBJECTIVE,
    },
    "mfgarchon/alg/optimization/variational_solvers/primal_dual_solver.py": {
        "PrimalDualMFGSolver._evaluate_all_constraints": REPORT,
    },
    "mfgarchon/alg/optimization/variational_solvers/variational_mfg_solver.py": {
        "VariationalMFGSolver._compute_penalty_terms": OBJECTIVE,
        "VariationalMFGSolver._compute_representative_trajectory": OBJECTIVE,
        "VariationalMFGSolver._evaluate_constraints": REPORT,
    },
    "mfgarchon/backends/numpy_backend.py": {
        "NumPyBackend.trapezoid": PRIMITIVE,
    },
    "mfgarchon/backends/torch_backend.py": {
        "TorchBackend.trapezoid": PRIMITIVE,
    },
    "mfgarchon/config/array_validation.py": {
        "MFGArrays.get_solution_statistics": REPORT,
        "MFGArrays.validate_U_solution": INPUT,
        "MFGArrays.validate_all_arrays": INPUT,
    },
    "mfgarchon/core/derivatives.py": {
        "DerivativeTensors.grad_norm_squared": OBJECTIVE,
    },
    "mfgarchon/core/hamiltonian.py": {
        "BoundedControlCost.lagrangian": OBJECTIVE,
        "L1ControlCost.lagrangian": OBJECTIVE,
        "LagrangianBase.proximal.objective_nd": OBJECTIVE,
        "QuadraticControlCost.evaluate": OBJECTIVE,
        "QuadraticControlCost.lagrangian": OBJECTIVE,
        "_MoreauYosidaControlCost.evaluate": OBJECTIVE,
        "_MoreauYosidaControlCost.lagrangian": OBJECTIVE,
        "refuse_a_hamiltonian_whose_reads_disagree": INPUT,
    },
    "mfgarchon/core/measure.py": {
        "ParticleMeasure._kde_nd": DENSITY,
    },
    "mfgarchon/core/measure_field.py": {
        "GridMeasureField._find_nearest_snapshot": GEOMETRY,
    },
    "mfgarchon/core/mfg_problem.py": {
        "_apart": GEOMETRY,
    },
    "mfgarchon/extensions/multi_population.py": {
        "MultiPopulationMFGProblem.hamiltonian_k": OBJECTIVE,
    },
    "mfgarchon/extensions/topology.py": {
        "NetworkHamiltonian._default_hamiltonian": OBJECTIVE,
    },
    "mfgarchon/factory/backend_factory.py": {
        "BackendFactory.benchmark_backends": PRIMITIVE,
    },
    "mfgarchon/geometry/base.py": {
        "Geometry.get_boundary_normal": GEOMETRY,
        "GraphGeometry.get_interpolator.interpolate_nearest_neighbor": GEOMETRY,
        "UnstructuredMesh._compute_triangle_quality": GEOMETRY,
        "UnstructuredMesh.get_interpolator.interpolate_nearest": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/applicator_meshfree.py": {
        "SDFParticleBCHandler._compute_normal": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/applicator_particle.py": {
        "ParticleApplicator.refuse_segments_it_would_drop": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/conditions.py": {
        "BoundaryConditions.get_outward_normal": GEOMETRY,
        "BoundaryConditions.identify_boundary_face": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/corner/velocity.py": {
        "_get_boundary_normal": GEOMETRY,
        "reflect_velocity": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/ghost.py": {
        "compute_normal_from_bounds": GEOMETRY,
        "compute_normal_from_sdf": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/periodic.py": {
        "periodic_distance": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/types.py": {
        "BCSegment.matches_point": GEOMETRY,
        "_compute_sdf_gradient": GEOMETRY,
        "normal_holds": GEOMETRY,
    },
    "mfgarchon/geometry/boundary/validation/spectral.py": {
        "spectral_diagnostics": GEOMETRY,
    },
    "mfgarchon/geometry/collocation.py": {
        "CartesianGridCollocation._compute_corner_normals": GEOMETRY,
        "CartesianGridCollocation._refine_lloyd_cartesian": GEOMETRY,
        "ImplicitDomainCollocation._compute_normals": GEOMETRY,
        "ImplicitDomainCollocation._project_to_boundary": GEOMETRY,
        "ImplicitDomainCollocation._refine_boundary_repulsion": GEOMETRY,
        "ImplicitDomainCollocation._refine_lloyd_cvt": GEOMETRY,
        "ImplicitDomainCollocation._refine_particle_repulsion": GEOMETRY,
        "_lloyd_relaxation_interior_only": GEOMETRY,
        "_lloyd_relaxation_pass": GEOMETRY,
        "_optimize_mesh_ratio_interior": GEOMETRY,
    },
    "mfgarchon/geometry/graph/network_geometry.py": {
        "NetworkGeometry.get_euclidean_distance": GEOMETRY,
    },
    "mfgarchon/geometry/grids/tensor_grid.py": {
        "TensorProductGrid.get_outward_normal": GEOMETRY,
    },
    "mfgarchon/geometry/implicit/hyperrectangle.py": {
        "Hyperrectangle.get_boundary_normals": GEOMETRY,
    },
    "mfgarchon/geometry/implicit/hypersphere.py": {
        "Hypersphere._face_normal": GEOMETRY,
        "Hypersphere._line_sets": GEOMETRY,
        "Hypersphere.sample_surface": GEOMETRY,
        "Hypersphere.signed_distance": GEOMETRY,
    },
    "mfgarchon/geometry/implicit/implicit_domain.py": {
        "ImplicitDomain._join_seams": GEOMETRY,
    },
    "mfgarchon/geometry/level_set/core.py": {
        "LevelSetEvolver.evolve_step": GEOMETRY,
        "LevelSetFunction.get_normal": GEOMETRY,
    },
    "mfgarchon/geometry/level_set/curvature.py": {
        "compute_curvature": GEOMETRY,
    },
    "mfgarchon/geometry/level_set/reinitialization.py": {
        "_reinitialize_pde": GEOMETRY,
    },
    "mfgarchon/geometry/meshes/mesh_3d.py": {
        "Mesh3D._compute_circumradius": GEOMETRY,
        "Mesh3D._compute_inradius": GEOMETRY,
    },
    "mfgarchon/geometry/predicates.py": {
        "sphere_region.predicate": GEOMETRY,
    },
    "mfgarchon/operators/differential/diffusion.py": {
        "DiffusionOperator._process_coefficient": OPERATOR,
    },
    "mfgarchon/operators/differential/directional.py": {
        "NormalDerivOperator._validate_unit_normal": OPERATOR,
        "NormalDerivOperator.from_sdf": OPERATOR,
    },
    "mfgarchon/operators/differential/function_gradient.py": {
        "_unit_normal": OPERATOR,
    },
    "mfgarchon/operators/differential/gradient.py": {
        "GradientOperator.magnitude": OPERATOR,
    },
    "mfgarchon/operators/interaction/convolution.py": {
        "ConvolutionCouplingOperator._build_kernel_samples": OPERATOR,
    },
    "mfgarchon/operators/interpolation/projection.py": {
        "GeometryProjector._project_particles_to_grid_kde": DENSITY,
    },
    "mfgarchon/utils/acceleration/jax_utils.py": {
        "mass_conservation_constraint": OBJECTIVE,
    },
    "mfgarchon/utils/data/polars_integration.py": {
        "MFGTimeSeriesAnalyzer.analyze_convergence_rate": REPORT,
    },
    "mfgarchon/utils/exceptions.py": {
        "check_numerical_stability": INPUT,
    },
    "mfgarchon/utils/experiment_manager.py": {
        "calculate_total_mass": REPORT,
    },
    "mfgarchon/utils/manufactured.py": {
        "_drift_coefficient": INPUT,
    },
    "mfgarchon/utils/numerical/flux_diagnostics.py": {
        "FluxDiagnostics.get_summary": REPORT,
    },
    "mfgarchon/utils/numerical/particle/density_estimation.py": {
        "gaussian_kde_gpu_nd": DENSITY,
    },
    "mfgarchon/utils/numerical/particle/interpolation.py": {
        "_lattice_spacings": GEOMETRY,
        "interpolate_particles_to_grid": DENSITY,
    },
    "mfgarchon/utils/numerical/particle/kde_boundary.py": {
        "reflection_kde": DENSITY,
        "renormalization_kde": DENSITY,
    },
    "mfgarchon/utils/numerical/particle/mcmc.py": {
        "LangevinDynamics.sample": STEP,
        "bayesian_neural_network_sampling.log_posterior": OBJECTIVE,
    },
    "mfgarchon/utils/numerical/particle/sampling.py": {
        "PoissonDiskSampler._generate_annulus_point": GEOMETRY,
        "PoissonDiskSampler._is_valid_point": GEOMETRY,
        "integrate_gaussian_quadrature_mc": PRIMITIVE,
    },
    "mfgarchon/utils/numerical/volatility.py": {
        "validate_symmetric_psd": OPERATOR,
    },
    "mfgarchon/utils/numpy_compat.py": {
        "numpy_trapezoid": PRIMITIVE,
        "trapezoid": PRIMITIVE,
    },
    "mfgarchon/utils/particle_utils.py": {
        "sample_from_density_gpu": DENSITY,
        "sample_from_density_numpy": DENSITY,
    },
    "mfgarchon/utils/pde_coefficients.py": {
        "CoefficientField._tensor_has_off_diagonal": OPERATOR,
        "check_adi_compatibility": OPERATOR,
    },
    "mfgarchon/utils/performance/optimization.py": {
        "AdvancedSparseOperations.fast_matrix_powers": OPERATOR,
        "AdvancedSparseOperations.matrix_exponential_sparse": OPERATOR,
    },
    "mfgarchon/utils/sparse_operations.py": {
        "estimate_sparsity": OPERATOR,
    },
    "mfgarchon/utils/validation/components.py": {
        "_compute_mass_cartesian": REPORT,
    },
    "mfgarchon/utils/validation/functions.py": {
        "_FDComparison.is_inconsistent": INPUT,
        "_FDComparison.is_witness": INPUT,
        "_compare_derivative": INPUT,
        "_probe_nodes": GEOMETRY,
        "_report_control": INPUT,
        "validate_composed_wall": INPUT,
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


def _scan(planted: dict[str, str] | None = None) -> tuple[dict, list, list]:
    """The places none names, the entries that name no place, and the norm defs outside the owner; ``planted`` maps a
    file to the text that replaces it."""
    read = dict(_read_all())
    for rel, text in (planted or {}).items():
        read[rel] = _read(rel, text)
    places = {place: sites for found, _ in read.values() for place, sites in found.items()}
    named = _classes()
    unnamed = {place: sites for place, sites in places.items() if place not in named}
    stale = sorted(place for place in named if place not in places)
    owner = {(rel, qualname) for rel, entries in OWNER.items() for qualname in entries}
    rivals = sorted(d for _, definitions in read.values() for d in definitions if d not in owner)
    return unnamed, stale, rivals


def _plant(rel: str, planted: str, anchor: str | None = None) -> dict[str, str]:
    text = _sources()[rel]
    if anchor is None:
        return {rel: text + "\n\n" + planted}
    assert text.count(anchor) == 1, anchor
    return {rel: text.replace(anchor, planted)}


# --- The structural check -------------------------------------------------------------------------------------------


def test_every_norm_under_mfgarchon_is_the_owner_a_remaining_member_or_excluded():
    unnamed, stale, rivals = _scan()
    assert not unnamed, f"a norm no entry names; classify it, or read it through the owner: {unnamed}"
    assert not stale, f"an entry whose place has no norm left; delete it: {stale}"
    assert not rivals, f"only the owner defines l1, l2 or linf: {rivals}"


def test_each_place_is_named_once_by_qualified_name():
    named = _classes()
    assert not [place for place, tables in named.items() if " and " in tables], named
    for entries in (OWNER, ALLOWED, EXCLUDED):
        for rel, places in entries.items():
            assert rel.startswith("mfgarchon/"), rel
            assert rel.endswith(".py"), rel
            assert places, rel
            assert all(places), rel
    issues = {STAGE_2, STAGES_3_AND_4, MESH_MEASURE}
    assert {issue for places in ALLOWED.values() for issue in places.values()} == issues
    reasons = {GEOMETRY, OPERATOR, INPUT, STEP, OBJECTIVE, DENSITY, PRIMITIVE, REPORT}
    assert {reason for places in EXCLUDED.values() for reason in places.values()} <= reasons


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
    unnamed, stale, rivals = _scan(_plant(rel, planted, anchor))
    assert list(unnamed) == [(rel, qualname)], unnamed
    assert stale == []
    assert rivals == []


def test_an_allowance_whose_place_is_gone_fails():
    rel = "mfgarchon/utils/acceleration/jax_utils.py"
    assert ALLOWED[rel]["compute_convergence_error"] == STAGES_3_AND_4
    unnamed, stale, rivals = _scan({rel: ""})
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
    unnamed, stale, rivals = _scan(_plant(rel, rival))
    assert rivals == [(rel, "_RivalMeasure.l2")], rivals
    assert unnamed == {}
    assert stale == []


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
    unnamed, _, _ = _scan(_plant(_SOLVER, body))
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


def _solve(name: str, monkeypatch) -> tuple[MFGProblem, list, list]:
    """Three sweeps of ``name``'s problem through `problem.solve()`: each sweep's `sweep_change` arguments and result,
    and each FP output `FPOutputRule` read with the figures it read."""
    sweeps, outputs = [], []
    measured, figures = coupled_driver.sweep_change, FPOutputRule._figures

    def recording_change(U_map, U_old, M_map, M_old, dt, *, l2):
        got = measured(U_map, U_old, M_map, M_old, dt, l2=l2)
        sweeps.append(([np.array(a, copy=True) for a in (U_map, U_old, M_map, M_old)], dt, got))
        return got

    def recording_figures(self, M_new):
        got = figures(self, M_new)
        outputs.append(([np.array(M, copy=True) for M in M_new], got))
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


def _change_ratios(problem: MFGProblem, sweeps: list) -> np.ndarray:
    """Each sweep's absolute change in u and in m, as `sweep_change` returned it, over the weights' space-time L2."""
    w = _weights(problem)
    ratios = []
    for (U_map, U_old, M_map, M_old), dt, got in sweeps:
        ratios.append(got["l2distu_abs"] / _space_time_l2(w, U_map - U_old, dt))
        ratios.append(got["l2distm_abs"] / _space_time_l2(w, M_map - M_old, dt))
    return np.asarray(ratios)


def _figure_ratios(problem: MFGProblem, outputs: list) -> np.ndarray:
    """Each figure `FPOutputRule` read over the weights' largest level mass of |M|."""
    w = _weights(problem)
    return np.asarray([got[0] / _largest_level_mass(w, M_new[0]) for M_new, got in outputs])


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
    np.testing.assert_allclose(_change_ratios(problem, sweeps), 1.0, rtol=1e-12)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_owners_l2_scaled_by_1_1_moves_the_outer_change(name, monkeypatch):
    _owner_l2_times_1_1(monkeypatch)
    problem, sweeps, _ = _solve(name, monkeypatch)
    np.testing.assert_allclose(_change_ratios(problem, sweeps), 1.1, rtol=1e-12)


@pytest.mark.parametrize("name", list(ROUTES))
def test_the_fp_output_rules_figure_is_the_owners_l1(name, monkeypatch):
    problem, _, outputs = _solve(name, monkeypatch)
    np.testing.assert_allclose(_figure_ratios(problem, outputs), 1.0, rtol=1e-12)


@pytest.mark.parametrize("name", list(ROUTES))
def test_a_route_handing_the_rule_l2_moves_its_figure(name, monkeypatch):
    _rule_handed_l2(monkeypatch)
    problem, _, outputs = _solve(name, monkeypatch)
    assert np.all(np.abs(_figure_ratios(problem, outputs) - 1.0) > 1e-3), _figure_ratios(problem, outputs)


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

    np.testing.assert_allclose(ratios(), 1.0, rtol=1e-12)
    with monkeypatch.context() as mutant:
        _owner_l2_times_1_1(mutant)
        np.testing.assert_allclose(ratios()[:2], 1.1, rtol=1e-12)
    with monkeypatch.context() as mutant:
        _rule_handed_l2(mutant)
        assert abs(ratios()[2] - 1.0) > 1e-3


#: The first output, then outputs that many times it; 5e3 and 2e4 sit either side of `FP_MASS_BLOWUP_FACTOR`, 1e4.
_SCALES = (1.0, 10.0, 100.0, 1e3, 5e3, 2e4, 1e6)


@pytest.mark.parametrize("name", [*ROUTES, "network"])
def test_the_blow_up_stop_fires_where_the_weights_integral_passes_its_factor(name):
    problem = _problem(name)
    w = _weights(problem)
    first = np.broadcast_to(np.asarray(problem.m_initial, dtype=float), (problem.Nt + 1, *w.shape)).copy()
    outputs = [scale * first for scale in _SCALES]
    by_the_weights = [_largest_level_mass(w, M) for M in outputs]
    expected = next(k for k in range(1, 7) if by_the_weights[k] > FP_MASS_BLOWUP_FACTOR * by_the_weights[0])
    assert expected == 5
    rule = FPOutputRule([problem.spatial_measure().l1], MassInvariant.EACH)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            stops = [rule.stop([M], [first], site="test", iteration=k) for k, M in enumerate(outputs)]
        finally:
            logging.disable(logging.NOTSET)
    assert stops == [None] * expected + ["diverged_mass_blowup"] * (7 - expected), stops
