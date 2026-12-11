"""
Scheme-Based Solver Factory for MFG Problems.

This module provides automatic creation of validated HJB-FP solver pairs based
on NumericalScheme selection (Issue #580). Both halves come from one scheme family
(_scheme_family trait matching), except under FVM_UPWIND / FVM_MUSCL, which pair the upwind
HJB-FDM half with an FVM FP half and skip the duality check (Issue #422). One family is not
the same as exact discrete adjointness: SL_CUBIC pairs a cubic HJB half with a linear FP
half. It also provides educational feedback for users.

Usage (Safe Mode - Phase 3):
    >>> from mfgarchon import MFGProblem, NumericalScheme
    >>> from mfgarchon.factory import create_paired_solvers
    >>>
    >>> problem = MFGProblem(...)
    >>> hjb, fp = create_paired_solvers(problem, NumericalScheme.FDM_UPWIND)
    >>> # hjb and fp come from one scheme family; create_paired_solvers' Returns and Raises say
    >>> # which config mismatches are reported or refused

Benefits over Manual Solver Selection:
    - Automatic duality guarantee (no mixing FDM with GFDM)
    - Config threading to both solvers
    - Scheme-appropriate defaults
    - Educational warnings for advanced users overriding defaults

References:
    - Issue #580: Adjoint-aware solver pairing
    - Issue #543: Validator pattern (getattr instead of hasattr)
    - Issue #706: Adjoint operators mathematical theory
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mfgarchon.types import NumericalScheme
from mfgarchon.utils.adjoint_validation import DualityStatus, check_solver_duality

if TYPE_CHECKING:
    from mfgarchon.alg.numerical.fp_solvers.base_fp import BaseFPSolver
    from mfgarchon.alg.numerical.hjb_solvers.base_hjb import BaseHJBSolver
    from mfgarchon.core.mfg_problem import MFGProblem


def create_paired_solvers(
    problem: MFGProblem,
    scheme: NumericalScheme,
    hjb_config: dict[str, Any] | None = None,
    fp_config: dict[str, Any] | None = None,
    validate_duality: bool = True,
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """
    Create a validated HJB-FP solver pair for a given numerical scheme.

    This factory function automatically selects the correct solver classes based
    on the specified NumericalScheme: from one scheme family, except for FVM (see the module docstring).
    Configuration parameters are threaded to both solvers.

    Args:
        problem: MFG problem instance to solve
        scheme: Numerical discretization scheme (FDM_UPWIND, SL_LINEAR, GFDM, etc.)
        hjb_config: Optional configuration dict for HJB solver initialization
        fp_config: Optional configuration dict for FP solver initialization
        validate_duality: If True, validate solver duality (recommended)

    Returns:
        Tuple of (hjb_solver, fp_solver), from one scheme family except under FVM_UPWIND / FVM_MUSCL,
        where validate_duality has no effect (#422). With validate_duality on, an SL pair
        whose halves disagree on sub-stepping is built as asked, with check_solver_duality's warning
        (#2448; canonical-CS / DPP HJB halves are not compared, #2441). check_solver_duality compares no
        other config key, so another same-family mismatch -- an FDM_UPWIND FP half given
        advection_scheme="divergence_centered", for one -- is built without a duality report.

    Raises:
        ValueError: If the two MESHLESS_GALERKIN halves built differently, as compared by
            ``pairing.pair_mismatch`` (#3080)
        ValueError: If, with validate_duality on, the factory itself built solvers of different
            families outside FVM, or a pair check_solver_duality cannot classify
            (VALIDATION_SKIPPED) -- a bug in either case
        NotImplementedError: For NumericalScheme.GFDM, whose FP half is withdrawn (#2583), before either
            half is built; for MESHLESS_GALERKIN when neither config holds ``collocation_points`` (#2569);
            or if the scheme is not implemented in the factory

    Examples:
        >>> # Safe Mode: Automatic dual pairing
        >>> hjb, fp = create_paired_solvers(problem, NumericalScheme.FDM_UPWIND)
        >>> assert hjb._scheme_family == fp._scheme_family  # Guaranteed
    """
    # Initialize configs
    # Copies: the pair builders fill in defaults with setdefault, and writing them into the caller's
    # dict made a reused fp_config carry one HJB half's sub-step schedule into the next pair (#2440).
    hjb_config = dict(hjb_config or {})
    fp_config = dict(fp_config or {})

    # Route to scheme-specific factory
    if scheme in (NumericalScheme.FDM_UPWIND, NumericalScheme.FDM_CENTERED):
        hjb_solver, fp_solver = _create_fdm_pair(problem, scheme, hjb_config, fp_config)

    elif scheme in (NumericalScheme.SL_LINEAR, NumericalScheme.SL_CUBIC):
        hjb_solver, fp_solver = _create_sl_pair(problem, scheme, hjb_config, fp_config)

    elif scheme in (NumericalScheme.FEM_P1, NumericalScheme.FEM_P2):
        hjb_solver, fp_solver = _create_fem_pair(problem, scheme, hjb_config, fp_config)

    elif scheme == NumericalScheme.MESHLESS_GALERKIN:
        hjb_solver, fp_solver = _create_meshless_galerkin_pair(problem, hjb_config, fp_config)

    elif scheme in (NumericalScheme.FVM_UPWIND, NumericalScheme.FVM_MUSCL):
        hjb_solver, fp_solver = _create_fvm_pair(problem, scheme, hjb_config, fp_config)

    elif scheme == NumericalScheme.GFDM:
        # Refused before either half is built: building the HJB first cost a stencil assembly, and without
        # `collocation_points` its TypeError pre-empted the reason (review 1 of #2585).
        raise NotImplementedError(
            "NumericalScheme.GFDM has no FP half: FP-GFDM is withdrawn. It built no wall (no flux or ghost row; its "
            "operator took no boundary-condition argument), so on every bounded domain it accepted the drift's flux "
            "crossed the boundary (#2583). Its rebuild, as the discrete adjoint of the GFDM generator, is #2584. On a "
            "grid without obstacles, use a scheme with a dual FP, e.g. problem.solve(scheme=NumericalScheme.FDM_UPWIND), "
            "or, to keep the GFDM HJB, pair it with an FP solver that builds walls: "
            "problem.solve(hjb_solver=HJBGFDMSolver(problem, collocation_points=...), fp_solver=FPFDMSolver(problem)), "
            "a non-dual pair that Expert Mode warns about. On an implicit domain or a grid with obstacles neither runs: "
            "FDM_UPWIND and FPFDMSolver refuse it."
        )

    else:
        raise NotImplementedError(
            f"Scheme {scheme.value} is defined but not yet implemented in factory. "
            f"Available schemes: FDM_UPWIND, FDM_CENTERED, SL_LINEAR, SL_CUBIC, "
            f"FEM_P1, FEM_P2, MESHLESS_GALERKIN (experimental), FVM_UPWIND, FVM_MUSCL"
        )

    # FVM is an FP-only conservative scheme with no HJB-FVM partner yet: it is paired with the
    # upwind HJB-FDM solver (the FVM advection is the higher-order extension of, and continuous-
    # dual to, the upwind FDM stencil). The strict same-family duality check would flag this
    # intentional cross-family pairing as NOT_DUAL, so it is skipped for FVM (mass conservation
    # is structural, not adjoint-renormalization-based). Issue #422.
    if scheme in (NumericalScheme.FVM_UPWIND, NumericalScheme.FVM_MUSCL):
        validate_duality = False

    # Validate duality
    if validate_duality:
        result = check_solver_duality(hjb_solver, fp_solver, warn_on_mismatch=True)

        # A same-family NOT_DUAL means the caller's own hjb_config / fp_config undid the match the
        # factory hands across (#2440). check_solver_duality has just warned, naming the cost. It is
        # built as asked: adjointness is reported, not gated (the owner's ruling, recorded in the
        # time-discretization design note).
        if result.status == DualityStatus.NOT_DUAL and result.hjb_family != result.fp_family:
            raise ValueError(
                f"Factory created non-dual solver pair (this is a bug!):\n"
                f"  HJB: {type(hjb_solver).__name__} ({result.hjb_family})\n"
                f"  FP: {type(fp_solver).__name__} ({result.fp_family})\n"
                f"Please report this as Issue #580 bug."
            )

        if result.status == DualityStatus.VALIDATION_SKIPPED:
            raise ValueError(
                f"Factory created solvers without _scheme_family traits (this is a bug!):\n"
                f"  HJB: {type(hjb_solver).__name__}\n"
                f"  FP: {type(fp_solver).__name__}\n"
                f"Please report this as Issue #580 bug."
            )

    return hjb_solver, fp_solver


def _create_fdm_pair(
    problem: MFGProblem,
    scheme: NumericalScheme,
    hjb_config: dict[str, Any],
    fp_config: dict[str, Any],
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """
    Create FDM HJB-FP solver pair.

    Discrete duality (Type A): the default pairing (gradient_upwind HJB +
    divergence_upwind FP) is structure-preserving -- both are mass-conservative
    and consistent with the continuous adjoint -- but the FP operator is assembled
    independently and is NOT a bit-exact transpose of the HJB operator in general
    (the two candidate HJB operators, the velocity advection and the linearized
    Jacobian, are themselves different). The exact discrete transpose L_FP = L_HJB^T
    is obtained on demand via the iterator's ``adjoint_mode="jacobian_transpose"``,
    which assembles the FP step as the transpose of the HJB Jacobian.

    Args:
        problem: MFG problem
        scheme: FDM variant (FDM_UPWIND or FDM_CENTERED)
        hjb_config: HJB solver config
        fp_config: FP solver config

    Returns:
        (HJBFDMSolver, FPFDMSolver) tuple
    """
    from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver
    from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver

    # Map scheme to FP advection scheme
    if scheme == NumericalScheme.FDM_UPWIND:
        # FDM upwind uses divergence_upwind for FP (mass conservative, handles boundaries correctly).
        # The FP gradient form was removed in #2007.
        fp_config.setdefault("advection_scheme", "divergence_upwind")
    elif scheme == NumericalScheme.FDM_CENTERED:
        # FDM centered uses divergence_centered: 2nd-order central and CONSERVATIVE
        # (telescoping flux, zero boundary flux). The non-conservative gradient_centered
        # (v.grad(m)) leaked probability mass through no-flux walls (Issue #1149) and was removed
        # in #2007. divergence_centered is second-order and oscillates for cell-Peclet > 2.
        fp_config.setdefault("advection_scheme", "divergence_centered")

    # Create solvers
    hjb_solver = HJBFDMSolver(problem, **hjb_config)
    fp_solver = FPFDMSolver(problem, **fp_config)

    return hjb_solver, fp_solver


def _create_fvm_pair(
    problem: MFGProblem,
    scheme: NumericalScheme,
    hjb_config: dict[str, Any],
    fp_config: dict[str, Any],
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """Create the finite-volume FP pair (Issue #422).

    The FVM is a conservative FP-only solver (mass-exact by flux telescoping). It has no
    HJB-FVM partner yet, so it is paired with the upwind HJB-FDM solver: the FVM advection is
    the higher-order extension of the divergence-upwind FDM stencil and is continuous-dual to
    the upwind HJB gradient. ``FVM_UPWIND`` selects 1st-order upwind reconstruction;
    ``FVM_MUSCL`` selects 2nd-order minmod-limited MUSCL.

    Args:
        problem: MFG problem
        scheme: FVM_UPWIND or FVM_MUSCL
        hjb_config: HJB solver config
        fp_config: FP solver config

    Returns:
        (HJBFDMSolver, FPFVMSolver) tuple
    """
    from mfgarchon.alg.numerical.fp_solvers import FPFVMSolver
    from mfgarchon.alg.numerical.hjb_solvers import HJBFDMSolver

    reconstruction = "upwind" if scheme == NumericalScheme.FVM_UPWIND else "muscl"
    fp_config.setdefault("reconstruction", reconstruction)

    hjb_solver = HJBFDMSolver(problem, **hjb_config)
    fp_solver = FPFVMSolver(problem, **fp_config)

    return hjb_solver, fp_solver


def _create_sl_pair(
    problem: MFGProblem,
    scheme: NumericalScheme,
    hjb_config: dict[str, Any],
    fp_config: dict[str, Any],
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """
    Create Semi-Lagrangian HJB-FP solver pair.

    Discrete duality (Type A): forward splatting (FP) is the transpose, in the grid's trapezoid inner
    product, of backward interpolation (HJB) along the same characteristics. On the HJB half's
    operator-splitting and stochastic paths both halves differentiate U through `value_gradient`: the
    geometry's central operator, with each non-periodic wall node taken from U's one-sided difference rather
    than from the ghost (#2439, #2467); the canonical-CS and DPP HJB paths do not differentiate U.
    They do not trace the same characteristics: the FP half holds the velocity of U at the start of a step
    over its sub-steps, while the HJB half's sub-steps take theirs from the evolving U (#2439). The FP
    half is built to sub-step exactly when the HJB half does.

    Args:
        problem: MFG problem
        scheme: SL variant (SL_LINEAR or SL_CUBIC)
        hjb_config: HJB solver config
        fp_config: FP solver config

    Returns:
        (HJBSemiLagrangianSolver, FPSLSolver) tuple

    Note:
        FPSLSolver (forward SL, splatting) is the adjoint of HJB backward SL.
    """
    from mfgarchon.alg.numerical.fp_solvers import FPSLSolver
    from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver

    # Map scheme to interpolation method
    if scheme == NumericalScheme.SL_LINEAR:
        hjb_config.setdefault("interpolation_method", "linear")
        # FP adjoint solver currently only supports linear (forward splatting)
        # Cubic interpolation in FP is future work (Issue #583)

    elif scheme == NumericalScheme.SL_CUBIC:
        hjb_config.setdefault("interpolation_method", "cubic")
        # Note: Cubic FP adjoint not yet implemented
        # For now, use linear splatting even with cubic HJB interpolation
        # This breaks exact duality; the FP half's density, for a given drift, converges as SL_LINEAR's
        # (FPSLSolver, Convergence; #2468)

    hjb_solver = HJBSemiLagrangianSolver(problem, **hjb_config)
    # The FP half sub-steps exactly when the HJB half does, with its settings: a pair structured
    # differently on its two sides is unstable either way round (#1880).
    fp_config.setdefault("enable_adaptive_substepping", hjb_solver.substeps_characteristics)
    fp_config.setdefault("cfl_target", hjb_solver.cfl_target)
    fp_config.setdefault("max_substeps", hjb_solver.max_substeps)
    # And with its diffusion theta, so the two halves' diffusion steps stay one scheme (#2463).
    fp_config.setdefault("diffusion_theta", hjb_solver.diffusion_theta)
    fp_solver = FPSLSolver(problem, **fp_config)

    return hjb_solver, fp_solver


def _create_meshless_galerkin_pair(
    problem: MFGProblem,
    hjb_config: dict[str, Any],
    fp_config: dict[str, Any],
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """Create the meshless Galerkin (MLS) HJB-FP solver pair, which is experimental (docs/user/CONVENTIONS.md, "The
    meshless Galerkin pair is experimental").

    Discrete duality (Type A): the FP operator is the transpose of the Galerkin HJB operator when both halves are
    built alike. ``collocation_points`` must be in one of the configs, and a key given in one config is threaded to
    the other. The pair is then compared by its one owner, ``pairing.refuse_a_pair_a_coupled_solve_does_not_accept``
    (#3080), which compares what the two halves built.
    """
    from mfgarchon.alg.numerical.meshless_galerkin import (
        MeshlessGalerkinFPSolver,
        MeshlessGalerkinHJBSolver,
    )
    from mfgarchon.alg.numerical.meshless_galerkin.pairing import refuse_a_pair_a_coupled_solve_does_not_accept

    if "collocation_points" not in hjb_config and "collocation_points" not in fp_config:
        raise NotImplementedError(
            "NumericalScheme.MESHLESS_GALERKIN needs the solvers' collocation_points, which neither config holds; "
            "problem.solve(scheme=...) has no way to pass them (#2569). Build the pair with them and pass it in "
            "Expert Mode: problem.solve(hjb_solver=MeshlessGalerkinHJBSolver(problem, collocation_points=...), "
            "fp_solver=MeshlessGalerkinFPSolver(problem, collocation_points=...)). The pair is experimental "
            '(docs/user/CONVENTIONS.md, "The meshless Galerkin pair is experimental").'
        )

    # A key given in one config only is threaded to the other, so the pair builds the same operators from it.
    for key in (
        "delta",
        "collocation_points",
        "degree",
        "n_gauss",
        "backend",
        "domain",
        "nitsche_penalty",
        "streamline_diffusion_scale",
    ):
        if key in hjb_config and key not in fp_config:
            fp_config[key] = hjb_config[key]
        elif key in fp_config and key not in hjb_config:
            hjb_config[key] = fp_config[key]

    hjb_solver = MeshlessGalerkinHJBSolver(problem, **hjb_config)
    fp_solver = MeshlessGalerkinFPSolver(problem, **fp_config)
    refuse_a_pair_a_coupled_solve_does_not_accept(hjb_solver, fp_solver, "create_paired_solvers")
    return hjb_solver, fp_solver


def _create_fem_pair(
    problem: MFGProblem,
    scheme: NumericalScheme,
    hjb_config: dict[str, Any],
    fp_config: dict[str, Any],
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """
    Create FEM HJB-FP solver pair using scikit-fem backend.

    Discrete duality (Type A): Stiffness and mass matrices are symmetric,
    so L_FP = L_HJB^T exactly.

    Requires:
        - Unstructured mesh geometry (Mesh2D/Mesh3D with mesh_data)
        - scikit-fem installed (pip install scikit-fem)

    Args:
        problem: MFG problem with unstructured mesh geometry
        scheme: FEM_P1 or FEM_P2
        hjb_config: HJB solver config
        fp_config: FP solver config

    Returns:
        (HJBFEMSolver, FPFEMSolver) tuple
    """
    from mfgarchon.alg.numerical.fem import FPFEMSolver, HJBFEMSolver

    order = 1 if scheme == NumericalScheme.FEM_P1 else 2

    hjb_solver = HJBFEMSolver(problem, order=order, **hjb_config)
    fp_solver = FPFEMSolver(problem, order=order, **fp_config)

    return hjb_solver, fp_solver


def get_recommended_scheme(problem: MFGProblem) -> NumericalScheme:
    """
    Recommend a numerical scheme based on problem geometry (Phase 3 integration).

    This function performs intelligent scheme selection based on:
    - Grid regularity (structured → FDM, unstructured → GFDM)
    - Domain complexity (simple → FDM, complex boundaries → GFDM)
    - Dimension (1D → FDM, 2D+ → consider GFDM for flexibility)

    Args:
        problem: MFG problem to analyze

    Returns:
        Recommended NumericalScheme

    Note:
        This is a placeholder for Phase 3 auto-selection logic.
        For now, returns FDM_UPWIND as safe default.
    """
    from mfgarchon.geometry.protocol import GeometryType

    geo_type = getattr(problem.geometry, "geometry_type", None)

    if geo_type == GeometryType.UNSTRUCTURED_MESH:
        # Unstructured mesh -> FEM (Issue #773)
        return NumericalScheme.FEM_P1
    elif geo_type == GeometryType.CARTESIAN_GRID:
        return NumericalScheme.FDM_UPWIND
    else:
        # Default: FDM upwind (stable, works everywhere)
        return NumericalScheme.FDM_UPWIND
