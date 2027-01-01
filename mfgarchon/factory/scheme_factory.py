"""
Build the HJB and FP solvers of one numerical scheme as a pair.

Both halves come from one scheme family (their ``_scheme_family``), except under FVM_UPWIND and FVM_MUSCL, which pair
the upwind HJB-FDM half with a finite-volume FP half. One family is not exact discrete adjointness: each pair's
builder below says what its two halves share.

    >>> from mfgarchon import MFGProblem, NumericalScheme
    >>> from mfgarchon.factory import create_paired_solvers
    >>>
    >>> problem = MFGProblem(...)
    >>> hjb, fp = create_paired_solvers(problem, NumericalScheme.FDM_UPWIND)
    >>> result = problem.solve(hjb_solver=hjb, fp_solver=fp)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mfgarchon.types import NumericalScheme
from mfgarchon.types.schemes import GRID_DEFAULT, MESH_DEFAULT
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
    Create the HJB-FP solver pair of a numerical scheme.

    Args:
        problem: MFG problem instance to solve
        scheme: Numerical discretization scheme (FDM_UPWIND, SL_LINEAR, FEM_P1, etc.)
        hjb_config: Keyword arguments of the HJB solver's constructor
        fp_config: Keyword arguments of the FP solver's constructor
        validate_duality: Whether to compare the two halves (`check_solver_duality`). It has no effect under
            FVM_UPWIND and FVM_MUSCL, whose halves are of two families by design.

    Returns:
        (hjb_solver, fp_solver). A pair a config made inconsistent is built as asked. With ``validate_duality``, an SL
        pair whose halves disagree on sub-stepping is warned of (canonical-CS and DPP HJB halves are not compared); no
        other config key is compared, so an FDM_UPWIND FP half given advection_scheme="divergence_centered", for one,
        is built without a report.

    Raises:
        ValueError: If the two MESHLESS_GALERKIN halves built differently, as compared by ``pairing.pair_mismatch``
        ValueError: If, with ``validate_duality``, the factory itself built solvers of two families outside FVM, or a
            pair `check_solver_duality` cannot classify: a bug in either case
        NotImplementedError: For NumericalScheme.GFDM, whose FP half is withdrawn, before either half is built; for
            MESHLESS_GALERKIN when neither config holds ``collocation_points`` (#2569); or if the factory does not
            build the scheme

    Examples:
        >>> hjb, fp = create_paired_solvers(problem, NumericalScheme.FDM_UPWIND)
        >>> assert hjb._scheme_family == fp._scheme_family
    """
    # Copies: the pair builders fill in defaults with setdefault, and writing them into the caller's dict would make a
    # reused fp_config carry one HJB half's sub-step schedule into the next pair.
    hjb_config = dict(hjb_config or {})
    fp_config = dict(fp_config or {})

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
        # Refused before either half is built: the HJB half assembles its stencils, and without `collocation_points` its
        # TypeError would come before the reason.
        raise NotImplementedError(
            "NumericalScheme.GFDM has no FP half: FP-GFDM is withdrawn. It built no wall (no flux or ghost row; its "
            "operator took no boundary-condition argument), so on every bounded domain it accepted the drift's flux "
            "crossed the boundary (#2583). Its rebuild, as the discrete adjoint of the GFDM generator, is #2584. On a "
            "grid without obstacles, use a scheme with a dual FP, e.g. problem.solve(scheme=NumericalScheme.FDM_UPWIND), "
            "or, to keep the GFDM HJB, pair it with an FP solver that builds walls: "
            "problem.solve(hjb_solver=HJBGFDMSolver(problem, collocation_points=..., stencil=...), fp_solver=FPFDMSolver(problem)), "
            "a non-dual pair that Expert Mode warns about. On an implicit domain or a grid with obstacles neither runs: "
            "FDM_UPWIND and FPFDMSolver refuse it."
        )

    else:
        raise NotImplementedError(
            f"Scheme {scheme.value} is defined but not yet implemented in factory. "
            f"Available schemes: FDM_UPWIND, FDM_CENTERED, SL_LINEAR, SL_CUBIC, "
            f"FEM_P1, FEM_P2, MESHLESS_GALERKIN, FVM_UPWIND, FVM_MUSCL"
        )

    # There is no HJB-FVM, so FVM's FP half is paired with the upwind HJB-FDM solver. The two are of different families,
    # which the check would report as NOT_DUAL, and mass conservation is the flux form's, not the pairing's.
    if scheme in (NumericalScheme.FVM_UPWIND, NumericalScheme.FVM_MUSCL):
        validate_duality = False

    if validate_duality:
        result = check_solver_duality(hjb_solver, fp_solver, warn_on_mismatch=True)

        # A same-family NOT_DUAL means the caller's own hjb_config or fp_config undid the match the factory hands
        # across. check_solver_duality has just warned, naming the cost. The pair is built as asked: adjointness is
        # reported, not gated.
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
    Create the FDM HJB-FP solver pair.

    The HJB half differentiates by ``gradient_upwind`` under both schemes: FDM_CENTERED centres the FP half only
    (#1866). The FP half is in divergence form, and conserves mass where no mass crosses the boundary.

    The FP operator is assembled on its own. With FDM_UPWIND, the HJB solver's default numerical Hamiltonian and a
    quadratic control cost it is the transpose of the HJB's linearised operator between interior nodes; in general it is
    not.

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

    if scheme == NumericalScheme.FDM_UPWIND:
        fp_config.setdefault("advection_scheme", "divergence_upwind")
    elif scheme == NumericalScheme.FDM_CENTERED:
        # Second order, conservative by its telescoping flux, and oscillating above a cell Peclet number of 2.
        fp_config.setdefault("advection_scheme", "divergence_centered")

    hjb_solver = HJBFDMSolver(problem, **hjb_config)
    fp_solver = FPFDMSolver(problem, **fp_config)

    return hjb_solver, fp_solver


def _create_fvm_pair(
    problem: MFGProblem,
    scheme: NumericalScheme,
    hjb_config: dict[str, Any],
    fp_config: dict[str, Any],
) -> tuple[BaseHJBSolver, BaseFPSolver]:
    """Create the pair whose FP half is the finite-volume solver.

    `FPFVMSolver` conserves mass by its telescoping flux. There is no HJB-FVM, so the HJB half is the upwind
    HJB-FDM solver: neither operator is built as the other's transpose. ``FVM_UPWIND`` selects first-order upwind
    reconstruction, ``FVM_MUSCL`` second-order minmod-limited MUSCL.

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

    Forward splatting (FP) is the transpose, in the grid's trapezoid inner product, of backward interpolation (HJB)
    along the same characteristics. On the HJB half's operator-splitting and stochastic paths both halves
    differentiate U through `reflected_value_gradient`: the geometry's central operator, with each non-periodic wall
    node taken from U's one-sided difference rather than from the ghost, or 0 where that would drive the control out;
    the canonical-CS and DPP HJB paths do not differentiate U. They do not trace the same characteristics: the FP half
    holds the velocity of U at the start of a step over its sub-steps, while the HJB half's sub-steps take theirs from
    the evolving U. The FP half is built to sub-step exactly when the HJB half does.

    Args:
        problem: MFG problem
        scheme: SL variant (SL_LINEAR or SL_CUBIC)
        hjb_config: HJB solver config
        fp_config: FP solver config

    Returns:
        (HJBSemiLagrangianSolver, FPSLSolver) tuple
    """
    from mfgarchon.alg.numerical.fp_solvers import FPSLSolver
    from mfgarchon.alg.numerical.hjb_solvers import HJBSemiLagrangianSolver

    if scheme == NumericalScheme.SL_LINEAR:
        hjb_config.setdefault("interpolation_method", "linear")

    elif scheme == NumericalScheme.SL_CUBIC:
        hjb_config.setdefault("interpolation_method", "cubic")
        # The FP half keeps its default, linear splatting, which is not the transpose of cubic interpolation: the
        # duality is not exact, and the density of a given drift converges as SL_LINEAR's. In 1-D fp_config can ask for
        # "cubic", whose splatting can make a density negative; in n-D `FPSLSolver` refuses it.

    hjb_solver = HJBSemiLagrangianSolver(problem, **hjb_config)
    # The FP half sub-steps exactly when the HJB half does, with its settings: a pair structured differently on its two
    # sides is unstable either way round.
    fp_config.setdefault("enable_adaptive_substepping", hjb_solver.substeps_characteristics)
    fp_config.setdefault("cfl_target", hjb_solver.cfl_target)
    fp_config.setdefault("max_substeps", hjb_solver.max_substeps)
    # And with its diffusion theta, so that the two halves' diffusion steps stay one scheme.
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

    Its two halves' drift blocks are not each other's transpose (#3083). ``collocation_points`` must be in one of
    the configs, and a key given in one config is threaded to the other. The pair is then compared by its one
    owner, ``pairing.refuse_a_pair_a_coupled_solve_does_not_accept``, which compares what the two halves built.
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
    Create the finite-element HJB-FP solver pair.

    The mass and stiffness blocks are symmetric. The two halves' drift blocks are not each other's transpose (#3083).
    At a wall that no mass crosses the FP step conserves mass whatever its drift, since the basis functions sum to 1.

    Args:
        problem: MFG problem on a mesh (Mesh1D, Mesh2D or Mesh3D, with its mesh_data)
        scheme: FEM_P1 or FEM_P2. FEM_P2 needs a mesh with edge midpoints.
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
    The scheme ``problem.solve()`` runs when none is given: `MESH_DEFAULT` on an unstructured mesh, and `GRID_DEFAULT`
    on a grid. It reads the geometry and nothing else of the problem.

    Args:
        problem: MFG problem

    Returns:
        NumericalScheme

    Raises:
        ValueError: The geometry is neither, and ``problem.solve()`` solves on no other.
    """
    from mfgarchon.geometry.base import CartesianGrid
    from mfgarchon.geometry.protocol import GeometryType

    geometry = problem.geometry
    if geometry.geometry_type == GeometryType.UNSTRUCTURED_MESH:
        return MESH_DEFAULT
    if isinstance(geometry, CartesianGrid):
        return GRID_DEFAULT
    raise ValueError(
        f"problem.solve() solves on a TensorProductGrid or an unstructured mesh, and the domain of this problem is a "
        f"{type(geometry).__name__}. "
        + (
            "On a network NetworkHJBSolver and FPNetworkSolver solve one equation each."
            if problem.is_network
            else "Give a mesh of the domain, such as Mesh2D or Mesh3D makes, or a grid on its box."
        )
    )
