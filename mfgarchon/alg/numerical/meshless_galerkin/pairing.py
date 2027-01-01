"""Which configuration of the meshless Galerkin pair a coupled solve accepts: the one owner.

The pair's two halves assemble each its own operators, and the transpose identity ``A_FP = A_HJB^T`` the pair is
built for (``check_solver_duality``'s Type A) can hold between them only when they built the same discretization, the
same boundary terms and the same streamline-diffusion block; their drift blocks differ even then (#3083). This module
compares the keys `pair_mismatch` names, on what the two halves built, not on the configurations they were handed, so
a pair from ``create_paired_solvers`` and one built by hand are judged alike, and two configurations that build the
same operators -- a ``domain`` predicate that clips no quadrature point against ``None``, an ``(N, 1)`` cloud against
an ``(N,)`` one -- are not told apart. ``backend`` is not compared: it selects how the MLS derivatives are computed,
and the two agree to rounding. The FP's own ``boundary_conditions=``, which the HJB half does not take, is not
compared: a no-flux HJB beside an FP given its own Dirichlet 0, and the reverse, are admitted (#3104).

Its callers: each coupler's constructor and ``MFGResidual.__init__``, beside their pairing guard
(``assert_paired_solver_geometry``) and on each slot of a multi-slot coupler; ``create_paired_solvers`` on the pair it
built; and ``check_solver_duality``, which reports a mismatched pair as ``NOT_DUAL``. The two scale checks run in the
constructors.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from mfgarchon.alg.numerical.meshless_galerkin.discretization import MeshlessGalerkinDiscretization
    from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver
    from mfgarchon.alg.numerical.meshless_galerkin.hjb_solver import MeshlessGalerkinHJBSolver


def checked_streamline_diffusion_scale(value: Any, who: str) -> float:
    """``value`` as a float, refused when it is not finite or below 0.

    Both halves read a scale at or below 0 as "off", so a negative scale would be a second spelling of 0 that the
    pair's value comparison calls unequal to it.
    """
    scale = float(value)
    if not math.isfinite(scale):
        raise ValueError(
            f"{who}: streamline_diffusion_scale is {scale}, which is not finite. It is the SUPG strength c: 0 turns "
            "streamline diffusion off, and 1 is the canonical value."
        )
    if scale < 0.0:
        raise ValueError(
            f"{who}: streamline_diffusion_scale is {scale}, below 0. It is the SUPG strength c: 0 turns streamline "
            "diffusion off, and 1 is the canonical value."
        )
    return scale


def why_the_scale_changes_the_equation(scale: float) -> str | None:
    """A scale above 1 adds more diffusion along the flow than the canonical term of the scheme."""
    return "its streamline_diffusion_scale is above 1" if scale > 1.0 else None


def refuse_a_scale_the_inner_solver_drops(scale: float, use_newton: Any) -> None:
    """Refuse a positive scale on an HJB whose inner solver is Picard, read with the solve's own truth test.

    The streamline-diffusion block enters only the Newton Jacobian, so under Picard the HJB would carry no ``S``
    while its FP partner does.
    """
    if scale > 0.0 and not use_newton:
        raise ValueError(
            "MeshlessGalerkinHJBSolver: streamline_diffusion_scale > 0 requires use_newton=True. "
            "Streamline diffusion enters only the Newton Jacobian; with Picard the HJB block "
            "omits S and the Type-A duality A_FP = A_HJB^T is lost."
        )


def pair_mismatch(hjb: Any, fp: Any) -> str | None:
    """How the two halves of a meshless Galerkin pair differ in what they built, or None.

    None also when either half is not an instance of the family's own HJB or FP class: a pair from two families
    shares none of these keys. Each difference names the constructor key that sets it.
    """
    from mfgarchon.alg.numerical.meshless_galerkin.fp_solver import MeshlessGalerkinFPSolver
    from mfgarchon.alg.numerical.meshless_galerkin.hjb_solver import MeshlessGalerkinHJBSolver

    if not (isinstance(hjb, MeshlessGalerkinHJBSolver) and isinstance(fp, MeshlessGalerkinFPSolver)):
        return None
    return _difference(hjb, fp)


def _difference(hjb: MeshlessGalerkinHJBSolver, fp: MeshlessGalerkinFPSolver) -> str | None:
    # Both halves build theirs with discretization_from_cloud; the weak-form base types it as its own base class.
    h = cast("MeshlessGalerkinDiscretization", hjb._disc)
    f = cast("MeshlessGalerkinDiscretization", fp._disc)
    found: list[str] = []
    same_nodes = hjb.dof_points.shape == fp.dof_points.shape and np.array_equal(hjb.dof_points, fp.dof_points)
    if not same_nodes:
        found.append("collocation_points: the two halves hold different nodes")
    if h.rho != f.rho:
        found.append(f"delta: the support radius is {h.rho} on the HJB and {f.rho} on the FP")
    if not np.array_equal(h.basis_exponents, f.basis_exponents):
        found.append(f"degree: the MLS basis degree is {h.degree} on the HJB and {f.degree} on the FP")
    if hjb._n_gauss != fp._n_gauss:
        found.append(f"n_gauss: {hjb._n_gauss} on the HJB and {fp._n_gauss} on the FP")
    elif same_nodes and not _same_quadrature(h, f):
        # Equal nodes and n_gauss build the same background quadrature; only the domain predicate then clips it.
        found.append(
            "domain: the two halves integrate over different quadrature points (their domain predicates keep "
            f"{h.quadrature_points.shape[0]} and {f.quadrature_points.shape[0]} points)"
        )
    if (not hjb._is_pure_neumann() or not fp._is_pure_neumann()) and hjb._nitsche_penalty != fp._nitsche_penalty:
        found.append(
            f"nitsche_penalty: {hjb._nitsche_penalty} on the HJB and {fp._nitsche_penalty} on the FP, and the wall "
            "of the HJB or the FP is not pure Neumann"
        )
    if hjb._sd_scale != fp._sd_scale:
        found.append(f"streamline_diffusion_scale: {hjb._sd_scale} on the HJB and {fp._sd_scale} on the FP")
    return "; ".join(found) if found else None


def _same_quadrature(h: Any, f: Any) -> bool:
    return (
        h.quadrature_points.shape == f.quadrature_points.shape
        and np.array_equal(h.quadrature_points, f.quadrature_points)
        and np.array_equal(h.quadrature_weights, f.quadrature_weights)
    )


def refuse_a_pair_a_coupled_solve_does_not_accept(hjb: Any, fp: Any, context: str) -> None:
    """Refuse a meshless Galerkin pair whose halves built different operators (`pair_mismatch`)."""
    mismatch = pair_mismatch(hjb, fp)
    if mismatch is not None:
        raise ValueError(
            f"{context}: the meshless Galerkin HJB and FP halves were built differently -- {mismatch}. Their "
            "operators then differ from the transpose pair a coupled solve is built on (#3080 measures each key on "
            "a line). Build both halves with the same values; create_paired_solvers threads a key given in one "
            "config to the other."
        )
