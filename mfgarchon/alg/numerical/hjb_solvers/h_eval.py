"""The Hamiltonian's value and gradient over a batch of points, and the implicit HJB residual and Newton matrix built
from them.

``H`` and ``∂H/∂p`` are the Hamiltonian's own ``evaluate_H`` and ``evaluate_dp``. HJB-FDM, HJB-GFDM and the
semi-Lagrangian solver call them here; the weak forms build the state themselves. The callers keep their own reshapes
and signs (``α* = -∂H/∂p``) and their own discrete gradient and Laplacian.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.core.hamiltonian import HEvalState, checked_control, checked_value
from mfgarchon.utils.numerical.volatility import diffusion_from_volatility


def _diffusion_coeff(volatility: float | NDArray) -> float | NDArray:
    """The diffusion ``D = σ²/2``: a number for a scalar volatility, and one value per node for an array, which is
    read as an isotropic field.
    """
    if np.ndim(volatility) == 0:
        return diffusion_from_volatility(volatility)
    return diffusion_from_volatility(volatility, kind="field")


if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from scipy.sparse import spmatrix

    from mfgarchon.core.hamiltonian import HamiltonianBase


def eval_H_batch(
    H_class: HamiltonianBase,
    x: NDArray | tuple[Any, ...],
    m: float | NDArray,
    p: NDArray,
    t: float,
    cross_density: NDArray | None = None,
) -> NDArray:
    """``H(t, x, p, m)`` over a batch of points, by the Hamiltonian's ``evaluate_H``. ``cross_density`` is every
    population's density at these points, one row each, or None for one population. A return that is not one value per
    row of ``p`` is refused, so that one number is not broadcast over the field.
    """
    return checked_value(
        H_class.evaluate_H(HEvalState(x=x, p=p, m=m, t=t, cross_density=cross_density)),
        m,
        reader="eval_H_batch",
        source=H_class,
        p=p,
        method="evaluate_H",
        points=np.shape(p)[:-1],
    )


def eval_dH_dp_batch(
    H_class: HamiltonianBase,
    x: NDArray,
    m: NDArray,
    p: NDArray,
    t: float,
    cross_density: NDArray | None = None,
) -> NDArray:
    """``∂H/∂p(t, x, p, m)`` over a batch of points, by the Hamiltonian's ``evaluate_dp``. The optimal control is its
    negative, ``α* = -∂H/∂p``, and a caller that wants the control negates it. ``cross_density`` is as in
    `eval_H_batch`.
    """
    return H_class.evaluate_dp(HEvalState(x=x, p=p, m=m, t=t, cross_density=cross_density))


def assemble_hjb_residual(
    *,
    H_class: HamiltonianBase,
    x: NDArray,
    m: NDArray,
    p: NDArray,
    lap_u: NDArray,
    volatility: float | NDArray,
    t: float,
    u_t: NDArray,
    additive_source: NDArray | None = None,
) -> NDArray:
    r"""The residual of the implicit backward Euler step: ``-u_t + H + additive_source - D Δu``, with ``D = σ²/2``.

    The caller supplies its own discrete gradient ``p``, Laplacian ``lap_u`` and time difference
    ``u_t = (u^{n+1} - u^n)/dt``.

    **The sign of** ``additive_source`` **is opposite to that of the solvers'** ``source_term``, which enters as
    ``(u - u_next)/dt + H - S``: a caller that holds such an ``S`` passes ``-S`` here.

    ``volatility`` is a scalar, or an array with one value per node, for which ``D`` multiplies ``lap_u`` node by
    node.
    """
    H = eval_H_batch(H_class, x, m, p, t)
    if additive_source is not None:
        H = H + additive_source
    return -u_t + H - _diffusion_coeff(volatility) * lap_u


def assemble_hjb_jacobian_diag(
    *,
    H_class: HamiltonianBase,
    x: NDArray,
    m: NDArray,
    p: NDArray,
    volatility: float | NDArray,
    t: float,
    dt: float,
    D_grad: Sequence[Any],
    D_lap: spmatrix,
) -> spmatrix:
    r"""The Newton matrix of `assemble_hjb_residual`: ``I/dt + Σ_d diag(∂H/∂p_d) D_grad[d] - D D_lap``, with
    ``D = σ²/2``.

    ``D_grad`` (one first-derivative matrix per dimension) and ``D_lap`` are the caller's discrete operators.

    ``volatility`` is a scalar, or an array with one value per node. An array scales the rows of ``D_lap``, which
    takes ``diags(D) @ D_lap``: ``D * D_lap`` does not scale the rows of a sparse matrix.
    """
    from scipy.sparse import diags, eye

    dH_dp = checked_control(
        eval_dH_dp_batch(H_class, x, m, p, t),
        p,
        reader="assemble_hjb_jacobian_diag",
        source=H_class,
        m=m,
        method="evaluate_dp",
    )
    n = D_lap.shape[0]
    jacobian = (1.0 / dt) * eye(n, format="csr")
    for dim in range(dH_dp.shape[1]):
        jacobian = jacobian + diags(dH_dp[:, dim], format="csr") @ D_grad[dim]
    D = _diffusion_coeff(volatility)
    if np.ndim(volatility) == 0:
        return jacobian - D * D_lap
    return jacobian - diags(D, format="csr") @ D_lap
