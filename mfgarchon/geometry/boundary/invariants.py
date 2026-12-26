"""What each boundary condition asserts about a solved field, as a number.

A solver declaring a ``BCType`` is making a claim. This module is the one place that says what
the claim MEANS operationally, so the claim can be measured instead of trusted -- and so the
measurement is the same one wherever it is taken.

It lives in the library rather than in ``tests/`` because tests are not the only consumer:
``scripts/capability_matrix.py`` drives the public solve surface and reads these.

Two kinds of residual:

- **Exact** -- zero in exact arithmetic at every resolution, so an absolute tolerance is right.
  A periodic seam (the two entries are one physical point) and a Dirichlet wall value (it is
  pinned) are of this kind.
- **Convergent** -- zero only in the limit, so only a trend may be asserted. Mass under a no-flux wall and a discrete
  normal derivative are of this kind: the schemes here do not claim conservation by construction, and an absolute
  tolerance on them measures the grid rather than the solver.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mfgarchon.geometry.boundary.types import BCType

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["RESIDUAL_IS_EXACT", "bc_residual", "mass_drift", "seam"]

#: Whether ``bc_residual`` for this type is zero in exact arithmetic (absolute tolerance is
#: valid) or only in the limit (only a convergence trend may be asserted). A type absent here
#: has no residual defined yet -- ``bc_residual`` raises rather than inventing one.
RESIDUAL_IS_EXACT: dict[BCType, bool] = {
    BCType.DIRICHLET: True,
    BCType.NEUMANN: False,
    BCType.NO_FLUX: False,
}


def seam(field: NDArray[np.floating]) -> float:
    """``max |field[..., 0] - field[..., -1]``, the periodic identity residual.

    On an endpoint-inclusive grid the first and last entries along an axis are the same physical
    point, so this is zero for any field that respects the identification -- at every resolution,
    which is what makes an absolute tolerance valid here.
    """
    arr = np.asarray(field)
    if arr.ndim == 1:
        arr = arr[None, :]
    return float(np.abs(arr[:, 0] - arr[:, -1]).max())


def mass_drift(field: NDArray[np.floating], x: NDArray[np.floating] | Any) -> float:
    """Relative change in total mass between the first and last time row.

    ``x`` is a grid, whose own quadrature weights give the mass in any dimension, or the coordinates of a 1-D axis,
    uniform or not, integrated by ``np.trapezoid``. An n-D field with 1-D axis coordinates is refused by name: that pair
    has no measure.

    On an endpoint-inclusive periodic axis the trapezoid equals the rectangle rule over the N-1 distinct nodes exactly
    WHEN THE SEAM IS CLOSED (:func:`seam`), because two half-weights sum to one full weight only when they weight one
    value. On a walled axis the two end nodes carry half a cell each, and ``sum(m)*dx`` over-counts them by
    ``dx*(m[0]+m[-1])/2``.

    So for a scheme that conserves ``sum(m)*dx`` instead, on a uniform grid, this returns exactly
    ``|(1-s_last)/(1-s_first) - 1|`` with ``s = dx*(m[0]+m[-1])/2 / (sum(m)*dx)``: the change in the endpoint share, and
    not a loss of mass. Whether a scheme does is read from ``M.sum(axis=1)*dx`` at the first and last rows, not from its
    name.

    A state concentrated on an end node is not resolved there, and no quadrature on this grid has a defensible answer for
    it. Compare ``s`` of the FIRST and LAST time rows before trusting the single number; where it moves, report the state
    instead.
    """
    arr = np.asarray(field)
    if arr.ndim == 1:
        raise ValueError("mass_drift needs a (time, space) field; a single row has no drift")

    # `x` may be the coordinates of a 1-D axis, or a GRID. The grid path is the one owner of the measure
    # (`TensorProductGrid.quadrature_weights`) and is what makes this work in n-D; on an axis `np.trapezoid` computes
    # the same weights. Passing a grid is the form to prefer: an n-D field has no single `x` to hand over.
    integrate = getattr(x, "integrate", None)
    if callable(integrate):
        totals = np.asarray(integrate(arr), dtype=float)
    else:
        if arr.ndim > 2:
            raise ValueError(
                f"mass_drift got a {arr.ndim - 1}-D spatial field with axis coordinates; pass the "
                f"grid instead so the measure has one owner (grid.integrate handles n-D)"
            )
        totals = np.array([float(np.trapezoid(arr[0], x)), float(np.trapezoid(arr[-1], x))])

    initial = float(totals[0])
    if not np.isfinite(initial) or initial == 0.0:
        raise ValueError(f"initial mass is {initial!r}; the relative drift would be undefined or meaningless")
    return abs(float(totals[-1]) / initial - 1.0)


def bc_residual(
    field: NDArray[np.floating],
    bc_type: BCType,
    x: NDArray[np.floating],
    kind: Literal["HJB", "FP"],
) -> float:
    """How far ``field`` is from what ``bc_type`` asserts. Zero when the BC is honoured.

    ``kind`` selects the invariant, because the same wall means different things to the two
    equations: a no-flux wall is a statement about mass for the FP side and about the normal
    derivative of the value function for the HJB side.

    Raises:
        KeyError: for a BC type with no residual defined. Returning 0.0 for an unknown type would
            certify it, which is the failure this module exists to make impossible.
    """
    if bc_type not in RESIDUAL_IS_EXACT:
        raise KeyError(
            f"no boundary residual is defined for {bc_type.name}; add one to "
            f"{__name__}.RESIDUAL_IS_EXACT rather than treating the type as satisfied"
        )

    arr = np.asarray(field)
    arr = arr[None, :] if arr.ndim == 1 else arr

    if bc_type is BCType.DIRICHLET:
        # Homogeneous case: the wall is pinned to zero. HJB reports u at t=0, FP the final density.
        row = arr[0] if kind == "HJB" else arr[-1]
        return float(max(abs(row[0]), abs(row[-1])))
    if kind == "FP":
        return mass_drift(arr, x)  # no flux crosses the wall, so mass is conserved
    dx = float(x[1] - x[0])  # HJB: the one-sided normal derivative vanishes at each wall
    return float(max(abs(arr[0, 1] - arr[0, 0]), abs(arr[0, -1] - arr[0, -2])) / dx)
