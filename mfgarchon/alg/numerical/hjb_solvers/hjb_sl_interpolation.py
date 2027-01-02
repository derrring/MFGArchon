"""
Which interpolant of the value function the semi-Lagrangian HJB steps read at a foot.

`sl_backend` names it for a method:
- 1D: linear, or the monotone cubic Hermite interpolant (PCHIP) for "cubic", which is C¹ and not a C² spline
- nD: ``scipy.interpolate.RegularGridInterpolator``'s (linear, slinear, nearest, cubic, quintic)
"""

from __future__ import annotations

# The methods each dimension implements:
#
#   1D  `sl_backend` recognises "linear" and "cubic", and answers linear for any other name.
#   nD  RegularGridInterpolator takes the name, and raises on an axis with too few points.
#
# A caller asks `honoured_methods` first, so that no name is accepted and replaced.
HONOURED_METHODS_1D = frozenset({"linear", "cubic"})
HONOURED_METHODS_ND = frozenset({"linear", "slinear", "nearest", "cubic", "quintic"})

# The fewest points per axis at which each method is what it names.
#
#   nD: RegularGridInterpolator raises below these, with ``bounds_error=False, fill_value=None`` (`carried_value`).
#   1D: PCHIP does not raise on 2 points: it returns the linear value, so "cubic" needs 3.
MIN_POINTS_PER_AXIS_ND = {"linear": 1, "slinear": 2, "nearest": 1, "cubic": 4, "quintic": 6}
MIN_POINTS_PER_AXIS_1D = {"linear": 2, "cubic": 3}


def sl_backend(method: str, dimension: int, *, monotone_required: bool) -> str:
    """The interpolant ``method`` means at ``dimension``.

    ``monotone_required``: the caller's scheme needs an interpolant that keeps the data's monotonicity, as
    ``diffusion_method='stochastic'`` does. Then, in nD, "cubic" and "quintic" are PCHIP and every other method is
    linear.

    In 1D "cubic" is always PCHIP, since a cubic spline overshoots at a steep front and the solve can blow up on it, and
    every other method is linear.

    Returns ``"linear"``, ``"pchip"``, or a ``RegularGridInterpolator`` method name. It names the interpolant and
    not what happens outside the grid: `carried_value` folds a foot into the domain first.
    """
    if dimension == 1:
        return "pchip" if method == "cubic" else "linear"
    if monotone_required:
        # "nearest" and "slinear" become linear here, which the caller has to disclose
        return "pchip" if method in ("cubic", "quintic") else "linear"
    return method


def honoured_methods(dimension: int) -> frozenset[str]:
    """The interpolation methods this module honours at ``dimension``."""
    return HONOURED_METHODS_1D if dimension == 1 else HONOURED_METHODS_ND


def min_points_per_axis(method: str, dimension: int) -> int:
    """Smallest per-axis point count at which ``method`` is honoured at ``dimension``."""
    table = MIN_POINTS_PER_AXIS_1D if dimension == 1 else MIN_POINTS_PER_AXIS_ND
    return table.get(method, 1)
