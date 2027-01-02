"""One owner for the implicit (theta-scheme) diffusion step at a Neumann wall.

On an endpoint-inclusive grid the wall lies on the end node and that node owns h/2, so the mass is the trapezoid
integral, with weights ``w = (1/2, 1, ..., 1, 1/2)``, and not the uniform sum. Each of the two walls conserves one of
them exactly, and neither conserves both:

- ``half_wall``: the wall row carries half the interior coefficient. It conserves ``sum(m)``, and is first order at the
  wall.
- ``mirror``: the ghost-point reflection ``u_{-1} = u_1``, the full ``2*theta*alpha``. It conserves the trapezoid
  integral, and is second order at the wall.

So ``mirror`` is the wall of this grid, and every caller names it. ``half_wall`` has no caller. It stays so that
`tests/unit/test_utils/test_neumann_cn_wall_2237.py` can show that each wall conserves its own measure and not the
other.

This holds for this module's callers and not for the library: `geometry.boundary`'s `ZeroGradientCalculator` on a
node-centred grid is the half wall.

A caller that measures mass as ``sum(M) * cell_volume`` sees a drift under ``mirror`` that is the rectangle rule's and
not the solver's. `utils.numerical.flux_diagnostics.compute_mass_conservation_error` measures it on the grid's weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.linalg import solve_banded

if TYPE_CHECKING:
    from numpy.typing import NDArray

from mfgarchon.utils.numerical.volatility import diffusion_from_volatility

__all__ = [
    "NeumannCNStencil",
    "WallTreatment",
    "cn_alpha",
    "neumann_cn_step",
    "neumann_cn_stencil",
    "wall_factor",
]

WallTreatment = Literal["half_wall", "mirror"]

_WALL_FACTOR: dict[str, float] = {"half_wall": 1.0, "mirror": 2.0}


def wall_factor(treatment: WallTreatment) -> float:
    """How many interior coefficients the wall row carries: 1.0 for ``half_wall``, 2.0 for ``mirror``.

    The whole difference between the two treatments is this number, so it has one definition.
    """
    factor = _WALL_FACTOR.get(treatment)
    if factor is None:
        raise ValueError(
            f"treatment must be one of {sorted(_WALL_FACTOR)}, got {treatment!r}. The two are not "
            f"interchangeable and neither is a safe default: 'half_wall' conserves sum(m) and is "
            f"first order at the wall; 'mirror' conserves the trapezoid integral -- the mass on an "
            f"endpoint-inclusive grid, per #2145 -- and is second order."
        )
    return factor


@dataclass(frozen=True)
class NeumannCNStencil:
    """Every coefficient of the theta-scheme at a zero-flux wall, derived in one place.

    ``implicit`` names the operator on ``u^{n+1}``, ``explicit`` the one on ``u^n``:

        (implicit) u^{n+1} = (explicit) u^n
    """

    alpha: float
    theta: float
    factor: float
    """1.0 for ``half_wall`` (wall row at half the interior coefficient), 2.0 for ``mirror``."""

    implicit_main: float
    implicit_off: float
    implicit_wall_main: float
    implicit_wall_off: float
    explicit_main: float
    explicit_off: float
    explicit_wall_main: float
    explicit_wall_off: float


def cn_alpha(dt: float, volatility: float, dx: float) -> float:
    """The diffusion number ``alpha = D dt / dx^2``, with ``D = sigma^2 / 2``."""
    return diffusion_from_volatility(volatility) * dt / dx**2


def neumann_cn_stencil(
    alpha: float,
    *,
    treatment: WallTreatment,
    theta: float = 0.5,
) -> NeumannCNStencil:
    """Derive the stencil for one theta-step at the diffusion number ``alpha`` (see `cn_alpha`).

    ``treatment`` selects the wall row and nothing else; the interior is identical either way. It is required, since
    neither wall is a safe default: the module docstring says what each one conserves.
    """
    factor = wall_factor(treatment)
    implicit_off = -theta * alpha
    explicit_off = (1.0 - theta) * alpha
    return NeumannCNStencil(
        alpha=alpha,
        theta=theta,
        factor=factor,
        implicit_main=1.0 + 2.0 * theta * alpha,
        implicit_off=implicit_off,
        implicit_wall_main=1.0 + factor * theta * alpha,
        implicit_wall_off=factor * implicit_off,
        explicit_main=1.0 - 2.0 * explicit_off,
        explicit_off=explicit_off,
        explicit_wall_main=1.0 - factor * explicit_off,
        explicit_wall_off=factor * explicit_off,
    )


def neumann_cn_step(
    u: NDArray[np.floating],
    dt: float,
    volatility: float,
    dx: float,
    *,
    treatment: WallTreatment,
    theta: float = 0.5,
) -> NDArray[np.floating]:
    """One theta-step of diffusion on ``[0, L]`` with a zero-flux wall at each end, for ``u`` of shape (n,), or for each
    column of (n, k).

    Solves ``(I - theta*alpha*L) u^{n+1} = (I + (1-theta)*alpha*L) u^n`` with
    ``alpha = D dt / dx^2`` and ``D = sigma^2 / 2`` taken from the single owner of that conversion.

    ``treatment`` selects the wall row and nothing else; the interior is identical either way, and it has no default
    -- see `neumann_cn_stencil`. What each conserves, and its order at the wall, is in the module docstring.
    """
    values = np.asarray(u, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError(f"neumann_cn_step: need at least 2 nodes, a wall at each end; got {n}.")

    st = neumann_cn_stencil(cn_alpha(dt, volatility, dx), treatment=treatment, theta=theta)

    # In both, the first and the last row are the walls', and the only place `treatment` acts.
    ab = np.zeros((3, n))
    ab[0, 1:] = st.implicit_off
    ab[1, :] = st.implicit_main
    ab[2, :-1] = st.implicit_off
    ab[1, 0] = ab[1, -1] = st.implicit_wall_main
    ab[0, 1] = ab[2, -2] = st.implicit_wall_off

    # A value that is not finite goes through: the solver refuses it after the step, and names the step
    with np.errstate(invalid="ignore"):
        rhs = st.explicit_main * values
        rhs[1:-1] += st.explicit_off * (values[:-2] + values[2:])
        rhs[0] = st.explicit_wall_main * values[0] + st.explicit_wall_off * values[1]
        rhs[-1] = st.explicit_wall_main * values[-1] + st.explicit_wall_off * values[-2]
    return solve_banded((1, 1), ab, rhs, check_finite=False)
