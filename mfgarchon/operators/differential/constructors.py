"""
Who builds a discretisation's differential operators (#3128): one constructor per kind.

``laplacian_operator``, ``gradient_operator``, ``divergence_operator`` and ``advection_operator`` take the geometry the
field lives on and read its spacing, shape and periodic axes, so a caller cannot state them a second time. A
`CartesianGrid` with uniform spacing gets the finite-difference operator; every other geometry is refused by name when the
operator is built.

``bc`` is required and the geometry's own condition is not a default: a caller that wants it passes
``geometry.get_boundary_conditions()``. The condition is bound to the geometry, which refuses one that names a face of a
periodic axis. ``None`` is the statement that no face is governed, so it is accepted only where every axis wraps.

Example:
    >>> from mfgarchon.operators import laplacian_operator
    >>> L = laplacian_operator(grid, bc=grid.get_boundary_conditions())
    >>> Lu = L(u)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from mfgarchon.geometry.base import CartesianGrid, GraphGeometry, UnstructuredMesh
from mfgarchon.geometry.boundary.conditions import bound_to
from mfgarchon.geometry.protocols.topology import periodic_axes
from mfgarchon.operators.differential.advection import AdvectionOperator
from mfgarchon.operators.differential.divergence import DivergenceOperator
from mfgarchon.operators.differential.gradient import PartialDerivOperator
from mfgarchon.operators.differential.laplacian import LaplacianOperator

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mfgarchon.geometry.base import Geometry
    from mfgarchon.geometry.boundary import BoundaryConditions


def require_uniform_grid(geometry: Any, consumer: str) -> CartesianGrid:
    """``geometry`` when it is a `CartesianGrid` with uniform spacing, else a refusal that names it and ``consumer``."""
    name = type(geometry).__name__
    if not isinstance(geometry, CartesianGrid):
        if isinstance(geometry, UnstructuredMesh):
            instead = "The FEM solvers assemble their own operators on a mesh."
        elif isinstance(geometry, GraphGeometry):
            instead = "A graph's Laplacian is geometry.get_graph_laplacian()."
        else:
            instead = "A geometry without a grid of nodes has no finite differences."
        raise TypeError(f"{consumer} needs a CartesianGrid with uniform spacing, and got a {name}. {instead}")
    spreads = {axis: _gap_spread(np.asarray(nodes)) for axis, nodes in enumerate(geometry.coordinates)}
    graded = {axis: spread for axis, spread in spreads.items() if spread}
    if graded:
        by = ", ".join(f"{spread:.2g} on axis {axis}" for axis, spread in graded.items())
        raise ValueError(
            f"{consumer} needs a CartesianGrid with uniform spacing, and the nodes of this {name} are graded on axes "
            f"{list(graded)}: the gaps between them differ, as a fraction of the largest, by {by}. If the axis is meant "
            f"to be even, build its nodes with np.linspace and do not round them."
        )
    return geometry


def _gap_spread(nodes: NDArray) -> float:
    """How far the gaps between ``nodes`` differ, as a fraction of the largest; 0 where that is the nodes' own rounding."""
    gaps = np.diff(nodes)
    if gaps.size < 2:
        return 0.0
    eps = float(np.finfo(nodes.dtype if np.issubdtype(nodes.dtype, np.floating) else float).eps)
    rounding = 8 * eps * float(np.max(np.abs(nodes)))
    spread, largest = float(np.ptp(gaps)), float(np.max(gaps))
    return 0.0 if spread <= 1e-9 * largest + rounding else spread / largest


def _on_grid(geometry: Any, bc: BoundaryConditions | None, consumer: str) -> dict[str, Any]:
    """What every finite-difference operator is told about its grid, from the geometry and the condition on it."""
    grid = require_uniform_grid(geometry, consumer)
    shape = tuple(grid.get_grid_shape())
    periods = periodic_axes(grid)
    if bc is None and len(periods) < len(shape):
        walled = [axis for axis in range(len(shape)) if axis not in periods]
        raise ValueError(
            f"{consumer} got bc=None, but axes {walled} of this {type(grid).__name__} are not periodic, so no condition "
            f"governs their faces. Pass one; the grid's own is geometry.get_boundary_conditions()."
        )
    return {
        "spacings": list(grid.get_grid_spacing()),
        "field_shape": shape,
        "bc": bound_to(bc, grid),
        "periods": periods,
    }


def laplacian_operator(
    geometry: Geometry,
    *,
    bc: BoundaryConditions | None,
    time: float | None = None,
    mass_conservative: bool = False,
) -> LaplacianOperator:
    """The Laplacian on ``geometry`` under ``bc``. The other arguments are `LaplacianOperator`'s."""
    return LaplacianOperator(
        **_on_grid(geometry, bc, "laplacian_operator"), time=time, mass_conservative=mass_conservative
    )


def gradient_operator(
    geometry: Geometry,
    *,
    bc: BoundaryConditions | None,
    time: float | None = None,
    scheme: Literal["central", "upwind", "backward", "forward", "one_sided", "weno5"] = "central",
) -> tuple[PartialDerivOperator, ...]:
    """The partial derivatives on ``geometry`` under ``bc``, one operator per axis. ``scheme`` and ``time`` are
    `PartialDerivOperator`'s."""
    on_grid = _on_grid(geometry, bc, "gradient_operator")
    return tuple(
        PartialDerivOperator(direction=axis, scheme=scheme, time=time, **on_grid)
        for axis in range(len(on_grid["field_shape"]))
    )


def divergence_operator(
    geometry: Geometry, *, bc: BoundaryConditions | None, time: float | None = None
) -> DivergenceOperator:
    """The divergence on ``geometry`` of a vector field, shape (dimension, *grid shape), under ``bc``."""
    return DivergenceOperator(**_on_grid(geometry, bc, "divergence_operator"), time=time)


def advection_operator(
    geometry: Geometry,
    velocity_field: NDArray,
    *,
    bc: BoundaryConditions | None,
    time: float | None = None,
    scheme: Literal["upwind", "centered"] = "upwind",
    form: Literal["gradient", "divergence"] = "divergence",
    mass_conservative: bool = False,
) -> AdvectionOperator:
    """Transport on ``geometry`` by ``velocity_field``, shape (dimension, *grid shape), under ``bc``. The other
    arguments are `AdvectionOperator`'s."""
    return AdvectionOperator(
        velocity_field=velocity_field,
        scheme=scheme,
        form=form,
        time=time,
        mass_conservative=mass_conservative,
        **_on_grid(geometry, bc, "advection_operator"),
    )
