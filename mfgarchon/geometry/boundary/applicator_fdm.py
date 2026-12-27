"""
Ghost cells and wall values of a boundary condition, for finite differences on a grid whose walls are grid nodes.

- `pad_array_with_ghosts`: one padded copy of an array. The finite-difference operators use it.
- `PreallocatedGhostBuffer`: the same ghosts in a buffer that is kept between calls, and the high-order fill of
  HJB-WENO.
- `FDMApplicator`: `pad_array_with_ghosts`, with one ghost layer, behind the applicators' common interface, and the
  values a condition prescribes on the wall nodes.
- `GhostBuffer`: ghosts from a topology and a calculator. On this grid most differ from those above (see its docstring).

A condition is the same type on every face, or one segment per face. A periodic axis is declared on the grid, not by a
condition, and is wrapped.

Ghost cell formulas
-------------------
`TensorProductGrid` puts x_0 on the wall, h = span/(N-1). Ghost layer k (k = 0 nearest) sits (k+1) h outside the wall
node u_b, and its mirror u_m the same distance inside. One formula serves the four derivative conditions
(`_write_wall_ghosts`):

Robin (alpha*u + beta*du/dn = g, du/dn outward), by the central difference about the wall node:
    beta * (u_g - u_m) / (2 (k+1) h) = g - alpha*u_b
    => u_g = u_m + 2 (k+1) h (g - alpha*u_b) / beta
Neumann (du/dn = g), no-flux and reflecting (g = 0): alpha = 0, beta = 1.

Dirichlet (u = g at the wall), and Robin with beta = 0, which is Dirichlet with g/alpha, take the odd reflection about
the wall node, u_g = 2*g - u_m.

`LaplacianOperator._matrix` writes the wall rows of Neumann, no-flux and Dirichlet without these ghosts, and they are
the rows that these ghosts give: change the two together.

The formulas of a grid whose wall lies half a cell outside the last node, u_g = u_b + h*g and u_g = 2*g - u_b, are not
consistent on this grid: with the first, the 3-point Laplacian's wall row is u''/2 at every h.

Corners
-------
The axes are filled in order, and a later axis reads the ghosts that an earlier one wrote. So a corner ghost holds the
last axis's value. A stencil along one axis does not read it; a cross derivative does. The geometry's
``corner_strategy`` is not read here for a ghost.

Example:
    >>> import numpy as np
    >>> from mfgarchon.geometry.boundary import no_flux_bc, pad_array_with_ghosts
    >>> pad_array_with_ghosts(np.array([1.0, 2.0, 3.0]), no_flux_bc(dimension=1), spacing=0.5)
    array([2., 1., 2., 3., 2.])
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from mfgarchon.utils.mfg_logging import get_logger

from .applicator_base import (
    BaseStructuredApplicator,
    BoundaryCalculator,
    BoundedTopology,
    DirichletCalculator,
    GridType,
    LinearExtrapolationCalculator,
    NeumannCalculator,
    QuadraticExtrapolationCalculator,
    RobinCalculator,
    Topology,
    ZeroFluxCalculator,
    ZeroGradientCalculator,
)
from .conditions import BoundaryConditions, _group_nodes, wrapped_axes
from .enforcement import enforce_dirichlet_value_nd, enforce_neumann_value_nd
from .ghost_cells import (
    GhostCellConfig,
    ghost_cell_linear_extrapolation,
    ghost_cell_quadratic_extrapolation,
)
from .periodic import periodic_layout
from .types import (
    BCSegment,
    BCType,
    BoundaryFace,
    PeriodicGridConvention,
    repeated_endpoint_count,
    segment_robin_coefficients,
    segment_value,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


class FDMApplicator(BaseStructuredApplicator):
    """
    A boundary condition on a grid of any dimension, for finite differences: ghosts by `apply`, wall values by
    `enforce_values`.

    Example:
        >>> import numpy as np
        >>> from mfgarchon.geometry.boundary import neumann_bc
        >>> applicator = FDMApplicator(dimension=1)
        >>> applicator.apply(np.array([1.0, 2.0, 3.0]), neumann_bc(dimension=1), grid_spacing=0.5)
        array([2., 1., 2., 3., 2.])
    """

    #: The types that both ghost paths, one condition for every face and one segment per face, have a branch for.
    _SUPPORTED_BC_TYPES: frozenset[BCType] = frozenset(
        {
            BCType.DIRICHLET,
            BCType.NEUMANN,
            BCType.ROBIN,
            BCType.REFLECTING,
            BCType.NO_FLUX,
            BCType.EXTRAPOLATION_LINEAR,
            BCType.EXTRAPOLATION_QUADRATIC,
        }
    )

    def __init__(
        self,
        dimension: int,
        grid_type: GridType | str = GridType.CELL_CENTERED,
    ):
        """
        Args:
            dimension: The number of space dimensions
            grid_type: A `GridType`, or a string: "vertex_centered" is ``VERTEX_CENTERED`` and any other is
                ``CELL_CENTERED``. It is kept for the ``grid_type`` property; `apply` and `enforce_values` do not read
                it, and take the walls to be nodes
        """
        if isinstance(grid_type, str):
            grid_type_enum = GridType.VERTEX_CENTERED if grid_type == "vertex_centered" else GridType.CELL_CENTERED
        else:
            grid_type_enum = grid_type

        super().__init__(dimension, grid_type_enum)
        self._config = GhostCellConfig(grid_type=grid_type_enum)

    @property
    def grid_type(self) -> GridType:
        """The `GridType` given."""
        return self._config.grid_type

    @property
    def grid_type_str(self) -> str:
        """The `GridType` as a string: "vertex_centered", or "cell_centered" for the other two."""
        return "vertex_centered" if self._config.is_vertex_centered else "cell_centered"

    def apply(
        self,
        field: NDArray[np.floating],
        boundary_conditions: BoundaryConditions,
        grid_spacing: float | tuple[float, ...] | None = None,
        domain_bounds: NDArray[np.floating] | None = None,
        time: float | None = None,
        geometry=None,  # SupportsRegionMarking | None
    ) -> NDArray[np.floating]:
        """
        The field padded with one layer of ghosts, in any dimension (`pad_array_with_ghosts`).

        Args:
            field: The values on the grid's nodes
            boundary_conditions: The condition
            grid_spacing: The grid spacing, a scalar or one value per axis
            domain_bounds: Gives the spacing when ``grid_spacing`` is not given: n - 1 intervals per axis over the
                field's n nodes, a grid with nodes on its walls
            time: The time at which a time-dependent condition is read
            geometry: The grid, needed when a segment names a region

        Returns:
            A new array, one node longer at each end of each axis
        """
        self._validate_bc_support(boundary_conditions)
        spacing = grid_spacing
        if spacing is None and domain_bounds is not None:
            bounds = np.atleast_2d(np.asarray(domain_bounds, dtype=float))
            spacing = tuple((hi - lo) / (n - 1) for (lo, hi), n in zip(bounds, np.shape(field), strict=True))
        return pad_array_with_ghosts(
            field, boundary_conditions, ghost_depth=1, time=time, geometry=geometry, spacing=spacing
        )

    def enforce_values(
        self,
        field: NDArray[np.floating],
        boundary_conditions: BoundaryConditions,
        spacing: tuple[float, ...] | NDArray[np.floating],
        time: float | None = None,
        geometry: Any = None,
    ) -> NDArray[np.floating]:
        """
        Write the values that the condition prescribes on the wall nodes into ``field``.

        `apply` returns ghosts, from which derivatives are taken. This sets the wall nodes themselves: a Dirichlet
        face to g, and a Neumann face to the value that gives the one-sided difference the slope g. A face of any
        other type is left as it is.

        Args:
            field: The values on the grid's nodes, shape (N1, ..., Nd). Changed in place
            boundary_conditions: The condition, a `BoundaryConditions`
            spacing: The grid spacing, one value per axis
            time: The time at which a time-dependent condition is read
            geometry: The grid the field lives on, on which a ``region``, ``sdf_region`` or ``region_name`` placement
                is read

        Returns:
            ``field``

        Example:
            >>> applicator = FDMApplicator(dimension=2)
            >>> U = applicator.enforce_values(U, bc, grid.spacing, time=0.5)
        """
        if not isinstance(boundary_conditions, BoundaryConditions):
            raise TypeError(
                f"enforce_values() requires BoundaryConditions, got {type(boundary_conditions).__name__}. "
                f"Legacy BC types should be converted first."
            )

        if isinstance(spacing, np.ndarray):
            spacing_tuple = tuple(spacing)
        else:
            spacing_tuple = spacing
        if len(spacing_tuple) != field.ndim:
            raise ValueError(
                f"spacing has {len(spacing_tuple)} entries for a {field.ndim}-D field; pass one per axis (#1936)."
            )

        from mfgarchon.geometry.boundary.types import BCType

        # One segment per face, from the face owner (`BoundaryConditions.segment_for_face`).
        def write(target: NDArray[np.floating], face: BoundaryFace, segment: Any) -> None:
            if segment.bc_type not in (BCType.DIRICHLET, BCType.NEUMANN):
                return  # imposed elsewhere (the ghosts); nothing is written here
            bc_value = segment_value(
                segment, t=time, time_keyword="time", x=None, where=f"FDM enforce_values on face {face.to_string()}"
            )
            if segment.bc_type == BCType.DIRICHLET:
                self._apply_dirichlet_enforcement(target, face.axis, face.side, bc_value)
            else:
                self._apply_neumann_enforcement(target, face.axis, face.side, bc_value, spacing_tuple[face.axis])

        corners = boundary_conditions.corner_nodes(field.shape, geometry)
        original = field.copy() if corners else None
        for face in boundary_conditions.box_faces(field.ndim, geometry):
            write(field, face, boundary_conditions.segment_for_face(face, geometry))
        # Where faces share a node, the owner's choice (`corner_nodes`): its segment written along its face, at the
        # node. A segment this applicator does not write leaves the node as it was before the faces were written.
        written = field.copy() if corners else None
        for face, segment, nodes in _group_nodes(corners):
            source = written.copy() if segment.bc_type in (BCType.DIRICHLET, BCType.NEUMANN) else original
            write(source, face, segment)
            field[nodes] = source[nodes]
        return field

    def _apply_dirichlet_enforcement(self, field: NDArray[np.floating], dim: int, side: str, value: float) -> None:
        """
        Set one face of ``field`` to ``value``, in place.

        Args:
            field: The array
            dim: The axis
            side: 'min' or 'max'
            value: The Dirichlet value
        """
        enforce_dirichlet_value_nd(field, dim, side, value)

    def _apply_neumann_enforcement(
        self, field: NDArray[np.floating], dim: int, side: str, grad_value: float, h: float
    ) -> None:
        """
        Set one face of ``field`` so that the first-order one-sided difference at the wall has outward slope
        ``grad_value``, in place.

        Args:
            field: The array
            dim: The axis
            side: 'min' or 'max'
            grad_value: The outward normal derivative
            h: The spacing of the axis
        """
        enforce_neumann_value_nd(field, dim, side, grad_value=grad_value, spacing=h, order=1)


def bc_to_topology_calculator(
    bc: BoundaryConditions,
    shape: tuple[int, ...],
    grid_type: GridType = GridType.CELL_CENTERED,
    use_zero_flux: bool = False,
    drift_velocity: float = 0.0,
    diffusion_coeff: float = 1.0,
) -> tuple[Topology, BoundaryCalculator]:
    """
    The topology and the calculator of a condition that is the same on every face, for `GhostBuffer`.

    Any other condition (`BoundaryConditions.uniform_segment` is None) is refused, and so is one bound to a grid with a
    periodic axis: this route has no periodic topology.

    Args:
        bc: The condition
        shape: The grid's shape, without ghosts
        grid_type: Handed to the calculator. It changes the Dirichlet, Robin and zero-flux formulas
        use_zero_flux: For NO_FLUX and REFLECTING: False takes `ZeroGradientCalculator`, du/dn = 0; True takes
            `ZeroFluxCalculator`, J.n = 0
        drift_velocity: For `ZeroFluxCalculator`, the drift along the axis
        diffusion_coeff: For `ZeroFluxCalculator`, D = σ²/2

    Returns:
        The pair (topology, calculator)

    Raises:
        NotImplementedError: For a condition whose ``uniform_segment`` is None, a type with no calculator, or a grid
            with a periodic axis

    Examples:
        >>> from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
        >>> bc = dirichlet_bc(0.0, dimension=2)
        >>> topology, calc = bc_to_topology_calculator(bc, shape=(100, 100))
        >>> type(calc).__name__
        'DirichletCalculator'

        >>> # Zero gradient (default for HJB)
        >>> bc = no_flux_bc(dimension=2)
        >>> topo, calc = bc_to_topology_calculator(bc, (100, 100))
        >>> type(calc).__name__
        'ZeroGradientCalculator'

        >>> # Zero flux (for FP mass conservation)
        >>> topo, calc = bc_to_topology_calculator(bc, (100, 100), use_zero_flux=True)
        >>> type(calc).__name__
        'ZeroFluxCalculator'
    """
    dimension = len(shape)

    def _get_no_flux_calculator() -> BoundaryCalculator:
        """The calculator for NO_FLUX, by ``use_zero_flux``."""
        if use_zero_flux:
            return ZeroFluxCalculator(drift_velocity, diffusion_coeff, grid_type)
        else:
            return ZeroGradientCalculator(grid_type)

    if not isinstance(bc, BoundaryConditions):
        raise TypeError(f"Unsupported BC type: {type(bc)}")
    wrapped = wrapped_axes(bc, dimension=dimension)
    if wrapped:
        raise NotImplementedError(
            f"bc_to_topology_calculator: the grid this BC is bound to declares axes {sorted(wrapped)} periodic, and "
            "this route has no periodic topology (#3125)."
        )

    seg = bc.uniform_segment
    if seg is None:
        raise NotImplementedError(
            "Mixed BCs not yet supported in Topology/Calculator architecture. "
            "Use PreallocatedGhostBuffer for mixed BCs."
        )
    bc_type = seg.bc_type

    if bc_type == BCType.DIRICHLET:
        value = segment_value(seg, t=None, x=None, where="the FDM calculator route (bc_to_topology_calculator)")
        return BoundedTopology(dimension, shape), DirichletCalculator(value, grid_type)
    elif bc_type == BCType.NEUMANN:
        flux = segment_value(seg, t=None, x=None, where="the FDM calculator route (bc_to_topology_calculator)")
        return BoundedTopology(dimension, shape), NeumannCalculator(flux, grid_type)
    elif bc_type == BCType.NO_FLUX:
        return BoundedTopology(dimension, shape), _get_no_flux_calculator()
    elif bc_type == BCType.ROBIN:
        where = "the FDM calculator route (bc_to_topology_calculator)"
        alpha, beta = segment_robin_coefficients(seg, where=where)
        rhs = segment_value(seg, t=None, x=None, where=where)
        return BoundedTopology(dimension, shape), RobinCalculator(alpha, beta, rhs, grid_type)
    elif bc_type == BCType.EXTRAPOLATION_LINEAR:
        return BoundedTopology(dimension, shape), LinearExtrapolationCalculator()
    elif bc_type == BCType.EXTRAPOLATION_QUADRATIC:
        return BoundedTopology(dimension, shape), QuadraticExtrapolationCalculator()
    elif bc_type == BCType.REFLECTING:
        return BoundedTopology(dimension, shape), _get_no_flux_calculator()
    else:
        _refuse_a_type_with_no_ghost(bc_type, "The FDM calculator route (bc_to_topology_calculator)")


def create_ghost_buffer_from_bc(
    bc: BoundaryConditions,
    shape: tuple[int, ...],
    dx: float | tuple[float, ...],
    ghost_depth: int = 1,
    grid_type: GridType = GridType.CELL_CENTERED,
    dtype: type = np.float64,
    use_zero_flux: bool = False,
    drift_velocity: float = 0.0,
    diffusion_coeff: float = 1.0,
) -> GhostBuffer:
    """
    A `GhostBuffer` for a condition that is the same on every face (`bc_to_topology_calculator`).

    Args:
        bc: The condition
        shape: The grid's shape, without ghosts
        dx: The grid spacing, a scalar or one value per axis
        ghost_depth: The number of ghost layers
        grid_type: Handed to the calculator. It changes the Dirichlet, Robin and zero-flux formulas
        dtype: The buffer's data type
        use_zero_flux: For NO_FLUX and REFLECTING: False takes `ZeroGradientCalculator`, du/dn = 0; True takes
            `ZeroFluxCalculator`, J.n = 0
        drift_velocity: For `ZeroFluxCalculator`, the drift along the axis
        diffusion_coeff: For `ZeroFluxCalculator`, D = σ²/2

    Returns:
        The buffer, with its interior at zero

    Raises:
        NotImplementedError: What `bc_to_topology_calculator` refuses

    Examples:
        >>> from mfgarchon.geometry.boundary import dirichlet_bc, no_flux_bc
        >>> # Default (zero gradient)
        >>> bc = dirichlet_bc(0.0, dimension=2)
        >>> buffer = create_ghost_buffer_from_bc(bc, shape=(100, 100), dx=0.01)

        >>> # Mass-conserving (zero total flux)
        >>> bc = no_flux_bc(dimension=2)
        >>> buffer = create_ghost_buffer_from_bc(
        ...     bc, shape=(100, 100), dx=0.01,
        ...     use_zero_flux=True, diffusion_coeff=0.5
        ... )
    """
    topology, calculator = bc_to_topology_calculator(
        bc, shape, grid_type, use_zero_flux, drift_velocity, diffusion_coeff
    )
    return GhostBuffer(topology, calculator, dx, ghost_depth, dtype)


class GhostBuffer:
    """
    A padded buffer whose ghosts come from a topology, the grid's shape, and a calculator, the formula of one
    condition.

    **Its ghosts are those of `pad_array_with_ghosts` for the extrapolation types only.** For any other condition that
    function mirrors the node beside the wall. A calculator does not read that node, whatever its ``grid_type``: it
    forms the first ghost from the wall node and the condition's value, or from the value alone. On a
    `TensorProductGrid`, whose walls are nodes, use `pad_array_with_ghosts` or `PreallocatedGhostBuffer` (#1919).

    Usage:
        >>> from mfgarchon.geometry.boundary.applicator_base import (
        ...     BoundedTopology, DirichletCalculator
        ... )
        >>> topology = BoundedTopology(dimension=2, shape=(100, 100))
        >>> calculator = DirichletCalculator(boundary_value=0.0)
        >>> buffer = GhostBuffer(topology, calculator, dx=0.1)

        >>> buffer.interior[:] = initial_condition
        >>> buffer.update()  # writes the ghosts in place
    """

    def __init__(
        self,
        topology: Topology,
        calculator: BoundaryCalculator,
        dx: float | tuple[float, ...],
        ghost_depth: int = 1,
        dtype: type = np.float64,
    ):
        """
        Args:
            topology: The grid's shape, a `BoundedTopology`. There is no periodic one: `PreallocatedGhostBuffer` fills
                a periodic axis
            calculator: The formula of the ghosts
            dx: The grid spacing, a scalar or one value per axis, handed to the calculator
            ghost_depth: The number of ghost layers
            dtype: The buffer's data type
        """

        self._topology = topology
        self._calculator = calculator
        self._ghost_depth = ghost_depth
        self._dtype = dtype

        if isinstance(dx, (int, float)):
            self._dx: tuple[float, ...] = tuple([float(dx)] * topology.dimension)
        else:
            self._dx = tuple(float(d) for d in dx)

        if dx is not None and len(self._dx) != topology.dimension:
            raise ValueError(
                f"Grid spacing dimension {len(self._dx)} must match topology dimension {topology.dimension}"
            )

        self._interior_shape = topology.shape
        self._dimension = topology.dimension
        self._padded_shape = tuple(s + 2 * ghost_depth for s in self._interior_shape)

        self._buffer = np.zeros(self._padded_shape, dtype=dtype)

        # A view, not a copy
        self._interior_slices = tuple(slice(ghost_depth, -ghost_depth) for _ in range(self._dimension))

    @property
    def topology(self) -> Topology:
        """The grid's topology."""
        return self._topology

    @property
    def calculator(self) -> BoundaryCalculator:
        """The calculator of the ghosts."""
        return self._calculator

    @property
    def padded(self) -> NDArray[np.floating]:
        """The whole buffer, with its ghosts."""
        return self._buffer

    @property
    def interior(self) -> NDArray[np.floating]:
        """The grid's nodes, a view into the buffer."""
        return self._buffer[self._interior_slices]

    @property
    def shape(self) -> tuple[int, ...]:
        """The grid's shape, without ghosts."""
        return self._interior_shape

    @property
    def padded_shape(self) -> tuple[int, ...]:
        """The buffer's shape, with ghosts."""
        return self._padded_shape

    @property
    def ghost_depth(self) -> int:
        """The number of ghost layers on each side."""
        return self._ghost_depth

    @property
    def dx(self) -> tuple[float, ...]:
        """The grid spacing of each axis."""
        return self._dx

    def update(self, **kwargs) -> None:
        """
        Write the ghosts from the interior's present values, in place.

        Args:
            **kwargs: Handed to the calculator's ``compute``. `ZeroFluxCalculator` reads ``drift_velocity``; a name that
                the calculator does not read is ignored
        """
        self._update_bounded(**kwargs)

    def _update_bounded(self, **kwargs) -> None:
        """Write both ghost slabs of each axis, in the order of the axes."""
        if self._calculator is None:
            raise RuntimeError("Calculator is None for bounded topology")

        d = self._dimension
        g = self._ghost_depth
        buf = self._buffer

        for axis in range(d):
            dx = self._dx[axis]

            lo_ghost = [slice(None)] * d
            lo_ghost[axis] = slice(0, g)
            lo_interior = [slice(None)] * d
            # Ghost layer k is formed from interior layer k, both counted from the wall. The ghost slice [0:g] runs from
            # the outermost layer in, so the interior slice runs backwards.
            lo_interior[axis] = slice(2 * g - 1, g - 1, -1)

            hi_ghost = [slice(None)] * d
            hi_ghost[axis] = slice(-g, None)
            hi_interior = [slice(None)] * d
            # Here the ghost slice runs from the wall out, and so does the interior slice, backwards from the wall.
            hi_interior[axis] = slice(-g - 1, -2 * g - 1, -1)

            # Views, not copies
            interior_lo = buf[tuple(lo_interior)]
            interior_hi = buf[tuple(hi_interior)]

            # An extrapolation needs the 2 or 3 layers nearest the wall, counted inward from it, and not the one layer
            # that a ghost layer is paired with.
            extra: dict = {}
            if self._calculator.__class__.__name__ in (
                "LinearExtrapolationCalculator",
                "QuadraticExtrapolationCalculator",
            ):
                n_pts = 3 if "Quadratic" in self._calculator.__class__.__name__ else 2
                if buf.shape[axis] - 2 * g < n_pts:
                    raise ValueError(
                        f"{self._calculator.__class__.__name__} needs {n_pts} interior cells along "
                        f"axis {axis} to build its one-sided stencil; this grid has "
                        f"{buf.shape[axis] - 2 * g}. Refuse rather than silently dropping to a "
                        f"lower order (#2059)."
                    )

                def _at(idx: int, ax: int = axis) -> object:
                    """One interior layer, with its axis kept at length 1, so that it broadcasts against
                    ``interior_value``, which keeps it too.
                    """
                    sl = [slice(None)] * d
                    sl[ax] = slice(idx, idx + 1) if idx != -1 else slice(idx, None)
                    return buf[tuple(sl)]

                extra["lo"] = {"second_interior_value": _at(g + 1)}
                extra["hi"] = {"second_interior_value": _at(-g - 2)}
                if n_pts == 3:
                    extra["lo"]["third_interior_value"] = _at(g + 2)
                    extra["hi"]["third_interior_value"] = _at(-g - 3)

                # The extrapolation is evaluated once, from the wall's own layers, and every ghost layer takes that
                # value, as in `pad_array_with_ghosts`. At two layers or more the ghosts are then constant and not a
                # continuation of the line or the parabola (#1966).
                interior_lo = _at(g)
                interior_hi = _at(-g - 1)

            ghost_lo = self._calculator.compute(
                interior_value=interior_lo,
                dx=dx,
                side="min",
                **extra.get("lo", {}),
                **kwargs,
            )
            ghost_hi = self._calculator.compute(
                interior_value=interior_hi,
                dx=dx,
                side="max",
                **extra.get("hi", {}),
                **kwargs,
            )

            buf[tuple(lo_ghost)] = ghost_lo
            buf[tuple(hi_ghost)] = ghost_hi

    def reset(self, fill_value: float = 0.0) -> None:
        """Set the whole buffer to ``fill_value``."""
        self._buffer.fill(fill_value)

    def copy_to_interior(self, data: NDArray[np.floating]) -> None:
        """Copy ``data`` into the interior."""
        self.interior[:] = data

    def __repr__(self) -> str:
        calc_str = repr(self._calculator) if self._calculator else "None"
        return (
            f"GhostBuffer(topology={self._topology!r}, calculator={calc_str}, "
            f"shape={self._interior_shape}, ghost_depth={self._ghost_depth})"
        )


if TYPE_CHECKING:
    from .applicator_base import BoundaryCalculator, Topology


def _periodic_ghost_slices(
    axis: int, side: str, d: int, g: int, convention: PeriodicGridConvention
) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Where a periodic ghost cell reads from.

    The two conventions differ by one node, and nothing in ``buf`` tells which one applies: it is a property of the
    grid (`PeriodicGridConvention`), so the argument has no default.

    Args:
        axis: The axis being filled
        side: ``"min"`` fills the low ghosts, ``"max"`` the high ones
        d: The number of dimensions of the padded buffer
        g: The number of ghost layers
        convention: Whether the last node repeats the first

    Returns:
        ``(ghost, source)``, both indexing the padded buffer, whose layout along ``axis`` is
        ``[ghost_lo (g) | interior (N) | ghost_hi (g)]``
    """
    ghost: list[slice] = [slice(None)] * d
    source: list[slice] = [slice(None)] * d
    # On an inclusive grid the shared endpoint is a duplicate and must be stepped over; on an
    # exclusive one every node is distinct and the wrap starts at the last one.
    skip = repeated_endpoint_count(convention)
    if side == "min":
        ghost[axis] = slice(0, g)
        source[axis] = slice(-2 * g - skip, -g - skip)
    else:
        ghost[axis] = slice(-g, None)
        source[axis] = slice(g + skip, 2 * g + skip)
    return tuple(ghost), tuple(source)


@functools.lru_cache(maxsize=256)
def _wall_layer_indices(axis: int, side: str, g: int) -> tuple[tuple, tuple[tuple[tuple, tuple], ...]]:
    """The wall node's index and each ghost layer's (ghost, mirror) indices along ``axis``.

    Cached, since an HJB-FDM solve pads its arrays at every residual, with the same few arguments.
    """
    head = (slice(None),) * axis
    wall = (*head, g if side == "min" else -(g + 1))
    if side == "min":
        layers = tuple(((*head, g - 1 - k), (*head, g + 1 + k)) for k in range(g))
    else:
        layers = tuple(((*head, -(g - k)), (*head, -(g + 2) - k)) for k in range(g))
    return wall, layers


_UNCONSTRAINED_WALL = (
    "Robin coefficients alpha = beta = 0 are singular: they do not constrain the solution, so no ghost value "
    "exists. This is the only degenerate case: beta = 0 alone is the Dirichlet condition u = value/alpha and is "
    "computed."
)


def _spacing_for_wall(dx: float | None, axis: int, side: str) -> float:
    """The spacing that a wall formula multiplies by, or a refusal when the caller did not give one."""
    if dx is None:
        raise ValueError(
            f"the ghost layers beyond the {side} wall of axis {axis} carry a non-zero flux or a Robin "
            "coefficient, which needs the grid spacing, and none was given: build the buffer with spacing= "
            "or domain_bounds=. The former fallback, dx = 1.0, applied a Neumann value g as g/h (#1904, #1936)."
        )
    return dx


def _write_wall_ghosts(
    buf: np.ndarray,
    axis: int,
    side: str,
    g: int,
    dx: float | None,
    value: float | np.ndarray,
    alpha: float | np.ndarray = 0.0,
    beta: float | np.ndarray = 1.0,
) -> None:
    """Fill the ``g`` ghost layers beyond one wall from ``alpha*u + beta*du/dn = value``, du/dn outward.

    The grid has a node on the wall, as `TensorProductGrid` puts one, with h = span/(N-1). Ghost layer k (k = 0
    nearest) sits (k+1) h outside the wall node and its mirror (k+1) h inside, so the central difference about the
    wall node reads du/dn = (ghost - mirror) / (2 (k+1) h) at both walls, outward being from the mirror toward the
    ghost, and the condition gives

        ghost = mirror + 2 (k+1) h (value - alpha * wall) / beta.

    Neumann, no-flux and reflecting are alpha = 0, beta = 1.

    beta = 0 is the Dirichlet condition u = value/alpha on the wall node, for which the condition gives no ghost;
    it takes the odd reflection about that value, ghost = 2 value/alpha - mirror, as the Dirichlet type does. alpha
    = beta = 0 constrains nothing, and raises.

    Layout along ``axis``: [ghost_lo (g) | interior (N) | ghost_hi (g)].

    ``dx = None`` means that the caller does not know the spacing. The pure mirror (alpha = 0, value = 0) and beta
    = 0 do not read it; every other condition is refused.
    """
    nodes = buf.shape[axis] - 2 * g
    if nodes < g + 1:
        raise ValueError(
            f"the node-centred ghost mirrors {g} layer(s) across the wall node, which needs {g + 1} nodes along "
            f"axis {axis}; this grid has {nodes}. Refuse rather than read a ghost layer as the mirror (#1935)."
        )
    wall, layers = _wall_layer_indices(axis, side, g)

    # Scalar coefficients, the common case: one step for the face, and a pure mirror is a copy. The field path below
    # costs several array operations a call. `np.float64` is a `float`, so a value evaluated from a callable takes this
    # path too.
    if isinstance(alpha, (int, float)) and isinstance(beta, (int, float)) and isinstance(value, (int, float)):
        if beta == 0:
            if alpha == 0:
                raise ValueError(_UNCONSTRAINED_WALL)
            for ghost_index, mirror_index in layers:
                buf[ghost_index] = 2 * value / alpha - buf[mirror_index]
            return
        if alpha == 0 and value == 0:
            for ghost_index, mirror_index in layers:
                buf[ghost_index] = buf[mirror_index]
            return
        dx = _spacing_for_wall(dx, axis, side)
        step = 2 * dx * value / beta if alpha == 0 else 2 * dx * (value - alpha * buf[wall]) / beta
        for k, (ghost_index, mirror_index) in enumerate(layers):
            buf[ghost_index] = buf[mirror_index] + (k + 1) * step
        return

    u_wall = buf[wall]
    dirichlet = np.abs(np.asarray(beta, dtype=float)) == 0.0
    if dx is None:
        mirror = (np.asarray(alpha) == 0) & (np.asarray(value) == 0)
        # At a pure mirror the step is 0, and at beta = 0 the ghost is 2 value/alpha - mirror: neither reads dx,
        # so a unit placeholder gives their exact ghosts. Any other point needs the real spacing.
        dx = 1.0 if np.all(dirichlet | mirror) else _spacing_for_wall(dx, axis, side)
    wall_value = None
    if np.any(dirichlet):
        if np.any(dirichlet & (np.asarray(alpha) == 0)):
            raise ValueError(_UNCONSTRAINED_WALL)
        # The wall value where beta = 0; elsewhere a placeholder whose result np.where discards.
        wall_value = np.asarray(value) / np.where(dirichlet, alpha, 1.0)
    for k, (ghost_index, mirror_index) in enumerate(layers):
        odd = None if wall_value is None else 2 * wall_value - buf[mirror_index]
        if np.all(dirichlet):
            buf[ghost_index] = odd
            continue
        node = buf[mirror_index] + 2 * (k + 1) * dx * (value - alpha * u_wall) / np.where(dirichlet, 1.0, beta)
        buf[ghost_index] = node if odd is None else np.where(dirichlet, odd, node)


def face_segment(bc: BoundaryConditions, target_face: BoundaryFace, geometry: Any = None) -> BCSegment:
    """The segment whose condition the FDM ghosts impose on ``target_face``.

    The ghosts (`PreallocatedGhostBuffer._update_ghosts_mixed`) and the rows that must agree with them
    (`dirichlet_wall_rows`) both ask :meth:`BoundaryConditions.segment_for_face`, which owns the placement:
    aliases, ``"all"``, priority, whole-face covers, ``default_bc``, and the refusal of a sub-face segment, of an
    unset default and of a ROBIN default.
    """
    return bc.segment_for_face(target_face, geometry)


def a_row_reads_u_itself(bc: BoundaryConditions | None, dirichlet_rows: NDArray[np.bool_]) -> bool:
    """Whether a wall gives a row that reads u itself and not only its differences: a Dirichlet row is u - g, and a Robin
    ghost is formed from u. ``dirichlet_rows`` is `dirichlet_wall_rows`' mask."""
    if bc is None:
        return False
    return bool(np.any(dirichlet_rows)) or BCType.ROBIN in (bc.default_bc, *(seg.bc_type for seg in bc.segments))


def dirichlet_wall_rows(
    bc: BoundaryConditions | None, shape: tuple[int, ...], time: float | None = None, geometry: Any = None
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """The nodes whose equation is ``u - g = 0``, and their ``g``: every node of a face whose ghost is Dirichlet.

    A prescribed node has no PDE row. A residual that keeps one there solves it with the Dirichlet ghost, and
    writing ``g`` afterwards returns an array that is not the root the solve found. Read through `face_segment`, so
    a face is Dirichlet here exactly when its ghost is. The FDM operators pad without a geometry
    (`pad_array_with_ghosts`); the placement is then decided on the grid the BC is bound to (`bind_geometry`).

    A node shared by several faces (a corner, or an edge in 3-D) takes the segment
    :meth:`BoundaryConditions.corner_nodes` gives it.
    """
    mask = np.zeros(shape, dtype=bool)
    values = np.zeros(shape, dtype=np.float64)
    if bc is None:
        return mask, values

    def wall_value(segment: Any) -> float:
        return segment_value(
            segment, t=time, time_keyword="time", x=None, where=f"the FDM Dirichlet rows of {segment.name!r}"
        )

    for face in bc.box_faces(len(shape), geometry):
        segment = face_segment(bc, face, geometry)
        slot: list[int | slice] = [slice(None)] * len(shape)
        slot[face.axis] = 0 if face.side == "min" else -1
        index = tuple(slot)
        dirichlet = segment.bc_type == BCType.DIRICHLET
        mask[index] = dirichlet
        values[index] = wall_value(segment) if dirichlet else 0.0
    for node, (_, segment) in bc.corner_nodes(shape, geometry).items():
        dirichlet = segment.bc_type == BCType.DIRICHLET
        mask[node] = dirichlet
        values[node] = wall_value(segment) if dirichlet else 0.0
    return mask, values


def _refuse_a_type_with_no_ghost(bc_type: BCType, reader: str = "The FDM ghost layer") -> NoReturn:
    """A type that a reader here has no branch for is refused, not written as some other condition.

    FLUX (``J.n = q``) is one: a condition on the total flux needs the drift, so a ghost layer, a calculator or a
    value written on the field cannot impose it. It is a Fokker-Planck solver's own condition, read by FP-FDM's
    implicit step and by FP-FEM.
    """
    raise NotImplementedError(
        f"{reader} has no reading of BCType.{bc_type.name}. A prescribed total flux J.n = q (FLUX) "
        "involves the drift, which a condition written on the field does not see, so it cannot be imposed here; it "
        "is the FP solver's own BC, read by FP-FDM's implicit step and by FP-FEM (#2581)."
    )


class PreallocatedGhostBuffer:
    """
    A padded buffer whose ghosts a boundary condition gives, kept between calls and updated in place.

    The layout is [ghosts | nodes | ghosts] along each axis, and `interior` is a view of the nodes.
    At ``order`` 1 and 2 `pad_array_with_ghosts` gives the same ghosts for one array.

    **Limits.** ``order`` above 2 acts on a condition that `BoundaryConditions.uniform_segment` finds the same on every
    face: it is extrapolated by a polynomial, and a Robin or extrapolation type is refused. Any other condition still
    takes the reflection of order 2 (#3063). With two or more ghost layers, an extrapolation type gives every layer one
    value (#1966).

    Usage:
        buffer = PreallocatedGhostBuffer(interior_shape=(100, 100), boundary_conditions=bc, spacing=(dx, dy))
        buffer.interior[:] = u_0
        for n in range(num_steps):
            buffer.update_ghosts(time=n * dt)
            buffer.interior[:] = step(buffer.padded)
    """

    def __init__(
        self,
        interior_shape: tuple[int, ...],
        boundary_conditions: BoundaryConditions | None,
        domain_bounds: NDArray[np.floating] | None = None,
        dtype: np.dtype = np.float64,
        ghost_depth: int = 1,
        order: int = 2,
        geometry: object | None = None,
        spacing: float | Sequence[float] | None = None,
        periods: dict[int, float] | None = None,
    ):
        """
        Args:
            interior_shape: The grid's shape, without ghosts, one entry per axis: (Nx, Ny) in 2-D, axis 0 being x
            boundary_conditions: The condition, or None where every axis is periodic
            domain_bounds: Gives the spacing when ``spacing`` is not given, with nodes on both walls
            dtype: The buffer's data type
            ghost_depth: The number of ghost layers on each side
            order: 1 and 2 take the reflection about the wall node. Above 2, a polynomial through ``order`` nodes and
                the condition, for a high-order scheme such as WENO
            geometry: The grid, needed when a segment names a region. Its periodic axes are wrapped, with its spacing
                when ``spacing`` is not given
            spacing: The grid spacing, a scalar or one value per axis
            periods: For an array with no ``geometry``: its periodic axes, each with its period L, as
                ``periodic_axes(geometry)`` gives them for the grid it lives on; with ``geometry``, periods that
                differ from its own are refused. Such an axis is wrapped, not given a wall, and where its last node
                sits is decided from L, its node count and the spacing (``periodic_layout``). `wrapped_axes` states
                what None and ``{}`` mean.

        Raises:
            ValueError: If order < 1, if a periodic axis is out of range, if an axis wraps and no ``spacing`` is
                known, if a periodic axis's L, node count and spacing fit neither layout, or if
                ``boundary_conditions`` is None and an axis has no period; from `wrapped_axes`, if
                ``boundary_conditions`` names a face of a wrapped axis, or carries any condition where every axis
                wraps
        """
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")

        self._interior_shape = interior_shape
        self._dimension = len(interior_shape)
        self._ghost_depth = ghost_depth
        self._order = order
        self._domain_bounds = domain_bounds
        self._geometry = geometry  # resolves a segment's region_name
        periods = wrapped_axes(boundary_conditions, geometry, periods, dimension=self._dimension)
        # None governs no face, so every axis must wrap.
        unwrapped = [axis for axis in range(self._dimension) if axis not in (periods or {})]
        if boundary_conditions is None and unwrapped:
            axis = unwrapped[0]
            raise ValueError(
                f"bc is None and axis {axis} has no period, so no boundary condition governs its faces: pass a "
                "BoundaryConditions for them, or, if the axis is periodic, declare it periodic on the grid "
                f"(periodic_dims=), or pass periods={{{axis}: L}} where the call takes no grid (#3125)."
            )
        self._boundary_conditions = (
            BoundaryConditions(dimension=self._dimension) if boundary_conditions is None else boundary_conditions
        )
        if periods and spacing is None and geometry is not None:
            get_spacing = getattr(geometry, "get_grid_spacing", None)
            spacing = get_spacing() if get_spacing is not None else None

        self._padded_shape = tuple(s + 2 * ghost_depth for s in interior_shape)

        self._buffer = np.zeros(self._padded_shape, dtype=dtype)

        # A view, not a copy
        self._interior_slices = tuple(slice(ghost_depth, -ghost_depth) for _ in range(self._dimension))

        # An explicit spacing wins. With neither spacing nor bounds it stays None, and a condition whose ghost needs it
        # is refused (`_spacing_for_wall`): a Neumann value g with a wrong dx is applied as another flux.
        self._grid_spacing: tuple[float, ...] | None = None
        if spacing is not None:
            values = (float(spacing),) * self._dimension if np.isscalar(spacing) else tuple(float(v) for v in spacing)
            if len(values) != self._dimension:
                raise ValueError(
                    f"spacing has {len(values)} entries for a {self._dimension}-D array; pass one per axis or a scalar"
                )
            self._grid_spacing = values
        elif domain_bounds is not None:
            domain_bounds = np.atleast_2d(domain_bounds)
            spacing = []
            for d in range(self._dimension):
                extent = domain_bounds[d, 1] - domain_bounds[d, 0]
                n_points = interior_shape[d]
                spacing.append(extent / (n_points - 1) if n_points > 1 else extent)
            self._grid_spacing = tuple(spacing)

        # Each periodic axis's layout, decided once from its period, node count and spacing. The spacing must be the
        # caller's: the one derived from domain_bounds above divides by n - 1, which assumes the inclusive layout and
        # would decide it.
        self._layouts: dict[int, PeriodicGridConvention] = {}
        if periods:
            if spacing is None:
                raise ValueError(
                    f"the axes {dict(periods)} (axis: period) wrap, and no spacing= was given: where a periodic axis's "
                    "last node sits is decided from its period, node count and spacing, so pass the grid's spacing."
                )
            for axis, period in sorted(periods.items()):
                if not 0 <= axis < self._dimension:
                    raise ValueError(f"periods names axis {axis} of a {self._dimension}-D array.")
                self._layouts[axis] = periodic_layout(axis, period, interior_shape[axis], self._grid_spacing[axis])

    @property
    def padded(self) -> NDArray[np.floating]:
        """The whole buffer, with its ghosts."""
        return self._buffer

    @property
    def interior(self) -> NDArray[np.floating]:
        """The grid's nodes, a view into the buffer."""
        return self._buffer[self._interior_slices]

    @property
    def shape(self) -> tuple[int, ...]:
        """The grid's shape, without ghosts."""
        return self._interior_shape

    @property
    def padded_shape(self) -> tuple[int, ...]:
        """The buffer's shape, with ghosts."""
        return self._padded_shape

    @property
    def ghost_depth(self) -> int:
        """The number of ghost layers on each side."""
        return self._ghost_depth

    def _wall_axes(self):
        """Each axis in order, the periodic ones wrapped here and not yielded.

        A fill writes whole slabs, so a later axis reads at its corners the ghosts an earlier axis wrote; wrapping a
        periodic axis at its own place in the order keeps that order whatever the BC fills the other axes with."""
        for axis in range(self._dimension):
            if axis in self._layouts:
                for side in ("min", "max"):
                    ghost, source = _periodic_ghost_slices(
                        axis, side, self._dimension, self._ghost_depth, self._layouts[axis]
                    )
                    self._buffer[ghost] = self._buffer[source]
            else:
                yield axis

    def update_ghosts(self, time: float | None = None) -> None:
        """
        Write the ghosts from the interior's present values, in place.

        Args:
            time: The time at which a time-dependent condition is read
        """
        bc = self._boundary_conditions

        if not isinstance(bc, BoundaryConditions):
            raise TypeError(f"Unsupported BC type: {type(bc)}")

        seg = bc.uniform_segment
        if seg is not None:
            # A Robin segment's alpha and beta go with its value; without them it would be the Neumann condition.
            where = "the FDM ghost layer of every face"
            value = segment_value(seg, t=time, time_keyword="time", x=None, where=where)
            # Only a Robin segment's coefficients are read: `_update_ghosts_uniform` uses them in its Robin arm alone.
            alpha, beta = segment_robin_coefficients(seg, where=where) if seg.bc_type == BCType.ROBIN else (1.0, 0.0)
            self._update_ghosts_uniform(seg.bc_type, value, time, alpha, beta)
        else:
            self._update_ghosts_mixed(bc, time)

    def _update_ghosts_uniform(
        self,
        bc_type: BCType,
        value: float | None,
        time: float | None,
        alpha: float = 0.0,
        beta: float = 1.0,
    ) -> None:
        """
        Write the ghosts of one condition on every wall: the reflection for ``order`` up to 2, the polynomial above.

        Args:
            alpha: The Robin coefficient of u, in alpha*u + beta*du/dn = value
            beta: The Robin coefficient of du/dn
        """
        if self._order <= 2:
            self._apply_linear_reflection(bc_type, value, time, alpha, beta)
        else:
            self._apply_poly_extrapolation(bc_type, value, time)

    def _apply_linear_reflection(
        self,
        bc_type: BCType,
        value: float | None,
        time: float | None,
        alpha: float = 0.0,
        beta: float = 1.0,
    ) -> None:
        """
        The ghosts of order 2: the reflection about the wall node, or for an extrapolation type its one-sided formula.

        Args:
            alpha: The Robin coefficient of u, in alpha*u + beta*du/dn = value; read for ROBIN only
            beta: The Robin coefficient of du/dn; read for ROBIN only
        """
        d = self._dimension
        g = self._ghost_depth
        buf = self._buffer

        v = value  # read by `segment_value` in `update_ghosts`

        if bc_type == BCType.DIRICHLET:
            # u = v on the wall node: the odd reflection about it, ghost = 2 v - mirror
            for axis in self._wall_axes():
                for side in ("min", "max"):
                    _write_wall_ghosts(buf, axis, side, g, None, v, alpha=1.0, beta=0.0)

        elif bc_type in [BCType.NO_FLUX, BCType.NEUMANN, BCType.REFLECTING]:
            # du/dn = v for NEUMANN, 0 for NO_FLUX and REFLECTING, about the wall node. `_write_wall_ghosts` owns the
            # outward sign and the order of the layers, for this path, the per-face one and ROBIN.
            flux = v if bc_type == BCType.NEUMANN else 0.0
            for axis in self._wall_axes():
                dx = None if self._grid_spacing is None else self._grid_spacing[axis]
                for side in ("min", "max"):
                    _write_wall_ghosts(buf, axis, side, g, dx, flux)

        elif bc_type == BCType.ROBIN:
            # alpha*u + beta*du/dn = v with du/dn the OUTWARD normal derivative, as `BCSegment.beta` and `BCType.ROBIN`
            # declare
            for axis in self._wall_axes():
                dx = None if self._grid_spacing is None else self._grid_spacing[axis]
                for side in ("min", "max"):
                    _write_wall_ghosts(buf, axis, side, g, dx, v, alpha, beta)

        elif bc_type in (BCType.EXTRAPOLATION_LINEAR, BCType.EXTRAPOLATION_QUADRATIC):
            # Both formulas are one-sided and read INWARD from the wall: forward from the first node on the low side,
            # backward from the last on the high side. Every ghost layer takes the one value (#1966).
            n_pts = 2 if bc_type == BCType.EXTRAPOLATION_LINEAR else 3
            formula = (
                ghost_cell_linear_extrapolation
                if bc_type == BCType.EXTRAPOLATION_LINEAR
                else ghost_cell_quadratic_extrapolation
            )
            for axis in self._wall_axes():
                if buf.shape[axis] - 2 * g < n_pts:
                    raise ValueError(
                        f"{bc_type.name} needs {n_pts} interior cells along axis {axis} to build "
                        f"its one-sided stencil; this grid has {buf.shape[axis] - 2 * g}. "
                        "Refuse rather than silently dropping to a lower order."
                    )

                def _slice(idx: int, ax: int = axis) -> tuple:
                    sl = [slice(None)] * d
                    sl[ax] = idx
                    return tuple(sl)

                lo_stencil = tuple(buf[_slice(g + j)] for j in range(n_pts))
                hi_stencil = tuple(buf[_slice(-g - 1 - j)] for j in range(n_pts))
                lo_value = formula(lo_stencil)
                hi_value = formula(hi_stencil)

                for k in range(g):
                    buf[_slice(g - 1 - k)] = lo_value
                    buf[_slice(-(g - k))] = hi_value

        else:
            _refuse_a_type_with_no_ghost(bc_type)

    def _apply_poly_extrapolation(
        self,
        bc_type: BCType,
        value: float | None,
        time: float | None,
    ) -> None:
        """
        The ghosts of ``order`` above 2, by a polynomial of degree ``order`` along the axis.

        It passes through the ``order`` nodes nearest the wall, without the wall node itself, whose value is not read,
        and satisfies the condition at the wall: p'(0) = the prescribed slope, or p(0) = the Dirichlet value.

        Args:
            bc_type: The condition's type
            value: The condition's value
            time: Not read; `update_ghosts` evaluated ``value`` at its time

        Raises:
            NotImplementedError: For a type other than NEUMANN, NO_FLUX, REFLECTING and DIRICHLET
        """
        buf = self._buffer

        v = value  # read by `segment_value` in `update_ghosts`

        if bc_type not in [BCType.NEUMANN, BCType.NO_FLUX, BCType.REFLECTING, BCType.DIRICHLET]:
            raise NotImplementedError(
                f"Polynomial extrapolation for {bc_type.value} BC not yet implemented. "
                f"Currently supports: NEUMANN, NO_FLUX, REFLECTING, DIRICHLET."
            )

        # ``order`` nodes and the condition: order + 1 equations for a polynomial of degree ``order``
        n_stencil = self._order

        for axis in self._wall_axes():
            self._extrapolate_boundary_1d(buf, axis, is_low=True, bc_type=bc_type, bc_value=v, n_stencil=n_stencil)

            self._extrapolate_boundary_1d(buf, axis, is_low=False, bc_type=bc_type, bc_value=v, n_stencil=n_stencil)

    def _extrapolate_boundary_1d(
        self,
        buf: np.ndarray,
        axis: int,
        is_low: bool,
        bc_type: BCType,
        bc_value: float,
        n_stencil: int,
    ) -> None:
        """
        Extrapolate the ghosts beyond one wall by a polynomial, one line of nodes at a time.

        Args:
            buf: The padded buffer, written in place
            axis: The axis
            is_low: True for the low wall, False for the high one
            bc_type: The condition's type
            bc_value: The condition's value
            n_stencil: The number of nodes the polynomial passes through
        """
        g = self._ghost_depth
        d = self._dimension

        if self._grid_spacing is not None:
            dx = self._grid_spacing[axis]
        elif bc_type == BCType.NEUMANN and bc_value != 0:
            raise ValueError(
                f"extrapolating a Neumann value {bc_value} beyond axis {axis} needs the grid spacing, and none "
                "was given: build the buffer with spacing= or domain_bounds= (#1936)."
            )
        else:
            # Dirichlet data and a zero flux give the same ghosts at every scale of x: the fit in x/dx is one
            # polynomial. Only a non-zero flux du/dn = g carries a length.
            dx = 1.0

        shape = list(buf.shape)
        n_total = shape[axis]

        if is_low:
            # The wall node is index g, and is not in the stencil
            ghost_indices = list(range(g))
            interior_indices = list(range(g + 1, g + 1 + n_stencil))
        else:
            # The wall node is index -g-1, and is not in the stencil. Nearest the wall first, the order of
            # ``x_interior`` below: the two are paired row by row.
            ghost_indices = list(range(n_total - g, n_total))
            interior_indices = list(range(n_total - g - n_stencil - 1, n_total - g - 1))[::-1]

        # Positions relative to the wall, x = 0 there
        if is_low:
            x_interior = np.arange(1, n_stencil + 1, dtype=np.float64) * dx
            x_ghost = np.arange(-g, 0, dtype=np.float64) * dx
        else:
            x_interior = -np.arange(1, n_stencil + 1, dtype=np.float64) * dx
            x_ghost = np.arange(1, g + 1, dtype=np.float64) * dx

        # One row per node, p(x_i) = u_i, and one for the condition at x = 0; the columns are the coefficients a_0, ...,
        # a_{n_stencil}
        n_poly = n_stencil  # the degree
        V = np.zeros((n_poly + 1, n_poly + 1))
        rhs = np.zeros(n_poly + 1)

        for i in range(n_stencil):
            for j in range(n_poly + 1):
                V[i, j] = x_interior[i] ** j

        if bc_type in [BCType.NEUMANN, BCType.NO_FLUX, BCType.REFLECTING]:
            # p'(0) = a_1
            V[n_stencil, 0] = 0.0
            V[n_stencil, 1] = 1.0
            for j in range(2, n_poly + 1):
                V[n_stencil, j] = 0.0
            # bc_value is du/dn, outward. x points into the domain at the low wall, so p'(0) = -bc_value there, and out
            # of it at the high wall, where p'(0) = +bc_value. NO_FLUX and REFLECTING are zero whatever the value given.
            if bc_type == BCType.NEUMANN:
                rhs[n_stencil] = -bc_value if is_low else bc_value
            else:
                rhs[n_stencil] = 0.0

        elif bc_type == BCType.DIRICHLET:
            # p(0) = a_0
            V[n_stencil, 0] = 1.0
            for j in range(1, n_poly + 1):
                V[n_stencil, j] = 0.0
            rhs[n_stencil] = bc_value

        other_axes = [i for i in range(d) if i != axis]
        if d == 1:
            slices_to_process = [()]
        else:
            from itertools import product

            other_shapes = [buf.shape[i] for i in other_axes]
            slices_to_process = list(product(*[range(s) for s in other_shapes]))

        for slice_indices in slices_to_process:
            full_index = [slice(None)] * d

            for other_idx, other_axis in enumerate(other_axes):
                full_index[other_axis] = slice_indices[other_idx]

            u_interior = np.zeros(n_stencil)
            for i, int_idx in enumerate(interior_indices):
                full_index[axis] = int_idx
                u_interior[i] = buf[tuple(full_index)]

            rhs[:n_stencil] = u_interior

            try:
                coeffs = np.linalg.solve(V, rhs)
            except np.linalg.LinAlgError:
                # Least squares if the matrix is singular
                coeffs, _, _, _ = np.linalg.lstsq(V, rhs, rcond=None)

            for i, ghost_idx in enumerate(ghost_indices):
                x = x_ghost[i]
                ghost_value = np.polyval(coeffs[::-1], x)  # polyval takes the highest degree first

                full_index[axis] = ghost_idx
                buf[tuple(full_index)] = ghost_value

    def _update_ghosts_mixed(self, bc: BoundaryConditions, time: float | None) -> None:
        """
        Write the ghosts of a condition with one segment per face, each face by its segment's formula of order 2.
        """
        g = self._ghost_depth
        buf = self._buffer

        for axis in self._wall_axes():
            for side in ["min", "max"]:
                target_face = BoundaryFace(axis, side)

                segment = face_segment(bc, target_face, self._geometry)

                self._apply_ghost_for_face(buf, axis, side, segment, time, g)

    def _apply_ghost_for_face(
        self,
        buf: NDArray,
        axis: int,
        side: str,
        segment: BCSegment,
        time: float | None,
        g: int,
    ) -> None:
        """
        Write the ghosts beyond one face from its segment.

        Args:
            buf: The padded buffer
            axis: The axis
            side: "min" or "max"
            segment: The segment that governs the face
            time: The time at which a time-dependent condition is read
            g: The number of ghost layers
        """
        d = self._dimension
        bc_type = segment.bc_type

        v = segment_value(
            segment,
            t=time,
            time_keyword="time",
            x=None,
            where=f"the FDM ghost layer of face {BoundaryFace(axis, side).to_string()}",
        )

        if side == "min":
            ghost_slices = [slice(None)] * d
            ghost_slices[axis] = slice(0, g)
            interior_slices = [slice(None)] * d
            interior_slices[axis] = slice(g, 2 * g)
            interior_next = [slice(None)] * d
            interior_next[axis] = slice(2 * g, 3 * g) if 3 * g <= buf.shape[axis] else slice(g, 2 * g)
        else:
            ghost_slices = [slice(None)] * d
            ghost_slices[axis] = slice(-g, None)
            interior_slices = [slice(None)] * d
            interior_slices[axis] = slice(-2 * g, -g)
            interior_next = [slice(None)] * d
            interior_next[axis] = slice(-3 * g, -2 * g) if 3 * g <= buf.shape[axis] else slice(-2 * g, -g)

        if bc_type == BCType.DIRICHLET:
            # u = v on the wall node: the odd reflection about it
            _write_wall_ghosts(buf, axis, side, g, None, v, alpha=1.0, beta=0.0)

        elif bc_type in [BCType.NO_FLUX, BCType.NEUMANN, BCType.REFLECTING]:
            flux = v if bc_type == BCType.NEUMANN else 0.0
            dx = None if self._grid_spacing is None else self._grid_spacing[axis]
            _write_wall_ghosts(buf, axis, side, g, dx, flux)

        elif bc_type == BCType.ROBIN:
            # alpha*u + beta*du/dn = v, du/dn outward, about the wall node
            alpha, beta = segment_robin_coefficients(
                segment, where=f"the FDM ghost layer of face {BoundaryFace(axis, side).to_string()}"
            )
            dx = None if self._grid_spacing is None else self._grid_spacing[axis]
            _write_wall_ghosts(buf, axis, side, g, dx, v, alpha, beta)

        elif bc_type in (BCType.EXTRAPOLATION_LINEAR, BCType.EXTRAPOLATION_QUADRATIC):
            n_pts = 2 if bc_type == BCType.EXTRAPOLATION_LINEAR else 3
            formula = (
                ghost_cell_linear_extrapolation
                if bc_type == BCType.EXTRAPOLATION_LINEAR
                else ghost_cell_quadratic_extrapolation
            )
            if buf.shape[axis] - 2 * g < n_pts:
                raise ValueError(
                    f"{bc_type.name} needs {n_pts} interior cells along axis {axis} to build its "
                    f"one-sided stencil; this grid has {buf.shape[axis] - 2 * g}. Refuse rather "
                    "than silently dropping to a lower order."
                )

            def _slice(idx: int) -> tuple:
                sl = [slice(None)] * d
                sl[axis] = idx
                return tuple(sl)

            # The formula reads INWARD from this wall: forward from the first node at a min face, backward from the last
            # at a max face. Every ghost layer takes the one value (#1966).
            stencil = tuple(buf[_slice(g + j if side == "min" else -g - 1 - j)] for j in range(n_pts))
            ghost_value = formula(stencil)
            for k in range(g):
                buf[_slice(g - 1 - k if side == "min" else -(g - k))] = ghost_value

        else:
            _refuse_a_type_with_no_ghost(bc_type)

    def reset(self, fill_value: float = 0.0) -> None:
        """Set the whole buffer to ``fill_value``."""
        self._buffer.fill(fill_value)

    def copy_to_interior(self, data: NDArray[np.floating]) -> None:
        """Copy ``data`` into the interior."""
        self.interior[:] = data

    def copy_from_padded(self, data: NDArray[np.floating]) -> None:
        """Copy a padded array into the whole buffer."""
        self._buffer[:] = data

    def get_padded_coordinates(
        self,
        coordinates: tuple[NDArray[np.floating], ...],
    ) -> tuple[NDArray[np.floating], ...]:
        """
        The coordinates of the buffer's cells: each axis's array, with ``ghost_depth`` positions added at each end.

        Args:
            coordinates: One 1-D array per axis, equally spaced

        Returns:
            The extended arrays. With one ghost layer, [0, 0.1, ..., 1.0] becomes [-0.1, 0, 0.1, ..., 1.0, 1.1]
        """
        if len(coordinates) != self._dimension:
            raise ValueError(f"Expected {self._dimension} coordinate arrays, got {len(coordinates)}")

        g = self._ghost_depth
        extended_coords = []

        for dim, coord in enumerate(coordinates):
            if len(coord) > 1:
                h = coord[1] - coord[0]
            elif self._grid_spacing is not None:
                h = self._grid_spacing[dim]
            else:
                raise ValueError(
                    f"axis {dim} has one coordinate, so its ghost positions need the grid spacing, and none was "
                    "given: build the buffer with spacing= or domain_bounds= (#1936)."
                )

            lo_ghost_coords = coord[0] - h * np.arange(g, 0, -1)
            hi_ghost_coords = coord[-1] + h * np.arange(1, g + 1)

            extended = np.concatenate([lo_ghost_coords, coord, hi_ghost_coords])
            extended_coords.append(extended)

        return tuple(extended_coords)


def pad_array_with_ghosts(
    array: NDArray[np.floating],
    bc: BoundaryConditions | None,
    ghost_depth: int = 1,
    time: float | None = None,
    geometry: object | None = None,
    spacing: float | Sequence[float] | None = None,
    periods: dict[int, float] | None = None,
) -> NDArray[np.floating]:
    """
    A copy of ``array`` with ghost layers that a boundary condition gives, on a grid whose walls are nodes.

    A time loop can keep a `PreallocatedGhostBuffer` instead, whose default ``order`` gives the same ghosts.

    Args:
        array: The values on the grid's nodes, in any dimension
        bc: The condition. None governs no face, so every axis must be periodic
        ghost_depth: The number of ghost layers
        time: The time at which a time-dependent condition is read
        geometry: The grid, needed when a segment names a region. Its periodic axes are wrapped (`wrapped_axes`)
        spacing: The grid spacing, a scalar or one value per axis. Required unless ``geometry`` gives it through
            ``get_grid_spacing()``
        periods: For an array with no ``geometry``: its periodic axes, each with its period L, as
            ``periodic_axes(geometry)`` gives them for the grid it lives on. With ``geometry``, the geometry gives
            them, and ``periods`` that differ are refused.

    Returns:
        A new array, ``ghost_depth`` longer at each end of each axis

    Raises:
        TypeError: If neither ``spacing`` nor ``geometry.get_grid_spacing()`` gives the spacing
        ValueError: From ``geometry.get_grid_spacing()`` on a non-uniform grid, when no ``spacing`` is passed; the
            ghost formulas take one spacing per axis. From `wrapped_axes`, when ``bc`` names a face of a wrapped axis,
            or carries any condition where every axis wraps

    Example:
        The zero-gradient ghost mirrors the node beside the wall, because the wall is a node:

        >>> import numpy as np
        >>> from mfgarchon.geometry.boundary import neumann_bc, pad_array_with_ghosts
        >>> pad_array_with_ghosts(np.array([1.0, 2.0, 3.0]), neumann_bc(dimension=1), spacing=0.5)
        array([2., 1., 2., 3., 2.])
    """
    if spacing is None and geometry is not None:
        get_spacing = getattr(geometry, "get_grid_spacing", None)
        spacing = get_spacing() if get_spacing is not None else None
    if spacing is None:
        raise TypeError(
            "pad_array_with_ghosts needs the grid spacing: pass spacing= (a scalar or one value per axis) "
            "or a geometry whose get_grid_spacing() returns it. The former fallback, dx = 1.0, applied a "
            "Neumann value g as g/h (#2140)."
        )
    domain_bounds = None
    if geometry is not None:
        domain_bounds = getattr(geometry, "domain_bounds", None)

    buffer = PreallocatedGhostBuffer(
        interior_shape=array.shape,
        boundary_conditions=bc,
        domain_bounds=domain_bounds,
        ghost_depth=ghost_depth,
        geometry=geometry,
        spacing=spacing,
        periods=periods,
    )
    buffer.interior[:] = array
    buffer.update_ghosts(time=time)
    return buffer.padded.copy()


__all__ = [
    "GhostCellConfig",
    # Ghost cells of one array
    "pad_array_with_ghosts",
    # Classes
    "GhostBuffer",
    "FDMApplicator",
    "PreallocatedGhostBuffer",
]
