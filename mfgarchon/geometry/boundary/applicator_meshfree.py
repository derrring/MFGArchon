"""
Meshfree boundary condition applicator for particle and collocation methods.

This module provides BC application for meshfree discretizations:
- Particle methods (Lagrangian particle FP solver)
- Collocation methods (RBF, GFDM)
- High-dimensional implicit domains (d >= 4)

BC Types Supported:
- Reflecting: Particles bounce off boundary (project back to interior)
- Absorbing: Particles at boundary are removed
- Periodic: Particles wrap around (hyperrectangle domains only)
- Penalty: Add penalty term to field values at boundary (collocation)
- Projection: Project field values at boundary nodes

Architecture:
    Domain provides geometry via GeometryProtocol (boundary detection, projection)
    MeshfreeApplicator applies BC based on domain's boundary info

Created: 2025-11-27
Part of: Unified Boundary Condition Architecture
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from mfgarchon.types.callable_protocols import read_region

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from .conditions import BoundaryConditions
    from .types import BCSegment

from mfgarchon.geometry.protocol import GeometryProtocol

# Import base class for inheritance
from .applicator_base import BaseMeshfreeApplicator
from .applicator_particle import particle_action_for_bc_type
from .conditions import wrapped_axes
from .types import BCType, boundary_value, segment_robin_coefficients, segment_value


def the_one_condition(boundary_conditions: BoundaryConditions, where: str) -> BCSegment:
    """The one condition `MeshfreeApplicator` and `ImplicitApplicator` impose at every boundary point: the BC's
    uniform segment (#2512 row B1, stage B1c-2), whose type, value and Robin coefficients they read.

    Neither places a condition by location, so a BC with no one condition for every location is refused rather
    than flattened onto every point (#1947). Before, both read the type from ``default_bc`` and the value from
    ``default_value``, whatever the segments imposed.
    """
    segment = boundary_conditions.uniform_segment
    if segment is None:
        seen = ", ".join(f"{s.name!r} ({s.bc_type.name})" for s in boundary_conditions.segments) or "none"
        default = getattr(boundary_conditions.default_bc, "name", None)
        raise NotImplementedError(
            f"{where}: this applicator cannot represent this boundary condition. It imposes one condition at every "
            f"boundary point, and the BC has no one condition for every location (segments {seen}; default_bc "
            f"{default}): its conditions differ by location, or a location falls to a default_bc that cannot govern it "
            "(unset, or ROBIN). Imposing one of them everywhere would drop the others (#1947). Give this applicator a "
            "uniform BC -- one segment with no placement, or a default_bc other than ROBIN alone; a solver that "
            "resolves each location's condition takes this one, and resolving it here is #2712."
        )
    return segment


class MeshfreeApplicator(BaseMeshfreeApplicator):
    """
    Boundary condition applicator for meshfree methods.

    Works with any geometry implementing GeometryProtocol, using the geometry's
    boundary methods to detect and handle boundary conditions.

    Supports two modes:
    1. Particle BC: Apply BC to particle positions (reflecting, absorbing, periodic)
    2. Field BC: Apply BC to field values at collocation points (penalty, projection)

    Examples:
        >>> from mfgarchon.geometry import Hyperrectangle
        >>> domain = Hyperrectangle([[0, 1], [0, 1]])
        >>> applicator = MeshfreeApplicator(domain)
        >>>
        >>> # Particle BC
        >>> particles = np.array([[0.5, 0.5], [1.2, 0.3]])  # One outside
        >>> particles_updated = applicator.apply_particle_bc(particles, "reflecting")
        >>> assert np.all(domain.contains(particles_updated))
        >>>
        >>> # Field BC at collocation points
        >>> u = np.random.rand(100)  # Field at 100 collocation points
        >>> points = domain.sample_interior(100)
        >>> u_with_bc = applicator.apply_field_bc(u, points, bc_type="dirichlet", bc_value=0.0)
    """

    #: Measured over the (applicator x BCType) product, not read off the branches: DIRICHLET and
    #: ROBIN apply; NO_FLUX has a branch that is a literal `pass`, so it is SILENT -- declared here
    #: because the branch exists, and closing that silence is the next step; NEUMANN
    #: already raises `NotImplementedError` with a reason, and REFLECTING and the two extrapolations
    #: raise `ValueError`. Those raises are the CORRECT behaviour and are what this gate generalises
    #: -- they are why "four different behaviours for an unhandled type" understates the problem:
    #: one of the four was already right. #1948
    _SUPPORTED_BC_TYPES: frozenset[BCType] = frozenset({BCType.DIRICHLET, BCType.ROBIN})

    def _validate_bc_support(self, bc: BoundaryConditions) -> None:
        """The #1948 type gate on the one condition this applicator imposes (`the_one_condition`), not on every type
        the BC names: a ``default_bc`` that governs no location is not imposed, so it is not refused (#2717)."""
        if self._SUPPORTED_BC_TYPES is None or bc is None:
            return
        segment = the_one_condition(bc, type(self).__name__)
        if segment.bc_type not in self._SUPPORTED_BC_TYPES:
            have = sorted(t.name for t in self._SUPPORTED_BC_TYPES)
            raise NotImplementedError(
                f"{type(self).__name__} does not support boundary condition type(s) {[segment.bc_type.name]} "
                f"(supported: {have}). An unsupported type would otherwise be applied as whatever the dispatch falls "
                f"through to, which is not the condition that was asked for."
            )

    def __init__(self, geometry: GeometryProtocol):
        """
        Initialize meshfree BC applicator.

        Args:
            geometry: Geometry implementing GeometryProtocol with boundary methods
        """
        if not isinstance(geometry, GeometryProtocol):
            raise TypeError(f"Geometry must implement GeometryProtocol, got {type(geometry).__name__}")

        super().__init__(dimension=geometry.dimension)
        self.geometry = geometry

    # =========================================================================
    # Particle Boundary Conditions
    # =========================================================================

    def apply_particle_bc(
        self,
        particles: NDArray[np.floating],
        bc_type: Literal["reflecting", "absorbing"] = "reflecting",
    ) -> NDArray[np.floating]:
        """
        Apply boundary conditions to particles.

        Args:
            particles: Particle positions - shape (N, d)
            bc_type: Boundary condition type
                - "reflecting": Project particles back into domain
                - "absorbing": Remove particles on or past the domain's wall (`_apply_absorbing_bc`)
                Either is a wall action, so a geometry with a periodic axis is refused (#3125): one periodic on
                every axis has no wall (``ValueError``; `apply_particles` with ``BoundaryConditions(dimension=d)``
                wraps every particle there), and walls beside a periodic axis are not handled here
                (``NotImplementedError``). A type cannot declare an axis periodic: the geometry does.

        Returns:
            Updated particle positions (may have fewer particles for "absorbing")

        Examples:
            >>> particles = np.array([[0.5, 0.5], [1.2, 0.3]])
            >>> updated = applicator.apply_particle_bc(particles, "reflecting")
        """
        particles = np.atleast_2d(particles)
        self._refuse_a_wall_action_on_a_torus(
            "apply_particle_bc",
            bc_type,
            f". apply_particles with BoundaryConditions(dimension={self.geometry.dimension}) wraps every particle there",
        )

        if bc_type == "reflecting":
            return self._apply_reflecting_bc(particles)

        elif bc_type == "absorbing":
            return self._apply_absorbing_bc(particles)

        else:
            raise ValueError(f"Unknown particle BC type: {bc_type}")

    def _refuse_a_wall_action_on_a_torus(self, reader: str, bc_type: str, remedy: str = "") -> None:
        """Refuse a wall action named by ``bc_type`` on a geometry with a periodic axis (#3125): on some axes only by
        `_wraps_every_axis`, and on every axis here, since a torus has no wall for it to act on. ``remedy`` ends the
        message."""
        if self._wraps_every_axis(reader):
            raise ValueError(
                f"MeshfreeApplicator.{reader}: bc_type={bc_type!r} acts on a wall, and {type(self.geometry).__name__} "
                f"declares every axis periodic, so it has none{remedy} (#3125)."
            )

    def _wraps_every_axis(self, reader: str, boundary_conditions: BoundaryConditions | None = None) -> bool:
        """Whether the geometry declares every axis periodic (`wrapped_axes`, #3125). Some axes only is refused: walls
        beside a periodic axis are not handled by this applicator. A ``boundary_conditions`` that names a face of a
        periodic axis, or carries any condition when every axis is periodic, is refused (`wrapped_axes`)."""
        periodic = wrapped_axes(boundary_conditions, self.geometry)
        if periodic and len(periodic) < self.geometry.dimension:
            raise NotImplementedError(
                f"MeshfreeApplicator.{reader}: {type(self.geometry).__name__} declares axes {sorted(periodic)} of "
                f"{self.geometry.dimension} periodic; walls beside a periodic axis are not handled here (#3125)."
            )
        return bool(periodic)

    def _apply_reflecting_bc(
        self,
        particles: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Reflect particles outside domain back to interior.

        For bounded domains (hyperrectangles), uses modular fold reflection
        which correctly handles particles that travel multiple domain widths.
        Uses canonical implementation from geometry.boundary.corner (Issue #521).

        At corners, all dimensions are processed simultaneously, producing
        diagonal reflection (equivalent to 'average' corner strategy).

        For other domains, falls back to projection to interior.
        """
        from .corner import reflect_positions

        bounds = self.geometry.get_bounds()

        if bounds is not None:
            # For bounded domains, use modular fold reflection
            min_coords, max_coords = bounds
            bounds_list = list(zip(min_coords, max_coords, strict=True))
            return reflect_positions(particles, bounds_list)

        # Fallback for unbounded/complex domains: project to interior
        return self.geometry.project_to_interior(particles)

    def _apply_absorbing_bc(
        self,
        particles: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """Remove the particles an absorbing wall takes: those on or past the geometry's box, read by the absorbing
        wall's owner with no band (`corner.absorb_at_walls`), and those its geometry puts on its boundary
        (`is_on_boundary`, at the geometry's own band). An unbounded geometry keeps all. On a geometry that is not a
        box, a particle outside it but inside its box is kept: #2693's shape, in this mode (#2573)."""
        from .corner import absorb_at_walls

        bounds = self.geometry.get_bounds()
        if bounds is None:
            # Unbounded domain - keep all particles
            return particles

        min_coords, max_coords = bounds
        leaves, _ = absorb_at_walls(particles, np.column_stack([min_coords, max_coords]), 0.0)
        leaves |= self.geometry.is_on_boundary(particles)
        return particles[~leaves]

    def _apply_periodic_bc(
        self,
        particles: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Wrap particles around domain (periodic BC), through the periodic owner, geometry.boundary.periodic (Issue #711).
        """
        from .periodic import wrap_positions

        bounds = self.geometry.get_bounds()
        if bounds is None:
            raise ValueError("Periodic BC requires bounded domain")

        min_coords, max_coords = bounds
        bounds_list = list(zip(min_coords, max_coords, strict=True))
        return wrap_positions(particles, bounds_list)

    # =========================================================================
    # Field Boundary Conditions (for collocation methods)
    # =========================================================================

    def apply_field_bc(
        self,
        field: NDArray[np.floating],
        points: NDArray[np.floating],
        bc_type: Literal["dirichlet", "neumann", "penalty"] = "dirichlet",
        bc_value: float | Callable[..., float] = 0.0,
        penalty_weight: float = 1e6,
    ) -> NDArray[np.floating]:
        """
        Apply boundary conditions to field values at collocation points.

        Args:
            field: Field values at collocation points - shape (N,)
            points: Collocation point positions - shape (N, d)
            bc_type: Boundary condition type
                - "dirichlet": Set field to bc_value at boundary
                - "neumann": Set normal derivative to bc_value (requires additional ops)
                - "penalty": Add penalty term pushing field toward bc_value
            bc_value: Boundary value: a number, or a function ``g(x)`` of one point ``x``, a tuple of scalars, a def
                or a lambda. Its parameter must be named ``x``: it is bound by name (#2512 row B2), and this method
                has no time to pass, so one that declares ``t`` is refused. Another callable, such as a SciPy
                interpolant over space, is refused too; wrap it, ``lambda x: s(x[0])``.
            penalty_weight: Weight for penalty method

        Each type acts on the geometry's boundary points, so a geometry with a periodic axis is refused (#3125): one
        periodic on every axis has no wall (``ValueError``), and the points of a periodic face are not a boundary, which
        this method cannot tell apart from a wall's (``NotImplementedError``).

        Returns:
            Updated field values with BC applied

        Examples:
            >>> u = np.random.rand(100)
            >>> points = domain.sample_interior(100)
            >>> u_bc = applicator.apply_field_bc(u, points, "dirichlet", bc_value=0.0)
        """
        self._refuse_a_wall_action_on_a_torus("apply_field_bc", bc_type)
        field = field.copy()
        points = np.atleast_2d(points)

        # Find boundary points
        on_boundary = self.geometry.is_on_boundary(points)

        if not np.any(on_boundary):
            return field

        # Get boundary value
        # Read through the one owner (#2512 row B2): a callable is g(x) here -- this reader has no time.
        where = "MeshfreeApplicator.apply_field_bc"
        if callable(bc_value):
            boundary_points = points[on_boundary]
            boundary_values = np.array(
                [
                    boundary_value(bc_value, kind="bc_value", t=None, x=np.asarray(p, dtype=float), where=where)
                    for p in boundary_points
                ]
            )
        else:
            boundary_values = boundary_value(bc_value, kind="bc_value", t=None, x=None, where=where)

        if bc_type == "dirichlet":
            field[on_boundary] = boundary_values

        elif bc_type == "penalty":
            # Soft enforcement via penalty
            field[on_boundary] = (field[on_boundary] + penalty_weight * boundary_values) / (1 + penalty_weight)

        elif bc_type == "neumann":
            # Neumann BC requires derivative info - not directly applicable to field values
            # This would need integration with the solver's derivative operators
            raise NotImplementedError(
                "Neumann BC for collocation requires solver-specific implementation. "
                "Use the solver's derivative operators to enforce Neumann conditions."
            )

        else:
            raise ValueError(f"Unknown field BC type: {bc_type}")

        return field

    # =========================================================================
    # Boundary Information Queries
    # =========================================================================

    def get_boundary_mask(
        self,
        points: NDArray[np.floating],
        tolerance: float = 1e-10,
    ) -> NDArray[np.bool_]:
        """
        Get boolean mask of boundary points.

        Args:
            points: Query points - shape (N, d)
            tolerance: Distance tolerance for boundary detection

        Returns:
            Boolean array - True for boundary points
        """
        return self.geometry.is_on_boundary(points, tolerance=tolerance)

    def get_boundary_normals(
        self,
        points: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Get outward normal vectors at points.

        Only meaningful for points near the boundary.

        Args:
            points: Query points - shape (N, d)

        Returns:
            Normal vectors - shape (N, d)
        """
        return self.geometry.get_boundary_normal(points)

    def get_boundary_regions(self) -> dict[str, dict]:
        """
        Get named boundary regions for mixed BC specification.

        Returns:
            Dictionary mapping region names to region info
        """
        return self.geometry.get_boundary_regions()

    # =========================================================================
    # Unified API (Issue #636 Phase 2)
    # =========================================================================

    def apply(
        self,
        field: NDArray[np.floating],
        boundary_conditions: BoundaryConditions,
        points: NDArray[np.floating],
        time: float | None = None,
    ) -> NDArray[np.floating]:
        """
        Apply boundary conditions to field values using unified BoundaryConditions.

        This is the unified API that accepts BoundaryConditions objects,
        mapping BCType to internal methods automatically.

        Args:
            field: Field values at collocation points - shape (N,)
            boundary_conditions: BC specification (unified BoundaryConditions)
            points: Collocation point positions - shape (N, d)
            time: Current time for time-dependent BC values

        Returns:
            Updated field values with BC applied

        BC Type Mapping:
            - BCType.DIRICHLET → Direct value assignment at boundary
            - BCType.NEUMANN → Not directly applicable (raises error)
            - BCType.ROBIN → Penalty method with α, β weights
            - BCType.NO_FLUX → Zero gradient (extrapolation)

        A geometry periodic on some axes only is refused, since the nodes of a periodic face are not a boundary; a BC
        that names a face of a periodic axis, or carries any condition when every axis is periodic, is refused
        (`wrapped_axes`, #3125).

        Examples:
            >>> from mfgarchon.geometry.boundary import dirichlet_bc
            >>> bc = dirichlet_bc(dimension=2, value=0.0)
            >>> u_with_bc = applicator.apply(u, bc, points)
        """
        self._wraps_every_axis("apply", boundary_conditions)
        field = field.copy()
        points = np.atleast_2d(points)
        segment = the_one_condition(boundary_conditions, "MeshfreeBoundaryApplicator.apply")

        # Find boundary points
        on_boundary = self.geometry.is_on_boundary(points)

        if not np.any(on_boundary):
            return field

        self._validate_bc_support(boundary_conditions)  # #1948
        bc_type = segment.bc_type

        if bc_type == BCType.DIRICHLET:
            bc_value = segment_value(segment, t=time, x=None, where="the meshfree applicator", time_keyword="time")
            field[on_boundary] = bc_value

        elif bc_type == BCType.NEUMANN:
            # Neumann BC requires derivative operators
            raise NotImplementedError(
                "Neumann BC for meshfree methods requires solver-specific derivative operators. "
                "Use the solver's infrastructure to enforce Neumann conditions."
            )

        elif bc_type == BCType.ROBIN:
            # Robin BC: α*u + β*du/dn = g
            # For meshfree without derivative info, use penalty approximation
            alpha, beta = segment_robin_coefficients(segment, where="the meshfree applicator")
            bc_value = segment_value(segment, t=time, x=None, where="the meshfree applicator", time_keyword="time")

            if np.isclose(beta, 0.0):
                # Pure Dirichlet: u = g/α
                field[on_boundary] = bc_value / alpha if not np.isclose(alpha, 0.0) else bc_value
            else:
                # Use penalty method as approximation
                penalty_weight = abs(alpha / beta) if not np.isclose(beta, 0.0) else 1e6
                field[on_boundary] = (field[on_boundary] + penalty_weight * bc_value) / (1 + penalty_weight)

        elif bc_type == BCType.NO_FLUX:
            # NO_FLUX is homogeneous Neumann, and this class already decided that case one branch
            # above: a meshfree method has no ghost layer, so enforcing a normal derivative needs
            # the solver's own derivative operators.
            #
            # ~~"We approximate by keeping current values (no modification)"~~ [FIXED 2026-08-15,
            # #1948] -- the comment stated the right answer ("boundary values should match nearby
            # interior") and then did something else. Keeping the current values does not make
            # du/dn = 0; it makes no claim at all, and the caller cannot distinguish that from a
            # condition that was applied and happened to change nothing. Measured over
            # tests/unit/test_geometry and tests/unit/test_alg (2857 tests): `apply` is reached 8
            # times, all from the conformance table, and never with NO_FLUX -- so refusing costs
            # nothing that was working.
            raise NotImplementedError(
                "NO_FLUX (homogeneous Neumann) for meshfree methods requires solver-specific "
                "derivative operators, for the same reason NEUMANN does. Use the solver's "
                "infrastructure; ImplicitApplicator enforces it along the boundary normal when the "
                "geometry is implicit."
            )

        else:
            raise ValueError(f"Unsupported BC type for meshfree: {bc_type}")

        return field

    def apply_particles(
        self,
        particles: NDArray[np.floating],
        boundary_conditions: BoundaryConditions,
    ) -> NDArray[np.floating]:
        """
        Apply boundary conditions to particle positions using unified BoundaryConditions.

        This is the unified API that accepts BoundaryConditions objects,
        mapping BCType to particle BC behavior automatically.

        Args:
            particles: Particle positions - shape (N, d)
            boundary_conditions: BC specification (unified BoundaryConditions)

        Returns:
            Updated particle positions

        BC Type Mapping:
            - BCType.NEUMANN (zero-flux) → Reflecting BC
            - BCType.NO_FLUX → Reflecting BC
            - BCType.DIRICHLET → Absorbing BC (particles removed at boundary)
            - a geometry periodic on every axis (`wrapped_axes`) → every particle wraps; a BC there that carries any
              condition is refused, as is one that names a face of a periodic axis (#3125)
            - BCType.ROBIN with β >> α → Reflecting BC
            - BCType.ROBIN with α >> β → Absorbing BC

        Examples:
            >>> from mfgarchon.geometry.boundary import neumann_bc
            >>> bc = neumann_bc(dimension=2)  # Zero-flux = reflecting
            >>> particles_updated = applicator.apply_particles(particles, bc)
        """
        if self._wraps_every_axis("apply_particles", boundary_conditions):
            return self._apply_periodic_bc(np.atleast_2d(particles))  # no wall for the BC to govern (#3125)
        segment = the_one_condition(boundary_conditions, "MeshfreeBoundaryApplicator.apply_particles")
        bc_type = segment.bc_type

        # One owner for BCType -> particle action, shared with ParticleApplicator. The two
        # copies had drifted on four of BCType's eight members; REFLECTING raised here and
        # reflected there, and a Robin BC left at its default coefficients absorbed here and
        # reflected there -- the same object building an absorbing wall on one path and an
        # impermeable one on the other.
        beta = None
        if bc_type == BCType.ROBIN:
            # The particle mapping dispatches on beta alone (#1960).
            _alpha, beta = segment_robin_coefficients(segment, where="the meshfree applicator")

        return self.apply_particle_bc(particles, particle_action_for_bc_type(bc_type, beta))


class SDFParticleBCHandler:
    """
    SDF-based particle boundary condition handler for complex geometry.

    Uses signed distance functions to detect boundary crossings and perform
    physics-based reflection with proper normal computation.

    Unlike rectangular domain handlers that only check axis-aligned bounds,
    this handler works with any geometry defined by an SDF function.

    The SDF convention is: negative inside, zero on boundary, positive outside.

    Examples:
        >>> def circle_sdf(x):  # x is a coordinate tuple
        ...     return np.hypot(x[0], x[1]) - 1.0
        >>> handler = SDFParticleBCHandler(circle_sdf, dimension=2)
        >>>
        >>> # Particles that crossed boundary get reflected
        >>> X_old = np.array([[0.5, 0], [0.9, 0]])
        >>> X_new = np.array([[0.6, 0], [1.2, 0]])  # Second one crossed
        >>> X_reflected = handler.apply_bc(X_old, X_new)
    """

    def __init__(
        self,
        sdf: Callable[..., NDArray],
        dimension: int,
        max_bisection_iterations: int = 20,
        bisection_tolerance: float = 1e-8,
        epsilon: float = 1e-5,
    ):
        """
        Initialize SDF-based particle BC handler.

        Args:
            sdf: Signed distance function, read by name with ``x`` a coordinate tuple: sdf(x) -> distances where
                negative = inside, zero = boundary, positive = outside
            dimension: Spatial dimension
            max_bisection_iterations: Max iterations for boundary point bisection
            bisection_tolerance: Tolerance for bisection convergence
            epsilon: Finite difference step for gradient computation
        """
        self.sdf = sdf
        self.dimension = dimension
        self.max_bisection_iterations = max_bisection_iterations
        self.bisection_tolerance = bisection_tolerance
        self.epsilon = epsilon

    def _signed_distance(self, points: NDArray, *, one_point: bool = False) -> NDArray:
        return read_region(self.sdf, points, role="sdf", one_point=one_point, moving=True)

    def apply_bc(
        self,
        X_old: NDArray[np.floating],
        X_new: NDArray[np.floating],
        velocities: NDArray[np.floating] | None = None,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating] | None]:
        """
        Apply boundary conditions to particles that crossed the boundary.

        For particles that moved from inside (sdf < 0) to outside (sdf > 0),
        finds the exact boundary crossing point and reflects them back.

        Args:
            X_old: Previous particle positions, shape (N, d)
            X_new: New particle positions (possibly outside), shape (N, d)
            velocities: Optional particle velocities for elastic reflection

        Returns:
            Tuple of (X_corrected, velocities_corrected)
            - X_corrected: Positions with boundary crossers reflected back
            - velocities_corrected: Velocities with normal component reversed (if provided)
        """
        X_old = np.atleast_2d(X_old)
        X_new = np.atleast_2d(X_new).copy()

        if velocities is not None:
            velocities = np.atleast_2d(velocities).copy()

        # Evaluate SDF at old and new positions
        sdf_old = self._signed_distance(X_old)
        sdf_new = self._signed_distance(X_new)

        # Detect boundary crossings: was inside (< 0), now outside (> 0)
        crossed = (sdf_old < 0) & (sdf_new > 0)
        crossed_indices = np.where(crossed)[0]

        if len(crossed_indices) == 0:
            return X_new, velocities

        # Process each crossing particle
        for i in crossed_indices:
            # Find boundary intersection point via bisection
            X_boundary = self._find_boundary_point(X_old[i], X_new[i])

            # Compute outward normal at boundary point
            normal = self._compute_normal(X_boundary)

            # Compute penetration vector (from boundary to current position)
            penetration = X_new[i] - X_boundary

            # Reflect: X_reflected = X_boundary + (penetration - 2*(penetration·n)*n)
            # This reflects the component of penetration normal to the boundary
            normal_component = np.dot(penetration, normal)
            X_new[i] = X_boundary + penetration - 2 * normal_component * normal

            # If still outside after reflection, project to boundary
            # (handles grazing angles and numerical issues)
            if np.ravel(self._signed_distance(X_new[i], one_point=True))[0] > 0:
                X_new[i] = X_boundary

            # Reflect velocity if provided (elastic collision)
            if velocities is not None:
                v_normal = np.dot(velocities[i], normal)
                velocities[i] = velocities[i] - 2 * v_normal * normal

        return X_new, velocities

    def _find_boundary_point(
        self,
        p_inside: NDArray[np.floating],
        p_outside: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Find boundary crossing point using bisection.

        Args:
            p_inside: Point inside domain (sdf < 0)
            p_outside: Point outside domain (sdf > 0)

        Returns:
            Point on boundary (sdf ≈ 0) between p_inside and p_outside
        """
        a, b = 0.0, 1.0  # t parameter: p(t) = p_inside + t * (p_outside - p_inside)
        direction = p_outside - p_inside

        for _ in range(self.max_bisection_iterations):
            t_mid = (a + b) / 2
            p_mid = p_inside + t_mid * direction
            sdf_mid = np.ravel(self._signed_distance(p_mid, one_point=True))[0]

            if abs(sdf_mid) < self.bisection_tolerance:
                return p_mid

            if sdf_mid < 0:
                a = t_mid  # Still inside, move toward outside
            else:
                b = t_mid  # Outside, move toward inside

        # Return best estimate
        t_final = (a + b) / 2
        return p_inside + t_final * direction

    def _compute_normal(
        self,
        point: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Compute outward unit normal at a point using finite differences on SDF.

        Args:
            point: Point at which to compute normal, shape (d,)

        Returns:
            Unit outward normal vector, shape (d,)
        """
        point = np.asarray(point, dtype=float).reshape(-1)
        grad = np.zeros(self.dimension)

        for i in range(self.dimension):
            shift = np.zeros(self.dimension)
            shift[i] = self.epsilon
            plus = np.ravel(self._signed_distance(point + shift, one_point=True))[0]
            minus = np.ravel(self._signed_distance(point - shift, one_point=True))[0]
            grad[i] = (plus - minus) / (2 * self.epsilon)

        # Normalize
        norm = np.linalg.norm(grad)
        if norm <= 1e-12:
            # Fail loud (Issue #1558): a vanishing SDF gradient has no well-defined outward
            # normal. Fabricating [1, 0, ...] reflects the particle along a geometry-independent
            # direction -- a silent-wrong that corrupts particle stepping. Raise, as #1047 ruled,
            # rather than manufacturing a normal.
            raise RuntimeError(
                f"SDFParticleBCHandler: vanishing SDF gradient (|grad| = {norm:.3e}) at point "
                f"{point.ravel()}; the outward normal is undefined there. This indicates a "
                f"degenerate geometry (locally flat / saddle SDF, or a point on the medial axis). "
                f"Check geometry.signed_distance for correctness near this point."
            )
        return grad / norm

    def contains(
        self,
        points: NDArray[np.floating],
    ) -> NDArray[np.bool_]:
        """
        Check if points are inside the domain (sdf < 0).

        Args:
            points: Points to check, shape (N, d)

        Returns:
            Boolean array, True if inside domain
        """
        return self._signed_distance(np.atleast_2d(points)) < 0


class ParticleReflector:
    """
    Optimized particle reflector for Lagrangian FP solvers.

    Handles reflection of particles that cross domain boundaries during
    time integration. Supports both simple projection and physics-based
    elastic reflection.

    Examples:
        >>> reflector = ParticleReflector(domain)
        >>> particles_new = reflector.reflect(particles, velocities, dt)
    """

    def __init__(
        self,
        geometry: GeometryProtocol,
        reflection_type: Literal["simple", "elastic"] = "simple",
    ):
        """
        Initialize particle reflector.

        Args:
            geometry: Domain geometry with boundary methods
            reflection_type: Type of reflection
                - "simple": Project to boundary (no velocity change)
                - "elastic": Reflect velocity at boundary normal
        """
        self.geometry = geometry
        self.reflection_type = reflection_type

    def reflect(
        self,
        positions: NDArray[np.floating],
        velocities: NDArray[np.floating] | None = None,
        dt: float = 1.0,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating] | None]:
        """
        Reflect particles at domain boundary.

        Args:
            positions: Particle positions after time step - shape (N, d)
            velocities: Particle velocities - shape (N, d), required for elastic
            dt: Time step (for elastic reflection distance calculation)

        Returns:
            Tuple of (updated_positions, updated_velocities)
        """
        positions = np.atleast_2d(positions)

        if self.reflection_type == "simple":
            # Simple projection back to interior
            new_positions = self.geometry.project_to_interior(positions)
            return new_positions, velocities

        elif self.reflection_type == "elastic":
            if velocities is None:
                raise ValueError("Elastic reflection requires velocities")

            velocities = np.atleast_2d(velocities)
            return self._elastic_reflect(positions, velocities, dt)

        else:
            raise ValueError(f"Unknown reflection type: {self.reflection_type}")

    def _elastic_reflect(
        self,
        positions: NDArray[np.floating],
        velocities: NDArray[np.floating],
        dt: float,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Elastic reflection with velocity reversal at boundary normal."""
        new_positions = positions.copy()
        new_velocities = velocities.copy()

        # Find particles at boundary
        on_boundary = self.geometry.is_on_boundary(positions)

        if not np.any(on_boundary):
            return new_positions, new_velocities

        # Project to interior
        new_positions[on_boundary] = self.geometry.project_to_interior(positions[on_boundary])

        # Reflect velocity: v_new = v - 2(v · n)n
        normals = self.geometry.get_boundary_normal(positions[on_boundary])
        v_normal = np.sum(velocities[on_boundary] * normals, axis=1, keepdims=True)
        new_velocities[on_boundary] = velocities[on_boundary] - 2 * v_normal * normals

        return new_positions, new_velocities


__all__ = [
    "MeshfreeApplicator",
    "ParticleReflector",
    "SDFParticleBCHandler",
]
