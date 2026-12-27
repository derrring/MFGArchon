"""
Boundary Handling Component for GFDM Solvers.

This component provides boundary-related functionality for GFDM-based HJB solvers:
- Outward normal computation for boundary points
- Local Coordinate Rotation (LCR) of boundary stencils
- Ghost nodes method for structural Neumann BC enforcement
- Wind-dependent BC for viscosity solutions
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.geometry.boundary.ghost import (
    compute_normal_from_bounds,
    create_reflection_ghost_points,
)
from mfgarchon.geometry.boundary.tolerances import BOUNDARY_TOL

if TYPE_CHECKING:
    from collections.abc import Callable


class BoundaryHandler:
    """
    Handles boundary operations for GFDM solvers (normals, LCR, ghost nodes).

    It provides:
    - Computation of outward normals at boundary points
    - Local Coordinate Rotation (LCR) of boundary stencils
    - Ghost nodes method for structural Neumann BC enforcement
    - Wind-dependent BC handling for Hamilton-Jacobi equations

    Parameters
    ----------
    collocation_points : np.ndarray
        Collocation points, shape (n_points, dimension)
    dimension : int
        Spatial dimension
    domain_bounds : list[tuple[float, float]]
        Domain bounds per dimension: [(xmin, xmax), (ymin, ymax), ...]
    boundary_indices : np.ndarray
        Indices of boundary collocation points
    neighborhoods : dict
        Neighborhood structure for each point
    boundary_conditions : Any
        Boundary conditions object (BoundaryConditions or dict)
    use_ghost_nodes : bool
        Whether to use ghost nodes for Neumann BC
    use_wind_dependent_bc : bool
        Whether to use wind-dependent BC
    gfdm_operator : Any
        GFDM operator instance (for derivative weights)
    bc_property_getter : Callable[[str, Any], Any]
        Function to get BC properties from boundary_conditions
    gradient_computer : Callable[[np.ndarray, int], np.ndarray] | None
        Function to compute gradient at a point (for wind-dependent BC)

    Attributes
    ----------
    collocation_points : np.ndarray
        Collocation points
    dimension : int
        Spatial dimension
    domain_bounds : list[tuple[float, float]]
        Domain bounds
    boundary_indices : np.ndarray
        Boundary point indices
    neighborhoods : dict
        Neighborhood structure
    boundary_conditions : Any
        BC object
    use_ghost_nodes : bool
        Ghost nodes flag
    use_wind_dependent_bc : bool
        Wind-dependent BC flag
    _gfdm_operator : Any
        GFDM operator
    _bc_property_getter : Callable
        BC property getter function
    _gradient_computer : Callable | None
        Gradient computation function
    _boundary_normals : np.ndarray | None
        Cached boundary normals
    _boundary_rotations : dict[int, np.ndarray]
        Rotation matrices for LCR
    _ghost_node_map : dict[int, dict]
        Ghost node mappings

    Examples
    --------
    >>> # Create boundary handler for GFDM solver
    >>> handler = BoundaryHandler(
    ...     collocation_points=points,
    ...     dimension=2,
    ...     domain_bounds=[(0, 1), (0, 1)],
    ...     boundary_indices=boundary_idx,
    ...     neighborhoods=neighborhoods,
    ...     boundary_conditions=bc_obj,
    ...     use_ghost_nodes=True,
    ...     use_wind_dependent_bc=False,
    ...     gfdm_operator=operator,
    ...     bc_property_getter=lambda prop, default: bc_obj.get(prop, default),
    ...     gradient_computer=None,
    ... )
    >>>
    >>> # Compute boundary normals
    >>> normals = handler.compute_boundary_normals()
    >>>
    >>> # Apply ghost nodes
    >>> handler.apply_ghost_nodes_to_neighborhoods()
    """

    def __init__(
        self,
        collocation_points: np.ndarray,
        dimension: int,
        domain_bounds: list[tuple[float, float]],
        boundary_indices: np.ndarray,
        neighborhoods: dict,
        boundary_conditions: Any,
        use_ghost_nodes: bool,
        use_wind_dependent_bc: bool,
        gfdm_operator: Any,
        bc_property_getter: Callable[[str, Any], Any],
        gradient_computer: Callable[[np.ndarray, int], np.ndarray] | None = None,
    ):
        """Initialize boundary handler."""
        self.collocation_points = np.asarray(collocation_points)
        self.dimension = dimension
        self.domain_bounds = domain_bounds
        self.boundary_indices = np.asarray(boundary_indices)
        self.neighborhoods = neighborhoods
        self.boundary_conditions = boundary_conditions
        self.use_ghost_nodes = use_ghost_nodes
        self.use_wind_dependent_bc = use_wind_dependent_bc
        self._gfdm_operator = gfdm_operator
        self._bc_property_getter = bc_property_getter
        self._gradient_computer = gradient_computer

        # Cached data
        self._boundary_normals: np.ndarray | None = None
        self._boundary_rotations: dict[int, np.ndarray] = {}
        self._ghost_node_map: dict[int, dict] = {}

        # Wind BC hyperviscosity parameter
        self._wind_bc_hyperviscosity: float = 0.0

    def compute_outward_normal(self, point_idx: int, tolerance: float = BOUNDARY_TOL) -> np.ndarray:
        """Compute outward normal vector at a single boundary point.

        The normal of the face ``BoundaryConditions.identify_boundary_face`` names, a unit vector along an axis.
        Without a ``BoundaryConditions`` object, or where the point lies on no face within ``tolerance``, it is
        ``compute_normal_from_bounds``, which is zero off the box's walls. So on a curved ``domain_sdf`` it is zero
        where ``compute_boundary_normals`` gives the normal of the SDF (#2677).

        Parameters
        ----------
        point_idx : int
            Index of boundary point.
        tolerance : float
            Distance from a face within which a point is on it, bounds included; the one ``identify_boundary_face``
            reads.

        Returns
        -------
        np.ndarray
            Outward normal, shape (dimension,).
        """
        point = self.collocation_points[point_idx]
        if self.boundary_conditions is not None:
            try:
                face = self.boundary_conditions.identify_boundary_face(
                    point=point,
                    tolerance=tolerance,
                    domain_bounds=np.asarray(self.domain_bounds, dtype=float)
                    if self.domain_bounds is not None
                    else None,
                )
                if face is not None:
                    return self.boundary_conditions.outward_normal_for_face(face, dimension=self.dimension)
            except AttributeError:
                # A BC object without these two methods is read as none.
                pass
        # No BC object, or no face at this point
        return compute_normal_from_bounds(point, self.domain_bounds)

    def compute_boundary_normals(self, tolerance: float = BOUNDARY_TOL) -> np.ndarray | None:
        """Compute outward normal vectors for all boundary points.

        Resolution order:

        1. **BoundaryConditions.identify_boundary_face** + **outward_normal_for_face**: on a rectangular (or hybrid)
           domain, the normal of the axis-aligned face the point lies on, as HJBGFDMSolver classifies its boundary
           points.
        2. **BoundaryConditions.get_outward_normal**: where no axis-aligned face matches, the normal from the SDF's
           gradient.
        3. **compute_normal_from_bounds**: where neither gives one, or no BoundaryConditions object is attached.

        The face comes first because on a difference domain ``domain_sdf`` can be the obstacle's, whose gradient at a
        point of the outer wall is not that wall's normal.

        Parameters
        ----------
        tolerance : float
            Distance from a face within which a point is on it, bounds included; the one ``identify_boundary_face``
            reads.

        Returns
        -------
        np.ndarray | None
            Array of shape (n_boundary, dimension) with unit normal vectors,
            or None if no boundary points.
        """
        if len(self.boundary_indices) == 0:
            return None

        normals = np.zeros((len(self.boundary_indices), self.dimension))
        bc_obj = self.boundary_conditions
        bounds = np.asarray(self.domain_bounds, dtype=float) if self.domain_bounds is not None else None

        for local_idx, global_idx in enumerate(self.boundary_indices):
            point = self.collocation_points[global_idx]

            # Path 1: the face's normal
            if bc_obj is not None:
                try:
                    face = bc_obj.identify_boundary_face(point=point, tolerance=tolerance, domain_bounds=bounds)
                except (AttributeError, TypeError):
                    face = None
                if face is not None:
                    try:
                        normals[local_idx] = bc_obj.outward_normal_for_face(face, dimension=self.dimension)
                        continue
                    except AttributeError:
                        pass  # a BC object without outward_normal_for_face

                # Path 2: the SDF's normal
                try:
                    normal = bc_obj.get_outward_normal(point)
                except AttributeError:
                    normal = None
                if normal is not None:
                    normals[local_idx] = normal
                    continue

            # Path 3: from the bounds
            normals[local_idx] = self.compute_outward_normal(global_idx)

        return normals

    def create_bc_config(self) -> dict | None:
        """
        Create the BC configuration dict that HJBGFDMSolver reads: the global type, where there is one, and the
        normals.

        Returns
        -------
        dict | None
            BC configuration dict with keys: type, values, normals
            or None if BC not specified
        """
        # Resolve BC type from boundary_conditions
        bc_type = self._bc_property_getter("type", None)

        if bc_type is None:
            # `.type` is undefined for mixed BC (multiple segments), so _bc_property_getter returned None. The type is
            # then the default BC's, or "mixed" where the BC carries segments, or None where there is no BC. No
            # enforcement path reads "mixed" as a uniform type: each routes mixed BC through use_per_point_bc /
            # _get_bc_type_for_point.
            from mfgarchon.geometry.boundary import BCType

            default_bc = getattr(self.boundary_conditions, "default_bc", None)
            if isinstance(default_bc, BCType):
                bc_type = default_bc.value.lower()
            elif getattr(self.boundary_conditions, "segments", None):
                bc_type = "mixed"
            else:
                # Unspecified
                return None

        if isinstance(bc_type, str):
            bc_type = bc_type.lower()

        bc_value = self._bc_property_getter("value", None)

        if callable(bc_value):
            bc_values = bc_value
        else:
            bc_values = bc_value

        return {
            "type": bc_type,
            "values": bc_values,
            "normals": self._boundary_normals,
        }

    def build_neumann_bc_weights(self) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
        """
        Build GFDM weights for normal derivative at boundary points: du/dn approx sum_j w_j u_j.

        Returns
        -------
        dict[int, tuple[np.ndarray, np.ndarray, float]]
            Dictionary mapping boundary point index to (neighbor_indices, weights, center_weight)
        """
        bc_weights: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

        for i in self.boundary_indices:
            weights_data = self._gfdm_operator.get_derivative_weights(i)
            if weights_data is None:
                raise ValueError(
                    f"build_neumann_bc_weights: operator returned None for "
                    f"boundary point {int(i)} at "
                    f"{self.collocation_points[int(i)].tolist()}. Cannot enforce "
                    f"Neumann BC without derivative weights. Likely degenerate "
                    f"stencil (collocation generator gave a point with no "
                    f"valid neighbors) or operator construction failure. "
                    f"Silent skip would leave this point with no BC; raising "
                    f"per #547 / Issue #1113."
                )

            neighbor_indices = weights_data["neighbor_indices"]
            grad_weights = weights_data["grad_weights"]  # shape: (d, n_neighbors)

            # Get outward normal at this point
            normal = self.compute_outward_normal(i)

            # Normal derivative weights: du/dn = n . grad_u
            normal_weights = np.zeros(len(neighbor_indices))
            for k in range(len(neighbor_indices)):
                for d in range(self.dimension):
                    normal_weights[k] += normal[d] * grad_weights[d, k]

            # Center contribution
            center_weight = -np.sum(normal_weights[neighbor_indices >= 0])

            bc_weights[i] = (neighbor_indices, normal_weights, center_weight)

        return bc_weights

    def count_deep_neighbors(self, point_idx: int, neighbor_points: np.ndarray, min_depth: float) -> int:
        """
        Count neighbors with sufficient depth in the inward normal direction.

        For boundary points, "deep" neighbors are those that lie sufficiently into the interior (in the direction
        opposite to the outward normal). With ``adaptive_neighborhoods``, the neighborhood builder enlarges a stencil
        that has too few of them.

        Parameters
        ----------
        point_idx : int
            Index of the center point
        neighbor_points : np.ndarray
            Array of neighbor coordinates, shape (n_neighbors, dim)
        min_depth : float
            Minimum required depth (projection onto inward normal)

        Returns
        -------
        int
            Number of neighbors with depth >= min_depth
        """
        center = self.collocation_points[point_idx]
        outward_normal = self.compute_outward_normal(point_idx)

        # Inward normal (direction into the domain)
        inward_normal = -outward_normal

        # Compute depth: projection of (neighbor - center) onto inward normal
        offsets = neighbor_points - center  # shape: (n_neighbors, dim)
        depths = offsets @ inward_normal  # shape: (n_neighbors,)

        return int(np.sum(depths >= min_depth))

    # =========================================================================
    # Local Coordinate Rotation (LCR) Methods
    # =========================================================================

    def build_rotation_matrix(self, normal: np.ndarray) -> np.ndarray:
        """
        Build the rotation matrix that carries the first axis onto the given normal vector: ``R @ e_1 == normal``,
        except for the normal (-1, 0, 0) in three dimensions, where it leaves the first axis in place.

        `apply_local_coordinate_rotation` multiplies the neighbor offsets by R. That brings the normal onto the first
        axis where the wall is perpendicular to an axis, and not on a slanted wall, where it would take the transpose.
        A solve's derivatives are turned back by the same R, so on a stencil of full rank they do not depend on it.

        Parameters
        ----------
        normal : np.ndarray
            Unit outward normal vector, shape (dimension,)

        Returns
        -------
        np.ndarray
            Orthogonal matrix R, shape (dimension, dimension); in four dimensions or more it is a reflection.
        """
        dim = len(normal)

        if dim == 1:
            # 1D: the sign
            return np.array([[np.sign(normal[0]) if abs(normal[0]) > 1e-10 else 1.0]])

        elif dim == 2:
            # 2D: the rotation that maps e_x to normal
            n_x, n_y = normal
            return np.array([[n_x, -n_y], [n_y, n_x]])

        elif dim == 3:
            # 3D: Rodrigues' formula
            e_x = np.array([1.0, 0.0, 0.0])

            # Aligned with e_x, where the formula divides by 0
            dot = np.dot(e_x, normal)
            if abs(dot - 1.0) < 1e-10:
                return np.eye(3)
            if abs(dot + 1.0) < 1e-10:
                return np.diag([1.0, -1.0, -1.0])

            v = np.cross(e_x, normal)
            s = np.linalg.norm(v)
            c = dot

            v_skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + v_skew + v_skew @ v_skew * (1 - c) / (s * s)
            return R

        else:
            # Higher dimensions: a Householder reflection
            e_1 = np.zeros(dim)
            e_1[0] = 1.0

            if np.allclose(normal, e_1):
                return np.eye(dim)
            if np.allclose(normal, -e_1):
                R = np.eye(dim)
                R[0, 0] = -1.0
                return R

            # Householder: R = I - 2*v*v^T / (v^T*v)
            v = e_1 - normal
            v = v / np.linalg.norm(v)
            return np.eye(dim) - 2.0 * np.outer(v, v)

    def apply_local_coordinate_rotation(self) -> None:
        """
        Apply Local Coordinate Rotation (LCR) to boundary point stencils.

        Rotates each boundary point's neighbor offsets by `build_rotation_matrix` before the Taylor weights are
        computed. The least-squares fit is over every monomial up to its order, a space that a rotation keeps, so on a
        stencil of full rank the rotation itself changes a solve's derivatives by round-off only. The rotated stencil's
        kernel is `NeighborhoodBuilder.compute_weights`'s, which is not everywhere the GFDM operator's, so a solve with
        rotation can still differ from one without.

        Must be called after neighborhood structure is built and before
        derivative computations.
        """
        if len(self.boundary_indices) == 0:
            return

        boundary_set = set(self.boundary_indices)

        for i in boundary_set:
            normal = self.compute_outward_normal(i)

            # A zero normal: the classifier found no face for this point. Refused, since the point would be left on an
            # unrotated stencil with no word.
            if np.linalg.norm(normal) < 1e-10:
                raise ValueError(
                    f"apply_local_coordinate_rotation: zero outward normal at "
                    f"boundary point {int(i)} ({self.collocation_points[int(i)].tolist()}). "
                    f"Indicates BC classifier failure — point not assigned to "
                    f"any face. Check tolerance settings and BoundaryConditions "
                    f"segment coverage. Raising per #547 / Issue #1113."
                )

            R = self.build_rotation_matrix(normal)
            self._boundary_rotations[i] = R

            neighborhood = self.neighborhoods[i]
            neighbor_points = neighborhood["points"]
            center = self.collocation_points[i]

            offsets = neighbor_points - center
            rotated_offsets = (R @ offsets.T).T  # shape: (n_neighbors, dim)

            neighborhood["rotated_offsets"] = rotated_offsets
            neighborhood["rotation_matrix"] = R

    def rotate_derivatives_back(
        self, derivatives: dict[tuple[int, ...], float], R: np.ndarray
    ) -> dict[tuple[int, ...], float]:
        """
        Rotate derivatives from rotated frame back to original coordinates.

        For LCR boundary points, derivatives are computed in a rotated frame. In two dimensions this method transforms
        them back to the original one; in any other it returns them as they are, in the rotated frame.

        Parameters
        ----------
        derivatives : dict[tuple[int, ...], float]
            Dictionary mapping multi-indices to derivative values
        R : np.ndarray
            Rotation matrix used for the forward transformation

        Returns
        -------
        dict[tuple[int, ...], float]
            Rotated derivatives dictionary

        Mathematical transformation:
        - First derivatives (gradient): grad_orig = R^T @ grad_rotated
        - Second derivatives (Hessian): H_orig = R^T @ H_rotated @ R
        """
        if self.dimension != 2:
            # Only the 2D transformation is implemented
            return derivatives

        rotated = dict(derivatives)
        R_T = R.T

        u_xp = derivatives.get((1, 0), 0.0)
        u_yp = derivatives.get((0, 1), 0.0)

        grad_rotated = np.array([u_xp, u_yp])
        grad_orig = R_T @ grad_rotated
        rotated[(1, 0)] = float(grad_orig[0])
        rotated[(0, 1)] = float(grad_orig[1])

        u_xxp = derivatives.get((2, 0), 0.0)
        u_xyp = derivatives.get((1, 1), 0.0)
        u_yyp = derivatives.get((0, 2), 0.0)

        H_rotated = np.array([[u_xxp, u_xyp], [u_xyp, u_yyp]])

        H_orig = R_T @ H_rotated @ R
        rotated[(2, 0)] = float(H_orig[0, 0])
        rotated[(1, 1)] = float(H_orig[0, 1])
        rotated[(0, 2)] = float(H_orig[1, 1])

        return rotated

    # =========================================================================
    # Ghost Nodes Methods
    # =========================================================================

    def create_ghost_neighbors(
        self, point_idx: int, neighbor_points: np.ndarray, neighbor_indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create ghost neighbors for a boundary point: the mirror images, outside the domain, of its interior neighbors.
        With the mirror's value at each, the stencil's normal derivative is that of an even function, 0.

        Delegates position computation to geometry/boundary/ghost.create_reflection_ghost_points().

        Parameters
        ----------
        point_idx : int
            Index of boundary point
        neighbor_points : np.ndarray
            Array of neighbor coordinates (n_neighbors, dim)
        neighbor_indices : np.ndarray
            Array of neighbor point indices (n_neighbors,)

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Tuple of (ghost_points, ghost_indices, mirror_indices)

        The indices are ``-(point_idx * 10000 + k)``, so point 0's first ghost has index 0 and reads as the node
        itself (#2749).
        """
        center = self.collocation_points[point_idx]
        normal = self.compute_outward_normal(point_idx)

        # Neighbors on the interior side of the tangent plane
        offsets = neighbor_points - center
        normal_components = offsets @ normal
        interior_mask = normal_components < -1e-10
        interior_points = neighbor_points[interior_mask]
        interior_indices = neighbor_indices[interior_mask]

        if len(interior_points) == 0:
            # No neighbor lies strictly inside the half-space of the outward normal, as where every neighbor sits along
            # the wall plane, so there is nothing to reflect. Refused, since a point with no ghost could not be told
            # from a ghosted one at the call site.
            raise ValueError(
                f"create_ghost_neighbors: no interior-side neighbor at "
                f"boundary point {int(point_idx)} "
                f"({self.collocation_points[int(point_idx)].tolist()}); "
                f"normal={normal.tolist()}. Stencil has {len(neighbor_indices)} "
                f"neighbors but all lie on the boundary plane "
                f"(offsets @ normal >= -1e-10). Cannot build reflection "
                f"ghosts. Likely an extremely degenerate collocation; "
                f"consider densifying interior near this boundary. Raising "
                f"per #547 / Issue #1113."
            )

        ghost_points = create_reflection_ghost_points(center, interior_points, normal)

        # Ghost points take negative indices
        n_ghosts = len(ghost_points)
        ghost_indices = -(point_idx * 10000 + np.arange(n_ghosts))

        return ghost_points, ghost_indices, interior_indices

    def apply_ghost_nodes_to_neighborhoods(self, bc_type_for_point: Callable[[int], str] | None = None) -> None:
        """Apply ghost-node augmentation to boundary point neighborhoods.

        For each boundary point classified as Neumann/no-flux, augments the
        neighborhood with mirror-image ghost neighbors that structurally
        enforce du/dn = 0. Skipped for Dirichlet (e.g. exit) segments.

        With ``bc_type_for_point`` each boundary point is read by its own type, which mixed BC needs. Without it one
        global type is read for every point, which is right only for uniform BC.

        Must be called after neighborhood structure is built and before
        Taylor matrix construction.

        Parameters
        ----------
        bc_type_for_point : Callable[[int], str] | None
            Per-point BC type resolver (returns "neumann"/"no_flux"/ "dirichlet"/etc. for a given collocation point
            index). The HJBGFDMSolver passes ``self._get_bc_type_for_point``.
        """
        if len(self.boundary_indices) == 0:
            return

        if bc_type_for_point is None:
            # Uniform BC: one type for every point
            bc_type_val = self._bc_property_getter("type", None)
            if bc_type_val is not None:
                global_bc_type = bc_type_val.lower() if isinstance(bc_type_val, str) else str(bc_type_val).lower()
            else:
                try:
                    from mfgarchon.geometry.boundary import BCType

                    default_bc = self.boundary_conditions.default_bc
                    global_bc_type = (
                        default_bc.value.lower() if isinstance(default_bc, BCType) else str(default_bc).lower()
                    )
                except AttributeError:
                    return
            # Ghost nodes apply to Neumann/no-flux only
            if global_bc_type not in ("neumann", "no_flux"):
                return
            bc_type_for_point = lambda _i: global_bc_type  # noqa: E731

        boundary_set = {int(i) for i in self.boundary_indices}

        for i in boundary_set:
            try:
                pt_bc_type = bc_type_for_point(int(i))
            except (KeyError, ValueError):
                # A point that is not classified (e.g. boundary_indices changed since) is left without ghosts
                continue
            if pt_bc_type not in ("neumann", "no_flux"):
                continue
            neighborhood = self.neighborhoods[i]
            neighbor_points = neighborhood["points"]
            neighbor_indices = neighborhood["indices"]

            ghost_points, ghost_indices, mirror_indices = self.create_ghost_neighbors(
                i, neighbor_points, neighbor_indices
            )

            augmented_points = np.vstack([neighbor_points, ghost_points])
            augmented_indices = np.concatenate([neighbor_indices, ghost_indices])

            center = self.collocation_points[i]
            augmented_distances = np.linalg.norm(augmented_points - center, axis=1)

            neighborhood["points"] = augmented_points
            neighborhood["indices"] = augmented_indices
            neighborhood["distances"] = augmented_distances
            neighborhood["size"] = len(augmented_points)
            neighborhood["has_ghost"] = True
            neighborhood["ghost_count"] = len(ghost_points)

            ghost_to_mirror = {}
            for ghost_idx, mirror_idx in zip(ghost_indices, mirror_indices, strict=True):
                ghost_to_mirror[int(ghost_idx)] = int(mirror_idx)

            self._ghost_node_map[i] = {
                "ghost_indices": ghost_indices,
                "mirror_indices": mirror_indices,
                "ghost_to_mirror": ghost_to_mirror,
                "n_ghosts": len(ghost_points),
            }

    def get_values_with_ghosts(
        self, u_values: np.ndarray, neighbor_indices: np.ndarray, point_idx: int | None = None
    ) -> np.ndarray:
        """
        Get u values for neighbors, mapping ghost indices to mirror values.

        A ghost point (negative index) takes the value of its mirror point, which enforces du/dn = 0. With
        ``use_wind_dependent_bc`` and a ``gradient_computer``, which `HJBGFDMSolver` does not give, a ghost of a
        boundary point where grad u . n >= 0 is extrapolated linearly through that point instead.

        Parameters
        ----------
        u_values : np.ndarray
            Solution vector at all collocation points
        neighbor_indices : np.ndarray
            Array of neighbor indices (may include negative ghost indices)
        point_idx : int | None
            Index of the point whose neighbors are being queried

        Returns
        -------
        np.ndarray
            Array of u values at neighbor locations
        """
        if not self.use_ghost_nodes or not self._ghost_node_map:
            return u_values[neighbor_indices]

        ghost_to_mirror_global: dict[int, int] = {}
        for ghost_info in self._ghost_node_map.values():
            ghost_to_mirror_global.update(ghost_info["ghost_to_mirror"])

        use_wind_check = self.use_wind_dependent_bc and point_idx is not None and point_idx in self._ghost_node_map

        if use_wind_check and self._gradient_computer is not None:
            grad_u = self._gradient_computer(u_values, point_idx)
            normal = self.compute_outward_normal(point_idx)
            grad_dot_normal = np.dot(grad_u, normal)
            enforce_bc = grad_dot_normal < 0
        else:
            enforce_bc = True

        u_neighbors = np.zeros(len(neighbor_indices))
        for i, idx in enumerate(neighbor_indices):
            if idx < 0:
                if enforce_bc:
                    mirror_idx = ghost_to_mirror_global.get(int(idx))
                    if mirror_idx is not None:
                        u_neighbors[i] = u_values[mirror_idx]
                    else:
                        u_neighbors[i] = 0.0
                else:
                    # Linear extrapolation
                    mirror_idx = ghost_to_mirror_global.get(int(idx))
                    if mirror_idx is not None and point_idx is not None:
                        u_boundary = u_values[point_idx]
                        u_mirror = u_values[mirror_idx]

                        epsilon = self._wind_bc_hyperviscosity
                        if epsilon > 0:
                            u_neighbors[i] = (2.0 - epsilon) * u_boundary - (1.0 - epsilon) * u_mirror
                        else:
                            u_neighbors[i] = 2.0 * u_boundary - u_mirror
                    elif point_idx is not None:
                        u_neighbors[i] = u_values[point_idx]
                    else:
                        u_neighbors[i] = 0.0
            else:
                u_neighbors[i] = u_values[int(idx)]

        return u_neighbors

    @property
    def boundary_normals(self) -> np.ndarray | None:
        """Get cached boundary normals (computed during initialization)."""
        return self._boundary_normals

    @boundary_normals.setter
    def boundary_normals(self, normals: np.ndarray | None) -> None:
        """Set boundary normals."""
        self._boundary_normals = normals

    @property
    def boundary_rotations(self) -> dict[int, np.ndarray]:
        """Get boundary rotation matrices (populated by LCR)."""
        return self._boundary_rotations

    @property
    def ghost_node_map(self) -> dict[int, dict]:
        """Get ghost node mapping (populated by ghost nodes)."""
        return self._ghost_node_map
