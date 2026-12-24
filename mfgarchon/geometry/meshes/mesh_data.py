"""
Base geometry classes for MFGarchon mesh generation pipeline.

This module defines the abstract base classes and core data structures
for the Gmsh → Meshio → PyVista mesh generation system.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.types.held import _RefusesWritesOnceBuilt

if TYPE_CHECKING:
    from numpy.typing import NDArray


class MeshVisualizationMode(Enum):
    """
    Mesh visualization display modes for PyVista rendering.

    Modes control edge display and quality metric coloring:
        SURFACE: Show only surface (no edges, no quality coloring)
        WITH_EDGES: Show surface with edges (default)
        QUALITY: Show quality-colored surface (no edges)
        QUALITY_WITH_EDGES: Show quality-colored surface with edges

    Examples:
        >>> mesh.visualize_mesh(mode=MeshVisualizationMode.WITH_EDGES)
        >>> mesh.visualize_mesh(mode="quality")  # String shorthand
    """

    SURFACE = auto()  # show_edges=False, show_quality=False
    WITH_EDGES = auto()  # show_edges=True, show_quality=False (default)
    QUALITY = auto()  # show_edges=False, show_quality=True
    QUALITY_WITH_EDGES = auto()  # show_edges=True, show_quality=True


#: The element types, with their dimension and their number of nodes, `MeshData.compute_element_volumes` has a formula
#: for, and the method that computes them (#3092)
_VOLUME_FORMULAS: dict[tuple[str, int, int], str] = {
    ("triangle", 2, 3): "_compute_triangle_areas",
    ("tetrahedron", 3, 4): "_compute_tetrahedron_volumes",
    ("line", 1, 2): "_compute_line_lengths",
    ("quad", 2, 4): "_compute_tensor_cell_volumes",
    ("hexahedron", 3, 8): "_compute_tensor_cell_volumes",
}

#: The corners of the unit cell in the order a tensor-product element lists its nodes, scikit-fem's, which the FEM solvers
#: read ``elements`` in
_TENSOR_CORNERS: dict[str, NDArray[np.floating]] = {
    "quad": np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float),
    "hexahedron": np.array(
        [[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float
    ),
}


@dataclass
class MeshData(_RefusesWritesOnceBuilt):
    """
    Universal mesh data container compatible with Gmsh → Meshio → PyVista pipeline.

    This class serves as the central data structure for mesh information,
    providing seamless conversion between different mesh formats.

    Supports arbitrary dimensions, though mesh generation tools (Gmsh) are
    limited to d≤3. For d>3, use point clouds or implicit domains.

    Attributes:
        vertices: (N_vertices, dim) coordinates [any dimension]
        elements: Element connectivity (varies by element type)
        element_type: Type of elements ("triangle", "tetrahedron", "point", etc.)
        boundary_tags: Boundary region identifiers
        element_tags: Element region identifiers
        boundary_faces: Boundary face connectivity (2D: edges, 3D: faces, d>3: experimental)
        dimension: Spatial dimension (any positive integer, though d>3 is experimental)
        quality_metrics: Mesh quality analysis data
        element_volumes: Element measures (areas, volumes, hypervolumes)
        metadata: Additional mesh information and parameters
    """

    vertices: NDArray[np.floating]  # (N_vertices, dim) coordinates
    elements: NDArray[np.integer]  # Element connectivity
    element_type: str  # "triangle", "tetrahedron", etc.
    boundary_tags: NDArray[np.integer]  # Boundary region IDs
    element_tags: NDArray[np.integer]  # Element region IDs
    boundary_faces: NDArray[np.integer]  # Boundary connectivity
    dimension: int  # 2 or 3
    quality_metrics: dict[str, Any] | None = None
    element_volumes: NDArray[np.floating] | None = None
    metadata: dict[str, Any] | None = None
    #: Filled by `compute_mesh_quality()`, after the build too, and read only by the export: a listed cache (#3092)
    _listed_caches: ClassVar[frozenset[str]] = frozenset({"quality_metrics"})

    def __post_init__(self):
        """Initialize derived quantities and validate mesh data."""
        if self.quality_metrics is None:
            self.quality_metrics = {}
        if self.metadata is None:
            self.metadata = {}

        # Validate dimensions
        if self.dimension < 1:
            raise ValueError(f"Dimension must be positive, got {self.dimension}")

        # Warn about experimental status for high dimensions
        if self.dimension > 3:
            import warnings

            warnings.warn(
                f"MeshData with dimension={self.dimension} is experimental. "
                f"Mesh generation tools (Gmsh) do not support d>3. "
                f"Consider using point clouds or implicit domains.",
                category=UserWarning,
                stacklevel=2,
            )

        if self.vertices.shape[1] != self.dimension:
            raise ValueError(
                f"Vertex coordinates dimension {self.vertices.shape[1]} "
                f"doesn't match specified dimension {self.dimension}"
            )

    @property
    def num_vertices(self) -> int:
        """Number of vertices in the mesh."""
        return self.vertices.shape[0]

    @property
    def num_elements(self) -> int:
        """Number of elements in the mesh."""
        return self.elements.shape[0]

    @property
    def bounds(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Bounding box of the mesh: (min_coords, max_coords)."""
        return np.min(self.vertices, axis=0), np.max(self.vertices, axis=0)

    def has_a_volume_formula(self) -> bool:
        """Whether `compute_element_volumes` has a formula for this mesh's element type and dimension: the table
        `_VOLUME_FORMULAS`, which a problem's build reads too, to fill the volumes before it holds the mesh (#3092)."""
        return self._formula_key() in _VOLUME_FORMULAS

    def _formula_key(self) -> tuple[str, int, int]:
        return self.element_type, self.dimension, self.elements.shape[1]

    def compute_element_volumes(self) -> NDArray[np.floating]:
        """Compute element lengths (1D), areas (2D) or volumes (3D): the one writer of ``element_volumes``, for an element type
        `_VOLUME_FORMULAS` has a formula for. A problem's build calls it, so a mesh a built problem holds has them; for
        another type it raises without writing."""
        if self.element_volumes is None:
            self.element_volumes = self._volumes_of_the_cells()
        return self.element_volumes

    def _volumes_of_the_cells(self) -> NDArray[np.floating]:
        if not self.has_a_volume_formula():
            raise NotImplementedError(
                f"Volume computation not implemented for {self.element_type} elements in {self.dimension}D with "
                f"{self.elements.shape[1]} nodes each, so the mesh has no measure (#3065). There is a formula for order-1 "
                "line, triangle, quad, tetrahedron and hexahedron elements: split or convert the mesh into those."
            )
        return getattr(self, _VOLUME_FORMULAS[self._formula_key()])()

    def points_in_no_cell(self) -> int:
        """How many vertices no element uses. An order-2 mesh that lists its edge midpoints as vertices has them."""
        return self.num_vertices - np.unique(self.elements).size

    def nodal_measure(self) -> NDArray[np.floating]:
        """The mesh's measure at its vertices: the integral of each vertex's order-1 basis function, which sums to the
        measure of the cells (#3065). A vertex in no cell has none, and reads 0.

        On a simplex each vertex owns an equal share of the cell; on a quad or a hexahedron, the integral of its
        multilinear function through the cell's own map. The orientation a cell lists its vertices in does not matter.
        A cell of volume 0, or one folded over itself, is refused. A sliver is measured by the volume
        its vertices give; the FEM solvers refuse it (`fem.assembly.create_basis`, #1489). The measure is read from the vertices,
        not from ``element_volumes``, which a caller can set.
        """
        volumes = self._volumes_of_the_cells()
        bad = np.flatnonzero(~(volumes > 0) | ~np.isfinite(volumes))
        if bad.size:
            raise ValueError(
                f"{bad.size} of the mesh's {volumes.size} {self.element_type} elements have no volume, the first element "
                f"{bad[0]}, of volume {volumes[bad[0]]}. The mesh has no measure there (#3065). Remove them."
            )
        if self.element_type in _TENSOR_CORNERS:
            shares = self._tensor_cell_shares()
        else:
            corners = self.elements.shape[1]
            shares = np.repeat(volumes[:, None] / corners, corners, axis=1)
        return np.bincount(np.ravel(self.elements), weights=np.ravel(shares), minlength=self.num_vertices)

    def _tensor_cell_shares(self) -> NDArray[np.floating]:
        """The integral of each corner's multilinear function over each quad or hexahedron, ``(n_elements, corners)``, by
        the two-point Gauss rule per axis, which is exact for it.

        A cell is refused as folded where its Jacobian changes sign among the Gauss points and the corners, by more than
        the rounding of its vertices can give: a quad with a straight corner has a Jacobian of 0 there and is not folded.
        That is every fold of a quad, a quad with a reflex corner among them. Inside a folded cell the Jacobian is 0 along
        a curve, and the diffusion terms carry its inverse, so FEM's diffusion matrix there changes with the quadrature
        order without settling, though the cell's area can still come out right. A hexahedron's Jacobian positive at those points is not proof that it is positive
        in the whole cell."""
        corners = _TENSOR_CORNERS[self.element_type]
        gauss = 0.5 + (corners - 0.5) / np.sqrt(3.0)  # one Gauss point near each corner
        at = np.concatenate([gauss, corners])[:, None, :]  # and the corners, where a quad's Jacobian is extreme
        factors = np.where(corners == 1.0, at, 1.0 - at)  # (points, corners, axes)
        slopes = np.where(corners == 1.0, 1.0, -1.0)
        gradients = np.stack(
            [slopes[:, k] * np.prod(np.delete(factors, k, axis=2), axis=2) for k in range(self.dimension)], axis=2
        )
        cells = self.vertices[self.elements]
        edges = cells - cells[:, :1]  # from the first corner, so a mesh far from the origin loses nothing
        jacobian = np.linalg.det(np.einsum("eci,pcj->epij", edges, gradients))
        # What moving each vertex by an ulp or so can change a Jacobian by
        reach = np.linalg.norm(cells, axis=2).max(axis=1)
        size = np.linalg.norm(edges, axis=2).max(axis=1)
        rounding = 16 * self.dimension * np.finfo(float).eps * reach * size ** (self.dimension - 1)
        folded = np.flatnonzero((jacobian.min(axis=1) < -rounding) & (jacobian.max(axis=1) > rounding))
        if folded.size:
            raise ValueError(
                f"{folded.size} of the mesh's {self.num_elements} {self.element_type} elements fold over themselves, the "
                f"first element {folded[0]}: its map covers some points twice, and FEM's diffusion matrix on it has no "
                "definite value (#3065). Check the order of its nodes, or split the cell into simplices."
            )
        n = len(corners)
        return np.abs(jacobian[:, :n]) @ np.prod(factors[:n], axis=2) / n

    def _compute_tensor_cell_volumes(self) -> NDArray[np.floating]:
        """Compute areas of quads or volumes of hexahedra."""
        return self._tensor_cell_shares().sum(axis=1)

    def _compute_line_lengths(self) -> NDArray[np.floating]:
        """Compute lengths of line elements."""
        x = self.vertices[:, 0]
        return np.abs(x[self.elements[:, 1]] - x[self.elements[:, 0]])

    def _compute_triangle_areas(self) -> NDArray[np.floating]:
        """Compute areas of triangular elements."""
        # 2D triangle area = 0.5 * |x_a*y_b - y_a*x_b|. Only 2D triangles reach here
        # (see `_VOLUME_FORMULAS`), so compute the scalar cross explicitly:
        # numpy 2.x removed np.cross for 2D inputs.
        a, b = self._edges_from_the_first_vertex()
        return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])

    def _compute_tetrahedron_volumes(self) -> NDArray[np.floating]:
        """Compute volumes of tetrahedral elements."""
        # Volume = (1/6) * |det(v1-v0, v2-v0, v3-v0)|
        return np.abs(np.linalg.det(np.stack(self._edges_from_the_first_vertex(), axis=2))) / 6.0

    def _edges_from_the_first_vertex(self) -> list[NDArray[np.floating]]:
        corners = self.vertices[self.elements]
        return [corners[:, k] - corners[:, 0] for k in range(1, corners.shape[1])]

    def to_meshio(self):
        """Convert to meshio format for I/O operations.

        Note: boundary_tags are not included in the meshio export as they
        represent boundary elements (edges/faces) rather than vertices or cells.
        Only element_tags (region identifiers) are exported as cell_data.
        """
        try:
            import meshio
        except ImportError as err:
            raise ImportError("meshio is required for mesh I/O operations") from err

        cells = [(self.element_type, self.elements)]

        # meshio cell_data format: {"data_name": [array_for_block1, array_for_block2, ...]}
        cell_data = {}
        if len(self.element_tags) > 0:
            cell_data["region"] = [self.element_tags]

        # Note: boundary_tags are not included because they don't map to
        # meshio's data model (not vertex data, not bulk element data)

        return meshio.Mesh(
            points=self.vertices,
            cells=cells,
            cell_data=cell_data if cell_data else None,
        )

    def to_pyvista(self):
        """Convert to PyVista format for visualization."""
        try:
            import pyvista as pv
        except ImportError as err:
            raise ImportError("pyvista is required for mesh visualization") from err

        if self.element_type == "triangle":
            # Create PyVista PolyData for 2D triangular mesh
            faces = np.hstack(
                [
                    np.full((self.num_elements, 1), 3),  # 3 vertices per triangle
                    self.elements,
                ]
            )
            mesh = pv.PolyData(self.vertices, faces)

        elif self.element_type == "tetrahedron":
            # Create PyVista UnstructuredGrid for 3D tetrahedral mesh
            cells = np.hstack(
                [
                    np.full((self.num_elements, 1), 4),  # 4 vertices per tetrahedron
                    self.elements,
                ]
            )
            cell_types = np.full(self.num_elements, pv.CellType.TETRA)
            mesh = pv.UnstructuredGrid(cells, cell_types, self.vertices)

        else:
            raise NotImplementedError(f"PyVista conversion not implemented for {self.element_type} elements")

        # Add data arrays
        if len(self.element_tags) > 0:
            mesh.cell_data["element_tags"] = self.element_tags

        return mesh


# Note: This file now contains only mesh data structures.
# The unified geometry hierarchy is in base.py (Geometry ABC and subclasses).
# BaseGeometry was removed as part of Issue #245 consolidation (completed in Issue #320).
