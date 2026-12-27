"""
2D unstructured mesh for FEM/FVM methods in MFGarchon.

This module implements 2D triangular meshes using the Gmsh → Meshio → PyVista pipeline,
supporting rectangles, circles, complex shapes, holes, and CAD import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.geometry.meshes.mesh_base import _MeshGeneratorBase, faces_of_one_element, nodes_of_elements
from mfgarchon.geometry.meshes.mesh_data import MeshData

if TYPE_CHECKING:
    from collections.abc import Callable


class Mesh2D(_MeshGeneratorBase):
    """2D unstructured triangular mesh for FEM/FVM methods using Gmsh pipeline."""

    _HOLES: ClassVar = {
        "circle": {"center": ("x", "y"), "radius": ()},
        "rectangle": {"bounds": ("xmin", "xmax", "ymin", "ymax")},
    }

    def __init__(
        self,
        domain_type: str = "rectangle",
        bounds: tuple[float, float, float, float] | None = None,
        holes: list[dict] | None = None,
        mesh_size: float = 0.1,
        **kwargs,
    ):
        """
        Initialize 2D domain.

        Args:
            domain_type: rectangle, "circle", "polygon", "custom", "cad_import"
            bounds: (xmin, xmax, ymin, ymax) of a "rectangle", by default the unit square; any other type refuses it
            holes: The holes of a "rectangle" or a "circle", a list of {"type": "circle", "center": (x, y), "radius": r}
                and {"type": "rectangle", "bounds": (xmin, xmax, ymin, ymax)}. Each overlaps the domain. Another domain
                type refuses them: draw such a domain with its holes in a geometry_func, with gmsh.model.occ.cut and
                then gmsh.model.occ.synchronize()
            mesh_size: Target mesh element size
            **kwargs: The domain type's own keywords; any other is refused. "circle" reads center and radius, "polygon"
                vertices, in order around the boundary, "custom" geometry_func, "cad_import" cad_file.
        """
        super().__init__(
            dimension=2,
            domain_type=domain_type,
            bounds=bounds,
            holes=holes,
            mesh_size=mesh_size,
            **kwargs,
        )

    def _setup_domain_parameters(self, options: dict[str, Any]) -> None:
        """Take the keywords this domain type reads out of ``options`` and set them as attributes."""
        if self.domain_type == "rectangle":
            self.xmin, self.xmax, self.ymin, self.ymax = options.pop("bounds", (0.0, 1.0, 0.0, 1.0))

        elif self.domain_type == "circle":
            self.center = options.pop("center", (0.5, 0.5))
            self.radius = options.pop("radius", 0.4)

        elif self.domain_type == "polygon":
            self.vertices = options.pop("vertices", [])
            if len(self.vertices) < 3:
                raise ValueError("Polygon must have at least 3 vertices")

        elif self.domain_type == "custom":
            self.geometry_func = options.pop("geometry_func", None)
            if self.geometry_func is None:
                raise ValueError("Custom domain requires 'geometry_func' parameter")

        elif self.domain_type == "cad_import":
            self.cad_file = options.pop("cad_file", None)
            if self.cad_file is None:
                raise ValueError("CAD import requires 'cad_file' parameter")

    def _get_domain_type_dispatch(self) -> dict[str, Callable[[], None]]:
        """Map domain_type to Gmsh geometry creator method."""
        return {
            "rectangle": self._create_rectangle_gmsh,
            "circle": self._create_circle_gmsh,
            "polygon": self._create_polygon_gmsh,
            "custom": self._create_custom_gmsh,
            "cad_import": self._import_cad_gmsh,
        }

    def _get_model_name(self) -> str:
        return "domain_2d"

    def _kernel(self) -> Any:
        """The gmsh kernel that draws the domain. Only OpenCASCADE cuts holes; a domain without one is drawn by gmsh's own."""
        import gmsh

        return gmsh.model.occ if self.holes else gmsh.model.geo

    def _create_rectangle_gmsh(self):
        """Create rectangular domain in Gmsh."""
        import gmsh

        draw = self._kernel()

        # Create corner points
        p1 = draw.addPoint(self.xmin, self.ymin, 0.0)
        p2 = draw.addPoint(self.xmax, self.ymin, 0.0)
        p3 = draw.addPoint(self.xmax, self.ymax, 0.0)
        p4 = draw.addPoint(self.xmin, self.ymax, 0.0)

        # Create edges
        l1 = draw.addLine(p1, p2)
        l2 = draw.addLine(p2, p3)
        l3 = draw.addLine(p3, p4)
        l4 = draw.addLine(p4, p1)

        # Create curve loop and surface
        curve_loop = draw.addCurveLoop([l1, l2, l3, l4])
        surface = draw.addPlaneSurface([curve_loop])

        # Add physical groups for boundary conditions
        draw.synchronize()
        gmsh.model.addPhysicalGroup(1, [l1], 1)  # Bottom boundary
        gmsh.model.addPhysicalGroup(1, [l2], 2)  # Right boundary
        gmsh.model.addPhysicalGroup(1, [l3], 3)  # Top boundary
        gmsh.model.addPhysicalGroup(1, [l4], 4)  # Left boundary
        gmsh.model.addPhysicalGroup(2, [surface], 1)  # Domain

    def _create_circle_gmsh(self):
        """Create circular domain in Gmsh."""
        import gmsh

        draw = self._kernel()

        center_x, center_y = self.center

        # Create center point
        center_point = draw.addPoint(center_x, center_y, 0.0)

        # Create points on circumference
        p1 = draw.addPoint(center_x + self.radius, center_y, 0.0)
        p2 = draw.addPoint(center_x, center_y + self.radius, 0.0)
        p3 = draw.addPoint(center_x - self.radius, center_y, 0.0)
        p4 = draw.addPoint(center_x, center_y - self.radius, 0.0)

        # Create circular arcs
        c1 = draw.addCircleArc(p1, center_point, p2)
        c2 = draw.addCircleArc(p2, center_point, p3)
        c3 = draw.addCircleArc(p3, center_point, p4)
        c4 = draw.addCircleArc(p4, center_point, p1)

        # Create curve loop and surface
        curve_loop = draw.addCurveLoop([c1, c2, c3, c4])
        surface = draw.addPlaneSurface([curve_loop])

        # Add physical groups
        draw.synchronize()
        gmsh.model.addPhysicalGroup(1, [c1, c2, c3, c4], 1)  # Circular boundary
        gmsh.model.addPhysicalGroup(2, [surface], 1)  # Domain

    def _create_polygon_gmsh(self):
        """Create polygonal domain in Gmsh."""
        import gmsh

        # Create points
        points = []
        for x, y in self.vertices:
            points.append(gmsh.model.geo.addPoint(x, y, 0.0))

        # Create lines
        lines = []
        for i in range(len(points)):
            next_i = (i + 1) % len(points)
            lines.append(gmsh.model.geo.addLine(points[i], points[next_i]))

        # Create curve loop and surface
        curve_loop = gmsh.model.geo.addCurveLoop(lines)
        surface = gmsh.model.geo.addPlaneSurface([curve_loop])

        # Add physical groups
        gmsh.model.geo.synchronize()
        gmsh.model.addPhysicalGroup(1, lines, 1)  # Boundary
        gmsh.model.addPhysicalGroup(2, [surface], 1)  # Domain

    def _create_custom_gmsh(self):
        """Create custom domain using user-provided function."""
        try:
            import gmsh
        except ImportError:
            raise ImportError("gmsh is required for custom geometry creation") from None

        if self.geometry_func is None:
            raise RuntimeError("geometry_func is None")

        self.geometry_func(gmsh)
        self._refuse_unjoined_bodies()

    def _import_cad_gmsh(self):
        """Import CAD geometry into Gmsh."""
        import gmsh

        # Import CAD file
        gmsh.model.occ.importShapes(self.cad_file)
        bodies = gmsh.model.occ.getEntities(2)
        if len(bodies) > 1:  # those that touch or overlap would be meshed as unconnected pieces (#3154)
            gmsh.model.occ.fragment(bodies, [])
        gmsh.model.occ.synchronize()

        if not gmsh.model.getEntities(2):
            raise ValueError("No surfaces found in CAD file")

    def _refuse_an_unknown_hole(self) -> None:
        if self.holes and self.domain_type not in ("rectangle", "circle"):
            raise ValueError(
                f"Mesh2D cuts holes from a 'rectangle' or a 'circle', and this domain is a {self.domain_type!r}. Draw it "
                f"with its holes in a geometry_func (domain_type='custom'), with gmsh.model.occ.cut and then "
                f"gmsh.model.occ.synchronize()."
            )
        super()._refuse_an_unknown_hole()

    def _create_hole_gmsh(self, hole: dict[str, Any]) -> tuple[int, int]:
        import gmsh

        occ = gmsh.model.occ
        if hole["type"] == "circle":
            return 2, occ.addDisk(*hole["center"], 0.0, hole["radius"], hole["radius"])
        xmin, xmax, ymin, ymax = hole["bounds"]
        return 2, occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)

    def generate_mesh(self) -> MeshData:
        """Generate 2D triangular mesh using Gmsh → Meshio pipeline.

        If ``self.mesh_data`` is already populated (e.g. injected from a pre-built mesh via
        ``mfgarchon.alg.numerical.fem.mesh_adapter.skfem_to_meshdata``), it is returned as-is —
        a gmsh-free path for callers that supply their own mesh, and idempotent memoization
        otherwise.

        Note: gmsh generation here emits **triangular (simplex)** elements only. The FEM solve
        path also supports **quadrilateral** meshes (Issue #470), but quad generation is not
        implemented — inject a pre-built quad mesh instead, e.g. ``skfem.MeshQuad.init_tensor``
        → ``skfem_to_meshdata`` (gmsh-free)."""
        if self.mesh_data is not None:
            return self.mesh_data
        try:
            import gmsh
            import meshio  # noqa: F401
        except ImportError:
            raise ImportError("gmsh and meshio are required for mesh generation") from None

        # Create geometry
        self.create_gmsh_geometry()

        # Generate mesh
        gmsh.model.mesh.generate(2)  # 2D mesh

        # Extract mesh data
        element_types, _element_tags, element_connectivity = gmsh.model.mesh.getElements()

        # Process elements (triangles)
        triangles = None
        for i, elem_type in enumerate(element_types):
            if elem_type == 2:  # Triangle element type in Gmsh
                connectivity = element_connectivity[i]
                triangles = connectivity.reshape(-1, 3)
                break

        if triangles is None:
            raise RuntimeError("No triangular elements found in generated mesh")

        node_tags, coordinates = nodes_of_elements(triangles)
        vertices = coordinates[:, :2]  # Remove z-coordinate for 2D
        triangles = np.searchsorted(node_tags, triangles)

        # Get boundary information
        boundary_tags = np.zeros(len(vertices), dtype=int)  # Placeholder
        element_tags_array = np.ones(len(triangles), dtype=int)  # All elements in same region

        # Create boundary faces (edges for 2D)
        boundary_faces = faces_of_one_element(triangles)

        gmsh.finalize()

        # Create MeshData object
        self.mesh_data = MeshData(
            vertices=vertices,
            elements=triangles,
            element_type="triangle",
            boundary_tags=boundary_tags,
            element_tags=element_tags_array,
            boundary_faces=boundary_faces,
            dimension=2,
            metadata={
                "domain_type": self.domain_type,
                "mesh_size": self.mesh_size,
            },
        )

        return self.mesh_data

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Get 2D domain bounding box."""
        if self.domain_type == "rectangle":
            min_coords = np.array([self.xmin, self.ymin])
            max_coords = np.array([self.xmax, self.ymax])
            return min_coords, max_coords

        elif self.domain_type == "circle":
            center_x, center_y = self.center
            min_coords = np.array([center_x - self.radius, center_y - self.radius])
            max_coords = np.array([center_x + self.radius, center_y + self.radius])
            return min_coords, max_coords

        elif self.domain_type == "polygon":
            vertices_array = np.array(self.vertices)
            min_coords = np.min(vertices_array, axis=0)
            max_coords = np.max(vertices_array, axis=0)
            return min_coords, max_coords

        else:
            # For custom domains, generate mesh first to get bounds
            if self.mesh_data is None:
                self.generate_mesh()
            if self.mesh_data is None:
                raise RuntimeError("Failed to generate mesh data")
            return self.mesh_data.bounds

    def export_mesh(self, file_format: str, filename: str) -> None:
        """Export mesh in specified format using meshio."""
        if self.mesh_data is None:
            self.generate_mesh()

        if self.mesh_data is None:
            raise RuntimeError("Failed to generate mesh data")

        meshio_mesh = self.mesh_data.to_meshio()
        meshio_mesh.write(filename, file_format=file_format)

    def refine_mesh(
        self,
        refinement_factor: float = 0.5,
        adaptive: bool = False,
        indicator_function: Callable | None = None,
    ) -> MeshData:
        """Refine mesh uniformly or adaptively."""
        if adaptive and indicator_function is None:
            raise ValueError("Adaptive refinement requires indicator_function")

        if adaptive:
            # Adaptive refinement based on indicator function
            if indicator_function is None:
                raise RuntimeError("indicator_function is None")
            return self._refine_adaptive(indicator_function)
        else:
            # Uniform refinement
            self.mesh_size *= refinement_factor
            return self.generate_mesh()

    def _refine_adaptive(self, indicator_function: Callable) -> MeshData:
        """Adaptive mesh refinement using indicator function."""
        # This is a placeholder for adaptive refinement
        # Full implementation would involve error estimation and local refinement
        raise NotImplementedError("Adaptive refinement not yet implemented")
