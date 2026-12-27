"""
Tetrahedral meshes of domains in space, built with gmsh.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.geometry.meshes.mesh_base import _MeshGeneratorBase, faces_of_one_element, nodes_of_elements
from mfgarchon.geometry.meshes.mesh_data import MeshData
from mfgarchon.utils.mfg_logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

logger = get_logger(__name__)


class Mesh3D(_MeshGeneratorBase):
    """A tetrahedral mesh of a box, a sphere, a cylinder, a polyhedron, a domain drawn in gmsh, or a CAD file.

    A boundary face's tag is the number of the physical group its surface is in, or 0. A group is kept whole or not
    at all, with a warning.
    """

    _HOLES: ClassVar = {
        "sphere": {"center": ("x", "y", "z"), "radius": ()},
        "box": {"bounds": ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")},
        "cylinder": {"center": ("x", "y"), "radius": (), "height": (), "axis": ()},
    }
    _HOLE_DEFAULTS: ClassVar = {"height": 1.0, "axis": "z"}

    def __init__(
        self,
        domain_type: str = "box",
        bounds: tuple[float, float, float, float, float, float] | None = None,
        holes: list[dict] | None = None,
        mesh_size: float = 0.1,
        **kwargs,
    ):
        """
        Args:
            domain_type: "box", "sphere", "cylinder", "polyhedron", "custom" or "cad_import"
            bounds: (xmin, xmax, ymin, ymax, zmin, zmax) of a "box", by default the unit cube; any other type refuses
                it
            holes: The holes, a list of {"type": "sphere", "center": (x, y, z), "radius": r}, {"type": "box",
                "bounds": (xmin, xmax, ymin, ymax, zmin, zmax)} and {"type": "cylinder", "center": (x, y), "radius":
                r, "height": h, "axis": "z"}. Each overlaps the domain. A cylinder goes from 0 to h on its axis, by
                default 1 and "z", and down for a negative h; its center is on the other two axes, in their order
            mesh_size: The largest element size asked of gmsh; a tenth of it is the smallest. gmsh's own default is a
                tenth of the diagonal of the domain's bounding box, so a ``mesh_size`` between that and the diagonal
                changes nothing, and one above the diagonal coarsens the mesh
            **kwargs: The domain type's own keywords; any other is refused. "sphere" reads center and radius,
                "cylinder" center, radius, height and axis, "polyhedron" vertices and faces, "custom" geometry_func,
                "cad_import" cad_file. geometry_func is called with this mesh object, builds the geometry in the
                current gmsh model and synchronizes it; bodies in it that touch or overlap must be joined there, with
                gmsh.model.occ.fragment. With holes, geometry_func builds with gmsh.model.occ, and a size that
                gmsh.model.mesh sets on a point, a curve or a face does not survive the cut. For a "polyhedron" gmsh
                refuses even a tetrahedron (#3146)
        """
        super().__init__(
            dimension=3,
            domain_type=domain_type,
            bounds=bounds,
            holes=holes,
            mesh_size=mesh_size,
            **kwargs,
        )

    def _setup_domain_parameters(self, options: dict[str, Any]) -> None:
        """Take the keywords this domain type reads out of ``options`` and set them as attributes."""
        if self.domain_type == "box":
            self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax = options.pop(
                "bounds", (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
            )

        elif self.domain_type == "sphere":
            self.center = options.pop("center", (0.5, 0.5, 0.5))
            self.radius = options.pop("radius", 0.4)

        elif self.domain_type == "cylinder":
            self.center = options.pop("center", (0.5, 0.5))  # On the two axes other than ``axis``, in their order
            self.radius = options.pop("radius", 0.4)
            self.height = options.pop("height", 1.0)
            self.axis = options.pop("axis", "z")

        elif self.domain_type == "polyhedron":
            self.vertices = options.pop("vertices", [])
            self.faces = options.pop("faces", [])
            if len(self.vertices) < 4:
                raise ValueError("Polyhedron must have at least 4 vertices")
            if len(self.faces) < 4:
                raise ValueError("Polyhedron must have at least 4 faces")

        elif self.domain_type == "custom":
            self.geometry_func = options.pop("geometry_func", None)
            if self.geometry_func is None:
                raise ValueError("Custom domain requires 'geometry_func' parameter")

        elif self.domain_type == "cad_import":
            self.cad_file = options.pop("cad_file", None)
            if self.cad_file is None:
                raise ValueError("CAD import requires 'cad_file' parameter")

    def _get_domain_type_dispatch(self) -> dict[str, Callable[[], None]]:
        """The method that draws each domain type."""
        return {
            "box": self._create_box_gmsh,
            "sphere": self._create_sphere_gmsh,
            "cylinder": self._create_cylinder_gmsh,
            "polyhedron": self._create_polyhedron_gmsh,
            "custom": self._create_custom_gmsh,
            "cad_import": self._import_cad_gmsh,
        }

    def _get_model_name(self) -> str:
        return "domain_3d"

    def _post_gmsh_options(self) -> None:
        """Delaunay for the tetrahedra."""
        import gmsh

        gmsh.option.setNumber("Mesh.Algorithm3D", 1)

    def _create_box_gmsh(self):
        """Draw the box, its faces in physical groups 1 to 6: xmin, xmax, ymin, ymax, zmin, zmax."""
        import gmsh

        box_tag = gmsh.model.occ.addBox(
            self.xmin, self.ymin, self.zmin, self.xmax - self.xmin, self.ymax - self.ymin, self.zmax - self.zmin
        )

        gmsh.model.occ.synchronize()

        gmsh.model.addPhysicalGroup(3, [box_tag], 1)
        gmsh.model.setPhysicalName(3, 1, "domain")

        boundary_tags = gmsh.model.getBoundary([(3, box_tag)], oriented=False)
        surface_tags = [abs(tag[1]) for tag in boundary_tags]

        # A face is found by its center: 1=xmin (left), 2=xmax (right), 3=ymin (front), 4=ymax (back), 5=zmin (bottom),
        # 6=zmax (top)
        surface_map = {}

        domain_size = max(self.xmax - self.xmin, self.ymax - self.ymin, self.zmax - self.zmin)
        tol = domain_size * 1e-6

        for surf_tag in surface_tags:
            mass = gmsh.model.occ.getCenterOfMass(2, surf_tag)
            x, y, z = mass[0], mass[1], mass[2]

            if abs(x - self.xmin) < tol:
                surface_map[1] = surf_tag
            elif abs(x - self.xmax) < tol:
                surface_map[2] = surf_tag
            elif abs(y - self.ymin) < tol:
                surface_map[3] = surf_tag
            elif abs(y - self.ymax) < tol:
                surface_map[4] = surf_tag
            elif abs(z - self.zmin) < tol:
                surface_map[5] = surf_tag
            elif abs(z - self.zmax) < tol:
                surface_map[6] = surf_tag

        boundary_names = ["left", "right", "front", "back", "bottom", "top"]
        for boundary_id in range(1, 7):
            if boundary_id in surface_map:
                try:
                    gmsh.model.addPhysicalGroup(2, [surface_map[boundary_id]], boundary_id)
                    gmsh.model.setPhysicalName(2, boundary_id, boundary_names[boundary_id - 1])
                except Exception as e:
                    logger.warning(
                        f"Failed to tag boundary surface '{boundary_names[boundary_id - 1]}' (id={boundary_id}): {e}"
                    )

        # Where a face was not recognised, all of them go into group 1
        if len(surface_map) < 6:
            try:
                gmsh.model.addPhysicalGroup(2, surface_tags, 1)
                gmsh.model.setPhysicalName(2, 1, "boundary")
            except Exception as e:
                logger.warning(f"Failed to assign fallback boundary group: {e}")

    def _create_sphere_gmsh(self):
        """Draw the sphere, its surface in physical group 1."""
        import gmsh

        sphere_tag = gmsh.model.occ.addSphere(self.center[0], self.center[1], self.center[2], self.radius)

        gmsh.model.occ.synchronize()

        gmsh.model.addPhysicalGroup(3, [sphere_tag], 1)
        gmsh.model.setPhysicalName(3, 1, "domain")

        boundary_tags = gmsh.model.getBoundary([(3, sphere_tag)], oriented=False)
        surface_tags = [abs(tag[1]) for tag in boundary_tags]
        gmsh.model.addPhysicalGroup(2, surface_tags, 1)
        gmsh.model.setPhysicalName(2, 1, "sphere_surface")

    def _create_cylinder_gmsh(self):
        """Draw the cylinder from 0 to ``height`` on its axis, each of its three surfaces in a physical group of its
        own.
        """
        import gmsh

        if self.axis == "z":
            cylinder_tag = gmsh.model.occ.addCylinder(
                self.center[0],
                self.center[1],
                0.0,
                0.0,
                0.0,
                self.height,
                self.radius,
            )
        elif self.axis == "y":
            cylinder_tag = gmsh.model.occ.addCylinder(
                self.center[0],
                0.0,
                self.center[1],
                0.0,
                self.height,
                0.0,
                self.radius,
            )
        elif self.axis == "x":
            cylinder_tag = gmsh.model.occ.addCylinder(
                0.0,
                self.center[0],
                self.center[1],
                self.height,
                0.0,
                0.0,
                self.radius,
            )
        else:
            raise ValueError(f"Invalid cylinder axis: {self.axis}")

        gmsh.model.occ.synchronize()

        gmsh.model.addPhysicalGroup(3, [cylinder_tag], 1)
        gmsh.model.setPhysicalName(3, 1, "domain")

        boundary_tags = gmsh.model.getBoundary([(3, cylinder_tag)], oriented=False)
        surface_tags = [abs(tag[1]) for tag in boundary_tags]

        for i, surf_tag in enumerate(surface_tags):
            gmsh.model.addPhysicalGroup(2, [surf_tag], i + 1)
            gmsh.model.setPhysicalName(2, i + 1, f"cylinder_surface_{i + 1}")

    def _create_polyhedron_gmsh(self):
        """Draw the polyhedron from its triangular faces, each in a physical group of its own."""
        import gmsh

        point_tags = []
        for vertex in self.vertices:
            tag = gmsh.model.occ.addPoint(vertex[0], vertex[1], vertex[2])
            point_tags.append(tag)

        # A face that is not a triangle is left out, with no word
        surface_tags = []
        for face in self.faces:
            if len(face) == 3:
                line_tags = []
                for i in range(3):
                    line_tag = gmsh.model.occ.addLine(point_tags[face[i]], point_tags[face[(i + 1) % 3]])
                    line_tags.append(line_tag)

                curve_loop = gmsh.model.occ.addCurveLoop(line_tags)
                surface_tag = gmsh.model.occ.addPlaneSurface([curve_loop])
                surface_tags.append(surface_tag)

        surface_loop = gmsh.model.occ.addSurfaceLoop(surface_tags)
        volume_tag = gmsh.model.occ.addVolume([surface_loop])

        gmsh.model.occ.synchronize()

        gmsh.model.addPhysicalGroup(3, [volume_tag], 1)
        gmsh.model.setPhysicalName(3, 1, "domain")

        for i, surf_tag in enumerate(surface_tags):
            gmsh.model.addPhysicalGroup(2, [surf_tag], i + 1)
            gmsh.model.setPhysicalName(2, i + 1, f"face_{i + 1}")

    def _create_custom_gmsh(self):
        """Let the user's function draw the domain, and refuse bodies that touch without sharing a face."""
        self.geometry_func(self)
        self._refuse_unjoined_bodies()

    def _import_cad_gmsh(self):
        """Read the volumes of the CAD file, their outer faces each in a physical group of its own."""
        import gmsh

        gmsh.model.occ.importShapes(self.cad_file)
        bodies = gmsh.model.occ.getEntities(3)
        if len(bodies) > 1:  # Joined: those that touch or overlap would otherwise be meshed as unconnected pieces
            gmsh.model.occ.fragment(bodies, [])
        gmsh.model.occ.synchronize()

        volumes = gmsh.model.getEntities(3)
        if volumes:
            volume_tags = [tag[1] for tag in volumes]
            gmsh.model.addPhysicalGroup(3, volume_tags, 1)
            gmsh.model.setPhysicalName(3, 1, "imported_domain")

        # A face between two bodies is no wall
        surface_tags = [tag for _, tag in gmsh.model.getEntities(2) if len(gmsh.model.getAdjacencies(2, tag)[0]) < 2]
        if surface_tags:
            for i, surf_tag in enumerate(surface_tags):
                gmsh.model.addPhysicalGroup(2, [surf_tag], i + 1)
                gmsh.model.setPhysicalName(2, i + 1, f"imported_surface_{i + 1}")

    def _create_hole_gmsh(self, hole: dict[str, Any]) -> tuple[int, int]:
        import gmsh

        occ = gmsh.model.occ
        if hole["type"] == "sphere":
            return 3, occ.addSphere(*hole["center"], hole["radius"])
        if hole["type"] == "box":
            xmin, xmax, ymin, ymax, zmin, zmax = hole["bounds"]
            return 3, occ.addBox(xmin, ymin, zmin, xmax - xmin, ymax - ymin, zmax - zmin)
        hole = {**self._HOLE_DEFAULTS, **hole}
        along = "xyz".index(hole["axis"])
        start = np.insert(np.asarray(hole["center"], dtype=float), along, 0.0)
        axis = hole["height"] * np.eye(3)[along]
        return 3, occ.addCylinder(*start, *axis, hole["radius"])

    def generate_mesh(self) -> MeshData:
        """The tetrahedral mesh. It is built once: a mesh that is already in ``mesh_data`` is returned as it is.

        So a mesh made elsewhere can be put there, without gmsh, for example a hexahedral mesh, which this class
        does not build: ``skfem.MeshHex.init_tensor`` and
        ``mfgarchon.alg.numerical.fem.mesh_adapter.skfem_to_meshdata``."""
        if self.mesh_data is not None:
            return self.mesh_data
        try:
            import gmsh
            import meshio  # noqa: F401
        except ImportError:
            raise ImportError("gmsh and meshio are required for mesh generation") from None

        self.create_gmsh_geometry()

        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("Netgen")

        element_types, element_tags, element_connectivity = gmsh.model.mesh.getElements(3)

        if len(element_types) == 0:
            raise RuntimeError("No 3D elements generated")

        tetrahedra = None
        for elem_type, _tags, connectivity in zip(element_types, element_tags, element_connectivity, strict=False):
            if elem_type == 4:
                tetrahedra = connectivity.reshape(-1, 4)
                break

        if tetrahedra is None:
            raise RuntimeError("No tetrahedral elements found")

        node_tags, vertices = nodes_of_elements(tetrahedra)
        outer = set(map(tuple, faces_of_one_element(tetrahedra)))
        tetrahedra = np.searchsorted(node_tags, tetrahedra)

        # The boundary faces: gmsh's surface triangles, less those inside the domain or on no element
        triangle_ids, triangles = gmsh.model.mesh.getElementsByType(2)
        triangles = triangles.reshape(-1, 3)
        on_boundary = np.array([tuple(face) in outer for face in np.sort(triangles, axis=1)], dtype=bool)
        boundary_faces = np.searchsorted(node_tags, triangles[on_boundary])
        boundary_tags, dropped = self._tags_of_whole_groups(triangle_ids[on_boundary])

        # The physical volume of each tetrahedron, 1 for one in no group
        physical_volumes = gmsh.model.getPhysicalGroups(3)
        volume_element_map = {}

        for dim_tag in physical_volumes:
            dim, phys_tag = dim_tag
            entities = gmsh.model.getEntitiesForPhysicalGroup(dim, phys_tag)
            for entity in entities:
                elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim, entity)
                for elem_type, tags in zip(elem_types, elem_tags, strict=False):
                    if elem_type == 4:
                        for tag in tags:
                            volume_element_map[int(tag)] = phys_tag

        element_physical_tags = np.ones(len(tetrahedra), dtype=int)
        for i, elem_tag in enumerate(element_tags[0]):
            phys_tag = volume_element_map.get(int(elem_tag), 1)
            element_physical_tags[i] = phys_tag

        gmsh.finalize()
        dropped += self._groups_cut
        if dropped:
            warnings.warn(
                f"The mesh does not keep these surface groups, so a boundary condition cannot name them: "
                f"{'; '.join(dropped)}. A group is kept only if all its faces are on the domain's boundary and in no "
                f"group with a higher tag, and cutting the holes leaves its surfaces as they were.",
                stacklevel=2,
            )

        mesh_data = MeshData(
            vertices=vertices,
            elements=tetrahedra,
            element_type="tetrahedron",
            boundary_tags=boundary_tags,
            element_tags=element_physical_tags,
            boundary_faces=boundary_faces,
            dimension=3,
        )

        mesh_data.quality_metrics = self.compute_mesh_quality_3d(mesh_data)

        self.mesh_data = mesh_data
        return mesh_data

    @staticmethod
    def _tags_of_whole_groups(boundary_ids: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """The tag of each boundary triangle, given by its gmsh id: its physical group, or 0. And the groups not kept.

        A group is kept whole or not at all, since a condition on part of it would leave the rest out in silence. One
        with a face that is not on the boundary, or in a group with a higher tag (a face has one tag), gets none.
        """
        import gmsh

        groups = {
            tag: np.concatenate(
                [
                    gmsh.model.mesh.getElementsByType(2, surface)[0]
                    for surface in gmsh.model.getEntitiesForPhysicalGroup(2, tag)
                ]
            )
            for _, tag in gmsh.model.getPhysicalGroups(2)
        }
        group_of = {face: tag for tag, faces in groups.items() for face in faces}
        tags = np.array([group_of.get(face, 0) for face in boundary_ids], dtype=np.int64)
        dropped = []
        for tag, faces in groups.items():
            off = int((~np.isin(faces, boundary_ids)).sum())
            taken = sum(group_of[face] != tag for face in faces)
            if off or taken:
                tags[tags == tag] = 0
                why = [f"{off} not on the boundary"] * bool(off) + [f"{taken} in a group with a higher tag"] * bool(
                    taken
                )
                name = gmsh.model.getPhysicalName(2, tag)
                dropped.append(f"region_{tag}{f' ({name})' if name else ''}: of {len(faces)} faces, {', '.join(why)}")
        return tags, dropped

    def compute_mesh_quality_3d(self, mesh_data: MeshData) -> dict[str, float]:
        """Figures of the elements' volumes and shapes.

        An element's quality is the radius of its inscribed sphere over half its longest edge: 0 for a flat
        element, 1/√6 = 0.41 for a regular tetrahedron. ``num_poor_elements`` counts those below 0.1.
        """
        volumes = mesh_data.compute_element_volumes()

        quality_ratios: list[float] = []
        for elem in mesh_data.elements:
            coords = mesh_data.vertices[elem]

            circumradius = self._compute_circumradius(coords)
            inradius = self._compute_inradius(coords)

            if circumradius > 0:
                quality_ratios.append(inradius / circumradius)
            else:
                quality_ratios.append(0.0)

        quality_ratios_array = np.array(quality_ratios)

        return {
            "min_volume": float(np.min(volumes)),
            "max_volume": float(np.max(volumes)),
            "mean_volume": float(np.mean(volumes)),
            "volume_ratio": float(np.max(volumes) / np.min(volumes)) if np.min(volumes) > 0 else np.inf,
            "min_quality": float(np.min(quality_ratios_array)),
            "mean_quality": float(np.mean(quality_ratios_array)),
            "num_poor_elements": int(np.sum(quality_ratios_array < 0.1)),
            "quality_histogram": np.histogram(quality_ratios_array, bins=10)[0].tolist(),
        }

    def _compute_circumradius(self, coords: np.ndarray) -> float:
        """Half the longest edge, in place of the radius of the circumscribed sphere, which is never smaller."""
        edges: list[float] = []
        for i in range(4):
            for j in range(i + 1, 4):
                edge_length = float(np.linalg.norm(coords[i] - coords[j]))
                edges.append(edge_length)

        return max(edges) / 2.0

    def _compute_inradius(self, coords: np.ndarray) -> float:
        """Radius of the inscribed sphere, 3 V / S with V the volume and S the area of the four faces; 0 when S is 0."""
        v1 = coords[1] - coords[0]
        v2 = coords[2] - coords[0]
        v3 = coords[3] - coords[0]
        volume = abs(np.dot(v1, np.cross(v2, v3))) / 6.0

        faces = [
            [coords[0], coords[1], coords[2]],
            [coords[0], coords[1], coords[3]],
            [coords[0], coords[2], coords[3]],
            [coords[1], coords[2], coords[3]],
        ]

        surface_area = 0.0
        for face in faces:
            edge1 = face[1] - face[0]
            edge2 = face[2] - face[0]
            area = 0.5 * np.linalg.norm(np.cross(edge1, edge2))
            surface_area += float(area)

        if surface_area > 0:
            return 3.0 * volume / surface_area
        else:
            return 0.0

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The least and the greatest coordinates, as (min, max), of the shape that the constructor was given, whatever
        its holes and whatever mesh stands in ``mesh_data``. For "custom" and "cad_import" they are the mesh's, which is
        built if need be.
        """
        if self.domain_type == "box":
            min_coords = np.array([self.xmin, self.ymin, self.zmin])
            max_coords = np.array([self.xmax, self.ymax, self.zmax])
            return min_coords, max_coords

        elif self.domain_type == "sphere":
            center_x, center_y, center_z = self.center
            min_coords = np.array([center_x - self.radius, center_y - self.radius, center_z - self.radius])
            max_coords = np.array([center_x + self.radius, center_y + self.radius, center_z + self.radius])
            return min_coords, max_coords

        elif self.domain_type == "cylinder":
            if self.axis == "z":
                center_x, center_y = self.center
                min_coords = np.array([center_x - self.radius, center_y - self.radius, 0.0])
                max_coords = np.array([center_x + self.radius, center_y + self.radius, self.height])
            elif self.axis == "y":
                center_x, center_z = self.center
                min_coords = np.array([center_x - self.radius, 0.0, center_z - self.radius])
                max_coords = np.array([center_x + self.radius, self.height, center_z + self.radius])
            else:  # axis == "x"
                center_y, center_z = self.center
                min_coords = np.array([0.0, center_y - self.radius, center_z - self.radius])
                max_coords = np.array([self.height, center_y + self.radius, center_z + self.radius])
            return min_coords, max_coords

        elif self.domain_type == "polyhedron":
            vertices_array = np.array(self.vertices)
            min_coords = np.min(vertices_array, axis=0)
            max_coords = np.max(vertices_array, axis=0)
            return min_coords, max_coords

        else:
            if self.mesh_data is None:
                self.mesh_data = self.generate_mesh()
            return self.mesh_data.bounds

    def export_mesh(self, file_format: str = "", filename: str = "") -> None:
        """Write the mesh, of tetrahedra, to ``filename`` with meshio.

        Args:
            file_format: One of meshio's formats, such as "vtk" or "gmsh". Empty lets meshio choose by the file's
                extension
            filename: The file to write
        """
        if self.mesh_data is None:
            self.generate_mesh()

        if self.mesh_data is None:
            raise RuntimeError("Failed to generate mesh data")

        try:
            import meshio
        except ImportError:
            raise ImportError("meshio required for mesh export") from None

        cells = [("tetra", self.mesh_data.elements)]

        mesh = meshio.Mesh(
            points=self.mesh_data.vertices, cells=cells, cell_data={"physical": [self.mesh_data.element_tags]}
        )

        if file_format:
            mesh.write(filename, file_format=file_format)
        else:
            mesh.write(filename)

    def visualize_interactive(self, show_quality: bool = False):
        """Show the mesh in a PyVista window. ``show_quality`` gives every element the same color, for the least
        quality of the mesh.
        """
        try:
            import pyvista as pv
        except ImportError:
            raise ImportError("pyvista required for interactive visualization") from None

        if self.mesh_data is None:
            self.mesh_data = self.generate_mesh()

        cells = np.hstack(
            [
                np.full((len(self.mesh_data.elements), 1), 4),
                self.mesh_data.elements,
            ]
        )

        mesh = pv.UnstructuredGrid(cells, np.full(len(self.mesh_data.elements), 10), self.mesh_data.vertices)

        plotter = pv.Plotter()
        plotter.add_mesh(mesh, show_edges=True, opacity=0.6)

        if show_quality and self.mesh_data.quality_metrics:
            quality_data = np.array(
                [self.mesh_data.quality_metrics.get("min_quality", 0.5)] * len(self.mesh_data.elements)
            )
            mesh.cell_data["quality"] = quality_data  # type: ignore[attr-defined]
            plotter.add_mesh(mesh, scalars="quality", cmap="coolwarm")

        plotter.show_grid()
        plotter.add_axes()
        plotter.show()
