"""Shared mesh generator base class for 2D and 3D unstructured meshes.

Extracts common constructor, ``set_mesh_parameters``, and ``create_gmsh_geometry``
from Mesh2D and Mesh3D into a single intermediate base class using the
Template Method pattern.

Part of: Issue #802 Phase 3 - Mesh class consolidation
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from mfgarchon.geometry.base import UnstructuredMesh

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def nodes_of_elements(element_nodes: NDArray) -> tuple[NDArray, NDArray]:
    """The nodes of the current gmsh model that ``element_nodes``, a connectivity of node tags, uses: their tags,
    ascending, and their coordinates ``(n, 3)`` in the same order.

    A node's row is ``np.searchsorted(tags, tag)``. Neither ``tag - 1`` nor the position in ``getNodes()`` is one: gmsh
    lists nodes entity by entity, not by tag, and lists nodes of no element, such as a circle's center (#3141).

    ``element_nodes`` holds simplices, one per row. A model that also has elements of another type in that dimension is
    refused: the mesh would cover only the simplices' part of the model.
    """
    import gmsh

    types = gmsh.model.mesh.getElementTypes(element_nodes.shape[1] - 1)
    if len(types) > 1:
        names = [gmsh.model.mesh.getElementProperties(kind)[0] for kind in types]
        gmsh.finalize()  # an open session keeps this model's options for the next mesh
        raise ValueError(
            f"The gmsh model mixes element types ({', '.join(names)}). Mesh2D keeps triangles only and Mesh3D "
            f"tetrahedra only, so the mesh would leave out part of the model. Mesh the geometry without recombination."
        )

    listed, coordinates, _ = gmsh.model.mesh.getNodes()
    tags = np.unique(element_nodes)
    order = np.argsort(listed)
    return tags, coordinates.reshape(-1, 3)[order[np.searchsorted(listed, tags, sorter=order)]]


def faces_of_one_element(elements: NDArray) -> NDArray:
    """The boundary of a mesh of simplices: each side that belongs to one element only, as a row of ascending nodes, in
    the order the elements list them. A side of two elements is inside the domain (#3131)."""
    sides = np.stack([np.delete(elements, i - 1, axis=1) for i in range(elements.shape[1])], axis=1)
    sides = np.sort(sides.reshape(-1, elements.shape[1] - 1), axis=1)
    _, first, count = np.unique(sides, axis=0, return_index=True, return_counts=True)
    return sides[np.sort(first[count == 1])]


class _MeshGeneratorBase(UnstructuredMesh):
    """Shared mesh generation logic for 2D and 3D meshes.

    Uses the Template Method pattern: ``create_gmsh_geometry`` defines the
    Gmsh pipeline (initialise -> create shape -> cut holes -> set options),
    while subclasses supply dimension-specific hooks.

    Subclasses **must** implement::

        _setup_domain_parameters  - take the shape's keywords, leaving the others
        _get_domain_type_dispatch - map domain_type -> creator method
        _get_model_name           - Gmsh model name string
        _add_holes_gmsh           - boolean-cut holes (primitives differ)
        generate_mesh             - element extraction (triangles vs tetrahedra)
        export_mesh               - format-specific export

    Subclasses **may** override::

        _post_gmsh_options        - extra Gmsh options (default: no-op)
    """

    def __init__(
        self,
        dimension: int,
        domain_type: str,
        bounds: tuple | None = None,
        holes: list[dict] | None = None,
        mesh_size: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize Gmsh mesh domain.

        Args:
            dimension: Spatial dimension (2 or 3)
            domain_type: Domain shape identifier (e.g. "rectangle", "box")
            bounds: The box of a shape that is one; any other shape refuses it
            holes: List of hole specifications
            mesh_size: Target mesh element size
            **kwargs: The domain shape's own keywords; any other is refused
        """
        super().__init__(dimension=dimension)
        self.domain_type = domain_type
        self.holes = holes or []
        self.mesh_size = mesh_size

        if bounds is not None:
            kwargs["bounds"] = bounds
        self._setup_domain_parameters(kwargs)
        if kwargs:
            raise TypeError(f"{type(self).__name__}(domain_type={domain_type!r}) does not read: {', '.join(kwargs)}")

    # ------------------------------------------------------------------
    # Abstract / hook methods
    # ------------------------------------------------------------------

    @abstractmethod
    def _setup_domain_parameters(self, options: dict[str, Any]) -> None:
        """Take the keywords this domain type reads out of ``options`` and set them as attributes."""
        ...

    @abstractmethod
    def _get_domain_type_dispatch(self) -> dict[str, Callable[[], None]]:
        """Return mapping from domain_type string to Gmsh geometry creator."""
        ...

    @abstractmethod
    def _get_model_name(self) -> str:
        """Return Gmsh model name (e.g. ``'domain_2d'``)."""
        ...

    @abstractmethod
    def _add_holes_gmsh(self) -> None:
        """Add holes to domain via Gmsh boolean operations."""
        ...

    def _post_gmsh_options(self) -> None:
        """Hook for additional Gmsh options after standard mesh size setup."""

    # ------------------------------------------------------------------
    # Concrete shared methods
    # ------------------------------------------------------------------

    def set_mesh_parameters(
        self,
        mesh_size: float | None = None,
        algorithm: str = "delaunay",
        **kwargs: Any,
    ) -> None:
        """Set mesh generation parameters."""
        if mesh_size is not None:
            self.mesh_size = mesh_size
        self.mesh_algorithm = algorithm
        self.mesh_kwargs = kwargs

    def _refuse_unjoined_bodies(self) -> None:
        """Refuse bodies that touch or overlap without sharing sides: each would be a separate piece of the mesh (#3151).

        Bodies are volumes and sides are faces in 3-D, surfaces and curves in 2-D. A copy is joined and compared, so the
        user's bodies, groups and mesh sizes stay as they are.
        """
        import gmsh

        occ, dim = gmsh.model.occ, self.dimension
        sides_of = {2: occ.getCurveLoops, 3: occ.getSurfaceLoops}[dim]
        bodies = sorted(set(gmsh.model.getEntities(dim)) & set(occ.getEntities(dim)))
        if len(bodies) < 2:
            return

        def shared_sides(tagged):
            sides = [side for _, body in tagged for loop in sides_of(body)[1] for side in loop]
            return len(sides) - len(set(sides))

        before = set(occ.getEntities())
        joined = [piece for piece in occ.fragment(occ.copy(bodies), [])[0] if piece[0] == dim]
        unjoined = len(joined) != len(bodies) or shared_sides(joined) != shared_sides(bodies)
        # Not only `joined`: fragment can leave a loose point, which a later synchronize would add to the model
        occ.remove(sorted(set(occ.getEntities()) - before, reverse=True))
        if unjoined:
            gmsh.finalize()  # an open session keeps this model's options for the next mesh
            raise ValueError(
                "The geometry has bodies that touch or overlap but share no side there, so the mesh would not connect them. "
                "In geometry_func, call gmsh.model.occ.fragment on the bodies and then gmsh.model.occ.synchronize(), before "
                "making groups or setting mesh sizes."
            )

    def create_gmsh_geometry(self) -> Any:
        """Create geometry using Gmsh API (template method).

        Pipeline: initialise Gmsh -> dispatch to shape creator ->
        boolean-cut holes -> set mesh size options -> subclass hook.
        """
        try:
            import gmsh
        except ImportError:
            raise ImportError("gmsh is required for mesh generation") from None

        gmsh.initialize()
        gmsh.clear()
        gmsh.model.add(self._get_model_name())

        dispatch = self._get_domain_type_dispatch()
        creator = dispatch.get(self.domain_type)
        if creator is None:
            raise ValueError(f"Unknown domain type: {self.domain_type}")
        creator()

        self._add_holes_gmsh()

        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", self.mesh_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", self.mesh_size / 10)
        self._post_gmsh_options()

        return gmsh.model
