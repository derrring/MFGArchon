"""Shared mesh generator base class for 2D and 3D unstructured meshes.

Extracts common constructor, ``set_mesh_parameters``, and ``create_gmsh_geometry``
from Mesh2D and Mesh3D into a single intermediate base class using the
Template Method pattern.

Part of: Issue #802 Phase 3 - Mesh class consolidation
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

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
        _HOLES                    - the hole types, and each one's keys with the names of their entries
        _create_hole_gmsh         - the gmsh body of one hole
        generate_mesh             - element extraction (triangles vs tetrahedra)
        export_mesh               - format-specific export

    Subclasses **may** override::

        _HOLE_DEFAULTS            - the keys of a hole that may be left out (default: none)
        _post_gmsh_options        - extra Gmsh options (default: no-op)
    """

    _HOLES: ClassVar[dict[str, dict[str, tuple[str, ...]]]]
    _HOLE_DEFAULTS: ClassVar[dict[str, Any]] = {}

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
        self.holes = [] if holes is None else list(holes)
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
    def _create_hole_gmsh(self, hole: dict[str, Any]) -> tuple[int, int]:
        """The gmsh body of one hole that `_refuse_an_unknown_hole` let through."""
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

    def _refuse_an_unknown_hole(self) -> None:
        """Refuse by its place the first hole that is not one of `_HOLES`, with each of its keys and no other (#3220)."""
        for number, hole in enumerate(self.holes):
            fault = self._fault_of(hole)
            if fault is not None:
                raise ValueError(f"holes[{number}] = {hole!r} is not a known hole: {fault}. {self._the_known_holes()}")

    def _fault_of(self, hole: Any) -> str | None:
        if not isinstance(hole, dict):
            return "a hole is a dict"
        if hole.get("type") not in tuple(self._HOLES):
            return f"its type is {hole['type']!r}" if "type" in hole else "it has no 'type'"
        keys = self._HOLES[hole["type"]]
        for key in keys:
            if key not in hole and key not in self._HOLE_DEFAULTS:
                return f"it has no {key!r}"
        for key, given in hole.items():
            if key == "type":
                continue
            if key not in keys:
                return f"{key!r} is no key of a {hole['type']}"
            if key == "axis":
                if given not in ("x", "y", "z"):
                    return f"its axis is {given!r}"
                continue
            count = len(keys[key])
            try:
                value = np.asarray(given)
            except ValueError:  # entries of different lengths
                value = np.asarray(None)
            if (
                value.shape != ((count,) if count else ())
                or value.dtype.kind not in "iuf"
                or not np.isfinite(value).all()
            ):
                return f"its {key!r} is not {f'{count} finite ints or floats' if count else 'a finite int or float'}"
            if key == "bounds" and not (value[::2] < value[1::2]).all():
                return "its 'bounds' have a minimum that is not below its maximum"
            if key == "radius" and not value > 0:
                return "its 'radius' is not positive"
            if key == "height" and value == 0:
                return "its 'height' is 0"
        return None

    def _the_known_holes(self) -> str:
        def form(key: str, entries: tuple[str, ...]) -> str:
            if key in self._HOLE_DEFAULTS:
                return f"{key}={self._HOLE_DEFAULTS[key]!r}"
            return f"{key} ({', '.join(entries)})" if entries else key

        known = "; ".join(
            f"{name}: {', '.join(form(*key) for key in keys.items())}" for name, keys in self._HOLES.items()
        )
        return f"The holes of a {type(self).__name__}, each of which overlaps the domain, are {known}."

    def _add_holes_gmsh(self) -> None:
        """Cut every hole from every body, in one cut, and carry the physical groups over (#3149). Bodies are volumes and
        walls are faces in 3-D, surfaces and curves in 2-D.

        gmsh gives a cut body and its walls new tags. A body is followed by gmsh's own map. A wall is not: the map can
        be empty for one, or name another. It is found by its center and size, so a wall that a hole cuts is not found,
        and `_groups_cut` names its groups.
        """
        import gmsh

        self._groups_cut: list[str] = []
        if not self.holes:
            return
        model, occ, top = gmsh.model, gmsh.model.occ, self.dimension

        def refuse(why: str) -> None:
            gmsh.finalize()  # an open session keeps this model's options for the next mesh
            raise ValueError(why)

        bodies = model.getEntities(top)
        if not set(bodies) <= set(occ.getEntities(top)):
            refuse("Holes are cut from a geometry built with gmsh.model.occ, and geometry_func built another kind.")
        if top == 2 and any(len(model.getAdjacencies(2, body)[0]) for _, body in bodies):
            refuse("A Mesh2D cuts holes from a surface that bounds no solid, and this geometry holds a solid's faces.")
        if top == 2 and self._sides_cross(bodies):
            refuse(
                "Two sides of the domain cross, or meet between their ends, so it has no inside to cut a hole from. "
                "A polygon's vertices go in order around the boundary."
            )
        tools = []
        for number, hole in enumerate(self.holes):
            tool = self._create_hole_gmsh(hole)
            if not self._overlaps(bodies, tool):
                refuse(f"holes[{number}] = {hole!r} removes nothing from the domain. {self._the_known_holes()}")
            tools.append(tool)

        box = np.array(model.getBoundingBox(-1, -1))
        length = (box[3:] - box[:3]).max()

        def place(wall):
            return np.array([*occ.getCenterOfMass(top - 1, wall)]) / length, occ.getMass(top - 1, wall)

        kept = [(dim, tag) for dim, tag in model.getPhysicalGroups() if dim >= top - 1]
        groups = [(*group, model.getPhysicalName(*group), model.getEntitiesForPhysicalGroup(*group)) for group in kept]
        old_walls = {wall: place(wall) for dim, _, _, walls in groups if dim == top - 1 for wall in walls}

        _, pieces = occ.cut(bodies, tools)
        occ.synchronize()
        left = {tag for _, tag in model.getEntities(top)}
        if not left:
            refuse("The holes remove the whole domain.")
        became = {(top, body): [tag for _, tag in of] for (_, body), of in zip(bodies, pieces, strict=False)}
        if left != {tag for of in became.values() for tag in of}:
            gmsh.finalize()
            raise RuntimeError("gmsh does not say which body each body was before the holes were cut.")
        new_walls = np.array([wall for _, wall in model.getEntities(top - 1)])
        centers, sizes = (np.array(of) for of in zip(*(place(wall) for wall in new_walls.tolist()), strict=True))
        for wall, (center, size) in old_walls.items():
            same = new_walls[(np.abs(centers - center) <= 1e-8).all(axis=1) & (np.abs(sizes - size) <= 1e-8 * size)]
            became[top - 1, wall] = same.tolist() if len(same) == 1 else []

        model.removePhysicalGroups(kept)
        for dim, tag, name, members in groups:
            lost = sum(not became[dim, member] for member in members)
            if dim == top - 1 and lost:
                label = f"region_{tag}{f' ({name})' if name else ''}"
                self._groups_cut.append(f"{label}: of {len(members)} surfaces, {lost} changed by cutting the holes")
                continue
            now = sorted({new for member in members for new in became[dim, member]})
            if now:
                model.addPhysicalGroup(dim, now, tag)
                model.setPhysicalName(dim, tag, name)

    @staticmethod
    def _sides_cross(surfaces: list[tuple[int, int]]) -> bool:
        """Whether two of the surfaces' curves cross, or meet away from an end. Joining a copy of the curves then leaves one
        in several pieces, or two sharing a piece."""
        import gmsh

        occ = gmsh.model.occ
        curves = sorted(set(gmsh.model.getBoundary(surfaces, combined=False, oriented=False)))
        if len(curves) < 2:
            return False
        before = set(occ.getEntities())
        _, became = occ.fragment(occ.copy(curves), [])
        occ.remove(sorted(set(occ.getEntities()) - before, reverse=True))
        pieces = [piece for of in became for piece in of if piece[0] == 1]
        return not len(pieces) == len(set(pieces)) == len(curves)

    @staticmethod
    def _overlaps(bodies: list[tuple[int, int]], hole: tuple[int, int]) -> bool:
        """Whether the hole shares a volume, in 2-D an area, with one of the bodies. Touching from outside is not sharing."""
        import gmsh

        occ = gmsh.model.occ
        common, _ = occ.intersect(occ.copy(bodies), occ.copy([hole]))
        shared = sum(occ.getMass(*part) for part in common if part[0] == hole[0])
        occ.remove(common, recursive=True)
        return shared > 1e-9 * min(occ.getMass(*body) for body in [hole, *bodies])

    def create_gmsh_geometry(self) -> Any:
        """Create geometry using Gmsh API (template method).

        Pipeline: initialise Gmsh -> dispatch to shape creator ->
        boolean-cut holes -> set mesh size options -> subclass hook.
        """
        try:
            import gmsh
        except ImportError:
            raise ImportError("gmsh is required for mesh generation") from None

        self._refuse_an_unknown_hole()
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
