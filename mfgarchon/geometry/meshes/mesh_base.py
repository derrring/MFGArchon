"""What `Mesh2D` and `Mesh3D` share: the constructor, the gmsh pipeline, and the cutting of holes."""

from __future__ import annotations

from abc import abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from mfgarchon.geometry.base import UnstructuredMesh

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray

    from mfgarchon.geometry.meshes.mesh_data import MeshData


def nodes_of_elements(element_nodes: NDArray) -> tuple[NDArray, NDArray]:
    """The nodes of the current gmsh model that ``element_nodes``, a connectivity of node tags, uses: their tags,
    ascending, and their coordinates ``(n, 3)`` in the same order.

    A node's row is ``np.searchsorted(tags, tag)``. Neither ``tag - 1`` nor the position in ``getNodes()`` is one:
    gmsh lists nodes entity by entity, not by tag, and lists nodes of no element, such as a circle's center.

    ``element_nodes`` holds simplices, one per row. A model that also has elements of another type in that dimension is
    refused: the mesh would cover only the simplices' part of the model.
    """
    import gmsh

    types = gmsh.model.mesh.getElementTypes(element_nodes.shape[1] - 1)
    if len(types) > 1:
        names = [gmsh.model.mesh.getElementProperties(kind)[0] for kind in types]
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
    the order the elements list them. A side of two elements is inside the domain."""
    sides = np.stack([np.delete(elements, i - 1, axis=1) for i in range(elements.shape[1])], axis=1)
    sides = np.sort(sides.reshape(-1, elements.shape[1] - 1), axis=1)
    _, first, count = np.unique(sides, axis=0, return_index=True, return_counts=True)
    return sides[np.sort(first[count == 1])]


@contextmanager
def _the_session_ends_on_an_error() -> Iterator[None]:
    """End the gmsh session unless the body gets to its end: an open session keeps the failed model and its options, and
    every later mesh of the process is built in it."""
    import gmsh

    done = False
    try:
        yield
        done = True
    finally:
        if not done and gmsh.isInitialized():  # a geometry_func may have ended it
            gmsh.finalize()


def _plain(value: Any) -> Any:
    """``value`` with each dict in it copied, and each list, tuple and array as a list, so that two can be compared."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return {key: _plain(entry) for key, entry in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(entry) for entry in value]
    return value


class _MeshGeneratorBase(UnstructuredMesh):
    """Base class of the gmsh meshes. ``create_gmsh_geometry`` runs the steps: draw the shape, cut the holes, set the
    options.

    Subclasses **must** implement::

        _setup_domain_parameters  - take the shape's keywords, leaving the others
        _get_domain_type_dispatch - map domain_type -> creator method
        _get_model_name           - Gmsh model name string
        _HOLES                    - the hole types, and each one's keys with the names of their entries
        _create_hole_gmsh         - the gmsh body of one hole
        _call_geometry_func       - call the user's drawing function with this class's argument
        _mesh_the_model           - mesh the open gmsh model and extract its elements (triangles vs tetrahedra)
        export_mesh               - format-specific export

    Subclasses **may** override::

        _HOLE_DEFAULTS            - the keys of a hole that may be left out (default: none)
        _post_gmsh_options        - extra Gmsh options (default: no-op)
    """

    _HOLES: ClassVar[dict[str, dict[str, tuple[str, ...]]]]
    _HOLE_DEFAULTS: ClassVar[dict[str, Any]] = {}
    _drawn_by: frozenset[str] = frozenset()  # the attributes that draw the mesh: those `__init__` sets
    _generated: MeshData | None = None  # the mesh `generate_mesh` built; another in ``mesh_data`` was put there
    _drawing_then: dict[str, Any]  # `_drawing` when ``mesh_data`` was written

    def __init__(
        self,
        dimension: int,
        domain_type: str,
        bounds: tuple | None = None,
        holes: list[dict] | None = None,
        mesh_size: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Take the shape and what draws it.

        Args:
            dimension: 2 or 3
            domain_type: The shape, one that the subclass draws
            bounds: The box of a shape that is one; any other shape refuses it
            holes: The holes, in the subclass's form
            mesh_size: The largest element size asked of gmsh; a tenth of it is the smallest. gmsh's own default is a
                tenth of the diagonal of the domain's bounding box, so a ``mesh_size`` between that and the diagonal
                changes nothing, and one above the diagonal coarsens the mesh
            **kwargs: The domain shape's own keywords; any other is refused
        """
        super().__init__(dimension=dimension)
        inherited = frozenset(vars(self))
        self.domain_type = domain_type
        self.holes = [] if holes is None else list(holes)
        self.mesh_size = mesh_size

        if bounds is not None:
            kwargs["bounds"] = bounds
        self._setup_domain_parameters(kwargs)
        if kwargs:
            raise TypeError(f"{type(self).__name__}(domain_type={domain_type!r}) does not read: {', '.join(kwargs)}")
        self._drawn_by = frozenset(vars(self)) - inherited

    # ------------------------------------------------------------------
    # What a subclass supplies
    # ------------------------------------------------------------------

    @abstractmethod
    def _setup_domain_parameters(self, options: dict[str, Any]) -> None:
        """Take the keywords this domain type reads out of ``options`` and set them as attributes."""
        ...

    @abstractmethod
    def _get_domain_type_dispatch(self) -> dict[str, Callable[[], None]]:
        """The method that draws each domain type."""
        ...

    @abstractmethod
    def _get_model_name(self) -> str:
        """The gmsh model's name."""
        ...

    @abstractmethod
    def _create_hole_gmsh(self, hole: dict[str, Any]) -> tuple[int, int]:
        """The gmsh body of one hole that `_refuse_an_unknown_hole` let through."""
        ...

    @abstractmethod
    def _call_geometry_func(self) -> None:
        """Call the function that draws a "custom" domain with the argument this class hands it."""
        ...

    @abstractmethod
    def _mesh_the_model(self) -> MeshData:
        """Mesh the model that `create_gmsh_geometry` built, in its open session."""
        ...

    def _post_gmsh_options(self) -> None:
        """More gmsh options, set after the element size."""

    # ------------------------------------------------------------------
    # Shared
    # ------------------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        """Write the attribute, and where it is one that draws the mesh, drop the mesh that `generate_mesh` built with the
        value before. A mesh that was put into ``mesh_data`` came from none of them, and the write is refused."""
        redraws = name in self._drawn_by and self.mesh_data is not None
        if redraws and self.mesh_data is not self._generated:
            raise self._did_not_make_the_mesh(name)
        super().__setattr__(name, value)
        if redraws:
            self.mesh_data = self._generated = None
        elif name == "mesh_data":
            self._drawing_then = self._drawing()

    def _drawing(self) -> dict[str, Any]:
        """The attributes that draw the mesh, copied: a later change inside one, as of a hole's bounds, shows beside it."""
        return {name: _plain(value) for name, value in vars(self).items() if name in self._drawn_by}

    def _did_not_make_the_mesh(self, name: str) -> ValueError:
        cls = type(self).__name__
        return ValueError(
            f"{name} did not make the mesh that was put into this {cls}'s mesh_data and does not change it: build a new "
            f"{cls} with the {name} you want."
        )

    def set_mesh_parameters(self, mesh_size: float | None = None) -> None:
        """Set ``mesh_size``. As with any attribute that draws the mesh, the next `generate_mesh` builds a new one."""
        if mesh_size is not None:
            self.mesh_size = mesh_size

    def generate_mesh(self) -> MeshData:
        """The mesh, of triangles in 2-D and tetrahedra in 3-D. It is built once, and again after a change of ``mesh_size``
        or of an attribute of the shape, inside its value too. What a ``geometry_func`` reads elsewhere, an attribute that
        you added to the mesh included, and the contents of a CAD file are not watched. A mesh that was put into
        ``mesh_data`` is returned as it is.

        So a mesh made elsewhere can be put there, without gmsh, for example one of quadrilaterals or hexahedra, which
        these classes do not build: ``skfem.MeshQuad.init_tensor`` or ``skfem.MeshHex.init_tensor``, and
        ``mfgarchon.alg.numerical.fem.mesh_adapter.skfem_to_meshdata``."""
        if self.mesh_data is not None:
            changed = [name for name, now in self._drawing().items() if now != self._drawing_then.get(name)]
            if not changed:
                return self.mesh_data
            if self.mesh_data is not self._generated:
                raise self._did_not_make_the_mesh(changed[0])
        try:
            import gmsh
            import meshio  # noqa: F401
        except ImportError:
            raise ImportError("gmsh and meshio are required for mesh generation") from None

        self.create_gmsh_geometry()
        with _the_session_ends_on_an_error():
            mesh_data = self._mesh_the_model()
        gmsh.finalize()
        self.mesh_data = self._generated = mesh_data
        return mesh_data

    def _create_custom_gmsh(self) -> None:
        """Let the user's function draw the domain, and refuse bodies that touch without sharing a side."""
        self._call_geometry_func()
        self._synchronize_the_last_changes()
        self._refuse_unjoined_bodies()

    def _synchronize_the_last_changes(self) -> None:
        """Take into the model what the user's function did with ``gmsh.model.occ`` after its last synchronize(), which was
        left out of the mesh. That of ``gmsh.model.geo`` is not called: it would drop the transfinite curves.

        A body that comes into the model here was drawn after that call, or was taken out of the model and not out of
        ``occ``. The two look the same and ask for two meshes, so it is refused, and so is a loose curve or point."""
        import gmsh

        model = gmsh.model
        before = set(model.getEntities())
        model.occ.synchronize()
        came = sorted(set(model.getEntities()) - before, reverse=True)
        loose = [(dim, tag) for dim, tag in came if not len(model.getAdjacencies(dim, tag)[0])]  # no side of a body
        if loose:
            raise ValueError(
                f"geometry_func leaves (dim, tag) = {loose[0]} in gmsh.model.occ and not in the model, so whether to mesh it "
                "is not known. To mesh it, call gmsh.model.occ.synchronize() after the last drawing call. To leave it out, "
                "take it out with gmsh.model.occ.remove and then synchronize, in place of gmsh.model.removeEntities."
            )

    def _refuse_unjoined_bodies(self) -> None:
        """Refuse bodies that touch or overlap without sharing sides: each would be a separate piece of the mesh.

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
            raise ValueError(
                "The geometry has bodies that touch or overlap but share no side there, so the mesh would not connect them. "
                "In geometry_func, call gmsh.model.occ.fragment on the bodies and then gmsh.model.occ.synchronize(), before "
                "making groups or setting mesh sizes."
            )

    def _refuse_an_unknown_hole(self) -> None:
        """Refuse by its place the first hole that is not one of `_HOLES`, with each of its keys and no other."""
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
                    return f"its axis is {given!r}, not 'x', 'y' or 'z'"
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
        """Cut every hole from every body, in one cut, and carry the physical groups over. Bodies are volumes and walls
        are faces in 3-D, surfaces and curves in 2-D.

        gmsh gives a cut body and its walls new tags. A body is followed by gmsh's own map. A wall is not: the map can
        be empty for one, or name another. It is found by its center and size, so a wall that a hole cuts is not found,
        and `_groups_cut` names its groups.
        """
        import gmsh

        self._groups_cut: list[str] = []
        if not self.holes:
            return
        model, occ, top = gmsh.model, gmsh.model.occ, self.dimension

        bodies = model.getEntities(top)
        if not set(bodies) <= set(occ.getEntities(top)):
            raise ValueError(
                "Holes are cut from a geometry built with gmsh.model.occ, and geometry_func built another kind."
            )
        tools = []
        for number, hole in enumerate(self.holes):
            tool = self._create_hole_gmsh(hole)
            if not self._overlaps(bodies, tool):
                raise ValueError(
                    f"holes[{number}] = {hole!r} removes nothing from the domain. {self._the_known_holes()}"
                )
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
            raise ValueError("The holes remove the whole domain.")
        became = {(top, body): [tag for _, tag in of] for (_, body), of in zip(bodies, pieces, strict=False)}
        if left != {tag for of in became.values() for tag in of}:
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
    def _overlaps(bodies: list[tuple[int, int]], hole: tuple[int, int]) -> bool:
        """Whether the hole shares a volume, in 2-D an area, with one of the bodies. Touching from outside is not sharing."""
        import gmsh

        occ = gmsh.model.occ
        common, _ = occ.intersect(occ.copy(bodies), occ.copy([hole]))
        shared = sum(occ.getMass(*part) for part in common if part[0] == hole[0])
        occ.remove(common, recursive=True)
        return shared > 1e-9 * min(occ.getMass(*body) for body in [hole, *bodies])

    def create_gmsh_geometry(self) -> Any:
        """Build the domain in a new gmsh model and return the model: draw the shape, cut the holes, set the element
        size and the subclass's options. The gmsh session stays open for the caller, who ends it; where this raises, it
        has ended it.
        """
        try:
            import gmsh
        except ImportError:
            raise ImportError("gmsh is required for mesh generation") from None

        self._refuse_an_unknown_hole()
        creator = self._get_domain_type_dispatch().get(self.domain_type)
        if creator is None:
            raise ValueError(f"Unknown domain type: {self.domain_type}")

        with _the_session_ends_on_an_error():
            gmsh.initialize()
            gmsh.clear()
            gmsh.model.add(self._get_model_name())
            creator()
            self._add_holes_gmsh()
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", self.mesh_size)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", self.mesh_size / 10)
            self._post_gmsh_options()
        return gmsh.model
