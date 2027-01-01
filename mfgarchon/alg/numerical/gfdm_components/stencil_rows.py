"""A stencil of HJB-GFDM as rows: the cloud it is built on, the form of the rows, and their check.

A time step reads ``grad u`` and ``Delta u`` at each node as weighted sums over other nodes, and a stencil is those weights.
``HJBGFDMSolver(stencil=...)`` takes a function that gives them:

    def stencil(cloud: Cloud) -> StencilRows: ...

It is called when the solver is built, and again at a solve that finds other boundary conditions on its problem, since a
wall's rows are the stencil's too. The library's own constructions hand their rows over in the same form, and `checked_rows`
checks every one of them.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, issparse

from mfgarchon.geometry.boundary.types import BCType
from mfgarchon.types.callable_protocols import CallableRefusedError
from mfgarchon.utils.numerical.linear_solve import real_array

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from mfgarchon.geometry.boundary.types import BCSegment

#: A row is exact on the polynomials of degree k where it misses their derivative by at most this times
#: ``sum_j |w_ij| |x_j - x_i|^k``. The library's fit leaves out a term that only neighbours of almost no weight tell
#: (`SVD_TOL`), and its Laplacian can then miss by 4e-4 where the solution is a good one. A Laplacian that lacks one of its
#: second derivatives misses by about 1.
_ON_POLYNOMIALS = 1e-2
#: The same for a constant, where k is 0. It is at rounding, because what is left multiplies u itself, by a weight that grows
#: as 1 / h^2.
_ON_CONSTANTS = 1e-12
#: How far a vector of `AdvectionFans` may end from its neighbour, in units of its length.
_ON_A_NEIGHBOUR = 1e-5
#: What rounding may leave of a weight that has to be at least 0, in units of its row's largest.
_OF_THE_SIGN = 1e-12
#: The angle in radians below which two rays are one, and a gap between two sectors is none.
_ANGLE = 1e-6
#: What to do about a row that is not exact, or is not there
_MORE = (
    " A row is as good as the neighbours it is built on: a fit needs as many with a weight as it has derivatives, in places "
    "that tell these derivatives apart. Give these nodes more, by a larger delta or k_neighbors where the stencil has them."
)


@dataclass(frozen=True, eq=False)
class BoundaryNode:
    """A node of a `Cloud` that lies on the boundary: its index, the condition that holds there, with its ``bc_type`` and its
    ``value``, and the outward unit normal."""

    index: int
    condition: BCSegment
    normal: NDArray


@dataclass(frozen=True, eq=False)
class Cloud:
    """What a stencil is built on.

    Attributes
    ----------
    points
        The nodes, (N, d). Row and column i of every matrix is node i.
    boundary
        The boundary nodes. Every other node is an interior one.
    periods
        The period of each axis, (d,), and 0 for an axis with walls.
    points_with_images
        ``(places, node)``, for a search of neighbours: the nodes and their images across the periodic axes, (M, d), and the
        node that each is, (M,). The vector from node i to a neighbour is ``places[k] - points[i]``, and its weight belongs
        to column ``node[k]``.
    box
        The least and the largest coordinate along each axis, (d, 2), that the geometry gives for the domain of the nodes.
        Not every face is a wall, nor every wall a face: a periodic axis has no wall at its two, and a disc's or an
        obstacle's wall lies elsewhere. A stencil that mirrors its nodes at a face of an axis whose period is 0 asks of each
        boundary node whether it is on it. None where the geometry gives no such bounds, or the conditions have a
        ``domain_sdf``, from which their walls are read.
    """

    points: NDArray
    boundary: tuple[BoundaryNode, ...]
    periods: NDArray
    points_with_images: tuple[NDArray, NDArray]
    box: NDArray | None

    def vectors(self, start: NDArray, end: NDArray) -> NDArray:
        """From each of the nodes ``start`` to the nearest image of the node ``end``, (K, d) for K of each."""
        z = self.points[end] - self.points[start]
        turns = np.divide(z, self.periods, out=np.zeros_like(z), where=self.periods > 0)
        return z - np.round(turns) * self.periods


@dataclass(frozen=True, eq=False, kw_only=True)
class AdvectionFans:
    """The advection of a monotone scheme in two dimensions: at each interior node, sectors that fill the plane around it.

    A sector lies between two rays, each from its node to a neighbour. A control in it is ``l0 z0 + l1 z1`` with l0, l1 >= 0,
    and is read as ``l0 (u_j0 - u_i) + l1 (u_j1 - u_i)``, whose weights off the diagonal are not negative.

    Attributes
    ----------
    node
        The node of each of the S sectors, (S,).
    neighbor
        The nodes j0 and j1 at the ends of its rays, (S, 2).
    vector
        The rays, (S, 2, 2): ``vector[s, k]`` goes from ``node[s]`` to ``neighbor[s, k]``. It is given, since from a node
        beside a wall a ray can go to a neighbour's mirror image.
    """

    node: NDArray
    neighbor: NDArray
    vector: NDArray


@dataclass(frozen=True, eq=False, kw_only=True)
class StencilRows:
    """The rows of a stencil on a cloud of N nodes in d dimensions, scipy.sparse matrices of shape (N, N).

    A step reads the rows of ``laplacian`` and ``gradient`` at the interior nodes. At a node where the condition gives the
    normal derivative it reads the row of ``normal_derivative``, and at a Dirichlet node none. The other rows need only be
    finite.

    `checked_rows` refuses rows that belong to another equation. Four things it cannot see are the caller's to answer for:
    that a row stands at its own node, since one that is exact at a node is exact at every other; that a neighbour does not
    lie behind an obstacle; that a row of ``folded`` belongs to its wall; and that no row has large weights which cancel on
    a polynomial and not on other functions, since a row is measured against its own weights. A row that misses a
    polynomial by less than a hundredth of them passes.

    Attributes
    ----------
    laplacian
        ``laplacian @ u`` is ``Delta u``.
    gradient
        One matrix for each axis: ``gradient[k] @ u`` is ``du/dx_k``. None is for a stencil whose ``fans`` stand in its place
        and that gives the ``normal_derivative`` its walls need.
    fans
        With them the scheme is monotone, and they stand in place of ``gradient``. That is checked: the Laplacian has no
        negative weight off the diagonal, the sectors of a node fill the plane, and a row of ``normal_derivative`` has a
        positive weight at its own node and none at another. None: no sign is refused, and the scheme need not be monotone.
    normal_derivative
        ``normal_derivative @ u`` is the outward normal derivative, which equals the condition's value. None is
        ``normal . gradient``. In `HJBGFDMSolver.rows` it holds the rows in use, and
        `PositiveLaplacianWithAdvectionFans`'s are the difference to a node inside, not divided by the distance.
    exact
        Whether the rows are exact on polynomials, the gradient's and the normal derivative's of degree 1 and the
        Laplacian's of degree 2, which is then checked, with the vector to a neighbour's nearest image. False is for rows
        that are consistent without being so, as of radial basis functions: that they are is then the caller's word, and a
        constant is checked alone.
    folded
        The nodes, by index, whose rows are exact on functions alone that meet a condition folded into them. At a wall it
        is that the normal derivative is 0: a mirror image's weight is added to its node's, or the wall takes the value of
        a node inside. On a periodic axis it is the period, where the row reaches half of it or more. They are checked on a
        constant alone.
    """

    laplacian: Any
    gradient: Sequence[Any] | None = None
    fans: AdvectionFans | None = None
    normal_derivative: Any | None = None
    exact: bool = True
    folded: NDArray | None = None


def checked_rows(given: Any, cloud: Cloud, said: str, exact_slopes: bool = True) -> StencilRows:
    """``given`` as a step reads it: its matrices in CSR, and ``normal_derivative`` with a row at each node whose condition
    gives a slope. Rows that a step would read as another equation are refused.

    Args:
        given: What the stencil returned
        cloud: The cloud it was built on
        said: What a refusal calls the stencil
        exact_slopes: Whether the slope at a wall is checked on linear functions, and not on a constant alone
    """
    if not isinstance(given, StencilRows):
        raise CallableRefusedError(f"{said} returned a {type(given).__name__}, and a StencilRows is read there.")
    n, d = cloud.points.shape
    laplacian = _matrix(given.laplacian, n, f"{said}: laplacian")
    gradient = given.gradient
    if gradient is not None:
        if issparse(gradient) or len(gradient) != d:
            raise CallableRefusedError(f"{said}: gradient takes one matrix for each of the {d} axes.")
        gradient = tuple(_matrix(G, n, f"{said}: gradient[{k}]") for k, G in enumerate(gradient))
    elif given.fans is None:
        raise ValueError(f"{said}: gradient is None, and without fans a step reads it.")
    folded = np.zeros(0, dtype=int) if given.folded is None else _nodes(given.folded, (None,), n, f"{said}: folded")

    pde_nodes = np.setdiff1d(np.arange(n), [b.index for b in cloud.boundary])
    slopes = [b for b in cloud.boundary if b.condition.bc_type is not BCType.DIRICHLET]
    walls = np.array([b.index for b in slopes], dtype=int)
    normals = np.zeros((n, d))
    for b in slopes:
        normals[b.index] = b.normal
    if given.normal_derivative is not None:
        normal = _matrix(given.normal_derivative, n, f"{said}: normal_derivative")
    elif gradient is not None:
        normal = _matrix(sum(diags(normals[:, k]) @ G for k, G in enumerate(gradient)), n, f"{said}: gradient")
    elif len(walls):
        raise ValueError(
            f"{said}: gradient is None, and so is normal_derivative, which the slope condition at node {walls[0]} reads."
        )
    else:
        normal = csr_matrix((n, n))

    def refuse(wrong: NDArray, nodes: NDArray, what: str, then: str = "") -> None:
        found = nodes[wrong[nodes]]
        if len(found):
            shown = "; ".join(f"{i} at {np.round(cloud.points[i], 6).tolist()}" for i in found[:10])
            raise ValueError(f"{said}: {what} at {len(found)} node(s). First 10: {shown}.{then}")

    if given.normal_derivative is None:
        refuse(~normals.any(axis=1), walls, "the condition gives a slope, and no outward normal is known,")
    refuse(np.diff(normal.indptr) == 0, walls, "the condition gives a slope, and no row reads one,", _MORE)
    for name, A, nodes in (
        ("laplacian", laplacian, pde_nodes),
        *((f"gradient[{k}]", G, pde_nodes) for k, G in enumerate(gradient or ())),
        ("normal_derivative", normal, walls),
    ):
        refuse(
            _off_by(A, cloud, {(): 0.0}) > _ON_CONSTANTS,
            nodes,
            f"the row of {name} is not 0 on a constant",
            " Set the weight at the node itself to minus the sum of the others.",
        )

    if given.exact:
        axes = range(d)
        inside = np.setdiff1d(pde_nodes, folded)
        checks: list[tuple[str, Any, dict[tuple[int, ...], Any], NDArray]] = [
            (f"gradient[{k}]", G, {(j,): float(j == k) for j in axes}, inside) for k, G in enumerate(gradient or ())
        ]
        name = "normal . gradient" if given.normal_derivative is None else "normal_derivative"
        if exact_slopes:
            checks.append((name, normal, {(j,): normals[:, j] for j in axes}, np.setdiff1d(walls, folded)))
        checks.append(("laplacian", laplacian, {(j,): 0.0 for j in axes}, inside))
        checks.append(("laplacian", laplacian, {(j, k): 2.0 * (j == k) for j in axes for k in range(j, d)}, inside))
        for name, A, wanted, nodes in checks:
            of_degree = "quadratic" if (0, 0) in wanted else "linear"
            wrong = _off_by(A, cloud, wanted) > _ON_POLYNOMIALS
            refuse(wrong, nodes, f"the row of {name} is not exact on {of_degree} functions", _MORE)

    fans = given.fans
    if fans is not None:
        fans = _checked_fans(fans, cloud, pde_nodes, folded, refuse, said)
        refuse(_has_a_negative(laplacian), pde_nodes, "with fans, the row of laplacian has a negative weight")
        refuse(
            _has_a_negative(-normal) | ~(normal.diagonal() > 0),
            walls,
            "with fans, the row of normal_derivative has a positive weight at another node, or none at its own,",
        )
    return replace(given, laplacian=laplacian, gradient=gradient, fans=fans, normal_derivative=normal, folded=folded)


def nodes_with_a_gap(fans: AdvectionFans, nodes: NDArray, n: int) -> NDArray:
    """Which of ``nodes`` have sectors that leave a direction out, or none, of a cloud of ``n``."""
    angle = np.arctan2(fans.vector[..., 1], fans.vector[..., 0])
    turn = (angle[:, 1] - angle[:, 0] + np.pi) % (2 * np.pi) - np.pi
    start = np.where(turn > 0, angle[:, 0], angle[:, 1]) % (2 * np.pi)
    order = np.lexsort((start, fans.node))
    node = fans.node[order]
    # The nodes one after another on one line, 4 pi each, more than the furthest end of a sector
    start = start[order] + 4 * np.pi * node
    reach = np.maximum.accumulate(start + np.abs(turn[order]))
    first = np.r_[True, node[1:] != node[:-1]]
    # Before a sector come those that start before it, and all of its node's a turn earlier
    a_turn_earlier = reach[np.r_[first[1:], True]][np.cumsum(first) - 1] - 2 * np.pi
    gap = start - np.maximum(np.r_[-np.inf, reach[:-1]], a_turn_earlier) > _ANGLE
    without = np.ones(n, dtype=bool)
    without[node] = False
    without[node[gap]] = True
    return nodes[without[nodes]]


def sectors_of(fans: AdvectionFans) -> dict[str, NDArray]:
    """``fans`` as `positive_laplacian_with_advection_fans.cone_policy` reads them: ``zinv`` is the inverse of the
    matrix with columns z0 and z1."""
    z0, z1 = fans.vector[:, 0], fans.vector[:, 1]
    zinv = np.linalg.inv(np.stack([z0, z1], axis=2))
    return {"node": fans.node, "j0": fans.neighbor[:, 0], "j1": fans.neighbor[:, 1], "z0": z0, "z1": z1, "zinv": zinv}


def _matrix(value: Any, n: int, said: str) -> csr_matrix:
    """``value`` as a CSR matrix of doubles of its own, which refuses a write."""
    if not issparse(value) or value.shape != (n, n) or value.dtype.kind not in "iuf":
        what = f"{value.shape} of {value.dtype}" if issparse(value) else type(value).__name__
        raise CallableRefusedError(
            f"{said} is a {what}, and a real scipy.sparse matrix of shape {(n, n)} is read there."
        )
    A = csr_matrix(value, dtype=float, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    if not np.all(np.isfinite(A.data)):
        raise ValueError(f"{said} has a weight that is not finite.")
    for part in (A.data, A.indices, A.indptr):
        part.flags.writeable = False
    return A


def _nodes(value: Any, shape: tuple[int | None, ...], n: int, said: str) -> NDArray:
    """``value`` as an array of node indices, of ``shape`` where that is given."""
    right = isinstance(value, np.ndarray) and value.dtype.kind in "iu" and value.ndim == len(shape)
    if not right or any(wanted not in (None, size) for size, wanted in zip(value.shape, shape, strict=True)):
        raise CallableRefusedError(f"{said} takes an integer array of node indices, of shape {shape}.")
    if value.size and not 0 <= value.min() <= value.max() < n:
        raise ValueError(f"{said} names a node that is not one of the {n}.")
    return value.astype(int)


def _off_by(A: csr_matrix, cloud: Cloud, wanted: dict[tuple[int, ...], Any]) -> NDArray:
    """By how much each row of A misses ``wanted``, its values on the monomials of one degree k about its node, by their
    axes, in units of ``sum_j |w_ij| |x_j - x_i|^k``."""
    A = coo_matrix(A)
    z, n = cloud.vectors(A.row, A.col), len(cloud.points)
    degree = len(next(iter(wanted)))
    size = np.bincount(A.row, np.abs(A.data) * np.linalg.norm(z, axis=1) ** degree, n) + np.finfo(float).tiny
    off = np.zeros(n)
    for axes, value in wanted.items():
        monomial = np.prod(z[:, list(axes)], axis=1)
        off = np.maximum(off, np.abs(np.bincount(A.row, A.data * monomial, n) - value) / size)
    return off


def _has_a_negative(A: csr_matrix) -> NDArray:
    """Which rows of A have a negative weight off the diagonal, beyond rounding."""
    A = coo_matrix(A)
    n = A.shape[0]
    size = np.zeros(n)
    np.maximum.at(size, A.row, np.abs(A.data))
    wrong = (A.row != A.col) & (A.data < -_OF_THE_SIGN * size[A.row])
    return np.bincount(A.row[wrong], minlength=n) > 0


def _checked_fans(
    given: Any, cloud: Cloud, pde_nodes: NDArray, folded: NDArray, refuse: Callable[..., None], said: str
) -> AdvectionFans:
    if not isinstance(given, AdvectionFans):
        raise CallableRefusedError(f"{said}: fans is a {type(given).__name__}, and an AdvectionFans is read there.")
    n = len(cloud.points)
    node = _nodes(given.node, (None,), n, f"{said}: fans.node")
    neighbor = _nodes(given.neighbor, (len(node), 2), n, f"{said}: fans.neighbor")
    vector = real_array(given.vector, (len(node), 2, 2), f"{said}: fans.vector is").copy()
    for mine in (node, neighbor, vector):
        mine.flags.writeable = False
    fans = AdvectionFans(node=node, neighbor=neighbor, vector=vector)

    def refuse_at(sector: NDArray, what: str) -> None:
        refuse(np.bincount(node[sector], minlength=n) > 0, np.arange(n), f"in fans, {what}")

    size = np.linalg.norm(vector, axis=2)
    z0, z1 = vector[:, 0], vector[:, 1]
    area = np.abs(z0[:, 0] * z1[:, 1] - z0[:, 1] * z1[:, 0])
    refuse_at(~(area > _ANGLE * size[:, 0] * size[:, 1]), "the two rays of a sector do not span an angle")
    for k in range(2):
        missed = np.linalg.norm(vector[:, k] - cloud.vectors(node, neighbor[:, k]), axis=1)
        off = ~(missed <= _ON_A_NEIGHBOUR * size[:, k]) & ~np.isin(node, folded)
        refuse_at(off, "a vector does not go to its neighbour")
    gaps = np.zeros(n, dtype=bool)
    gaps[nodes_with_a_gap(fans, pde_nodes, n)] = True
    refuse(gaps, pde_nodes, "the sectors of fans do not fill the plane")
    return fans
