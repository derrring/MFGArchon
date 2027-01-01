"""
Energy functionals with analytic flat derivatives for measure-dependent MFG.

An :class:`EnergyFunctional` packages a coupling energy ``F[m]`` together with
its first variation ``delta F / delta m``, computed *analytically* rather than
by finite differences. Feeding such an object to
:func:`mfgarchon.alg.numerical.coupling.lions_correction.create_lions_source`
selects the exact-derivative path and skips the FD approximation.

Discretization convention
--------------------------
A discrete measure is the pair ``(m, weights)``: densities ``m`` sampled on a point set, and ``weights`` the
**quadrature weights of the measure representation** -- cell volumes on a grid, particle masses for an empirical
measure. On a grid ``weights`` is the grid's measure, the trapezoid weights (``problem.spatial_measure().weights``);
on a scattered GFDM cloud it is the per-point cell volume array. Integrals are discretized as ``integral g(x) m(x) dx
= sum_k w_k g_k m_k``.

Grid cell volumes sum to ``|Omega|``; particle masses are normalized to sum to
1 (compare ``utils/functional_calculus.py`` and ``core/measure.py``, which
normalize the two differently under the same word). Both are valid inputs here
-- the functional never renormalizes ``weights``, it only integrates against
them, so the two ontologies are handled by the same code path.

Three related but distinct objects, and the factor that separates them:

- ``energy(m)`` is the **physical** scalar ``F[m]``, mesh-independent: it
  converges under refinement rather than scaling as ``1/h``.
- ``flat_derivative(m)`` is the **flat** (linear-functional) derivative
  ``delta F / delta m``, a scalar field of shape ``(N,)``. This is the object
  that enters the HJB as a source term. It is *not* the Lions / L- /
  Wasserstein derivative, which is ``grad_x delta F / delta m``, a vector field
  of shape ``(N, d)``; no class here returns that.
- The **unweighted entry gradient** ``d F / d m_k`` returned by
  :class:`~mfgarchon.utils.functional_calculus.FiniteDifferenceFunctionalDerivative`
  (which perturbs ``m_k += epsilon``, an unweighted Dirac) equals
  ``w_k * (delta F / delta m)_k``.

That last relation is the FD bridge, and it lives in exactly one place:
:func:`flat_derivative_from_energy_gradient`. Anything comparing an analytic
``flat_derivative`` against an FD gradient of ``energy`` must go through it.

Concretely, for the two shipped forms:

- Interaction ``F[m] = (1/2) integral integral K(x-y) m(x) m(y) dx dy`` has
  ``delta F / delta m = K * m`` and ``delta^2 F / delta m^2 = K``.
- Potential ``F[m] = integral V(x) m(x) dx`` has ``delta F / delta m = V(x)``
  and ``delta^2 F / delta m^2 = 0``.

``flat_derivative(m)`` evaluates at the nodes ``m`` is given at. A solver that evaluates its source at its own points,
such as HJB-GFDM's collocation points, needs ``delta F / delta m`` there: :class:`PointwiseFlatDerivative`, which the
shipped energies implement when bound to a problem.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

import numpy as np

from mfgarchon.types.held import _RefusesWritesOnceBuilt, as_handed

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from .convolution import ConvolutionCouplingOperator

#: Distances that ``QuadraticInteractionEnergy.flat_derivative_at`` forms in one array.
_DISTANCES_AT_ONCE = 1_000_000


@runtime_checkable
class EnergyFunctional(Protocol):
    """Protocol for coupling energies with analytic flat derivatives.

    Because this Protocol is ``runtime_checkable``, ``isinstance`` checks member **presence only** -- an arity
    mismatch would surface as a ``TypeError`` inside a Picard iteration rather than at construction. The signatures
    below are therefore the contract; implementers must match them.

    All time arguments are **keyword-only**. The source pipeline already
    carries the true per-slice ``t`` (``source_composition.compose_hjb_source``
    calls ``source_term_hjb(t, x, v, m)``), so non-autonomous running couplings
    ``F_t[m]`` are expressible without a later signature break. The functionals
    shipped in this module are autonomous and ignore ``t``.

    Attributes
    ----------
    weights : NDArray
        Quadrature weights of the measure representation, shape ``(N,)``: cell
        volumes on a grid, particle masses for an empirical measure. Strictly
        positive, and **read-only** -- the array the shipped classes expose is
        frozen (``writeable=False``) so that a caller cannot reach into operator
        internals through the public member (see :func:`validate_weights`).

    Notes
    -----
    ``second_variation`` is part of the required member set: a class that does
    not define it is **not** an ``EnergyFunctional`` under ``isinstance``, even
    though this Protocol supplies a default body. Implementers that want the
    ``None`` default may subclass ``EnergyFunctional`` explicitly; structural
    implementers must define all three methods and ``weights``.

    These are **single-population** functionals. A stacked multi-population
    density of length ``K*N`` is refused loudly (see
    :func:`as_single_population`) rather than silently contracted against
    itself.
    """

    weights: NDArray

    def energy(self, m: NDArray, *, t: float = 0.0) -> float:
        """Evaluate the physical coupling energy ``F[m]`` (scalar)."""
        ...

    def flat_derivative(self, m: NDArray, *, t: float = 0.0) -> NDArray:
        """Evaluate the flat derivative ``delta F / delta m``, shape ``(N,)``."""
        ...

    def second_variation(self, m: NDArray, *, t: float = 0.0) -> NDArray | None:
        """Evaluate ``delta^2 F / delta m^2``, shape ``(N, N)``, or ``None``.

        The returned kernel is the symmetric bilinear form in the *measure*
        pairing: ``d^2/deps^2 F[m + eps nu] = sum_ij w_i nu_i S_ij w_j nu_j``.
        The Jacobian of :meth:`flat_derivative` with respect to the unweighted
        entries ``m_l`` is ``S * weights[None, :]`` (not symmetric when the
        weights are non-uniform).

        ``None`` means "not available for this functional", not "zero".
        """
        return None


#: The attribute under which a source built from a bound energy holds that energy
_ENERGY_A_SOURCE_READS = "_energy_this_source_reads"


def a_source_reading(energy: EnergyFunctional, read: Callable[..., NDArray]) -> Callable[..., NDArray]:
    """``read``, an HJB or FP source that reads ``energy``'s flat derivative ``delta F / delta m``, marked with that
    energy: what ``create_lions_source(energy)`` returns for an `EnergyFunctional`. A source is a plain function
    (#2875), so the mark is an attribute of it. A problem given it reads the mark (`energy_a_source_reads`) and
    compares the energy's weights with its measure, as it does for a binding."""
    vars(read)[_ENERGY_A_SOURCE_READS] = energy
    return read


#: The attribute that marks a source the library built from arrays over one domain's points
_BUILT_AT_POINTS = "_built_at_one_domains_points"


def a_source_built_at_points(read: Callable[..., NDArray]) -> Callable[..., NDArray]:
    """``read``, a source that holds quadrature weights, a kernel matrix or an energy over one domain's points, marked so:
    what ``create_lions_source`` and ``create_nonlocal_source`` return. `MFGProblem.with_domain` reads the mark
    (`is_built_at_points`)."""
    vars(read)[_BUILT_AT_POINTS] = True
    return read


def is_built_at_points(source: object) -> bool:
    """Whether ``source`` carries the mark of `a_source_built_at_points`."""
    return bool(getattr(source, "__dict__", {}).get(_BUILT_AT_POINTS, False))


#: The attribute under which an energy holds the grid nodes a library cost built it on
_NODES_AN_ENERGY_WAS_BOUND_ON = "_nodes_it_was_bound_on"


def stamp_the_nodes_an_energy_is_bound_on(energy: object, nodes: NDArray) -> None:
    """Record on ``energy`` the grid nodes a library cost built it on: `PotentialCost` and `InteractionCost` write it
    where they build the energy from a problem's grid measure, so an energy kept and handed to another problem carries
    the nodes it was built on, which that problem compares with its own. An energy a user's cost builds is not
    stamped, and neither is one that holds no ``__dict__``: only its weights are compared."""
    held = getattr(energy, "__dict__", None)
    if held is not None:
        held[_NODES_AN_ENERGY_WAS_BOUND_ON] = np.array(nodes, dtype=float, copy=True)


def nodes_an_energy_was_bound_on(energy: object) -> NDArray | None:
    """The grid nodes a library cost built ``energy`` on (`stamp_the_nodes_an_energy_is_bound_on`), or None: an energy
    built outside a library cost's grid binding, such as one a user builds, carries none."""
    return getattr(energy, "__dict__", {}).get(_NODES_AN_ENERGY_WAS_BOUND_ON)


def every_energy_summed_in(energy: Any) -> list[Any]:
    """``energy`` and, transitively, every energy a `CombinedEnergy` sums, each compared with the problem's nodes and
    measure by the one check: a part a cost kept is read through the sum."""
    found: list[Any] = []
    pending: list[Any] = [energy]
    while pending:
        current = pending.pop(0)
        found.append(current)
        if isinstance(current, CombinedEnergy):
            pending.extend(current.components)
    return found


def energy_a_source_reads(source: object) -> EnergyFunctional | None:
    """The energy ``source`` reads, when `a_source_reading` built it; None for any other source."""
    return getattr(source, "__dict__", {}).get(_ENERGY_A_SOURCE_READS)


@runtime_checkable
class PointwiseFlatDerivative(Protocol):
    """An energy whose flat derivative evaluates at points other than the nodes it was bound on.

    A protocol of its own rather than a member of :class:`EnergyFunctional`, so a user's energy without it still is
    one; the HJB source refuses to evaluate such an energy anywhere but at its nodes, by name
    (``mfg_problem._coupling_part``). The shipped energies implement it when bound to a problem:
    ``PotentialEnergy`` evaluates V(x), ``QuadraticInteractionEnergy`` applies the bound quadrature at x, and
    ``CombinedEnergy`` sums its parts.
    """

    def flat_derivative_at(self, m: NDArray, x: NDArray, *, t: float = 0.0) -> NDArray:
        """``delta F / delta m`` at the density ``m``, given at the nodes in their order, evaluated at the points ``x``,
        shape ``(n, d)`` in the problem's frame (``(n,)`` in 1-D). Returns shape ``(n,)``."""
        ...


def _as_points(x: NDArray, owner: str) -> NDArray:
    """``x`` as an ``(n, d)`` float array of points; a 1-D array is n points in 1-D."""
    pts = np.asarray(x, dtype=float)
    if pts.ndim == 1:
        return pts[:, None]
    if pts.ndim != 2:
        raise ValueError(f"{owner}: points are an array of shape (n, d), got shape {pts.shape}")
    return pts


def potential_reader(V: Callable[..., Any], *, owner: str) -> Callable[[NDArray], NDArray]:
    """The one reader of an autonomous potential: ``V`` by the names it declares, with ``x`` a coordinate tuple (#2875), at
    points of shape ``(n, d)``, returning shape ``(n,)``, a constant holding at every point."""
    from mfgarchon.types.callable_protocols import Slots, _remembered, coordinate_tuple

    try:
        declared = set(inspect.signature(V).parameters)
    except (TypeError, ValueError):
        declared = set()
    if "t" in declared:
        raise TypeError(
            f"{owner}(V): V takes t, and this F[m] = integral V m is autonomous -- binding V once would read it "
            "at t = 0 for the whole horizon. A time-dependent potential goes in the Hamiltonian, as "
            "SeparableHamiltonian(potential=...)."
        )
    bound = _remembered(V, Slots(("x",)), f"{owner}'s V")

    def read(points: NDArray) -> NDArray:
        points = np.asarray(points, dtype=np.float64)
        points = points.reshape(points.shape[0], -1)
        values = np.asarray(bound(x=coordinate_tuple(points, points.shape[1])), dtype=float)
        return np.array(np.broadcast_to(values.ravel() if values.size > 1 else values, (points.shape[0],)))

    return read


def validate_weights(weights: NDArray, owner: str) -> NDArray:
    """Return ``weights`` as a validated, read-only 1-D float array.

    Quadrature weights must be finite and strictly positive: the FD bridge
    divides by them (:func:`flat_derivative_from_energy_gradient`) and a zero
    or negative cell volume is a broken discretization, not a degenerate case
    to absorb.

    The returned array is a **copy with ``writeable=False``**. ``weights`` is a public Protocol member: a view would
    let a caller write into the operator's own weights, past the positivity checked here. A write to the copy raises
    ``ValueError: assignment destination is read-only``.
    """
    w = np.array(weights, dtype=float).ravel()
    if w.size == 0:
        raise ValueError(f"{owner}: weights must be non-empty")
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{owner}: weights must be finite, got non-finite entries")
    if not np.all(w > 0.0):
        raise ValueError(f"{owner}: quadrature weights must be strictly positive, got min {w.min()!r}")
    w.flags.writeable = False
    return w


_ABSENT = object()


def energy_functional_members() -> tuple[str, ...]:
    """Return the required :class:`EnergyFunctional` member names, sorted.

    Read off the Protocol itself, so the diagnostic in
    :func:`missing_energy_functional_members` cannot drift from the contract
    when a member is added or removed.
    """
    return tuple(sorted(EnergyFunctional.__protocol_attrs__))


def missing_energy_functional_members(obj: object) -> tuple[str, ...]:
    """Return the required :class:`EnergyFunctional` members ``obj`` lacks, sorted.

    Empty means ``obj`` satisfies the Protocol structurally. A *non-empty but proper* subset is the dangerous case --
    a near-miss that ``isinstance`` rejects wholesale, so a dispatcher can silently fall through to a different code
    path. Callers use this to name the missing members instead of guessing.
    """
    return tuple(n for n in energy_functional_members() if getattr(obj, n, _ABSENT) is _ABSENT)


def as_single_population(m: NDArray, weights: NDArray, owner: str) -> NDArray:
    """Return ``m`` as a flat single-population density, or refuse loudly.

    ``EnergyFunctional`` is single-population by decision. A stacked ``(K*N,)`` multi-population density is a caller
    error, and the refusal has to be explicit: without it, some functionals contract a stacked array against a
    broadcastable operand and return a plausible number.
    """
    arr = np.asarray(m, dtype=float).ravel()
    if arr.shape != weights.shape:
        raise ValueError(
            f"{owner} is a single-population functional: expected a density of shape "
            f"({weights.size},) matching its quadrature weights, got shape {arr.shape}. "
            "A stacked multi-population density (K*N,) is not supported here -- split it "
            "per population and combine the per-population energies explicitly "
            "(Issue #1642 D-5)."
        )
    return arr


def flat_derivative_from_energy_gradient(gradient: NDArray, weights: NDArray) -> NDArray:
    """Convert an unweighted entry gradient ``d F / d m_k`` to ``delta F / delta m``.

    The single owner of the quadrature factor between the two derivative conventions.
    :class:`FiniteDifferenceFunctionalDerivative` perturbs ``m_k += epsilon`` -- an *unweighted* Dirac -- so its
    output is ``d F / d m_k = w_k * (delta F / delta m)_k``. Dividing by ``w_k`` here, and only here, keeps the two
    conventions from forking.

    Parameters
    ----------
    gradient : NDArray
        Entry gradient ``d F / d m_k``, shape ``(N,)``.
    weights : NDArray
        Quadrature weights, shape ``(N,)``, strictly positive.

    Returns
    -------
    NDArray
        The flat derivative ``delta F / delta m``, shape ``(N,)``.
    """
    w = validate_weights(weights, "flat_derivative_from_energy_gradient")
    g = np.asarray(gradient, dtype=float).ravel()
    if g.shape != w.shape:
        raise ValueError(f"gradient shape {g.shape} does not match weights shape {w.shape}")
    return g / w


class QuadraticInteractionEnergy(_RefusesWritesOnceBuilt):
    """Quadratic interaction energy ``F[m] = (1/2) integral integral K(x-y) m(x) m(y) dx dy``.

    Wraps a :class:`~mfgarchon.operators.interaction.convolution.ConvolutionCouplingOperator`
    ``F_op`` (which applies ``F_op @ m = W @ (m * w)``, carrying the ``dy``
    quadrature weight) so that

        energy(m)            = (1/2) * sum_k w_k m_k (F_op @ m)_k
        flat_derivative(m)   = F_op @ m  = (K * m)(x)
        second_variation(m)  = W         (the raw kernel matrix, symmetric)

    The outer ``dx`` weight in ``energy`` is what makes the value physical: it
    converges under refinement instead of scaling as ``1/h``.

    Parameters
    ----------
    convolution_operator : ConvolutionCouplingOperator
        The interaction convolution ``F_op[m] = integral K(x-y) m(y) dy``. Its
        ``weights`` become this functional's quadrature weights.
    nodes : NDArray | None
        Where the nodes are, shape ``(N, d)`` in the problem's frame and in the
        order of ``m``: what :meth:`flat_derivative_at` needs, and only it. The
        operator's own ``points`` will not do, since on a regular grid they start
        at the origin, which differences between nodes cannot see and an
        evaluation at x can. ``InteractionCost.bind`` passes the grid's nodes.
    """

    def __init__(self, convolution_operator: ConvolutionCouplingOperator, *, nodes: NDArray | None = None):
        self._conv = convolution_operator
        self._w = validate_weights(convolution_operator.weights, "QuadraticInteractionEnergy")
        self._nodes: NDArray | None = None
        if nodes is not None:
            pts = _as_points(np.array(nodes, dtype=float), "QuadraticInteractionEnergy")  # a copy, as the weights are
            d = np.asarray(convolution_operator.points).reshape(self._w.size, -1).shape[1]
            if pts.shape != (self._w.size, d):
                raise ValueError(
                    f"QuadraticInteractionEnergy: nodes= is one point per node, shape ({self._w.size}, {d}) for this "
                    f"convolution; got {pts.shape}"
                )
            pts.flags.writeable = False
            self._nodes = pts

    @property
    def weights(self) -> NDArray:
        """Quadrature weights of the measure representation, shape ``(N,)``."""
        return self._w

    def energy(self, m: NDArray, *, t: float = 0.0) -> float:
        """Physical interaction energy ``F[m]`` (autonomous: ``t`` is ignored)."""
        arr = as_single_population(m, self._w, "QuadraticInteractionEnergy")
        return 0.5 * float(np.dot(self._w * arr, self._conv @ arr))

    def flat_derivative(self, m: NDArray, *, t: float = 0.0) -> NDArray:
        """``delta F / delta m = (K * m)(x)`` (autonomous: ``t`` is ignored)."""
        arr = as_single_population(m, self._w, "QuadraticInteractionEnergy")
        return np.asarray(self._conv @ arr, dtype=float)

    def flat_derivative_at(self, m: NDArray, x: NDArray, *, t: float = 0.0) -> NDArray:
        """``(K * m)(x)`` at points ``x`` that need not be nodes: the bound quadrature applied at x, ``sum_j K(|x - y_j|)
        w_j m_j`` over the nodes y_j, O(n N) in time and formed a block of points at a time. Autonomous: ``t`` is ignored. Refused by name when the
        energy was not given its ``nodes``."""
        arr = as_single_population(m, self._w, "QuadraticInteractionEnergy")
        if self._nodes is None:
            raise NotImplementedError(
                "QuadraticInteractionEnergy.flat_derivative_at: this energy was built without nodes=, so it does not "
                "know where its nodes are and evaluates only at them. Bind InteractionCost(kernel) to the problem, "
                "or pass nodes= in the problem's frame (#1642)."
            )
        pts = _as_points(x, "QuadraticInteractionEnergy")
        if pts.shape[1] != self._nodes.shape[1]:
            raise ValueError(
                f"QuadraticInteractionEnergy.flat_derivative_at: x has points of dimension {pts.shape[1]}, and the "
                f"nodes are of dimension {self._nodes.shape[1]}"
            )
        weighted = self._w * arr
        out = np.empty(len(pts))
        rows = max(1, _DISTANCES_AT_ONCE // len(self._nodes))
        for start in range(0, len(pts), rows):
            block = slice(start, start + rows)
            diff = pts[block, None, :] - self._nodes[None, :, :]
            out[block] = self._conv.kernel(np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))) @ weighted
        return out

    def second_variation(self, m: NDArray, *, t: float = 0.0) -> NDArray:
        """``delta^2 F / delta m^2 = K(x - y)``, the raw kernel matrix, shape ``(N, N)``.

        Independent of ``m`` (the energy is quadratic). Allocates a dense
        ``(N, N)`` array, including on the FFT path where the operator itself
        never forms one.
        """
        as_single_population(m, self._w, "QuadraticInteractionEnergy")
        return self._conv.kernel_matrix()

    def __repr__(self) -> str:
        return f"QuadraticInteractionEnergy({self._conv!r})"


class PotentialEnergy(_RefusesWritesOnceBuilt):
    """Linear potential energy ``F[m] = integral V(x) m(x) dx``.

    With a fixed potential field ``V`` sampled on the point set,

        energy(m)            = sum_k w_k V_k m_k
        flat_derivative(m)   = V   (independent of m)
        second_variation(m)  = 0   (shape (N, N))

    ``V`` is the pointwise cost an agent pays for occupying ``x`` (cost-signed:
    positive ``V`` repels).

    Parameters
    ----------
    potential : NDArray
        Potential field ``V`` sampled on the point set, shape ``(N,)``.
    weights : NDArray
        Quadrature weights of the measure representation, shape ``(N,)`` (or a
        scalar cell volume, broadcast to ``(N,)``). Required -- a default would
        silently substitute a mesh-independent number for a mesh-dependent one.
    V : Callable | None
        V itself, read by the names it declares, as `potential_reader` says. What
        :meth:`flat_derivative_at` evaluates, and only it.
    """

    def __init__(self, potential: NDArray, weights: NDArray | float, *, V: Callable[..., Any] | None = None):
        self._V = np.asarray(potential, dtype=float).ravel()
        self._V_at = None if V is None else potential_reader(V, owner="PotentialEnergy")
        w = np.asarray(weights, dtype=float)
        if w.ndim == 0:
            w = np.full(self._V.shape, float(w))
        self._w = validate_weights(w, "PotentialEnergy")
        if self._w.shape != self._V.shape:
            raise ValueError(
                f"PotentialEnergy: weights shape {self._w.shape} does not match potential shape {self._V.shape}"
            )

    @classmethod
    def sampled_from(
        cls, V: Callable[..., Any], nodes: NDArray, weights: NDArray | float, *, owner: str
    ) -> PotentialEnergy:
        """``V`` at ``nodes``, which it keeps to evaluate elsewhere: one binding, so its batch and point reads are compared
        once. ``owner`` is who took ``V``, for its refusals."""
        read = potential_reader(V, owner=owner)
        energy = cls(read(nodes), weights)
        energy._V_at = read
        return energy

    @property
    def weights(self) -> NDArray:
        """Quadrature weights of the measure representation, shape ``(N,)``."""
        return self._w

    def energy(self, m: NDArray, *, t: float = 0.0) -> float:
        """Physical potential energy ``F[m]`` (autonomous: ``t`` is ignored)."""
        arr = as_single_population(m, self._w, "PotentialEnergy")
        return float(np.dot(self._w * self._V, arr))

    def flat_derivative(self, m: NDArray, *, t: float = 0.0) -> NDArray:
        """``delta F / delta m = V(x)`` (autonomous: ``t`` is ignored)."""
        as_single_population(m, self._w, "PotentialEnergy")
        return self._V.copy()

    def flat_derivative_at(self, m: NDArray, x: NDArray, *, t: float = 0.0) -> NDArray:
        """``delta F / delta m = V(x)`` at points ``x`` that need not be nodes. Autonomous: ``t`` is ignored. Refused by
        name when the energy was given V's values and not V."""
        as_single_population(m, self._w, "PotentialEnergy")
        if self._V_at is None:
            raise NotImplementedError(
                "PotentialEnergy.flat_derivative_at: this energy holds V sampled at its nodes, not V, so it evaluates "
                "only at them. Bind PotentialCost(V) to the problem, or pass V= (#1642)."
            )
        return self._V_at(_as_points(x, "PotentialEnergy"))

    def second_variation(self, m: NDArray, *, t: float = 0.0) -> NDArray:
        """``delta^2 F / delta m^2 = 0``, shape ``(N, N)``. Identically zero (F is linear)."""
        as_single_population(m, self._w, "PotentialEnergy")
        n = self._V.size
        return np.zeros((n, n), dtype=float)

    def __repr__(self) -> str:
        return f"PotentialEnergy(V shape={self._V.shape})"


class CombinedEnergy(_RefusesWritesOnceBuilt):
    """Sum of energy functionals ``F[m] = sum_k F_k[m]``.

    Energy, flat derivative and second variation are all additive:

        energy(m)            = sum_k F_k.energy(m)
        flat_derivative(m)   = sum_k F_k.flat_derivative(m)
        second_variation(m)  = sum_k F_k.second_variation(m)

    Used to combine a repulsive interaction with a central attractive potential
    (towel-on-the-beach): ``CombinedEnergy([interaction, potential])``.

    All components must carry the same quadrature weights: summing energies
    discretized against different measures is meaningless, and the mismatch
    would otherwise show up as a wrong number rather than an error.

    Parameters
    ----------
    components : Sequence[EnergyFunctional]
        Energy functionals to sum. Must be non-empty and share the same
        ``weights``.
    """

    _WEIGHT_RTOL = 1e-12

    def __init__(self, components: Sequence[EnergyFunctional]):
        comps = list(components)
        if not comps:
            raise ValueError("CombinedEnergy requires at least one component")
        w0 = validate_weights(comps[0].weights, "CombinedEnergy")
        for i, c in enumerate(comps[1:], start=1):
            wi = np.asarray(c.weights, dtype=float).ravel()
            if wi.shape != w0.shape or not np.allclose(wi, w0, rtol=self._WEIGHT_RTOL, atol=0.0):
                raise ValueError(
                    f"CombinedEnergy components must share the same quadrature weights: "
                    f"component 0 ({comps[0]!r}) has weights of shape {w0.shape}, "
                    f"component {i} ({c!r}) has weights of shape {wi.shape} that differ. "
                    "Summing energies discretized against different measures is not defined."
                )
        self._components = comps
        self._w = w0

    @property
    def weights(self) -> NDArray:
        """Quadrature weights shared by all components, shape ``(N,)``."""
        return self._w

    @property
    def components(self) -> tuple[EnergyFunctional, ...]:
        """The summed energies, in order."""
        return tuple(self._components)

    def energy(self, m: NDArray, *, t: float = 0.0) -> float:
        """Sum of component energies (``t`` forwarded to each component)."""
        return float(sum(c.energy(m, t=t) for c in self._components))

    def flat_derivative(self, m: NDArray, *, t: float = 0.0) -> NDArray:
        """Sum of component flat derivatives (``t`` forwarded to each component)."""
        arr = as_single_population(m, self._w, "CombinedEnergy")
        total = np.zeros_like(arr)
        for c in self._components:
            total = total + np.asarray(c.flat_derivative(as_handed(arr), t=t), dtype=float).ravel()
        return total

    def flat_derivative_at(self, m: NDArray, x: NDArray, *, t: float = 0.0) -> NDArray:
        """Sum of the components' ``flat_derivative_at``. Refused by name, naming the component, when one is not a
        :class:`PointwiseFlatDerivative`: the others' sum alone would be a different F."""
        arr = as_single_population(m, self._w, "CombinedEnergy")
        pts = _as_points(x, "CombinedEnergy")
        for c in self._components:
            if not isinstance(c, PointwiseFlatDerivative):
                raise NotImplementedError(
                    f"CombinedEnergy.flat_derivative_at: its part, {type(c).__name__}, has no flat_derivative_at, so "
                    "it evaluates only at its nodes, and the sum with it does too (#1642)."
                )
        total = np.zeros(pts.shape[0])
        for c in self._components:
            part = cast("PointwiseFlatDerivative", c)
            total = total + np.asarray(part.flat_derivative_at(as_handed(arr), as_handed(pts), t=t), dtype=float)
        return total

    def second_variation(self, m: NDArray, *, t: float = 0.0) -> NDArray | None:
        """Sum of component second variations, or ``None`` if any component lacks one.

        ``None`` propagates: a partial sum would be a wrong operator, not a
        degraded one.
        """
        arr = as_single_population(m, self._w, "CombinedEnergy")
        total = np.zeros((arr.size, arr.size), dtype=float)
        for c in self._components:
            part = c.second_variation(arr, t=t)
            if part is None:
                return None
            total = total + np.asarray(part, dtype=float)
        return total

    def __repr__(self) -> str:
        return f"CombinedEnergy({self._components!r})"
