"""
An interaction energy as a source of the HJB equation.

The first variation of an energy F[m] is the running cost that a player pays for it, and enters the HJB equation's
right-hand side (docs/user/CONVENTIONS.md § The source term):

    -du/dt + H(t, x, Du, m) - (sigma^2/2) Laplacian(u) = (delta F / delta m)[m](x)

    F[m] = (1/2) int int W(x,y) m(x) m(y) dx dy  has, for a symmetric W,  int W(x,y) m(y) dy
    F[m] = int f(m(x)) dx                        has                      f'(m(x))

The source holds that function's values at the nodes, not the gradient of the discrete energy. With quadrature weights
w the double integral is ``(1/2) sum_ij w_i w_j W_ij m_i m_j``, with two factors of w, and its first variation at node
i is ``sum_j W_ij w_j m_j``, with one (`mfgarchon.operators.interaction.energy_functionals`).

- `create_lions_source`: the source of any energy
- `create_nonlocal_source`: the source of a kernel's double integral, from its matrix
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from mfgarchon.operators.interaction.energy_functionals import EnergyFunctional
    from mfgarchon.utils.functional_calculus import FunctionalDerivative, FunctionalOnMeasures


@runtime_checkable
class _AppliedWithMatmul(Protocol):
    """A kernel that `create_nonlocal_source` applies as it is, with ``@``. The check finds ``__matmul__`` statically,
    on the type or on the instance, while Python's ``@`` uses the type's alone. The shape is read apart, since a
    wrapper can forward it through ``__getattr__``, which this check does not see."""

    def __matmul__(self, other: Any) -> Any: ...


def _spatial_density(m: NDArray, n: int, *, from_x: bool = False) -> NDArray:
    """One density slice, flat in the grid's C order.

    A source is handed the density level that its HJB step reads: shape (Nx,) in 1-D, the grid's shape in n-D.
    ``n`` is the number of nodes the functional is on, from its weights, or from the evaluation's x where the
    weight is one scalar (``from_x``). A density of any other size is refused by name, a (Nt+1, ...) trajectory
    above all: its last slice would be a wrong level. ``n`` values in another order than the grid's cannot be told
    apart here.
    """
    m = np.asarray(m)
    if m.size != n:
        source = (
            "the rows of the evaluation's x, since the weight is one scalar"
            if from_x
            else "the size of the quadrature weights"
        )
        stranger = "an x that is not the density's nodes" if from_x else "a density on another grid than the weights'"
        raise ValueError(
            f"Lions source expects one time-t density slice of {n} values, {source}; got an array of shape "
            f"{m.shape}, {m.size} values. That is a (Nt+1, ...) trajectory, a stacked multi-population density -- "
            f"each population's source reads its own density alone (#1642) -- or {stranger}. Pass one population's "
            "time-t density slice on the nodes the source evaluates at (see source_composition.compose_hjb_source; "
            "Issue #1285, #2728)."
        )
    return m.ravel()


def create_lions_source(
    energy_functional: FunctionalOnMeasures | EnergyFunctional,
    functional_derivative: FunctionalDerivative | None = None,
    *,
    weights: NDArray | float | None = None,
) -> Callable[[float, NDArray, NDArray, NDArray], NDArray]:
    """A ``source_term_hjb`` from an energy of the density.

    It returns the values of delta F / delta m at the nodes, from one of two kinds of ``energy_functional``:

    1. An `~mfgarchon.operators.interaction.energy_functionals.EnergyFunctional`, by its own ``flat_derivative``,
       which is handed the time. It carries its weights, so ``weights`` is refused, and ``functional_derivative``
       is not read.
    2. A plain callable ``F[m] -> float``, by finite differences, with ``functional_derivative`` and ``weights``
       both required. Perturbing the value at node k gives ``dF/dm_k = w_k * (delta F / delta m)_k``, which is
       divided by w_k (`~mfgarchon.operators.interaction.energy_functionals.flat_derivative_from_energy_gradient`).
       The weights have no default: with w = 1 the coupling would scale with the mesh and vanish under refinement.

    An object that has some of an ``EnergyFunctional``'s members and not all is refused, since its exact derivative
    would not be called.

    Args:
        energy_functional: An ``EnergyFunctional``, or a callable that returns the energy, not a sum without the
            quadrature weights. The density it is handed has shape (N,), flat in the grid's C order
        functional_derivative: `FiniteDifferenceFunctionalDerivative` or
            `ParticleApproximationFunctionalDerivative`, for a callable
        weights: The quadrature weights of the measure, for a callable: cell volumes on a grid, particle masses for
            an empirical measure. Shape (N,), or one scalar for every node; positive

    Returns:
        source_term_hjb(t, x, v, m) -> NDArray, one value per node, for ``MFGProblem(source_term_hjb=...)``

    Example:
        >>> from mfgarchon.utils.functional_calculus import FiniteDifferenceFunctionalDerivative
        >>>
        >>> # F[m] = (1/2) int int W(x,y) m(x) m(y) dx dy on a grid, both quadrature factors its weights
        >>> grid = TensorProductGrid(...)
        >>> w = grid.measure_weights().ravel()  # problem.spatial_measure().weights on this grid, flattened
        >>> W = ...  # the kernel's matrix W(x_i, x_j) on the grid's nodes, shape (N, N)
        >>> def energy(m):
        ...     return 0.5 * np.sum(w * m * (W @ (w * m)))
        >>>
        >>> fd = FiniteDifferenceFunctionalDerivative(epsilon=1e-4)
        >>> problem = MFGProblem(..., domain=grid, source_term_hjb=create_lions_source(energy, fd, weights=w))
    """
    from mfgarchon.operators.interaction.energy_functionals import (
        EnergyFunctional,
        a_source_built_at_points,
        a_source_reading,
        energy_functional_members,
        flat_derivative_from_energy_gradient,
        missing_energy_functional_members,
        validate_weights,
    )

    if isinstance(energy_functional, EnergyFunctional):
        if weights is not None:
            raise ValueError(
                "create_lions_source: weights= is for the finite-difference path only. "
                f"{type(energy_functional).__name__} is an EnergyFunctional and carries its "
                "own quadrature weights, so a second set here would be a silent second source "
                "of the same quantity."
            )
        analytic = energy_functional

        def source_term_hjb_analytic(
            t: float,
            x: NDArray,
            v: NDArray,
            m: NDArray,
        ) -> NDArray:
            """delta F / delta m at ``m``, by the functional's own derivative."""
            m_flat = _spatial_density(m, np.size(analytic.weights))
            return np.asarray(analytic.flat_derivative(m_flat, t=t)).ravel()

        # It holds the energy, so that the problem given this source can decide whether the energy is its own.
        return a_source_built_at_points(a_source_reading(analytic, source_term_hjb_analytic))

    # An object that is almost an EnergyFunctional and happens to be callable would take the finite-difference path with
    # its exact flat_derivative never called.
    missing = missing_energy_functional_members(energy_functional)
    if missing and len(missing) < len(energy_functional_members()):
        provided = [n for n in energy_functional_members() if n not in missing]
        raise TypeError(
            f"create_lions_source: {type(energy_functional).__name__} provides "
            f"{provided} but is missing {list(missing)}, so it is not an EnergyFunctional. "
            "Refusing rather than falling through to the finite-difference path, which would "
            "never call its exact flat_derivative. Implement the missing members -- or "
            "subclass EnergyFunctional to inherit the second_variation default -- or pass a "
            "plain F[m] -> float callable together with functional_derivative= and weights=."
        )
    if not callable(energy_functional):
        raise TypeError(
            f"create_lions_source: expected an EnergyFunctional or a plain F[m] -> float "
            f"callable, got {type(energy_functional).__name__}, which provides none of "
            f"{list(energy_functional_members())} and is not callable."
        )

    if functional_derivative is None:
        raise ValueError(
            "functional_derivative is required when energy_functional is a plain "
            "callable (FD path); pass an EnergyFunctional to use the analytic path"
        )
    if weights is None:
        raise ValueError(
            "create_lions_source: weights= is required on the finite-difference path. "
            "The FD engine perturbs an unweighted Dirac (m_k += epsilon), so it returns the "
            "entry gradient dF/dm_k = w_k * (delta F / delta m)_k, while the HJB source slot "
            "holds the pointwise delta F / delta m. Pass the quadrature weights of the measure "
            "representation (cell volumes on a grid, particle masses for an empirical measure) "
            "so the conversion can be applied. There is no default: assuming w = 1 makes the "
            "interaction coupling scale with the mesh and switch off under refinement, with no "
            "error (Issue #1642 A2). Pass an EnergyFunctional to use the analytic path instead."
        )

    w_input = np.asarray(weights, dtype=float)
    w_scalar = float(w_input) if w_input.ndim == 0 else None
    # Checked when the source is built, not in the middle of a solve.
    w_array = validate_weights(
        np.full(1, w_scalar) if w_scalar is not None else w_input,
        "create_lions_source (finite-difference path)",
    )

    def source_term_hjb(
        t: float,
        x: NDArray,
        v: NDArray,
        m: NDArray,
    ) -> NDArray:
        """delta F / delta m at ``m``, by finite differences.

        Args:
            t: The time, not read
            x: The nodes, shape (N,) or (N, d)
            v: The value function, not read
            m: The density level that the HJB step reads, shape (N,) or the grid's shape, with as many values as
                the weights, or as x has rows for one scalar weight. Another size is refused by name

        Returns:
            The source, shape (N,)
        """
        if w_scalar is not None:
            rows = np.size(np.broadcast_arrays(*x)[0]) if isinstance(x, tuple) else int(np.shape(x)[0])
            m_flat = _spatial_density(m, rows, from_x=True)
        else:
            m_flat = _spatial_density(m, w_array.size)
        Nx = len(m_flat)

        # One entry of dF/dm for each node
        y_indices = np.arange(Nx)

        gradient = functional_derivative.compute(
            energy_functional,
            m_flat,
            x_points=x,
            y_points=y_indices,
        )

        w = np.full(Nx, w_scalar) if w_scalar is not None else w_array
        return flat_derivative_from_energy_gradient(gradient, w)

    return a_source_built_at_points(source_term_hjb)


def create_nonlocal_source(
    interaction_kernel: Any,
    weights: NDArray,
) -> Callable[[float, NDArray, NDArray, NDArray], NDArray]:
    """A ``source_term_hjb`` from the matrix of an interaction kernel: ``W @ (w * m)``, the integral of W(x,y) m(y)
    over y.

    It is the first variation of (1/2) int int W(x,y) m(x) m(y) dx dy for a symmetric W. W need not be
    translation-invariant; for a kernel K(x - y), `ConvolutionCouplingOperator`, as ``InteractionCost`` builds it
    on a problem's grid, computes the same integral, by FFT where the grid is uniform.

    Args:
        interaction_kernel: The unweighted kernel W(x_i, x_j), shape (N, N), N the number of nodes in the grid's C
            order: anything of that shape that applies itself with ``@`` -- a dense array, a sparse matrix, a
            ``LinearOperator``, a matrix-free object -- or anything ``np.asarray`` makes a numeric matrix. A matrix
            that carries the measure's weights would be weighted twice. The library's weighted operators, a
            ``ConvolutionCouplingOperator`` or a ``GraphonCouplingOperator`` passed as built, are refused; a form
            derived from one (``op.T``, ``2 * op``, ``op.as_dense()``, a wrapper) cannot be told from an unweighted
            kernel and is not
        weights: The measure's per-node weights, ``problem.spatial_measure().weights``, shape (N,) or the grid's
            shape. A scalar is refused: one cell volume for every node gives each end node a full cell past the
            domain

    Returns:
        source_term_hjb(t, x, v, m) -> NDArray, one value per node

    Example:
        >>> # A Gaussian kernel on a problem's 1-D grid
        >>> x = problem.geometry.get_spatial_grid().ravel()
        >>> W = np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * 0.1**2))
        >>> source = create_nonlocal_source(W, problem.spatial_measure().weights)
    """
    from mfgarchon.operators.interaction.energy_functionals import a_source_built_at_points, validate_weights

    if np.ndim(weights) == 0:
        raise ValueError(
            f"create_nonlocal_source: weights is the scalar {weights!r}, one cell volume for every node. That is the "
            "rectangle rule, which gives each end node a full cell past the domain. Pass the measure's per-node "
            "weights, problem.spatial_measure().weights (#1642)."
        )
    from mfgarchon.operators.integro_diff.graphon_coupling import GraphonCouplingOperator
    from mfgarchon.operators.interaction.convolution import ConvolutionCouplingOperator

    # The library's weighted operators, passed as built: their @ is the integral, weights included. A form derived from
    # one is not refused, since whether a matrix carries the weights cannot be read from it.
    if isinstance(interaction_kernel, ConvolutionCouplingOperator):
        raise ValueError(
            "create_nonlocal_source: the interaction kernel is a ConvolutionCouplingOperator, whose @ already carries "
            "its weights, so W @ (w * m) would weight m twice. Its own channel to the HJB source is "
            "create_lions_source(QuadraticInteractionEnergy(op)); or pass its unweighted matrix, op.kernel_matrix() "
            "(#1642)."
        )
    if isinstance(interaction_kernel, GraphonCouplingOperator):
        raise ValueError(
            "create_nonlocal_source: the interaction kernel is a GraphonCouplingOperator, whose @ is already the "
            "integral over [0, 1], quadrature weights included, so W @ (w * m) would weight m twice. Pass the "
            "unweighted matrix of the graphon kernel it was built with, kernel.evaluate(x, x) on the grid's nodes x "
            "(#1642)."
        )
    w = validate_weights(weights, "create_nonlocal_source")
    applied_as_given = isinstance(interaction_kernel, _AppliedWithMatmul)
    if applied_as_given:
        # Applied as it is -- an ndarray, a sparse matrix, a LinearOperator, a matrix-free object of the caller's, a
        # wrapper of one; np.asarray would wrap a matrix-free one in a 0-d object array.
        W = interaction_kernel
        try:
            shape = tuple(interaction_kernel.shape)
        except AttributeError:
            raise ValueError(
                f"create_nonlocal_source: the interaction kernel, a {type(W).__name__}, applies itself with @ but has "
                f"no shape, so it cannot be checked against the weights' {w.size} nodes. Give it a shape "
                f"({w.size}, {w.size}), as a LinearOperator has (#2726)."
            ) from None
    else:
        W = np.asarray(interaction_kernel)
        shape = W.shape
        if W.dtype == object:
            raise ValueError(
                f"create_nonlocal_source: the interaction kernel, a {type(interaction_kernel).__name__}, neither "
                f"applies itself with @ nor converts to a numeric array (np.asarray gives an object array of shape "
                f"{W.shape}) (#2726)."
            )
    if shape != (w.size, w.size):
        raise ValueError(
            f"create_nonlocal_source: the interaction kernel has shape {shape} and the weights {w.size} nodes; it "
            f"must be ({w.size}, {w.size})"
        )

    def source_term_hjb(
        t: float,
        x: NDArray,
        v: NDArray,
        m: NDArray,
    ) -> NDArray:
        """The integral of W(x,y) m(y) over y."""
        m_spatial = _spatial_density(m, w.size)
        return W @ (w * m_spatial)

    return a_source_built_at_points(source_term_hjb)
