"""
The derivatives of u at one point, as tensors.

The order-p derivative in dimension d is a tensor of shape (d,) * p, whose entry [i, j, k, ...] is ∂ᵖu/∂xᵢ∂xⱼ∂xₖ... In
2-D:

    order 0: float                    u
    order 1: shape (2,)               [u_x, u_y]
    order 2: shape (2, 2)             [[u_xx, u_xy], [u_xy, u_yy]]
    order 3: shape (2, 2, 2)          [[[u_xxx, u_xxy], [u_xxy, u_xyy]],
                                       [[u_xxy, u_xyy], [u_xyy, u_yyy]]]

Usage:
    from mfgarchon.core.derivatives import DerivativeTensors

    grad = np.array([0.5, 0.3])
    hess = np.array([[0.1, 0.05], [0.05, 0.2]])
    derivs = DerivativeTensors.from_arrays(grad=grad, hess=hess)

    derivs.grad           # array([0.5, 0.3]), also derivs[1]
    derivs.hess           # array([[0.1, 0.05], [0.05, 0.2]]), also derivs[2]
    derivs[2][0, 1]       # 0.05 (mixed partial ∂²u/∂x∂y)
    derivs.laplacian      # 0.3 (trace of Hessian)

See Also:
    docs/user/CONVENTIONS.md § Derivatives
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class DerivativeTensors:
    """
    Derivatives of u at one point, up to any order.

    Attributes:
        dimension: Spatial dimension d
        tensors: Dict mapping order p to tensor of shape (d,) * p

    An order that is not held raises AttributeError where it is read.
    """

    dimension: int
    tensors: dict[int, NDArray | float] = field(default_factory=dict)

    def __getitem__(self, order: int) -> NDArray | float:
        """Get derivative tensor of given order."""
        if order in self.tensors:
            return self.tensors[order]
        raise AttributeError(f"Derivative tensor of order {order} missing.")

    def __setitem__(self, order: int, tensor: NDArray | float) -> None:
        """Set derivative tensor of given order."""
        self.tensors[order] = tensor

    def __contains__(self, order: int) -> bool:
        """Check if derivative of given order is available."""
        return order in self.tensors

    @property
    def value(self) -> float:
        """Function value u (order 0)."""
        if 0 in self.tensors:
            return float(self.tensors[0])
        raise AttributeError("Function value (order 0) missing.")

    @property
    def grad(self) -> NDArray:
        """Gradient ∇u, shape (d,)."""
        if 1 in self.tensors:
            return self.tensors[1]
        raise AttributeError("Gradient (order 1) missing.")

    @property
    def hess(self) -> NDArray:
        """Hessian ∇²u, shape (d, d)."""
        if 2 in self.tensors:
            return self.tensors[2]
        raise AttributeError("Hessian (order 2) missing.")

    @property
    def third(self) -> NDArray:
        """Third-order derivatives, shape (d, d, d)."""
        if 3 in self.tensors:
            return self.tensors[3]
        raise AttributeError("Third-order derivatives (order 3) missing.")

    @property
    def laplacian(self) -> float:
        """Laplacian Δu = tr(∇²u) = Σᵢ ∂²u/∂xᵢ²."""
        if 2 in self.tensors:
            return float(np.trace(self.tensors[2]))
        raise AttributeError("Laplacian calculation failed: second-order derivatives (Hessian) missing.")

    @property
    def grad_norm_squared(self) -> float:
        """Squared gradient norm |∇u|² = Σᵢ (∂u/∂xᵢ)²."""
        if 1 in self.tensors:
            return float(np.sum(self.tensors[1] ** 2))
        raise AttributeError("Gradient norm calculation failed: first-order derivatives (gradient) missing.")

    @property
    def max_order(self) -> int:
        """The highest order held, -1 with none."""
        if not self.tensors:
            return -1
        return max(self.tensors.keys())

    @classmethod
    def from_arrays(
        cls,
        grad: NDArray | None = None,
        hess: NDArray | None = None,
        third: NDArray | None = None,
        value: float | None = None,
        **higher_order: NDArray,
    ) -> DerivativeTensors:
        """
        The derivatives given, with the dimension read off the first of them.

        Args:
            grad: Gradient array, shape (d,)
            hess: Hessian array, shape (d, d)
            third: Third-order tensor, shape (d, d, d)
            value: Function value (scalar)
            **higher_order: Tensors of order 4 and up, as order4=..., order5=...; another keyword is ignored.

        Example:
            >>> grad = np.array([0.5, 0.3])
            >>> hess = np.array([[0.1, 0.05], [0.05, 0.2]])
            >>> derivs = DerivativeTensors.from_arrays(grad=grad, hess=hess)
        """
        dimension = None
        if grad is not None:
            dimension = len(grad)
        elif hess is not None:
            dimension = hess.shape[0]
        elif third is not None:
            dimension = third.shape[0]
        elif higher_order:
            first_tensor = next(iter(higher_order.values()))
            dimension = first_tensor.shape[0]

        if dimension is None:
            raise ValueError("At least one derivative tensor must be provided")

        tensors: dict[int, NDArray | float] = {}

        if value is not None:
            tensors[0] = value
        if grad is not None:
            tensors[1] = np.asarray(grad)
        if hess is not None:
            tensors[2] = np.asarray(hess)
        if third is not None:
            tensors[3] = np.asarray(third)

        for key, tensor in higher_order.items():
            if key.startswith("order"):
                order = int(key[5:])
                tensors[order] = np.asarray(tensor)

        return cls(dimension=dimension, tensors=tensors)

    @classmethod
    def from_gradient(cls, grad: NDArray, value: float | None = None) -> DerivativeTensors:
        """
        The gradient alone, of shape (d,), and the value where it is given.
        """
        return cls.from_arrays(grad=grad, value=value)

    @classmethod
    def zeros(cls, dimension: int, max_order: int = 1) -> DerivativeTensors:
        """
        Zero tensors of orders 0 to ``max_order`` in dimension ``dimension``.
        """
        tensors: dict[int, NDArray | float] = {0: 0.0}

        for order in range(1, max_order + 1):
            shape = (dimension,) * order
            tensors[order] = np.zeros(shape)

        return cls(dimension=dimension, tensors=tensors)

    def with_gradient(self, grad: NDArray) -> DerivativeTensors:
        """Return new instance with updated gradient."""
        new_tensors = self.tensors.copy()
        new_tensors[1] = np.asarray(grad)
        return DerivativeTensors(dimension=self.dimension, tensors=new_tensors)

    def with_hessian(self, hess: NDArray) -> DerivativeTensors:
        """Return new instance with updated Hessian."""
        new_tensors = self.tensors.copy()
        new_tensors[2] = np.asarray(hess)
        return DerivativeTensors(dimension=self.dimension, tensors=new_tensors)


# === The dict by multi-index, which MFGProblem.H takes too ===


def from_multi_index_dict(
    derivs: dict[tuple[int, ...], float],
    dimension: int | None = None,
) -> DerivativeTensors:
    """
    The tensors of a dict by multi-index, {(1, 0): u_x, (0, 1): u_y, (2, 0): u_xx, ...}.

    A mixed derivative given once fills every permutation of its indices. A derivative of an order the dict holds and
    does not list is 0.

    Args:
        derivs: Dict by multi-index
        dimension: Spatial dimension, the keys' length where it is not given

    Example:
        >>> derivs = from_multi_index_dict({(1, 0): 0.5, (0, 1): 0.3, (2, 0): 0.1, (0, 2): 0.2, (1, 1): 0.05})
        >>> derivs.grad  # array([0.5, 0.3])
        >>> derivs.hess  # array([[0.1, 0.05], [0.05, 0.2]])
    """
    if not derivs:
        raise ValueError("Empty derivatives dict")

    if dimension is None:
        first_key = next(iter(derivs.keys()))
        dimension = len(first_key)

    by_order: dict[int, dict[tuple[int, ...], float]] = {}
    for key, val in derivs.items():
        order = sum(key)
        if order not in by_order:
            by_order[order] = {}
        by_order[order][key] = val

    tensors: dict[int, NDArray | float] = {}

    if 0 in by_order:
        zero_key = tuple([0] * dimension)
        tensors[0] = by_order[0].get(zero_key, 0.0)

    if 1 in by_order:
        grad = np.zeros(dimension)
        for key, val in by_order[1].items():
            idx = key.index(1)
            grad[idx] = val
        tensors[1] = grad

    if 2 in by_order:
        hess = np.zeros((dimension, dimension))
        for key, val in by_order[2].items():
            indices = _multi_index_to_tensor_indices(key)
            if len(indices) == 2:
                i, j = indices
                hess[i, j] = val
                hess[j, i] = val
        tensors[2] = hess

    for order in sorted(by_order.keys()):
        if order <= 2:
            continue
        shape = (dimension,) * order
        tensor = np.zeros(shape)
        for key, val in by_order[order].items():
            indices = _multi_index_to_tensor_indices(key)
            _set_symmetric(tensor, indices, val)
        tensors[order] = tensor

    return DerivativeTensors(dimension=dimension, tensors=tensors)


def _multi_index_to_tensor_indices(multi_index: tuple[int, ...]) -> list[int]:
    """
    The tensor indices [i, j, k, ...] of a multi-index: (2, 1, 0), which is ∂³u/∂x₀²∂x₁, gives [0, 0, 1].
    """
    indices = []
    for dim, count in enumerate(multi_index):
        indices.extend([dim] * count)
    return indices


def _set_symmetric(tensor: NDArray, indices: list[int], value: float) -> None:
    """Set ``value`` at every permutation of ``indices``."""
    from itertools import permutations

    for perm in set(permutations(indices)):
        tensor[perm] = value


def to_multi_index_dict(
    derivs: DerivativeTensors,
    max_order: int | None = None,
) -> dict[tuple[int, ...], float]:
    """
    The derivatives as a dict by multi-index, {(1, 0): u_x, (0, 1): u_y, (2, 0): u_xx, ...}.

    Of the entries a symmetric tensor repeats, the one with increasing indices is read.

    Args:
        derivs: The derivatives
        max_order: The highest order above 2 to include (default: all held); orders 0 to 2 are always included
    """
    if max_order is None:
        max_order = derivs.max_order

    d = derivs.dimension
    result: dict[tuple[int, ...], float] = {}

    if 0 in derivs and derivs[0] is not None:
        result[tuple([0] * d)] = float(derivs[0])

    if 1 in derivs and derivs[1] is not None:
        grad = derivs[1]
        for i in range(d):
            key = tuple(1 if j == i else 0 for j in range(d))
            result[key] = float(grad[i])

    if 2 in derivs and derivs[2] is not None:
        hess = derivs[2]
        for i in range(d):
            for j in range(i, d):
                key = [0] * d
                key[i] += 1
                key[j] += 1
                result[tuple(key)] = float(hess[i, j])

    for order in range(3, max_order + 1):
        if order not in derivs or derivs[order] is None:
            continue
        tensor = derivs[order]
        for multi_idx in _generate_multi_indices(d, order):
            indices = _multi_index_to_tensor_indices(multi_idx)
            result[multi_idx] = float(tensor[tuple(indices)])

    return result


def _generate_multi_indices(dimension: int, order: int):
    """Every multi-index of the given order in the given dimension."""
    from itertools import combinations_with_replacement

    for combo in combinations_with_replacement(range(dimension), order):
        multi_idx = [0] * dimension
        for dim in combo:
            multi_idx[dim] += 1
        yield tuple(multi_idx)
