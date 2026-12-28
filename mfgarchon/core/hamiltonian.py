"""
Hamiltonians and Lagrangians of a mean-field game, and the control costs they are built from.

An agent minimises

    J[α] = E[∫₀ᵀ L(t, x, α, m) dt + g(x(T), m(T))]

with L the running cost, α the control (a velocity) and m the population's density. The HJB equation is written with
the Hamiltonian, the Legendre transform of L:

    H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }

whose maximiser is the optimal control, α* = -∂H/∂p.

Three families:

1. ``HamiltonianBase``: H(t, x, p, m), with ``dp``, ``dm`` and ``dx`` by finite differences of ``__call__`` where a
   class does not override them, and ``optimal_control`` as ``-dp``.
2. ``ControlCostBase``: the part of a cost that depends on the control alone, as L(α) and as H(p).
   ``SeparableHamiltonian``, ``CongestionHamiltonian`` and ``SeparableLagrangian`` hold one.
3. ``LagrangianBase``: L(t, x, α, m). ``legendre_transform``, on either base, goes from one to the other.

The library minimises only: the value function is a cost-to-go, and an agent moves down its gradient. A Lagrangian
with no closed form for its Hamiltonian declares ``convex_in_alpha = True``, and the Legendre transform is then
computed numerically.
"""

from __future__ import annotations

import copy
import functools
import inspect
import math
import numbers
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import numpy as np

from mfgarchon.types import HamiltonianJacobians
from mfgarchon.types.callable_protocols import (
    DENSITY_SLOTS,
    HAMILTONIAN_SLOTS,
    MARGIN_AT_A_POINT,
    MARGIN_ON_A_BATCH,
    POTENTIAL_SLOTS,
    BoundCallable,
    CallableRefusedError,
    Slots,
    _refuse_unless_equal,
    bound_attribute,
    coordinate_tuple,
    point_at,
    point_tuple,
    refuse_overridden,
)
from mfgarchon.types.held import _RefusesWritesOnceBuilt, as_handed, call_handed
from mfgarchon.utils.exceptions import report_inner_failure

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray
    from scipy.optimize import OptimizeResult


def _check_minimiser(res: OptimizeResult, where: str, routine: str, at: str) -> None:
    """Raise, through `report_inner_failure`, unless scipy's ``routine`` reports success: the point where a minimiser
    stopped without success is not known to be the optimum."""
    if not res.success:
        report_inner_failure(
            res,
            f"{where} at {at}: scipy's {routine} stopped without success after {res.nit} iterations and {res.nfev} "
            f"evaluations ({' '.join(str(res.message).split())}). scipy reported x={np.atleast_1d(res.x).tolist()} "
            f"and fun={float(res.fun)!r}; that x is not known to be the optimum, and fun is scipy's, not known to be "
            "the objective at x (#2644).",
            solver=where,
            steps=int(res.nit),
            residual=float("nan"),
        )


def _central_difference(f_plus: NDArray | float, f_minus: NDArray | float, eps: float) -> NDArray | float:
    """The one place this module forms a central difference quotient."""
    return (f_plus - f_minus) / (2 * eps)


def _says_it_is_smooth(operator: ControlCostBase | HamiltonianBase) -> bool:
    """Whether the class of ``operator`` says that it is C^1 in p: it overrides ``is_smooth``, itself or through a class
    it derives from, and that returns True. The two bases' own True is a default and says nothing."""
    silent = type(operator).is_smooth in (ControlCostBase.is_smooth, HamiltonianBase.is_smooth)
    return not silent and operator.is_smooth()


class ControlCostBase(_RefusesWritesOnceBuilt, ABC):
    """
    The part of a running cost that depends on the control alone, as L(alpha) and as its Legendre transform H(p).

    ``SeparableHamiltonian``, ``CongestionHamiltonian`` and ``SeparableLagrangian`` hold one. It is not a Hamiltonian
    H(t, x, p, m): that is a ``HamiltonianBase``.

    A subclass implements ``optimal_control``, ``dp``, ``evaluate`` and ``lagrangian``. It overrides
    ``effective_domain`` where its controls are bounded, ``is_smooth`` where H is not C^1, and ``proximal`` where it
    has a closed form. A subclass of a cost that has a ``proximal`` and redefines ``evaluate``, ``dp`` and
    ``optimal_control`` writes its own ``proximal`` too: a regularized cost takes its ``dp`` and its control from that
    one alone, and its value from it and ``evaluate``.

    Parameters
    ----------
    control_cost : float
        The weight lambda, under its other name. Giving both is refused.
    lambda_ : float or None
        The weight lambda, a finite positive number. Default 1.0.
    """

    def __init__(
        self,
        control_cost: float | None = None,
        *,
        lambda_: float | None = None,
    ):
        if lambda_ is not None and control_cost is not None:
            raise ValueError("Cannot specify both 'lambda_' and 'control_cost'. Use 'lambda_' only.")
        if lambda_ is not None:
            lam = lambda_
        elif control_cost is not None:
            lam = control_cost
        else:
            lam = 1.0  # default

        # The weight is the first positional parameter, so a value meant for something else lands here. Both tests are
        # needed: ``True`` is a ``numbers.Real``, and ``np.bool_`` is not a ``bool``.
        if isinstance(lam, bool) or not isinstance(lam, numbers.Real):
            raise TypeError(
                f"{type(self).__name__}: the control cost weight must be a real number, got "
                f"{lam!r} of type {type(lam).__name__}. It is the first positional parameter, so "
                f"a value meant for something else lands here."
            )
        # Before the sign test: ``nan <= 0`` and ``inf <= 0`` are both False.
        if not math.isfinite(lam):
            raise ValueError(f"lambda_ must be finite, got {lam}")
        if lam <= 0:
            raise ValueError(f"lambda_ must be positive, got {lam}")

        # ``float`` so that a numpy scalar is stored as the type ``lambda_`` declares.
        self._lambda: float = float(lam)
        # The cost that `_MoreauYosidaControlCost` regularizes; None on any other.
        self.base: ControlCostBase | None = None

    @property
    def lambda_(self) -> float:
        """Control cost weight lambda."""
        return self._lambda

    # === What a subclass implements ===

    @abstractmethod
    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """
        The optimal control alpha*(p) = -dH/dp (docs/user/CONVENTIONS.md § The library minimises).

        Parameters
        ----------
        p : ndarray
            Momentum, nabla u

        Returns
        -------
        ndarray
            Optimal control, same shape as p
        """
        ...

    @abstractmethod
    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """
        H_control(p) = -p . alpha*(p) - L(alpha*(p)), one total over the components. It must be finite for every p.

        Parameters
        ----------
        p : ndarray
            Momentum

        Returns
        -------
        ndarray
            Hamiltonian value at each point (always finite)
        """
        ...

    @abstractmethod
    def dp(self, p: np.ndarray) -> np.ndarray:
        """
        The gradient dH/dp, finite for every p. At a kink of H it returns one element of the subdifferential.

        Parameters
        ----------
        p : ndarray
            Momentum

        Returns
        -------
        ndarray
            Gradient of H w.r.t. p, same shape as p
        """
        ...

    @abstractmethod
    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """
        The running cost L(alpha), one total over the components.

        Parameters
        ----------
        alpha : ndarray
            Control

        Returns
        -------
        ndarray
            Running cost at each point
        """
        ...

    # === The control set ===

    def effective_domain(self) -> tuple[float, float] | None:
        """The control set A = dom(L), where L(alpha) is finite: the one owner of which controls are admissible.

        Whatever bounds a control reads it here: an optimization box, a conjugate, a semi-Lagrangian sweep over the
        controls. How densely a search samples A is the search's own choice.

        Returns
        -------
        tuple[float, float] | None
            ``(a_min, a_max)`` when A is the box [a_min, a_max]^d, one interval for every component; ``None`` when
            A = R^d. For another set, the interval of the smallest such box that contains it
            (docs/user/CONVENTIONS.md § The control set); that box is larger than A, and a search over it overshoots H.

        Notes
        -----
        ``lagrangian(alpha)`` does not enforce A: it evaluates the smooth branch everywhere, so it returns a finite
        value where the true L is +inf. A search that maximizes ``-p . alpha - L(alpha)`` has to keep to A, or it
        overshoots H.
        """
        return None

    # === REGULARIZATION ===

    def is_smooth(self) -> bool:
        """Whether H_control is C^1 in p; a class may return False for an H that is C^1 too, as ``BoundedControlCost``
        does, to have it treated as one that is not. HJB-SL solves a separable Hamiltonian that says False on its
        dynamic-programming path where it and its cost are as the library ships them, and refuses any other.

        Default True. ``regularize`` does not read the default as an answer: it regularizes a cost for which no
        class overrides this."""
        return True

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> ControlCostBase:
        """Return a C^{1,1} smooth approximation of this control cost.

        On a cost that is already regularized it regularizes the original cost again, with the new epsilon.

        A cost that neither defines nor inherits a ``proximal`` is regularized in 1-D only: the result refuses a
        momentum of more than one component.

        Parameters
        ----------
        epsilon : float
            Regularization parameter. Smaller = closer to original.
        method : str
            Regularization method. Currently: "moreau-yosida" (default).

        Returns
        -------
        ControlCostBase
            Smooth version. Returns self where the cost's class says, by overriding ``is_smooth``, that it is smooth.
        """
        if self.base is None and _says_it_is_smooth(self):
            return self
        base = self.base if self.base is not None else self
        return _make_regularized(base, epsilon, method)

    # === VARIATIONAL / ADMM interface ===

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """Proximal of the Lagrangian: prox_{tau * L}(z).

        prox_{tau*L}(z) = argmin_alpha { L(alpha) + |alpha - z|^2 / (2*tau) }, over alpha in the control set A
        (docs/user/CONVENTIONS.md § The control set)

        This is the prox of L (Lagrangian), not of H (Hamiltonian). A regularized cost reads it, for its H, its dp
        and its control; it is also what an ADMM or a Chambolle-Pock solver needs. ``lagrangian`` does not enforce A,
        so a formula derived from it alone returns controls outside A. A regularized cost refuses a control outside
        ``effective_domain()``, the box that contains A; one inside that box and outside A is not caught there. L has
        to be convex, which is not checked. The library's costs give it in closed form; this base raises
        NotImplementedError.

        Parameters
        ----------
        tau : float
            Step size parameter
        z : ndarray
            Point to compute proximal at

        Returns
        -------
        ndarray
            Proximal point, same shape as z
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide an analytic proximal. "
            "Implement proximal() or use a standard cost (Quadratic, L1, Bounded)."
        )


class QuadraticControlCost(ControlCostBase):
    """
    Quadratic control cost: L(alpha) = lambda/2 * |alpha|^2.

    In its three forms:
    - Lagrangian: L(alpha) = lambda/2 * |alpha|^2
    - Hamiltonian: H(p) = |p|^2 / (2*lambda)
    - Optimal control: alpha* = -p/lambda

    Parameters
    ----------
    control_cost : float
        The weight lambda, under its other name.
    lambda_ : float
        Control cost weight (higher = more costly to move). Default 1.0.

    Examples
    --------
    >>> cost = QuadraticControlCost(lambda_=2.0)
    >>> cost.evaluate(np.array([1.0, 2.0]))  # 1.25 -- one total, reduced over components
    >>> cost.dp(np.array([1.0, 2.0]))        # [0.5, 1.0] -- per component, a gradient
    """

    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """alpha* = -p/lambda."""
        return -p / self._lambda

    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """H(p) = |p|^2 / (2*lambda)."""
        return 0.5 * np.sum(p**2, axis=-1) / self._lambda

    def dp(self, p: np.ndarray) -> np.ndarray:
        """dH/dp = p / lambda."""
        return p / self._lambda

    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """L(alpha) = lambda/2 * |alpha|^2."""
        return 0.5 * self._lambda * np.sum(alpha**2, axis=-1)

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * lambda/2 * |.|^2}(z) = z / (1 + tau * lambda)."""
        return z / (1 + tau * self._lambda)

    def is_smooth(self) -> bool:
        return True


class L1ControlCost(ControlCostBase):
    """
    Bounded bang-bang control: L(alpha) = lambda * sum_i |alpha_i| on the box |alpha_i| <= 1.

    Models minimum fuel/effort with each component of the control bounded on its own, so in d dimensions the
    Euclidean speed reaches sqrt(d) (docs/user/CONVENTIONS.md § The control set).
    Each component of the control is bang-bang: alpha*_i in {-1, 0, +1}.

    - Lagrangian: L(alpha) = lambda * sum_i |alpha_i| where every |alpha_i| <= 1, else +inf
    - Hamiltonian: H(p) = sum_i max(|p_i| - lambda, 0)  -- finite for all p
    - Optimal control: alpha*_i = -sign(p_i) if |p_i| > lambda, else 0

    With alpha in R^d and no bound, H would be 0 or +inf; the bound makes it finite.

    Parameters
    ----------
    control_cost : float
        The weight lambda, under its other name.
    lambda_ : float
        Control cost weight (activation threshold). Default 1.0.

    Examples
    --------
    >>> cost = L1ControlCost(lambda_=0.5)
    >>> cost.optimal_control(np.array([0.3, 0.7, -0.8]))
    array([ 0., -1.,  1.])
    >>> cost.evaluate(np.array([0.3, 0.7, -0.8]))  # one total, about 0.5
    """

    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """Bang-bang: alpha* = -sign(p) where |p| > lambda, else 0."""
        alpha = np.zeros_like(p)
        active = np.abs(p) > self._lambda
        alpha[active] = -np.sign(p[active])
        return alpha

    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """H(p) = sum_i max(|p_i| - lambda, 0). Always finite."""
        return np.sum(np.maximum(np.abs(np.atleast_1d(p)) - self._lambda, 0.0), axis=-1)

    def dp(self, p: np.ndarray) -> np.ndarray:
        """sign(p) where |p| > lambda and 0 otherwise, the element 0 of the subdifferential at the kink |p| = lambda."""
        p_arr = np.atleast_1d(p)
        result = np.zeros_like(p_arr, dtype=float)
        active = np.abs(p_arr) > self._lambda
        result[active] = np.sign(p_arr[active])
        return result

    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """L(alpha) = lambda * sum_i |alpha_i|. Finite everywhere; see effective_domain()."""
        return self._lambda * np.sum(np.abs(alpha), axis=-1)

    def effective_domain(self) -> tuple[float, float]:
        """A = [-1, 1]^d, each component on its own: the bound that ``optimal_control`` attains."""
        return (-1.0, 1.0)

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * L}(z): soft-threshold then clip to [-1, 1]."""
        soft = np.sign(z) * np.maximum(np.abs(z) - tau * self._lambda, 0.0)
        return np.clip(soft, -1.0, 1.0)

    def is_smooth(self) -> bool:
        return False


class BoundedControlCost(ControlCostBase):
    """
    Quadratic cost with each component of the control bounded: L(alpha) = lambda/2 * |alpha|^2, |alpha_i| <= alpha_max.

    The control set is the box [-alpha_max, alpha_max]^d. In one dimension that is a limit on the speed; in d
    dimensions the Euclidean speed reaches sqrt(d) * alpha_max. A limit on the Euclidean speed is another cost, which
    docs/user/CONVENTIONS.md § The control set writes. Quadratic in the interior, saturates at the bounds.

    - Lagrangian: L(alpha) = lambda/2 * |alpha|^2 where every |alpha_i| <= alpha_max, else +inf
    - Hamiltonian: H(p) = sum_i h(p_i), with h(q) = q^2/(2*lambda) for |q| <= lambda*alpha_max,
                          alpha_max*|q| - lambda*alpha_max^2/2 beyond
    - Optimal control: alpha* = clip(-p/lambda, -alpha_max, alpha_max), per component

    Parameters
    ----------
    control_cost : float
        The weight lambda, under its other name.
    lambda_ : float
        Control cost weight. Default 1.0.
    max_control : float
        The bound alpha_max on each component's magnitude. Default 1.0. ``float("inf")`` means unbounded: the control
        is ``-p/lambda``, as ``QuadraticControlCost``'s. NaN is refused.

    Examples
    --------
    >>> cost = BoundedControlCost(lambda_=1.0, max_control=2.0)
    >>> cost.optimal_control(np.array([1.0, 3.0, 5.0]))
    array([-1., -2., -2.])
    """

    def __init__(
        self,
        control_cost: float | None = None,
        max_control: float = 1.0,
        *,
        lambda_: float | None = None,
    ):
        super().__init__(control_cost, lambda_=lambda_)
        if np.any(np.isnan(np.asarray(max_control, dtype=float))) or max_control <= 0:
            raise ValueError(f"max_control must be positive, got {max_control} (#2974)")
        self.max_control = max_control

    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """alpha* = clip(-p/lambda, -alpha_max, alpha_max)."""
        alpha_unconstrained = -p / self._lambda
        return np.clip(alpha_unconstrained, -self.max_control, self.max_control)

    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """H(p) = sup_alpha { -p . alpha - L(alpha) }, one total over the components. Always finite.

        The closed form holds because this L is even in alpha. A subclass whose L is not has to derive its own.
        """
        p_arr = np.atleast_1d(p)
        threshold = self._lambda * self.max_control
        # Quadratic region: H = |p|^2 / (2*lambda)
        h = 0.5 * p_arr**2 / self._lambda
        # Saturated region: H = alpha_max * |p| - lambda * alpha_max^2 / 2
        saturated = np.abs(p_arr) > threshold
        h[saturated] = self.max_control * np.abs(p_arr[saturated]) - 0.5 * self._lambda * self.max_control**2
        return np.sum(h, axis=-1)

    def dp(self, p: np.ndarray) -> np.ndarray:
        """dH/dp = p/lambda in unsaturated region, +/-alpha_max at saturation."""
        p_arr = np.atleast_1d(p)
        threshold = self._lambda * self.max_control
        result = p_arr / self._lambda
        saturated = np.abs(p_arr) > threshold
        result[saturated] = self.max_control * np.sign(p_arr[saturated])
        return result

    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """L(alpha) = lambda/2 * |alpha|^2. Finite everywhere, where the true L is +inf outside
        ``effective_domain()``, so a search over alpha has to keep to it.
        """
        return 0.5 * self._lambda * np.sum(alpha**2, axis=-1)

    def effective_domain(self) -> tuple[float, float]:
        """A = [-max_control, max_control]^d, each component on its own."""
        return (-self.max_control, self.max_control)

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * L}(z) = clip(z / (1 + tau*lambda), -alpha_max, alpha_max)."""
        return np.clip(z / (1 + tau * self._lambda), -self.max_control, self.max_control)

    def is_smooth(self) -> bool:
        return False  # C^1, and not C^2 where the control saturates


# ============================================================================
# Regularization: Internal implementation
# ============================================================================


def _make_regularized(base: ControlCostBase, epsilon: float, method: str) -> ControlCostBase:
    """Factory for regularized control costs. Internal, not exported."""
    if method == "moreau-yosida":
        return _MoreauYosidaControlCost(base, epsilon)
    raise ValueError(f"Unknown regularization method: {method!r}. Supported: 'moreau-yosida'")


class _MoreauYosidaControlCost(ControlCostBase):
    """Moreau-Yosida envelope of a ControlCostBase. C^{1,1} smooth. Internal.

    H_eps(p) = inf_q { H(q) + |p-q|^2 / (2*epsilon) }
    dH_eps/dp = (p - prox_{eps*H}(p)) / epsilon = -prox_{L/epsilon}(-p/epsilon)

    The second equality is Moreau's identity, for L convex and closed and H(p) = sup_a { -p.a - L(a) }. The
    derivative is read from it, through the base cost's own ``proximal``: past the layer that the smoothing curves,
    the first form loses about ulp(p) / epsilon; inside the layer the second does where the proximal subtracts a
    threshold, as the L1 cost's does. A cost that neither defines nor inherits a ``proximal`` is minimised
    numerically over one component, so a momentum of more than one is refused: one component at a time gives the
    envelope only where H is a sum over components, which the cost does not say.
    """

    def __init__(self, base: ControlCostBase, epsilon: float):
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        super().__init__(lambda_=base._lambda)
        self.base = base
        self.epsilon = epsilon

    def _base_implements_proximal(self) -> bool:
        return type(self.base).proximal is not ControlCostBase.proximal

    def _refuse_a_control_outside_the_domain(self, control: np.ndarray) -> None:
        """Each bound has a slack of 1e-12 of itself, for the round-off of a user's formula, so a bound at 0 is exact."""
        domain = self.base.effective_domain()
        if domain is None:
            return
        low, high = domain
        if np.any(control < low - 1e-12 * abs(low)) or np.any(control > high + 1e-12 * abs(high)):
            raise ValueError(
                f"{type(self.base).__name__}.proximal returned a control in [{np.min(control):.15g}, "
                f"{np.max(control):.15g}], outside its effective_domain() [{low:.15g}, {high:.15g}]. The proximal is the "
                "argmin over the control set: for a cost that is a sum over components, that set is this interval in "
                "each, so clip the result to it."
            )

    def _prox_h(self, p: np.ndarray) -> np.ndarray:
        """Proximal of H (Hamiltonian), not L. Used for Moreau-Yosida."""
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        if self._base_implements_proximal():
            return p_arr - self.epsilon * self.dp(p_arr)
        if p_arr.shape[-1] > 1:
            raise NotImplementedError(
                f"{type(self.base).__name__} implements no proximal, so its regularization is computed for a momentum of "
                f"one component only, and this one has {p_arr.shape[-1]}. Implement proximal(tau, z), the argmin of "
                "L(alpha) + |alpha - z|^2 / (2 tau) over the control set: for lambda/2 |alpha|^2 on a closed convex set, "
                "the projection of z / (1 + tau lambda) onto it."
            )
        from scipy.optimize import minimize_scalar

        result = np.empty_like(p_arr)
        for i in range(p_arr.size):
            pi = float(p_arr.flat[i])
            res = minimize_scalar(
                lambda q, _pi=pi: float(self.base.evaluate(np.array([q]))) + (_pi - q) ** 2 / (2 * self.epsilon)
            )
            _check_minimiser(res, f"{type(self).__name__}._prox_h", "minimize_scalar (Brent)", f"p={pi!r}")
            result.flat[i] = res.x
        return result

    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """Smooth optimal control from Moreau-Yosida gradient."""
        return -self.dp(p)

    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """H_eps(p) = H(prox(p)) + |p - prox(p)|^2 / (2*eps).

        The envelope is a functional of the whole momentum. The base cost returns one total over the components, so
        only the quadratic term is summed here.
        """
        p_arr = np.atleast_1d(p)
        q = self._prox_h(p_arr)
        base_total = self.base.evaluate(as_handed(q))
        return base_total + np.sum((p_arr - q) ** 2, axis=-1) / (2 * self.epsilon)

    def dp(self, p: np.ndarray) -> np.ndarray:
        """dH_eps/dp, Lipschitz with constant 1/epsilon (the class docstring gives its two forms)."""
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        if self._base_implements_proximal():
            control = self.base.proximal(1.0 / self.epsilon, -p_arr / self.epsilon)
            self._refuse_a_control_outside_the_domain(control)
            return -control
        return (p_arr - self._prox_h(p_arr)) / self.epsilon

    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """L_eps(alpha) = L(alpha) + epsilon/2 * |alpha|^2."""
        return self.base.lagrangian(as_handed(alpha)) + self.epsilon / 2 * np.sum(alpha**2, axis=-1)

    def effective_domain(self) -> tuple[float, float] | None:
        """Same domain as the wrapped cost.

        L_eps = L + (eps/2)|.|^2 adds a finite-everywhere term, so
        dom(L_eps) = dom(L). Moreau-Yosida smooths H, it does not enlarge A.
        """
        return self.base.effective_domain()

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * L_eps}(z). L_eps = L + eps/2 |.|^2."""
        # For an L1 base, L_eps = lambda|a| + eps/2|a|^2 and
        # prox_{tau*L_eps}(z) = soft_threshold(z/(1+tau*eps), tau*lambda/(1+tau*eps)), clipped to the control set
        if isinstance(self.base, L1ControlCost):
            denom = 1 + tau * self.epsilon
            z_scaled = z / denom
            thresh = tau * self.base._lambda / denom
            soft = np.sign(z_scaled) * np.maximum(np.abs(z_scaled) - thresh, 0.0)
            return np.clip(soft, -1.0, 1.0)
        # General: compose proximals
        # prox_{tau*(L + eps/2|.|^2)}(z) = prox_{tau'*L}(z/(1+tau*eps))
        # where tau' = tau/(1+tau*eps)
        denom = 1 + tau * self.epsilon
        tau_prime = tau / denom
        z_prime = z / denom
        return self.base.proximal(tau_prime, z_prime)

    def is_smooth(self) -> bool:
        return True


# Convenience aliases
QuadraticHamiltonian = QuadraticControlCost
L1Hamiltonian = L1ControlCost
BoundedHamiltonian = BoundedControlCost


# ============================================================================
# MFGOperator: Common base for Hamiltonian and Lagrangian
# ============================================================================


# The order of a family method's arguments: time, space, the u-derivative slot (p, or its conjugate alpha), the measure.
_ARGUMENT_RANK = {"t": 0, "x": 1, "p": 2, "alpha": 2, "m": 3}


def _ruling8_order_violation(member: object) -> tuple[str, ...] | None:
    """The ranked arguments ``member`` takes, where they are out of `_ARGUMENT_RANK`'s order; ``None`` if it complies.

    Only ``t, x, p|alpha, m`` are ranked; other parameters are ignored. Non-callables and
    callables without an inspectable signature comply by definition.
    """
    fn = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
    if not callable(fn):
        return None
    try:
        named = tuple(p for p in inspect.signature(fn).parameters if p in _ARGUMENT_RANK)
    except (TypeError, ValueError):
        return None
    return named if _out_of_ruling8_order(named) else None


def _declares_cross_density(member: object) -> bool:
    """Whether ``member``, a family method, takes a parameter named ``cross_density``, which only a density term may."""
    fn = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
    if not callable(fn):
        return False
    try:
        return "cross_density" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _overridden_arguments(member: object, declared: object) -> list[str]:
    """Those of ``t``, ``x``, ``p``, ``alpha`` and ``m`` that ``member`` freezes by keyword and that ``declared``, the
    library's method of that name, requires: every call passes a required argument, so the frozen value would never be
    read.

    ``member`` is read as far as it is a ``functools.partial`` or ``partialmethod``, or a ``staticmethod`` or
    ``classmethod`` of one. A function is not looked into, since it decides what it passes.
    """
    frozen: set[str] = set()
    while isinstance(member, (functools.partial, functools.partialmethod, staticmethod, classmethod)):
        if isinstance(member, (staticmethod, classmethod)):
            member = member.__func__
        else:
            frozen.update(member.keywords)
            member = member.func
    if not frozen or not inspect.isfunction(declared):
        return []
    required = {p.name for p in inspect.signature(declared).parameters.values() if p.default is p.empty}
    return [name for name in _ARGUMENT_RANK if name in frozen and name in required]


def _out_of_ruling8_order(names: Iterable[str]) -> bool:
    """Whether the ranked names among ``names`` are out of `_ARGUMENT_RANK`'s order, or two share a rank. The
    class-creation check and the library-wide test both read it.
    """
    ranks = [_ARGUMENT_RANK[p] for p in names if p in _ARGUMENT_RANK]
    return ranks != sorted(ranks) or len(set(ranks)) != len(ranks)


def _bound_potential(owner: Any) -> BoundCallable:
    """``owner._potential`` bound to its slots, rebound whenever it is replaced."""
    return bound_attribute(owner, "_potential", POTENTIAL_SLOTS, role="potential")


def _read_of_the_potential(owner: Any, name: str, x: Any, t: float) -> NDArray:
    """``owner.<name>``, a function of t and x, read at them as the Hamiltonians' evaluation reads it: converted to
    floats as numpy converts, so an entry that holds no number (None) is NaN where the solver reads it. The
    construction check reads a held potential through it too."""
    return np.asarray(bound_attribute(owner, name, POTENTIAL_SLOTS, role=name.lstrip("_"))(x=x, t=t), dtype=float)


def _unpaired_density(
    what: str, handed: int, count: int, *, returned: int | None = None, after: Exception | None = None
) -> str:
    """The refusal of a density whose values cannot be paired with ``count`` points, saying what was run."""
    if returned is not None:
        return (
            f"{what} was called once on the density it was handed, {handed} values for {count} points, and returned "
            f"{returned} values, which cannot be paired with the {count} points: a density term returns one value per "
            f"point, or one for all of them (#2335)."
        )
    tried = (
        f" It was reached because the batch call raised {type(after).__name__}: {after}" if after is not None else ""
    )
    return (
        f"{what}'s per-point loop pairs one density value with each of {count} points and was handed {handed} values, "
        f"so it was not run (#2335).{tried}"
    )


def _density_at_points(m: Any, count: int, what: str, *, after: Exception | None = None) -> NDArray:
    """``m`` as one density value per point of a batch of ``count`` points: one value holds at every point, and
    ``count`` values pair with the points in order. Any other count is refused, since nothing says which value
    belongs to which point."""
    values = np.asarray(m, dtype=float).ravel()
    if values.size == count:
        return values
    if values.size == 1:
        return np.full(count, values[0])
    raise ValueError(_unpaired_density(what, values.size, count, after=after))


def _read_of_the_density(owner: Any, name: str, m: Any, cross_density: NDArray, count: int | None = None) -> Any:
    """``owner.<name>``, a function of the density, read by name at ``m``, the own density, and at ``cross_density``,
    every population's rows, if it declares that slot: a float at one point, and on a batch of ``count`` points one
    value per point, a constant holding for all of them. The rows are always handed, the stack a door handed or the
    own row (`_own_rows`), so the reader has no ``None`` to read. A return of any other count is refused, as a
    `CallableRefusedError`. Nothing falls back to reading a batch one point at a time: a body that cannot read a
    batch raises, and the problem's check refuses it when it takes the Hamiltonian."""
    read = bound_attribute(owner, name, DENSITY_SLOTS, role=name.lstrip("_"))
    if count is None:
        return float(read(m=m, cross_density=cross_density))
    values = np.asarray(read(m=np.asarray(m), cross_density=cross_density), dtype=float).ravel()
    if values.size not in (1, count):
        what = f"{type(owner).__name__}.{name.lstrip('_')}"
        raise CallableRefusedError(_unpaired_density(what, np.size(m), count, returned=values.size))
    return np.broadcast_to(values, (count,))


def _bind_density_terms(owner: Any, *names: str) -> None:
    """Refuse a name-unbound density term where it is handed over, as ``_bound_potential`` does for the potential, and
    record the owner's density terms, which ``_terms_reading_every_population`` reads."""
    for name in names:
        if getattr(owner, name) is not None:
            bound_attribute(owner, name, DENSITY_SLOTS, role=name.lstrip("_"))
    owner._density_terms = (*getattr(owner, "_density_terms", ()), *names)


def held_sources(owner: Any) -> dict[str, tuple[str, Slots]]:
    """``HELD_SOURCES`` merged along ``type(owner)``'s MRO, base first, so each class declares only what it adds: the
    constructor parameter of each caller-supplied source the operator holds, the attribute that holds it, and the
    slots it is read with."""
    merged: dict[str, tuple[str, Slots]] = {}
    for klass in reversed(type(owner).__mro__):
        merged.update(vars(klass).get("HELD_SOURCES", {}))
    return merged


def _terms_reading_every_population(owner: Any) -> list[str]:
    """The density terms of ``owner`` that declare ``cross_density``: the ones a door must hand every population's rows."""
    return [
        name.lstrip("_")
        for name in getattr(owner, "_density_terms", ())
        if getattr(owner, name) is not None
        and "cross_density" in bound_attribute(owner, name, DENSITY_SLOTS, role=name.lstrip("_")).passes
    ]


class MFGOperatorBase(_RefusesWritesOnceBuilt, ABC):
    """
    Base of `HamiltonianBase` and `LagrangianBase`.

    The two are Legendre duals:

        H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }
        L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }

    with the same sign on the pairing in both. With the signs opposed, the round trip would return L(-α), which is L
    only where L is even in α. The maximiser of the first is the optimal control, α* = -∂H/∂p.

    **The potential V and the coupling f are costs.** They are part of the running cost the agent pays, so

        L(t, x, α, m) = L_ctrl(α) + V(t, x) + f(m)

    and, since neither depends on α, they enter the Hamiltonian with the opposite sign:

        H(t, x, p, m) = H_ctrl(p) - V(t, x) - f(m)

    which gives the HJB equation -∂u/∂t + H_ctrl(∇u) - D Δu = V + f, with D = σ²/2. With one sign for V and f in both
    H and L, the two are not conjugate: they are off by 2(V + f).

    Parameters
    ----------
    finite_diff_eps : float
        Step of the finite-difference derivatives (default: 1e-6)
    population_index : int
        The population whose terms a ``NetworkHamiltonian`` reads (default: 0). No other class of the library reads
        it.
    """

    def __init_subclass__(cls, **kwargs):
        """Refuse a subclass that overrides a family method with its arguments out of order.

        The order is ``(t, x, p, m)`` for a Hamiltonian and ``(t, x, alpha, m)`` for a Lagrangian. A method that
        uses only some of them keeps their relative order, and further parameters follow. The library calls these
        methods by keyword, so one out of order would compute correctly there, and silently wrongly wherever it is
        called by position.

        Checked: a method the subclass defines, under a public name or as ``__call__``, that a class of the library
        among its bases defines too. So a method the library adds is covered without an edit here. Not checked: a
        subclass's own helpers. A checked method that declares ``cross_density`` is refused as well.

        Refused too: such a method, the subclass's or one it inherits from a class outside the library, that is a
        ``functools.partial`` freezing by keyword one of those arguments that the library's method requires. Not seen:
        a partial that a function, an object or a descriptor of the class calls or returns, and a method put on the
        class once it exists.
        """
        super().__init_subclass__(**kwargs)
        library = [
            base
            for base in cls.__mro__[1:]
            if isinstance(base, type) and issubclass(base, MFGOperatorBase) and base.__module__.startswith("mfgarchon.")
        ]
        api = {name for base in library for name in vars(base) if name == "__call__" or not name.startswith("_")}
        for name, member in cls.__dict__.items():
            if name not in api:
                continue
            if _declares_cross_density(member):
                raise TypeError(
                    f"{cls.__qualname__}.{name} declares cross_density. A family method reads the population's own "
                    f"density as m (#2335). The coupling= or congestion_factor= of a SeparableHamiltonian or "
                    f"CongestionHamiltonian as the library ships it, declaring cross_density, is handed every "
                    f"population's rows."
                )
            named = _ruling8_order_violation(member)
            if named is not None:
                raise TypeError(
                    f"{cls.__qualname__}.{name} takes ({', '.join(named)}) out of order. Since #2378 phase 5 "
                    f"(#2375 ruling 8) the order is (t, x, p, m) for a Hamiltonian and (t, x, alpha, m) for a "
                    f"Lagrangian, with any further parameters after them: reorder the parameters, and call the "
                    f"method by keyword."
                )
        for name in sorted(api):
            holder = next(base for base in cls.__mro__ if name in vars(base))
            declared = next(vars(base)[name] for base in library if name in vars(base))
            frozen = "" if holder in library else ", ".join(_overridden_arguments(vars(holder)[name], declared))
            if frozen:
                raise TypeError(
                    f"{cls.__qualname__}.{name} is a functools.partial that freezes {frozen}. Every call of {name} passes "
                    f"{frozen}, so the frozen value would be overridden without an error. Write a def that takes "
                    f"{frozen} as a plain parameter and computes with the value it means."
                )

    def __init__(
        self,
        finite_diff_eps: float = 1e-6,
        population_index: int = 0,
    ):
        # Both tests are needed: ``True`` is a ``numbers.Integral``, and ``np.bool_`` is not a ``bool``.
        if isinstance(population_index, bool) or not isinstance(population_index, numbers.Integral):
            raise TypeError(
                f"{type(self).__name__}: population_index must be an integer, got "
                f"{population_index!r} of type {type(population_index).__name__}."
            )
        if population_index < 0:
            raise ValueError(f"population_index must be non-negative, got {population_index}")
        # ``int`` so that a numpy integer is stored as the type the signature declares. The annotations are for mypy,
        # which does not infer either attribute after ``numbers.Integral`` narrows the argument.
        self.finite_diff_eps: float = finite_diff_eps
        self.population_index: int = int(population_index)

    @property
    @abstractmethod
    def is_hamiltonian(self) -> bool:
        """Return True if this is a Hamiltonian operator."""
        ...

    @property
    @abstractmethod
    def is_lagrangian(self) -> bool:
        """Return True if this is a Lagrangian operator."""
        ...


# ============================================================================
# Hamiltonian: Full MFG Hamiltonian H(t, x, p, m)
# ============================================================================


@dataclass(frozen=True)
class HEvalState:
    """The points a Hamiltonian is evaluated at, as ``evaluate_H``, ``evaluate_dp``, ``evaluate_optimal_control`` and
    ``dH_dm`` take them: the time, the position, the momentum and the density, at one point or on a batch of N. It
    holds nothing of the discretization.

    Attributes
    ----------
    t : float
        Time.
    x : NDArray | tuple
        Position(s), shape ``(N, d)`` (or ``(d,)`` for a single point). The Hamiltonian reads them as a coordinate
        tuple, with ``d`` the last axis of ``p``. A coordinate tuple is read as it is, whatever the shape of ``p``.
    p : NDArray
        Momentum ``p = ∇u``, shape ``(N, d)``. Also read as ``grad_u``.
    m : float | NDArray
        The population's own density, shape ``(N,)``, a scalar at one point. In a multi-population solve too.
    cross_density : NDArray | None
        Every population's density at the same points, its own included: shape ``(K, N)``, row ``j`` population
        ``j``'s, and ``(K,)`` at one point. A multi-population door hands it at two or more populations, and
        ``None`` means one population. It reaches a density term that declares ``cross_density`` through the
        primitive of a ``SeparableHamiltonian`` or ``CongestionHamiltonian`` as the library ships it
        (`_takes_the_rows_path`), never a family method.

    A method the user wrote reads it, so each read of an array gives a read-only copy of its own (`as_handed`):
    what one method writes reaches neither the solver's array nor the next method that reads the state.
    """

    t: float
    x: NDArray | tuple[Any, ...]
    p: NDArray
    m: float | NDArray
    cross_density: NDArray | None = None

    def __getattribute__(self, name: str) -> Any:
        return as_handed(super().__getattribute__(name))

    @property
    def grad_u(self) -> NDArray:
        """Alias for ``p`` — the momentum is the value-function gradient ``∇u``."""
        return self.p


def _own_rows(m: Any) -> NDArray:
    """One population's rows: its own density alone, ``m[np.newaxis]``, at the same points as ``m``."""
    return np.asarray(m, dtype=float)[np.newaxis]


def _population_rows(stack: Any, count: int, where: str) -> NDArray:
    """A solver's flat multi-population stack, ``K * count`` values for ``count`` points, as ``(K, count)`` rows, one
    per population, which is how a density term reads ``cross_density``."""
    flat = np.asarray(stack, dtype=float).ravel()
    rows, rest = divmod(flat.size, count)
    if rest or rows == 0:
        raise ValueError(
            f"{where}: a cross density of {flat.size} values is not a whole number of rows of the {count} points it is "
            f"read at (#2335)."
        )
    return flat.reshape(rows, count)


def _shadows(held: Any) -> list[str]:
    """The names ``held``'s instance holds in its own ``__dict__`` that its type also resolves along its MRO: instance
    attributes standing in for what its class defines, a family method or anything else a reader reads."""
    own = getattr(held, "__dict__", {})
    return sorted(name for name in own if any(name in vars(kind) for kind in type(held).__mro__))


def _why_the_cost_is_not_as_it_ships(held: Any, cost: type | tuple[type, ...]) -> str | None:
    """Why the control cost ``held`` is not one of ``cost`` as the library ships it, or ``None`` if it is: its type one
    of ``cost`` exactly, compared by identity, and no instance attribute that shadows its class (`_shadows`). A
    regularized cost (``regularize()``'s Moreau-Yosida envelope) is as shipped only when the cost it wraps is: a
    user's cost wrapped is still a user's cost. The cost half of `_why_not_as_it_ships`, for a reader that holds a
    cost and no Hamiltonian."""
    costs = cost if isinstance(cost, tuple) else (cost,)
    if not any(type(held) is shipped for shipped in costs):
        return f"its control cost is a {type(held).__name__}, not a {' or '.join(c.__name__ for c in costs)}"
    own = _shadows(held)
    if own:
        return f"its control cost's instance holds {own} of its own"
    if type(held) is _MoreauYosidaControlCost:
        why = _why_the_cost_is_not_as_it_ships(held.base, costs)
        if why is not None:
            return f"its control cost regularizes a cost that is not as shipped ({why})"
    return None


def why_the_cost_is_not_the_hamiltonians(hamiltonian: Any, cost: type | tuple[type, ...] | None = None) -> str | None:
    """Why ``hamiltonian``'s control cost is not known to stand for it, or ``None`` when it is.

    A reader that takes a quantity from the cost, or from the Lagrangian derived from it, in place of the
    Hamiltonian's own methods reads it only for a ``SeparableHamiltonian`` or ``QuadraticMFGHamiltonian`` and a cost
    of ``cost`` (default: every cost class the library ships), exactly as the library ships them
    (`_why_not_as_it_ships`). The semi-Lagrangian DPP path, GFDM's Howard and `PositiveQPFan` read it."""
    costs = (
        (QuadraticControlCost, L1ControlCost, BoundedControlCost, _MoreauYosidaControlCost) if cost is None else cost
    )
    return _why_not_as_it_ships(hamiltonian, classes=(SeparableHamiltonian, QuadraticMFGHamiltonian), cost=costs)


def _why_not_as_it_ships(
    hamiltonian: Any, classes: tuple[type, ...] | None = None, cost: type | tuple[type, ...] | None = None
) -> str | None:
    """Why ``hamiltonian`` is not one of ``classes`` as the library ships it, or ``None`` if it is one: the one owner
    of "as the library ships it".

    A Hamiltonian ships as it is when its type is one of ``classes`` exactly, compared by identity, and its
    instance holds no attribute in its own ``__dict__`` that its class also defines (`_shadows`). With ``cost``,
    its control cost must also be of that type exactly (one type, or any of a tuple), with no such attribute of its
    own. ``classes`` defaults to ``SeparableHamiltonian`` and ``CongestionHamiltonian``, the set a library
    primitive reads its terms at a door's rows for (`_takes_the_rows_path`). The check is by type, not by what a
    method reports, so a wrapper or a subclass reads as not shipped whatever it serves.
    """
    classes = (SeparableHamiltonian, CongestionHamiltonian) if classes is None else classes
    kind = type(hamiltonian)
    if not any(kind is shipped for shipped in classes):
        return f"its class is {kind.__name__}"
    own = _shadows(hamiltonian)
    if own:
        return f"its instance holds {own} of its own"
    if cost is not None:
        return _why_the_cost_is_not_as_it_ships(getattr(hamiltonian, "control_cost", None), cost)
    return None


def _as_it_ships(hamiltonian: Any) -> bool:
    """Whether ``hamiltonian`` is a ``SeparableHamiltonian`` or ``CongestionHamiltonian`` as the library ships it
    (`_why_not_as_it_ships`)."""
    return _why_not_as_it_ships(hamiltonian) is None


def _takes_the_rows_path(hamiltonian: Any, state: HEvalState) -> bool:
    """Whether a library primitive reads its terms at the state's rows: the state carries a stack, and the Hamiltonian
    is `_as_it_ships`. Otherwise the primitive calls the public method with ``state.m``. The library's own solves
    hand a stack at two or more populations only; a direct door call handed one at one population takes the rows path
    too."""
    return state.cross_density is not None and _as_it_ships(hamiltonian)


def _state_x(state: HEvalState) -> tuple[Any, ...]:
    """``state.x`` as a body reads it. Where ``p`` is one point's, of shape ``(d,)``, ``x`` is that one point, a tuple
    of scalars at ``d = 1`` too; otherwise a coordinate tuple, with ``d`` the last axis of ``p``. A coordinate tuple
    is taken as it is."""
    x = state.x
    if isinstance(x, tuple):
        return x
    p_shape = np.shape(state.p)
    if len(p_shape) == 1 and np.ndim(x) <= 1:
        return point_tuple(x)
    return coordinate_tuple(x, p_shape[-1])


@dataclass(frozen=True)
class HamiltonianValues:
    """``H``, ``∂H/∂p`` and the volatility σ at a state's points, as :meth:`HamiltonianBase.evaluate` returns them.

    Attributes
    ----------
    H : NDArray
        Hamiltonian value, shape ``(N,)``.
    dH_dp : NDArray
        Momentum gradient ``∂H/∂p``, shape ``(N, d)``. The optimal control is its negative.
    volatility : NDArray
        σ, always an array: one value per point where ``evaluate`` was handed a scalar, and otherwise the array it
        was handed. It is not the diffusion coefficient ``D = σ²/2``.
    """

    H: NDArray
    dH_dp: NDArray
    volatility: NDArray


class Regularizer(Protocol):
    """What :meth:`HamiltonianBase.with_regularizer` takes: an object that returns a regularized copy of a
    Hamiltonian, with ``epsilon`` its strength. The library ships none (#1071); the ``regularize`` of
    ``SeparableHamiltonian`` and ``CongestionHamiltonian`` smooths their control cost.

    It is for a regularization of the model. A numerical viscosity, which vanishes with the mesh, belongs to a
    solver.
    """

    epsilon: float

    def apply(self, h: HamiltonianBase) -> HamiltonianBase:
        """Return a NEW Hamiltonian with this regularization composed on."""
        ...


#: What each method's return is documented to be, for the refusals of ``checked_control`` and ``checked_value``.
_SHAPE_CONTRACTS = {
    "optimal_control": "a control of p's shape, as HamiltonianBase.optimal_control and ControlCostBase.optimal_control document",
    "evaluate_optimal_control": (
        "a control of p's shape, as HamiltonianBase.optimal_control and ControlCostBase.optimal_control document"
    ),
    "dp": "dH/dp of p's shape, as HamiltonianBase.dp and ControlCostBase.dp document",
    "evaluate_dp": "dH/dp of p's shape, as HamiltonianBase.dp and ControlCostBase.dp document",
    "__call__": "H's value, one per point and so of m's shape, as HamiltonianBase.__call__ documents",
    "evaluate_H": "H's value, one per point and so of m's shape, as HamiltonianBase.__call__ documents",
    "dm": "dH/dm, one per point and so of m's shape, as HamiltonianBase.dm documents",
}


def checked_control(
    alpha: Any, p: Any, *, reader: str, source: Any, m: Any = None, method: str = "optimal_control"
) -> NDArray:
    """What ``source.<method>`` returned for ``p``, read only if it has p's shape.

    For what ``optimal_control``, ``evaluate_optimal_control``, ``dp`` or ``evaluate_dp`` returned, before a reader
    reshapes, broadcasts or indexes it. Another shape is refused, naming the reader, the source and its method, the
    shapes of p and m handed, and the shape that came back; so is a return numpy cannot read as an array, and one of
    another shape that is not an array of numbers is named as such rather than as a shape. At a 0-d p such a return,
    ``None`` for instance, has p's shape () and passes; it fails at the reader's first arithmetic. One more form is
    admitted, a 0-d p answered with shape ``(1,)``, returned 0-d; the contract and why are in
    docs/user/CONVENTIONS.md, "What optimal_control and dp return".
    """
    return _checked_shape(alpha, np.shape(p), p=p, m=m, reader=reader, source=source, method=method, admit_1_at_0d=True)


def checked_value(value: Any, m: Any, *, reader: str, source: Any, p: Any = None, method: str = "__call__") -> NDArray:
    """What ``source.<method>`` returned for density ``m``, read only if it is one value per point, m's shape.

    ``checked_control``'s sibling for the methods whose return is one value per point, ``__call__`` and ``dm``: it shares
    that owner's contract table and the form of its refusal. A float m, one point, takes a value of shape (); an m of
    shape (N,), a batch, takes shape (N,). Another shape is refused, naming the reader, the source and its method, the
    shapes handed, and the shape that came back; so is a return numpy cannot read as an array. At a float m a return of
    shape () that is not a number, ``None`` for instance, passes here, and its reader decides: the one reader of
    ``validate_hamiltonian_consistency`` counts it as a probe the source could not be evaluated at.

    No other form is admitted. The checks a problem makes when it is built read through here, and the solvers do not.
    """
    return _checked_shape(
        value, np.shape(m), p=p, m=m, reader=reader, source=source, method=method, admit_1_at_0d=False
    )


def _checked_shape(
    value: Any, wanted: tuple[int, ...], *, p: Any, m: Any, reader: str, source: Any, method: str, admit_1_at_0d: bool
) -> NDArray:
    """The one refusal behind ``checked_control`` and ``checked_value``: ``value`` read only if it has shape ``wanted``."""
    handed_p = f"p of shape {np.shape(p)}"
    handed_m = "m None" if m is None else f"m of shape {np.shape(m)}"
    named = (
        source.__name__ if isinstance(source, type) else type(source).__name__
    )  # a classmethod's source is its class
    handed = f"{reader}: {named}.{method} was handed {handed_p} and {handed_m}, and"
    contract = (
        f"The library reads {_SHAPE_CONTRACTS[method]} "
        f'(docs/user/CONVENTIONS.md, "What optimal_control and dp return"; #2875).'
    )
    try:
        got = np.asarray(value)
    except ValueError as unreadable:
        raise ValueError(
            f"{handed} returned a {type(value).__name__} that numpy cannot read as an array ({unreadable}). {contract}"
        ) from unreadable
    if got.shape == wanted:
        return got
    if admit_1_at_0d and wanted == () and got.shape == (1,):
        return got.reshape(())
    if got.dtype.kind in "biufc":
        returned = f"returned shape {got.shape}"
    elif isinstance(value, np.ndarray):
        returned = f"returned shape {got.shape} of dtype {got.dtype}"
    else:
        returned = f"returned a {type(value).__name__}, not an array of numbers"
    raise ValueError(f"{handed} {returned}. {contract}")


class HamiltonianBase(MFGOperatorBase):
    """
    Base of a mean-field game's Hamiltonian H(t, x, p, m), which the HJB equation reads as

        -∂u/∂t + H(t, x, ∇u, m) - D Δu = 0,   D = σ²/2

    ``SeparableHamiltonian`` is the usual one, H = H_control(p) - V(t, x) - f(m), with the potential V and the
    coupling f costs (``MFGOperatorBase``). For another, subclass this class and write ``__call__``.

    **One Hamiltonian.** ``__call__``, ``dp``, ``dm`` and ``optimal_control`` describe one Hamiltonian. This class
    derives the others from ``__call__``: ``dp``, ``dm`` and ``dx`` by central differences, and ``optimal_control`` as
    ``-dp``. One that a subclass overrides is its author's, who keeps it consistent with ``__call__``.
    ``SeparableHamiltonian``, ``CongestionHamiltonian`` and ``DualHamiltonian`` override them, from their control cost
    or their Lagrangian, so a subclass of those that redefines ``__call__`` redefines the others too.

    **Each method reads a batch as its points:** the value at a row is the value at that point alone. A class whose
    methods read one point only declares ``reads_a_batch = False``, and the solvers that hand a batch raise on it.

    A problem compares both when it is built, at the few probes that docs/user/CONVENTIONS.md § What construction
    compares lists: ``dm`` at one point only, and nothing on a network. So a class that passes is not shown to keep
    either: a difference elsewhere is not seen, and ``MFGARCHON_COMPARE_EVERY_READ=1`` does not reach a class's
    methods.

    Parameters
    ----------
    finite_diff_eps : float
        Step size for finite difference derivatives (default: 1e-6)
    population_index : int
        The population whose terms a ``NetworkHamiltonian`` reads (default: 0). No other class of the library reads
        it.

    Examples
    --------
    Basic usage with separable Hamiltonian:

    >>> H = SeparableHamiltonian(
    ...     control_cost=QuadraticControlCost(control_cost=2.0),
    ...     potential=lambda t, x: np.sin(x[0]),
    ...     coupling=lambda m: m**2
    ... )
    >>> x, m, p, t = (0.5,), 0.3, np.array([1.0]), 0.0
    >>> H(t, x, p, m)  # Evaluate Hamiltonian
    >>> H.dp(t, x, p, m)  # Get ∂H/∂p
    >>> H.dm(t, x, p, m)  # Get ∂H/∂m
    >>> L = H.legendre_transform()  # Its Lagrangian

    See Also
    --------
    LagrangianBase : Running cost L(t, x, α, m)
    DualHamiltonian : Hamiltonian from Lagrangian via Legendre transform
    DualLagrangian : Lagrangian from Hamiltonian via inverse Legendre
    """

    # Whether this Hamiltonian's doors read a batch. No solver reads the flag: every batch path hands a batch whatever
    # it says, so a False Hamiltonian's batch read may raise, and the batch paths will raise on it at solve time. It
    # changes one thing, in `refuse_a_hamiltonian_whose_reads_disagree`: a door of a Hamiltonian that declares False and
    # raises on a batch is not compared there rather than refused. A batch read that disagrees with the method is
    # refused either way.
    reads_a_batch = True

    # The caller-supplied sources this class holds, by constructor parameter: the attribute that holds each and the
    # slots it is read with. `_refuse_a_non_finite_source` reads every one where a problem is built, and refuses a
    # non-finite value there by name. Each class declares what it adds; the reader merges the declarations along the MRO
    # (`held_sources`).
    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {}

    @property
    def is_hamiltonian(self) -> bool:
        """Return True - this is a Hamiltonian operator."""
        return True

    @property
    def is_lagrangian(self) -> bool:
        """Return False - this is not a Lagrangian operator."""
        return False

    # === What the solvers read ===

    def evaluate_H(self, state: HEvalState) -> NDArray:
        """``H`` at a state's points, a float array of the shape ``__call__`` returns. The solvers read H here, the
        network HJB solver apart, which calls the Hamiltonian itself.
        """
        return np.asarray(self(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def evaluate_dp(self, state: HEvalState) -> NDArray:
        """``∂H/∂p`` at a state's points, a float array of the shape ``dp`` returns. The solvers read it here; the
        optimal control is its negative.
        """
        return np.asarray(self.dp(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def evaluate_optimal_control(self, state: HEvalState) -> NDArray:
        """Optimal control ``α*`` over a batch: the FP velocity door's primitive, as :meth:`evaluate_dp` is the
        Jacobian's. This base reads ``optimal_control`` at the population's own density; a library family class whose
        terms may read every population's reads them here at the state's rows."""
        return np.asarray(self.optimal_control(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def dH_dm(self, state: HEvalState) -> NDArray:
        """``∂H/∂m`` at a state's points, a float array of the shape ``dm`` returns. No solver reads it."""
        return np.asarray(self.dm(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def evaluate(self, state: HEvalState, volatility: float | NDArray) -> HamiltonianValues:
        """``H``, ``∂H/∂p`` and the volatility σ in one ``HamiltonianValues``. No solver reads it.

        ``volatility`` is σ, a scalar, broadcast to one value per point of ``state``, or an array, returned as
        given. A non-finite value, ``None`` among them, is refused.
        """
        sig = np.asarray(volatility, dtype=float)
        if not np.all(np.isfinite(sig)):
            raise ValueError(f"HamiltonianBase.evaluate: volatility must be finite, got {volatility!r} (#3092)")
        if sig.ndim == 0:
            sig = np.full(np.size(_state_x(state)[0]), float(sig))
        return HamiltonianValues(H=self.evaluate_H(state), dH_dp=self.evaluate_dp(state), volatility=sig)

    def with_regularizer(self, reg: Regularizer) -> HamiltonianBase:
        """The Hamiltonian ``reg.apply(self)`` returns: a new one, with ``reg`` composed on (`Regularizer`)."""
        return reg.apply(self)

    @abstractmethod
    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        Evaluate Hamiltonian H(t, x, p, m).

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x, shape (d,), or (N, d) for a batch
        m : float | NDArray
            Density at x, a number, or shape (N,) for a batch

        Returns
        -------
        float | NDArray
            The Hamiltonian's value, one per point and so of m's shape: shape () at a point, where m is a number, and
            shape (N,) for a batch of N (``checked_value``). A ``NetworkHamiltonian`` is read otherwise: its m is the
            density at every node, and it returns one value for the node it is handed.
        """
        ...

    def dp(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        The gradient ∂H/∂p. The optimal control is its negative.

        This default takes central differences of ``__call__`` with step ``finite_diff_eps``; override it with the
        closed form. It hands ``__call__`` a batch whole, and one point at a time where that raises TypeError or
        ValueError.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x, shape (d,), or (N, d) for a batch
        m : float | NDArray
            Density at x, a number, or shape (N,) for a batch

        Returns
        -------
        NDArray
            Gradient ∂H/∂p, shape (d,) for single-point, (N, d) for batch
        """
        p_arr = np.asarray(p)
        if p_arr.ndim == 2:
            # The whole batch first, in 2d reads; one point at a time where ``__call__`` does not read a batch
            eps = self.finite_diff_eps
            N, d = p_arr.shape
            try:
                grad = np.zeros((N, d))
                for i in range(d):
                    p_plus = p_arr.copy()
                    p_plus[:, i] += eps
                    p_minus = p_arr.copy()
                    p_minus[:, i] -= eps
                    H_plus = np.asarray(call_handed(self, x=x, m=m, p=p_plus, t=t), dtype=float).ravel()
                    H_minus = np.asarray(call_handed(self, x=x, m=m, p=p_minus, t=t), dtype=float).ravel()
                    grad[:, i] = _central_difference(H_plus, H_minus, eps)
                return grad
            except (TypeError, ValueError) as batch_error:
                m_points = _density_at_points(m, N, f"{type(self).__name__}.dp", after=batch_error)
                return np.stack([self._finite_diff_dp(point_at(x, i), m_points[i], p_arr[i], t) for i in range(N)])
        return self._finite_diff_dp(x, m, p, t)

    def dm(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        The derivative ∂H/∂m: a float at one point, where p has shape (d,), and shape (N,) on a batch. No solver reads
        it.

        This default takes central differences of ``__call__`` with step ``finite_diff_eps``, a batch as in ``dp``.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x, shape (d,) or (N, d)
        m : float | NDArray
            Density at x, scalar or shape (N,)

        Returns
        -------
        float | NDArray
            Derivative ∂H/∂m
        """
        p_arr = np.asarray(p)
        if p_arr.ndim == 2:
            # The whole batch first, then one point at a time, as in ``dp``
            m_arr = np.asarray(m)
            eps = self.finite_diff_eps
            try:
                H_plus = np.asarray(call_handed(self, x=x, m=m_arr + eps, p=p_arr, t=t), dtype=float).ravel()
                H_minus = np.asarray(call_handed(self, x=x, m=m_arr - eps, p=p_arr, t=t), dtype=float).ravel()
                return _central_difference(H_plus, H_minus, eps)
            except (TypeError, ValueError) as batch_error:
                m_points = _density_at_points(m, p_arr.shape[0], f"{type(self).__name__}.dm", after=batch_error)
                return np.array(
                    [self._finite_diff_dm(point_at(x, i), m_points[i], p_arr[i], t) for i in range(p_arr.shape[0])]
                )
        return self._finite_diff_dm(x, m, p, t)

    def dx(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """The gradient ∂H/∂x, by central differences of ``__call__`` with step ``finite_diff_eps``. No solver reads it.

        It enters the characteristics of -∂u/∂t + H(t, x, ∇u, m) = 0, which are dx/dt = -∂H/∂p, dp/dt = ∂H/∂x.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum at x, shape (d,) or (N, d) for batch
        m : float | NDArray
            Density at x

        Returns
        -------
        NDArray
            Gradient dH/dx, shape (d,) or (N, d)
        """
        if np.ndim(x[0]) > 0:
            p_arr = np.asarray(p)
            m_points = _density_at_points(m, np.size(x[0]), f"{type(self).__name__}.dx")
            return np.stack(
                [self._finite_diff_dx(point_at(x, i), m_points[i], p_arr[i], t) for i in range(np.size(x[0]))]
            )
        return self._finite_diff_dx(x, m, p, t)

    def optimal_control(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        The optimal control α* = -∂H/∂p, the velocity of an agent at x.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x
        m : float | NDArray
            Density at x

        Returns
        -------
        NDArray
            Optimal control α*, same shape as p

        Notes
        -----
        Which ``t`` and ``m`` a Fokker–Planck solver hands it, for the step it advances, is stated in
        docs/user/CONVENTIONS.md, "What the Fokker–Planck solver receives".
        """
        dH_dp = self.dp(x=x, m=m, p=p, t=t)
        return -dH_dp

    def jacobian_fd(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
        dx: float,
        scheme: str = "central",
    ) -> HamiltonianJacobians:
        """
        The derivatives of H at one node of a 1-D grid with respect to u at the node and its two neighbours:

        ∂H/∂U_j = ∂H/∂p · ∂p/∂U_j

        with p the difference quotient ``scheme`` names. It reads the first component of ∂H/∂p only. No solver reads
        it.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x
        m : float | NDArray
            Density at x
        dx : float
            Grid spacing
        scheme : str
            FD scheme: "central", "upwind_forward", "upwind_backward"
            - "central": p ≈ (U[i+1] - U[i-1])/(2dx)
            - "upwind_forward": p ≈ (U[i+1] - U[i])/dx
            - "upwind_backward": p ≈ (U[i] - U[i-1])/dx

        Returns
        -------
        HamiltonianJacobians
            Its ``diagonal``, ``lower`` and ``upper``, one entry each

        Example
        -------
        >>> H = SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0))
        >>> jac = H.jacobian_fd(t=0.0, x=x, p=p, m=m, dx=0.01, scheme="central")
        >>> # Use in Newton iteration:
        >>> A_diag = diffusion_diag + jac.diagonal
        >>> A_lower = diffusion_lower + jac.lower
        >>> A_upper = diffusion_upper + jac.upper
        """
        dH_dp = checked_control(
            self.dp(x=x, m=m, p=p, t=t), p, reader="HamiltonianBase.jacobian_fd", source=self, m=m, method="dp"
        )
        dH_dp_scalar = float(dH_dp[0]) if np.ndim(dH_dp) > 0 else float(dH_dp)

        if scheme == "central":
            # p ≈ (U[i+1] - U[i-1]) / (2dx)
            # ∂p/∂U[i+1] = +1/(2dx)
            # ∂p/∂U[i-1] = -1/(2dx)
            # ∂p/∂U[i] = 0
            coeff = dH_dp_scalar / (2 * dx)
            return HamiltonianJacobians(
                diagonal=np.array([0.0]),
                lower=np.array([-coeff]),  # ∂H/∂U[i-1]
                upper=np.array([coeff]),  # ∂H/∂U[i+1]
            )
        elif scheme == "upwind_forward":
            # p ≈ (U[i+1] - U[i]) / dx
            # ∂p/∂U[i+1] = +1/dx
            # ∂p/∂U[i] = -1/dx
            coeff = dH_dp_scalar / dx
            return HamiltonianJacobians(
                diagonal=np.array([-coeff]),
                lower=np.array([0.0]),
                upper=np.array([coeff]),
            )
        elif scheme == "upwind_backward":
            # p ≈ (U[i] - U[i-1]) / dx
            # ∂p/∂U[i] = +1/dx
            # ∂p/∂U[i-1] = -1/dx
            coeff = dH_dp_scalar / dx
            return HamiltonianJacobians(
                diagonal=np.array([coeff]),
                lower=np.array([-coeff]),
                upper=np.array([0.0]),
            )
        else:
            raise ValueError(f"Unknown FD scheme: {scheme}. Supported: 'central', 'upwind_forward', 'upwind_backward'")

    def _finite_diff_dp(
        self,
        x: tuple[Any, ...],
        m: float | NDArray,
        p: NDArray,
        t: float,
    ) -> NDArray:
        """Compute ∂H/∂p using central finite differences."""
        eps = self.finite_diff_eps
        d = p.shape[0] if p.ndim > 0 else 1
        grad = np.zeros(d)

        p_flat = np.atleast_1d(p).astype(float)

        for i in range(d):
            p_plus = p_flat.copy()
            p_minus = p_flat.copy()
            p_plus[i] += eps
            p_minus[i] -= eps

            H_plus = call_handed(self, x=x, m=m, p=p_plus, t=t)
            H_minus = call_handed(self, x=x, m=m, p=p_minus, t=t)
            grad[i] = _central_difference(H_plus, H_minus, eps)

        return grad

    def _finite_diff_dm(
        self,
        x: tuple[Any, ...],
        m: float | NDArray,
        p: NDArray,
        t: float,
    ) -> float:
        """∂H/∂m at one point, by central differences. An array ``m`` is read at its mean."""
        eps = self.finite_diff_eps
        m_scalar = float(m) if np.isscalar(m) else float(np.mean(m))

        H_plus = call_handed(self, x=x, m=m_scalar + eps, p=p, t=t)
        H_minus = call_handed(self, x=x, m=m_scalar - eps, p=p, t=t)

        return float(_central_difference(H_plus, H_minus, eps))

    def _finite_diff_dx(
        self,
        x: tuple[Any, ...],
        m: float | NDArray,
        p: NDArray,
        t: float,
    ) -> NDArray:
        """Compute dH/dx using central finite differences."""
        eps = self.finite_diff_eps
        d = len(x)
        grad = np.zeros(d)

        for i in range(d):
            x_plus = (*x[:i], x[i] + eps, *x[i + 1 :])
            x_minus = (*x[:i], x[i] - eps, *x[i + 1 :])

            H_plus = call_handed(self, x=x_plus, m=m, p=p, t=t)
            H_minus = call_handed(self, x=x_minus, m=m, p=p, t=t)
            grad[i] = _central_difference(H_plus, H_minus, eps)

        return grad

    # === REGULARIZATION ===

    def is_smooth(self) -> bool:
        """Whether H is C^1 in p. Default True. Subclasses override. ``regularize`` does not read the default as an
        answer: it refuses a class that does not override this."""
        return True

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> HamiltonianBase:
        """Return smoothed Hamiltonian. SeparableHamiltonian and CongestionHamiltonian override this to regularize their
        control cost and keep the rest.

        This method smooths nothing. It returns self where the class says, by overriding ``is_smooth``, that it is
        smooth, and raises NotImplementedError otherwise, for DualHamiltonian and NetworkHamiltonian among them:
        regularize the control cost of the Lagrangian that a DualHamiltonian is built from.

        Parameters
        ----------
        epsilon : float
            Regularization parameter.
        method : str
            Method name (default: "moreau-yosida").

        Returns
        -------
        HamiltonianBase
            Smoothed Hamiltonian. A class that can hold a regularized cost overrides this method, since self is at the
            epsilon of that cost.
        """
        if _says_it_is_smooth(self):
            return self
        raise NotImplementedError(
            f"{type(self).__name__} does not define regularize, and does not say that it is smooth in p. Regularize the "
            "control cost it is built from, override regularize, or, for an H that is C^1 in p, override is_smooth to "
            "return True."
        )

    def legendre_transform(
        self,
        p_bounds: tuple[float, float] | None = None,
        n_search: int = 100,
    ) -> LagrangianBase:
        """
        The Lagrangian of this Hamiltonian, L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }, as a ``DualLagrangian``.

        It is computed numerically at each read, over ``p_bounds`` only: where the maximising p lies outside them, the
        value is too small, and nothing says so.

        Parameters
        ----------
        p_bounds : tuple[float, float] | None
            Bounds on each component of p. None means (-10, 10).
        n_search : int
            Points of the grid over ``p_bounds`` that a 1-D read searches (default: 100)

        Returns
        -------
        LagrangianBase
            The Legendre-transformed Lagrangian (DualLagrangian)

        Examples
        --------
        >>> H = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=2.0))
        >>> L = H.legendre_transform()
        >>> # L(α) = ½λ|α|², up to the search, from H = ½|p|²/λ
        >>> H_back = L.legendre_transform() # back to a Hamiltonian
        """
        return DualLagrangian(
            hamiltonian=self,
            p_bounds=p_bounds or (-10.0, 10.0),
            n_search=n_search,
        )


# =============================================================================
# Lagrangian: Running cost L(t, x, α, m) with Legendre transform
# =============================================================================

#: Search box used by the numerical fallbacks when ``control_bounds()`` returns None (A = R^d). It is a solver
#: convenience, not a modelling statement: a maximizer or minimizer on its edge means that the box truncated the answer,
#: so ``conjugate_argmax`` and ``proximal`` raise there. HJB-SL's DPP does not check it (#2573).
_FALLBACK_CONTROL_BOUNDS: tuple[float, float] = (-10.0, 10.0)


def search_box(declared: tuple[float, float] | None) -> tuple[tuple[float, float], bool]:
    """The box a numerical search over alpha runs on, and whether it is the fallback stand-in: ``declared``, the control
    set, or ``_FALLBACK_CONTROL_BOUNDS`` when it is ``None`` (A = R^d). The one owner of that decision, read by the
    numerical Legendre step and by HJB-SL's DPP."""
    if declared is None:
        return _FALLBACK_CONTROL_BOUNDS, True
    return declared, False


def _refuse_a_batch(lagrangian: Any, routine: str, name: str, value: NDArray) -> None:
    """Refuse ``value`` of two or more dimensions: the numerical Legendre step reads one point. A ``ValueError``, the
    class the batch readers meet from a Hamiltonian that does not read a batch (``reads_a_batch`` False)."""
    if value.ndim >= 2:
        raise ValueError(
            f"{type(lagrangian).__name__}.{routine} reads one point, and {name} has shape {value.shape}: its numerical "
            "Legendre step is one search per point (#3092)."
        )


class LagrangianBase(MFGOperatorBase):
    """
    Base of a running cost L(t, x, alpha, m), the other way to describe a game beside ``HamiltonianBase``. Its
    Hamiltonian is

        H(t, x, p, m) = sup_alpha { -p . alpha - L(t, x, alpha, m) }

    A subclass writes ``__call__``, overrides ``control_bounds`` where its controls are bounded, and
    ``conjugate_argmax`` where it has the closed form.

    An override of ``conjugate_argmax`` or ``evaluate_hamiltonian`` is its author's, as ``HamiltonianBase`` says of a
    Hamiltonian's methods: it agrees with ``__call__``, and one that takes a batch gives each row the value of that
    row's own read. A problem compares the two with each other, and their batch with their point reads, at its probes
    only. Where both are overridden, nothing compares them with ``__call__``.

    The numerical Legendre step, the default bodies of ``conjugate_argmax`` and ``proximal``, is a local search over
    alpha, which can stop at a local optimum unless L is convex in alpha. So it runs only for a subclass that declares
    ``convex_in_alpha = True``, on the class or on an instance; the declaration is its author's. A subclass that
    overrides ``conjugate_argmax`` with the closed form needs no declaration for ``DualHamiltonian``, and one that
    overrides ``proximal`` needs none for it. See docs/user/CONVENTIONS.md, "A Lagrangian's numerical Legendre step".
    """

    #: Whether L is convex in alpha, the precondition of the numerical Legendre step. Only ``True`` or ``False`` is
    #: read: any other value is refused by name where the step would run.
    convex_in_alpha: bool = False

    # The caller-supplied sources this class holds, by constructor parameter: the attribute that holds each and the
    # slots it is read with. `_refuse_a_non_finite_source` reads every one where a problem is built, and refuses a
    # non-finite value there by name. Each class declares what it adds; the reader merges the declarations along the MRO
    # (`held_sources`).
    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {}

    def __init_subclass__(cls, **kwargs):
        """Refuse a subclass that defines ``legendre_transform``: a problem's Hamiltonian is built by the derivation,
        which reads no ``legendre_transform`` (`the_hamiltonian_of`), so an override would be a Hamiltonian no route
        of a problem solves."""
        super().__init_subclass__(**kwargs)
        if "legendre_transform" in cls.__dict__:
            raise TypeError(
                f"{cls.__qualname__} defines legendre_transform, which a problem does not read: the Hamiltonian of a "
                "LagrangianBase is DualHamiltonian(L), which reads its conjugate_argmax and evaluate_hamiltonian. Give "
                "the closed form as conjugate_argmax, or describe the game as a Hamiltonian (#3092)."
            )

    @property
    def is_hamiltonian(self) -> bool:
        return False

    @property
    def is_lagrangian(self) -> bool:
        return True

    @abstractmethod
    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        alpha: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """Evaluate L(t, x, alpha, m)."""
        ...

    # === The precondition of the numerical Legendre step: one predicate ===

    def _refusal_of_the_numerical_step(self, routine: str) -> TypeError | None:
        """None when this Lagrangian declares ``convex_in_alpha = True``; otherwise the refusal ``routine`` raises.

        The one reader of the declaration: the default bodies of ``conjugate_argmax`` and ``proximal`` read it each
        time they run, and ``DualHamiltonian.__init__`` reads it for a Lagrangian that does not override
        ``conjugate_argmax``. A ``TypeError``, since it concerns the object's declared protocol and not a value."""
        declared = self.convex_in_alpha
        if declared is True:
            return None
        name = type(self).__name__
        ways_in = (
            f"Declare `convex_in_alpha = True` on {name} (or on the instance) if L is convex in alpha, or override "
            f'{routine} with the closed form (docs/user/CONVENTIONS.md, "A Lagrangian\'s numerical Legendre step"; '
            "#3092)."
        )
        if not isinstance(declared, bool):
            kind = type(declared)
            kind_name = kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"
            return TypeError(
                f"{name}.{routine}: convex_in_alpha is {declared!r}, of type {kind_name}, where True or False is read. "
                f"{ways_in}"
            )
        return TypeError(
            f"{name}.{routine}: the numerical Legendre step is a local search over alpha, which can stop at a local "
            f"optimum unless L is convex in alpha, and {name} does not declare convex_in_alpha. {ways_in}"
        )

    # === Numerical search box: one owner for the control_bounds() fallback ===

    def _resolve_search_bounds(self) -> tuple[tuple[float, float], bool]:
        """Return ((a_min, a_max), used_fallback) for the numerical routines: ``control_bounds()`` through
        `search_box`, shared by conjugate_argmax() and proximal() so the two cannot drift apart on either the box or
        the truncation check."""
        return search_box(self.control_bounds())

    def _reject_fallback_truncation(
        self,
        alpha: NDArray,
        used_fallback: bool,
        routine: str,
    ) -> None:
        """Raise if a search over the fallback box ended on the box's edge, where the value is truncated and not
        optimal. The edge of a control set that ``control_bounds()`` declares is an active constraint, and is left
        alone.
        """
        if not used_fallback:
            return
        lo, hi = _FALLBACK_CONTROL_BOUNDS
        # scipy's bounded minimizers stop ~xatol (1e-5) shy of a binding bound;
        # 1e-5 * range gives ~20x margin over that without flagging the interior.
        tol = 1e-5 * (hi - lo)
        alpha_arr = np.atleast_1d(alpha)
        if np.any((alpha_arr <= lo + tol) | (alpha_arr >= hi - tol)):
            raise ValueError(
                f"{type(self).__name__}.{routine}: the numerical search hit the edge of "
                f"the fallback box {_FALLBACK_CONTROL_BOUNDS} at alpha={alpha_arr.tolist()}. "
                "control_bounds() returned None (A = R^d), so this box is a solver "
                "stand-in, not the control set -- the result is truncated, not optimal. "
                "Either override control_bounds() with the real admissible set, or "
                "override conjugate_argmax()/proximal() with the closed form."
            )

    # === Conjugate maximizer: the single owner of the numerical Legendre step ===

    def conjugate_argmax(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """∂H/∂p for H = sup_alpha { -p . alpha - L(t, x, alpha, m) }: minus the maximizer, so the optimal control is
        alpha* = -∂H/∂p.

        **This is the method to override with a closed form.** ``optimal_control`` and ``evaluate_hamiltonian``
        both derive from it. Overriding ``optimal_control`` alone leaves ``evaluate_hamiltonian`` on the numerical
        search.

        This default is a scalar search in 1-D and L-BFGS-B in n-D, both scipy's. It runs only when the class
        declares ``convex_in_alpha = True``, reads one point (a ``p`` of two or more dimensions is refused), and
        raises if the search ends on the edge of the control_bounds() fallback box.
        """
        from scipy.optimize import minimize_scalar

        refusal = self._refusal_of_the_numerical_step("conjugate_argmax")
        if refusal is not None:
            raise refusal
        p_arr = np.atleast_1d(p)
        _refuse_a_batch(self, "conjugate_argmax", "p", p_arr)
        d = len(p_arr)

        bounds, used_fallback = self._resolve_search_bounds()

        if d == 1:
            p_val = float(p_arr.flat[0])

            def neg_objective(a):
                alpha = np.array([a])
                return -(-p_val * a - float(call_handed(self, x=x, alpha=alpha, m=m, t=t)))

            res = minimize_scalar(neg_objective, bounds=bounds, method="bounded")
            _check_minimiser(
                res, f"{type(self).__name__}.conjugate_argmax", "minimize_scalar (bounded)", f"p={p_val!r}"
            )
            argmax = np.array([res.x])
            self._reject_fallback_truncation(argmax, used_fallback, "conjugate_argmax")
            return -argmax

        # nD: scipy.optimize.minimize
        from scipy.optimize import minimize as scipy_minimize

        def neg_objective_nd(alpha):
            return -(-np.dot(p_arr.ravel(), alpha) - float(call_handed(self, x=x, alpha=alpha, m=m, t=t)))

        x0 = np.clip(-p_arr.ravel(), bounds[0], bounds[1])
        res = scipy_minimize(neg_objective_nd, x0, bounds=[bounds] * d, method="L-BFGS-B")
        _check_minimiser(
            res, f"{type(self).__name__}.conjugate_argmax", "minimize (L-BFGS-B)", f"p={p_arr.ravel().tolist()}"
        )
        self._reject_fallback_truncation(res.x, used_fallback, "conjugate_argmax")
        return -res.x

    # === Optimal control (same signature AND same convention as HamiltonianBase) ===

    def optimal_control(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """The optimal control alpha* = -dH/dp, the velocity of an agent at x, as ``HamiltonianBase.optimal_control``:
        minus ``conjugate_argmax``.

        Override ``conjugate_argmax``, not this method: ``evaluate_hamiltonian`` reads that one, so an override
        placed here alone would not reach it.
        """
        return -self.conjugate_argmax(x=x, m=m, p=p, t=t)

    # === On-the-fly H evaluation ===

    def evaluate_hamiltonian(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """H(t, x, p, m) = sup_alpha { -p . alpha - L(t, x, alpha, m) }, evaluated at the maximizer, which is minus
        ``conjugate_argmax``.

        It forms one number, so it refuses a ``p`` of two or more dimensions before it reads ``conjugate_argmax``,
        which a subclass may override with a closed form that reads a batch.
        """
        _refuse_a_batch(self, "evaluate_hamiltonian", "p", np.asarray(p))
        dH_dp = call_handed(self.conjugate_argmax, x=x, m=m, p=p, t=t)
        # L is read at the maximizer alpha* = -dH/dp, so -p.alpha* = +p.dH/dp. An L even in alpha does not show the
        # wrong sign.
        alpha_star = -dH_dp
        p_dot_alpha = float(np.sum(np.atleast_1d(p) * dH_dp))
        return p_dot_alpha - float(call_handed(self, x=x, alpha=alpha_star, m=m, t=t))

    # === ADMM / variational interface ===

    def proximal(
        self,
        tau: float,
        z: np.ndarray,
        *,
        t: float = 0.0,
        x: tuple[Any, ...] | None = None,
        m: float | NDArray | None = None,
    ) -> np.ndarray:
        """Proximal of L: prox_{tau*L}(z) = argmin_alpha { L(alpha) + |alpha-z|^2/(2*tau) }, for an ADMM or a
        Chambolle-Pock solver.

        This default is a numerical search; override it with the closed form. It runs only when the class declares
        ``convex_in_alpha = True``: overriding ``conjugate_argmax`` does not admit it. It reads one point, so a
        ``z`` of two or more dimensions is refused, and it raises if the search ends on the edge of the
        control_bounds() fallback box, as ``conjugate_argmax`` does.

        An ``x`` or an ``m`` that is not given is read as 0. For a separable L neither matters, since V and f do
        not depend on alpha.
        """
        from scipy.optimize import minimize_scalar

        refusal = self._refusal_of_the_numerical_step("proximal")
        if refusal is not None:
            raise refusal
        z_arr = np.atleast_1d(z)
        _refuse_a_batch(self, "proximal", "z", z_arr)
        d = len(z_arr)
        bounds, used_fallback = self._resolve_search_bounds()

        if x is None:
            x = point_tuple(np.zeros(max(d, 1)))
        if m is None:
            m = 0.0

        if d == 1:
            z_val = float(z_arr.flat[0])

            def objective(a):
                alpha = np.array([a])
                return float(call_handed(self, x=x, alpha=alpha, m=m, t=t)) + (a - z_val) ** 2 / (2 * tau)

            res = minimize_scalar(objective, bounds=bounds, method="bounded")
            _check_minimiser(
                res, f"{type(self).__name__}.proximal", "minimize_scalar (bounded)", f"z={z_val!r}, tau={tau!r}"
            )
            prox = np.array([res.x])
            self._reject_fallback_truncation(prox, used_fallback, "proximal")
            return prox

        from scipy.optimize import minimize as scipy_minimize

        def objective_nd(alpha):
            return float(call_handed(self, x=x, alpha=alpha, m=m, t=t)) + np.sum((alpha - z_arr) ** 2) / (2 * tau)

        x0 = np.clip(z_arr, bounds[0], bounds[1])
        res = scipy_minimize(objective_nd, x0, bounds=[bounds] * d, method="L-BFGS-B")
        _check_minimiser(
            res, f"{type(self).__name__}.proximal", "minimize (L-BFGS-B)", f"z={z_arr.tolist()}, tau={tau!r}"
        )
        self._reject_fallback_truncation(res.x, used_fallback, "proximal")
        return res.x

    # === Semi-Lagrangian interface ===

    def control_bounds(self) -> tuple[float, float] | None:
        """The control set A as one interval for every component, (a_min, a_max), or None if A = R^d. The numerical
        searches of ``conjugate_argmax`` and ``proximal`` run over it.
        """
        return None

    # === Legendre transform ===

    def legendre_transform(self) -> HamiltonianBase:
        """The Hamiltonian of this Lagrangian, the one a problem described by it solves (`the_hamiltonian_of`):
        ``DualHamiltonian(self)``, which reads its ``evaluate_hamiltonian`` and ``conjugate_argmax``, the closed form
        where the subclass overrides ``conjugate_argmax`` and otherwise the numerical step, which needs
        ``convex_in_alpha = True``; for a ``SeparableLagrangian``, the ``SeparableHamiltonian`` on its control cost,
        potential and coupling."""
        return the_hamiltonian_of(self)


class SeparableLagrangian(LagrangianBase):
    """Separable Lagrangian: L(t, x, alpha, m) = L_control(alpha) + V(t, x) + f(m), V and f costs.

    V and f enter its Hamiltonian with the opposite sign, as ``MFGOperatorBase`` derives. The control cost gives
    ``optimal_control``, ``evaluate_hamiltonian`` and ``proximal`` in closed form.

    Parameters
    ----------
    control_cost : ControlCostBase
        Control cost specification (Quadratic, L1, Bounded, etc.)
    potential : callable or None
        V(t, x). If None, V = 0.
    coupling : callable or None
        f(m). If None, f = 0.

    A problem described by it solves the ``SeparableHamiltonian`` built on its control cost, potential and coupling,
    and the routes that price a Lagrangian read one the library builds on that Hamiltonian's own objects
    (`derive_the_hamiltonian_and_lagrangian`). No method of this object is read on a problem's route, so a subclass
    is refused at class creation, and a write after construction is refused: subclass ``LagrangianBase`` with
    ``convex_in_alpha = True`` for a Lagrangian of your own, or give this class a control cost.
    """

    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {
        "potential": ("_potential", POTENTIAL_SLOTS),
        "coupling": ("_coupling", DENSITY_SLOTS),
    }

    def __init_subclass__(cls, **kwargs):
        """Refuse every subclass: a problem reads no method of a ``SeparableLagrangian``, only its control cost,
        potential and coupling, so whatever a subclass defines would be a value no route reads."""
        super().__init_subclass__(**kwargs)
        raise TypeError(
            f"{cls.__qualname__} subclasses SeparableLagrangian, whose methods a problem does not read: a problem built "
            "from a SeparableLagrangian solves the SeparableHamiltonian on its control cost, potential and coupling. "
            "Subclass LagrangianBase with convex_in_alpha = True for a Lagrangian of your own, or give "
            'SeparableLagrangian a control cost (docs/user/CONVENTIONS.md, "A Lagrangian\'s numerical Legendre step"; '
            "#3092)."
        )

    def __init__(
        self,
        control_cost: ControlCostBase,
        potential: callable | None = None,
        coupling: callable | None = None,
    ):
        super().__init__()
        self.control_cost = control_cost
        self._potential = potential
        self._coupling = coupling
        if potential is not None:
            _bound_potential(self)
        _bind_density_terms(self, "_coupling")
        self._seal(SeparableLagrangian)

    def __call__(self, t, x, alpha, m):
        """L = L_control(alpha) + V(t, x) + f(m) at one point, V and f costs."""
        L_ctrl = self.control_cost.lagrangian(np.atleast_1d(alpha))
        V = np.asarray(_bound_potential(self)(x=x, t=t)).item() if self._potential is not None else 0.0
        f_m = _read_of_the_density(self, "_coupling", m, _own_rows(m)) if self._coupling is not None else 0.0
        return L_ctrl + V + f_m

    def conjugate_argmax(self, t, x, p, m):
        """dH/dp = -alpha*, the control cost's closed form: minus ``control_cost.optimal_control(p)``."""
        return -self.control_cost.optimal_control(np.atleast_1d(p))

    def optimal_control(self, t, x, p, m):
        """Delegates to control_cost.optimal_control(p). Analytic."""
        return self.control_cost.optimal_control(np.atleast_1d(p))

    def evaluate_hamiltonian(self, t, x, p, m):
        """H = H_control(p) - V(t, x) - f(m). Uses control_cost.evaluate()."""
        p_arr = np.atleast_1d(p)
        H_ctrl = self.control_cost.evaluate(p_arr)
        if not isinstance(H_ctrl, (int, float)):
            H_ctrl = float(H_ctrl.sum()) if p_arr.ndim < 2 else H_ctrl
        V = np.asarray(_bound_potential(self)(x=x, t=t)).item() if self._potential is not None else 0.0
        f_m = _read_of_the_density(self, "_coupling", m, _own_rows(m)) if self._coupling is not None else 0.0
        return H_ctrl - V - f_m

    def proximal(self, tau, z, *, t=0.0, x=None, m=None):
        """Delegates to control_cost.proximal(). V and f don't depend on alpha."""
        return self.control_cost.proximal(tau, np.atleast_1d(z))

    def control_bounds(self):
        """The control set, read from the control cost's ``effective_domain``."""
        return self.control_cost.effective_domain()

    def as_hamiltonian(self) -> SeparableHamiltonian:
        """The ``SeparableHamiltonian`` on this Lagrangian's control cost, potential and coupling, the one a problem
        described by it solves (`the_hamiltonian_of`)."""
        return cast("SeparableHamiltonian", the_hamiltonian_of(self))


def the_hamiltonian_of(lagrangian: LagrangianBase) -> HamiltonianBase:
    """The Hamiltonian of ``lagrangian``, built by the library, the one every route of a problem described by it solves:
    for a ``SeparableLagrangian``, the ``SeparableHamiltonian`` on its control cost, potential and coupling; for any
    other ``LagrangianBase``, ``DualHamiltonian(lagrangian)``. It reads no method of ``lagrangian`` to build it, so
    ``legendre_transform`` and ``as_hamiltonian`` return what it returns."""
    if isinstance(lagrangian, SeparableLagrangian):
        return SeparableHamiltonian(
            control_cost=lagrangian.control_cost,
            potential=lagrangian._potential,
            coupling=lagrangian._coupling,
        )
    return DualHamiltonian(lagrangian)


class DualHamiltonian(HamiltonianBase):
    """
    The Hamiltonian of a Lagrangian, H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }.

    It keeps no search of its own: ``__call__`` reads the Lagrangian's ``evaluate_hamiltonian`` and ``dp`` its
    ``conjugate_argmax``, the one owner of the Legendre step, over the Lagrangian's ``control_bounds()``. It takes a
    ``LagrangianBase``. Where it is built, it refuses one that neither declares ``convex_in_alpha = True`` nor
    overrides ``conjugate_argmax``. An override that hands the call to the default body with ``super()`` is admitted
    there, and an undeclared Lagrangian is then refused at the first default body it reaches.

    A subclass that redefines ``__call__`` alone keeps the ``dp`` and the ``optimal_control`` of its Lagrangian, as
    ``SeparableHamiltonian`` says of its control cost.

    For separable Lagrangians, ``SeparableLagrangian.as_hamiltonian()`` gives the analytic SeparableHamiltonian.

    Parameters
    ----------
    lagrangian : LagrangianBase
        The Lagrangian to transform

    See Also
    --------
    DualLagrangian : Lagrangian created from Hamiltonian via Legendre transform
    LagrangianBase.legendre_transform : Symmetric operation (L → H)
    """

    # The owner's numerical step reads one point and refuses a batch, which a problem does not compare.
    reads_a_batch = False

    def __init__(self, lagrangian: LagrangianBase):
        super().__init__()
        if not isinstance(lagrangian, LagrangianBase):
            raise TypeError(
                f"DualHamiltonian takes a LagrangianBase, and was handed a {type(lagrangian).__name__}: subclass "
                "LagrangianBase, or give a SeparableLagrangian a control cost (#3092)."
            )
        if type(lagrangian).conjugate_argmax is LagrangianBase.conjugate_argmax:
            refusal = lagrangian._refusal_of_the_numerical_step("conjugate_argmax")
            if refusal is not None:
                raise refusal
        self.lagrangian = lagrangian
        self._seal(DualHamiltonian)

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }, the Lagrangian's ``evaluate_hamiltonian``."""
        return self.lagrangian.evaluate_hamiltonian(t=t, x=x, p=p, m=m)

    def dp(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        Compute ∂H/∂p = -α*, the Lagrangian's ``conjugate_argmax``.

        By the envelope theorem applied to H = sup_α { -p·α - L }, ∂H/∂p is the NEGATIVE
        of the maximiser, so ``optimal_control`` (= -dp on ``HamiltonianBase``) returns α*.
        """
        return self.lagrangian.conjugate_argmax(t=t, x=x, p=p, m=m)


class DualLagrangian(LagrangianBase):
    """
    The Lagrangian of a Hamiltonian, L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }, computed numerically at each
    read.

    The supremum is taken over ``p_bounds`` in each component. Where the maximising p lies outside them, the value is
    too small, and nothing says so. In 1-D the search is over a grid of ``n_search`` points, so the value is at most
    the supremum. In n-D it is a local search, L-BFGS-B, which gives the supremum over the box only where H is convex
    in p.

    Parameters
    ----------
    hamiltonian : HamiltonianBase
        The Hamiltonian to inverse-transform
    p_bounds : tuple[float, float]
        Bounds on each component of p
    n_search : int
        Points of the grid that a 1-D read searches

    See Also
    --------
    DualHamiltonian : Hamiltonian created from Lagrangian via Legendre transform
    HamiltonianBase.legendre_transform : Symmetric operation (H → L)
    """

    # A supremum over p of functions affine in alpha, so convex in alpha: its numerical Legendre step is admitted. Its
    # n-D search over p is the true supremum only where H is convex in p (#1644).
    convex_in_alpha = True

    def __init__(
        self,
        hamiltonian: HamiltonianBase,
        p_bounds: tuple[float, float] = (-10.0, 10.0),
        n_search: int = 100,
    ):
        super().__init__()
        refuse_overridden(hamiltonian, HAMILTONIAN_SLOTS.order, role="hamiltonian")
        self.hamiltonian = hamiltonian
        self.p_bounds = p_bounds
        self.n_search = n_search

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        alpha: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        Compute L via inverse Legendre transform.

        L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }
        """
        d = alpha.shape[0] if alpha.ndim > 0 else 1
        alpha_flat = np.atleast_1d(alpha)

        # For 1D, use simple grid search
        if d == 1:
            p_grid = np.linspace(self.p_bounds[0], self.p_bounds[1], self.n_search)
            values = np.array(
                [
                    -float(p) * float(alpha_flat[0])
                    - float(call_handed(self.hamiltonian, x=x, m=m, p=np.array([p]), t=t))
                    for p in p_grid
                ]
            )

            return float(np.max(values))

        # For higher dimensions, use scipy if available
        try:
            from scipy.optimize import minimize as scipy_minimize

            def neg_objective(p):
                return -(-np.dot(p, alpha_flat) - float(call_handed(self.hamiltonian, x=x, m=m, p=p, t=t)))

            x0 = np.clip(-alpha_flat, self.p_bounds[0], self.p_bounds[1])
            bounds = [self.p_bounds] * d
            result = scipy_minimize(neg_objective, x0, bounds=bounds, method="L-BFGS-B")
            _check_minimiser(
                result, f"{type(self).__name__}.__call__", "minimize (L-BFGS-B)", f"alpha={alpha_flat.tolist()}"
            )
            return float(-result.fun)

        except ImportError:
            from itertools import product

            p_1d = np.linspace(self.p_bounds[0], self.p_bounds[1], 20)
            best_val = -np.inf

            for p_tuple in product(p_1d, repeat=d):
                p = np.array(p_tuple)
                val = -np.dot(p, alpha_flat) - float(call_handed(self.hamiltonian, x=x, m=m, p=p, t=t))
                best_val = max(best_val, val)

            return float(best_val)

    def d_alpha(
        self,
        t: float,
        x: tuple[Any, ...],
        alpha: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        Compute ∂L/∂α = -p*.

        The mirror of ``DualHamiltonian.dp``: under L = sup_p { -p·α - H }, ∂L/∂α is the
        negative of the maximising momentum.
        """
        return self._find_optimal_p(x, alpha, m, t)

    def dm(
        self,
        t: float,
        x: tuple[Any, ...],
        alpha: NDArray,
        m: float | NDArray,
    ) -> float:
        """∂L/∂m at one point, by central differences. An array ``m`` is read at its mean."""
        eps = self.finite_diff_eps
        m_scalar = float(m) if np.isscalar(m) else float(np.mean(m))

        L_plus = call_handed(self, x=x, alpha=alpha, m=m_scalar + eps, t=t)
        L_minus = call_handed(self, x=x, alpha=alpha, m=m_scalar - eps, t=t)

        return float(_central_difference(L_plus, L_minus, eps))

    def _find_optimal_p(
        self,
        x: tuple[Any, ...],
        alpha: NDArray,
        m: float | NDArray,
        t: float,
    ) -> NDArray:
        """Return ∂L/∂α for L = sup_p { -p·α - H }, i.e. MINUS the maximising p."""
        d = alpha.shape[0] if alpha.ndim > 0 else 1
        alpha_flat = np.atleast_1d(alpha)

        if d == 1:
            p_grid = np.linspace(self.p_bounds[0], self.p_bounds[1], self.n_search)
            values = np.array(
                [
                    -float(p) * float(alpha_flat[0])
                    - float(call_handed(self.hamiltonian, x=x, m=m, p=np.array([p]), t=t))
                    for p in p_grid
                ]
            )
            best_idx = np.argmax(values)
            # The maximiser of a NaN value is undefined, so the argmax is NaN with it rather than a grid point.
            return -np.array([p_grid[best_idx] if np.isfinite(values[best_idx]) else np.nan])

        # Higher dimensions: scipy or grid
        try:
            from scipy.optimize import minimize as scipy_minimize

            def neg_objective(p):
                return -(-np.dot(p, alpha_flat) - float(call_handed(self.hamiltonian, x=x, m=m, p=p, t=t)))

            x0 = np.clip(-alpha_flat, self.p_bounds[0], self.p_bounds[1])
            bounds = [self.p_bounds] * d
            result = scipy_minimize(neg_objective, x0, bounds=bounds, method="L-BFGS-B")
            _check_minimiser(
                result, f"{type(self).__name__}._find_optimal_p", "minimize (L-BFGS-B)", f"alpha={alpha_flat.tolist()}"
            )
            return -result.x

        except ImportError:
            from itertools import product

            p_1d = np.linspace(self.p_bounds[0], self.p_bounds[1], 20)
            best_val = -np.inf
            best_p = np.zeros(d)

            for p_tuple in product(p_1d, repeat=d):
                p = np.array(p_tuple)
                val = -np.dot(p, alpha_flat) - float(call_handed(self.hamiltonian, x=x, m=m, p=p, t=t))
                if val > best_val:
                    best_val = val
                    best_p = p

            return -best_p


# ============================================================================
# Concrete Implementations
# ============================================================================


def _with_its_cost_regularized(hamiltonian: Any, epsilon: float, method: str) -> Any:
    """A copy of ``hamiltonian`` whose control cost is ``control_cost.regularize(epsilon, method)``, or ``hamiltonian``
    itself where the cost returns itself, being smooth from the start.

    The cost decides what is regularized, so a second call is at the new ``epsilon`` on the original cost. Everything
    else is copied: the class, its own terms, ``population_index``. A subclass that keeps something it computed from
    its cost keeps the old value, and overrides ``regularize`` to compute it again.
    """
    cost = hamiltonian.control_cost.regularize(epsilon, method)
    if cost is hamiltonian.control_cost:
        return hamiltonian
    regularized = copy.copy(hamiltonian)
    object.__setattr__(regularized, "control_cost", cost)
    return regularized


class SeparableHamiltonian(HamiltonianBase):
    """
    Separable Hamiltonian: H(t, x, p, m) = H_control(p) - V(t, x) - f(m).

    Its terms:
    - H_control(p): Control cost (from ControlCostBase)
    - V(t, x): Potential
    - f(m): Density coupling term

    A subclass that redefines ``__call__`` alone keeps the ``dp`` and the ``optimal_control`` of its control cost, which
    the solvers read beside ``__call__``. Construction refuses it where they disagree at a probe, and only there: a cap
    on H that binds beyond the probes' momenta, such as |p| > 2 in 1-D, is accepted and gives a wrong density.

    Sign convention
    --------------------------------
    ``V`` and ``f`` are costs the agent pays, so they enter ``H`` with a minus sign and the HJB equation reads
    ``-d_t u + H_control(p) - D Δu = V + f + S``, with ``D = σ²/2`` and ``S`` a source. A positive ``V`` raises ``u``
    and repels.

    - **Attractive** potential at ``x_c``: ``V(t, x) = +0.5 * C * (x - x_c)**2``
      (bowl, minimum at ``x_c``).
    - **Repulsive** potential at ``x_c``: ``V(t, x) = -0.5 * C * (x - x_c)**2``.
    - **Congestion**: an ``f`` increasing in ``m``, e.g. ``f(m) = m``.

    ``MFGProblem(source_term_hjb=...)`` has the same sign: it enters the right-hand side as a
    cost, so a positive source repels too.

    Parameters
    ----------
    control_cost : ControlCostBase
        Control cost specification (quadratic, L1, bounded, etc.)
    potential : callable | None
        Potential V(t, x), a cost, its arguments named ``t`` and ``x``. If None, V = 0.
    coupling : callable | None
        Density coupling f(m), a cost. If None, f = 0.
    coupling_dm : callable | None
        Its derivative df/dm. If None, ``dm`` takes finite differences.

    Examples
    --------
    Standard MFG with quadratic control, no potential, m² congestion:

    >>> H = SeparableHamiltonian(
    ...     control_cost=QuadraticControlCost(control_cost=1.0),
    ...     coupling=lambda m: m**2,
    ...     coupling_dm=lambda m: 2*m,  # Analytic df/dm
    ... )
    >>> H(x=(0.5,), m=0.3, p=np.array([1.0]), t=0.0)

    With potential field:

    >>> def potential(t, x):
    ...     return np.sin(2 * np.pi * x[0])  # Periodic potential
    >>>
    >>> H = SeparableHamiltonian(
    ...     control_cost=QuadraticControlCost(),
    ...     potential=potential,
    ... )
    """

    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {
        "potential": ("_potential", POTENTIAL_SLOTS),
        "coupling": ("_coupling", DENSITY_SLOTS),
    }

    def __init__(
        self,
        control_cost: ControlCostBase,
        potential: callable | None = None,
        coupling: callable | None = None,
        coupling_dm: callable | None = None,
        population_index: int = 0,
    ):
        super().__init__(population_index=population_index)
        self.control_cost = control_cost
        self._potential = potential
        self._coupling = coupling
        self._coupling_dm = coupling_dm
        if potential is not None:
            _bound_potential(self)
        _bind_density_terms(self, "_coupling", "_coupling_dm")
        self._seal(SeparableHamiltonian)

    def _hold_a_composed_potential(self, potential: Any) -> None:
        """Write ``potential`` as this Hamiltonian's potential, past the write refusal: the one writer, for a problem's
        soft wall composed into a copy of the Hamiltonian it was given (`derive_the_hamiltonian_and_lagrangian`)."""
        object.__setattr__(self, "_potential", potential)

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        Evaluate H = H_control(p) - V(t, x) - f(m).

        Supports both single-point and batch inputs. For batch: p.shape = (N, d), returns shape (N,). For
        single-point: p.shape = (d,), returns float.
        """
        return self._value(t, x, p, m, _own_rows(m))

    def _value(self, t: float, x: tuple[Any, ...], p: NDArray, m: float | NDArray, rows: NDArray) -> float | NDArray:
        """``__call__``'s body, its coupling reading every population's density ``rows`` beside the own ``m``: the own
        row from ``__call__``, a door's stack from :meth:`evaluate_H`."""
        p_arr = np.atleast_1d(p)
        is_batch = p_arr.ndim == 2

        H_control = self.control_cost.evaluate(p_arr)
        if not is_batch and isinstance(H_control, np.ndarray):
            H_control = float(H_control.sum())

        # Potential term
        if self._potential is not None:
            V = _read_of_the_potential(self, "_potential", x, t)
            V = np.broadcast_to(V, (p_arr.shape[0],)) if is_batch else V.item()
        else:
            V = np.zeros(p_arr.shape[0]) if is_batch else 0.0

        # Coupling term
        if self._coupling is not None:
            if is_batch:
                f_m = _read_of_the_density(self, "_coupling", m, rows, p_arr.shape[0])
            else:
                f_m = _read_of_the_density(self, "_coupling", m, rows)
        else:
            f_m = np.zeros(p_arr.shape[0]) if is_batch else 0.0

        return H_control - V - f_m

    def evaluate_H(self, state: HEvalState) -> NDArray:
        """The residual door's primitive: on `_takes_the_rows_path`, the library body with the coupling reading the
        state's rows; otherwise ``__call__`` with ``state.m``."""
        if not _takes_the_rows_path(self, state):
            return super().evaluate_H(state)
        return np.asarray(self._value(state.t, _state_x(state), state.p, state.m, state.cross_density), dtype=float)

    def dp(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        ∂H/∂p = ``control_cost.dp(p)``: for a separable H it depends on p alone.
        """
        return self.control_cost.dp(np.atleast_1d(p))

    def dm(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        Compute ∂H/∂m = -df/dm (only the coupling term depends on m, and it enters H as -f).

        Supports both single-point and batch inputs. For batch: p.shape = (N, d), returns shape (N,). For
        single-point: p.shape = (d,), returns float.
        """
        p_arr = np.asarray(p)
        is_batch = p_arr.ndim == 2

        if self._coupling_dm is not None:
            if is_batch:
                result = _read_of_the_density(self, "_coupling_dm", m, _own_rows(m), p_arr.shape[0])
                return -result
            return -_read_of_the_density(self, "_coupling_dm", m, _own_rows(m))

        if self._coupling is None:
            if is_batch:
                return np.zeros(p_arr.shape[0])
            return 0.0

        # Finite difference fallback (with batch dispatch)
        if is_batch:
            m_points = _density_at_points(m, p_arr.shape[0], f"{type(self).__name__}.dm")
            return np.array(
                [self._finite_diff_dm(point_at(x, i), m_points[i], p_arr[i], t) for i in range(p_arr.shape[0])]
            )
        return self._finite_diff_dm(x, m, p, t)

    def dx(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """∂H/∂x = -∇V(t, x) at one point, by central differences of the potential, and zero where there is none: V is
        the only term that depends on x. It does not read a batch.
        """
        if self._potential is None:
            return np.zeros(len(x))

        # FD on V(t, x)
        eps = self.finite_diff_eps
        d = len(x)
        grad = np.zeros(d)
        for i in range(d):
            x_plus = (*x[:i], x[i] + eps, *x[i + 1 :])
            x_minus = (*x[:i], x[i] - eps, *x[i + 1 :])
            grad[i] = _central_difference(
                np.asarray(_bound_potential(self)(x=x_plus, t=t)).item(),
                np.asarray(_bound_potential(self)(x=x_minus, t=t)).item(),
                eps,
            )
        return -grad

    def optimal_control(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        ``control_cost.optimal_control(p)``: for a separable H it depends on p alone.
        """
        return self.control_cost.optimal_control(np.atleast_1d(p))

    def is_smooth(self) -> bool:
        """Delegates to control cost component."""
        return self.control_cost.is_smooth()

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> SeparableHamiltonian:
        """A copy of this Hamiltonian with its control cost regularized (`_with_its_cost_regularized`)."""
        regularized = _with_its_cost_regularized(self, epsilon, method)
        if regularized is not self:
            regularized._seal(SeparableHamiltonian)
        return regularized


class CongestionHamiltonian(HamiltonianBase):
    """
    Non-separable Hamiltonian whose control cost depends on the density:

    H(t, x, p, m) = H_control(p) / c(m) - V(t, x) - f(m)

    which is |p|^2 / (2*lambda*c(m)) - V(t, x) - f(m) for a ``QuadraticControlCost``. A larger congestion factor c(m)
    makes movement costlier. V and f are costs, as in ``SeparableHamiltonian``. As there, a subclass that redefines
    ``__call__`` alone keeps the ``dp`` and the ``optimal_control`` of its control cost.

    Congestion as Gomes, Pimentel and Voskanyan state it (*Regularity Theory for Mean-Field Game Systems*, p. 116), H
    = (m^alpha / gamma) * (|p| / m^alpha)^gamma with 1 <= gamma < 2 and 0 < alpha < 1, is this family at gamma = 2:
    ``congestion_factor=lambda m: m**alpha`` with a control cost of 1 gives |p|^2 / (2 m^alpha). gamma = 2 sits
    outside the hypotheses of the section cited.

    Parameters
    ----------
    control_cost : ControlCostBase
        The control cost, which gives H_control
    congestion_factor : callable
        c(m) -> float or ndarray. It must be positive at every density of the solve: H is concave in p where
        c(m) < 0. A problem does not check it; HJB-FDM's upwind scheme does, at the densities 0.5 and 1. Example:
        ``lambda m: 1 + gamma * domain_volume * m``
    congestion_factor_dm : callable or None
        c'(m) -> float or ndarray. If None, ``dm`` takes finite differences of H.
    potential : callable or None
        V(t, x) -> float. Spatial potential term.
    coupling : callable or None
        f(m) -> float or ndarray. Additive density coupling term.
    coupling_dm : callable or None
        f'(m) -> float or ndarray. Give it with ``congestion_factor_dm`` where there is a coupling: ``dm`` reads one
                 that is missing there as 0, and a problem refuses the Hamiltonian for it.

    Examples
    --------
    Movement costlier where the crowd is denser:

    >>> gamma, domain_volume = 1.0, 1.0
    >>> H = CongestionHamiltonian(
    ...     control_cost=QuadraticControlCost(control_cost=1.0),
    ...     congestion_factor=lambda m: 1 + gamma * domain_volume * m,
    ...     congestion_factor_dm=lambda m: gamma * domain_volume,
    ... )
    """

    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {
        "congestion_factor": ("_congestion_factor", DENSITY_SLOTS),
        "potential": ("_potential", POTENTIAL_SLOTS),
        "coupling": ("_coupling", DENSITY_SLOTS),
    }

    def __init__(
        self,
        control_cost: ControlCostBase,
        congestion_factor: callable,
        congestion_factor_dm: callable | None = None,
        potential: callable | None = None,
        coupling: callable | None = None,
        coupling_dm: callable | None = None,
        population_index: int = 0,
    ):
        super().__init__(population_index=population_index)
        self.control_cost = control_cost
        self._congestion_factor = congestion_factor
        self._congestion_factor_dm = congestion_factor_dm
        _bind_density_terms(self, "_congestion_factor", "_congestion_factor_dm")
        self._potential = potential
        self._coupling = coupling
        self._coupling_dm = coupling_dm
        if potential is not None:
            _bound_potential(self)
        _bind_density_terms(self, "_coupling", "_coupling_dm")

    def __call__(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        Evaluate H = H_control(p) / c(m) - V(t, x) - f(m).

        Supports both single-point and batch inputs. For batch: p.shape = (N, d), returns shape (N,). For
        single-point: p.shape = (d,), returns float.
        """
        return self._value(t, x, p, m, _own_rows(m))

    def _value(self, t: float, x: tuple[Any, ...], p: NDArray, m: float | NDArray, rows: NDArray) -> float | NDArray:
        """``__call__``'s body, its congestion factor and coupling reading every population's density ``rows`` beside
        the own ``m``: the own row from ``__call__``, a door's stack from :meth:`evaluate_H`."""
        p_arr = np.atleast_1d(p)
        is_batch = p_arr.ndim == 2

        # Kinetic term: H_control(p) / c(m)
        H_kinetic = self.control_cost.evaluate(p_arr)
        if not is_batch and isinstance(H_kinetic, np.ndarray):
            H_kinetic = float(H_kinetic.sum())

        # Congestion factor c(m)
        if is_batch:
            c_m = _read_of_the_density(self, "_congestion_factor", m, rows, p_arr.shape[0])
        else:
            c_m = _read_of_the_density(self, "_congestion_factor", m, rows)

        H_kinetic = H_kinetic / c_m

        # Potential term V(t, x)
        if self._potential is not None:
            V = _read_of_the_potential(self, "_potential", x, t)
            V = np.broadcast_to(V, (p_arr.shape[0],)) if is_batch else V.item()
        else:
            V = np.zeros(p_arr.shape[0]) if is_batch else 0.0

        # Coupling term f(m)
        if self._coupling is not None:
            if is_batch:
                f_m = _read_of_the_density(self, "_coupling", m, rows, p_arr.shape[0])
            else:
                f_m = _read_of_the_density(self, "_coupling", m, rows)
        else:
            f_m = np.zeros(p_arr.shape[0]) if is_batch else 0.0

        return H_kinetic - V - f_m

    def dp(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        dH/dp = ``control_cost.dp(p) / c(m)``, of shape (d,) at one point and (N, d) on a batch.
        """
        return self._dp(p, m, _own_rows(m))

    def _dp(self, p: NDArray, m: float | NDArray, rows: NDArray) -> NDArray:
        """``dp``'s body, its congestion factor reading every population's density ``rows`` beside the own ``m``."""
        p_arr = np.atleast_1d(p)
        is_batch = p_arr.ndim == 2

        # Congestion factor c(m)
        if is_batch:
            c_m = _read_of_the_density(self, "_congestion_factor", m, rows, p_arr.shape[0])
        else:
            c_m = _read_of_the_density(self, "_congestion_factor", m, rows)

        # Its return is checked before the division broadcasts it
        base_dp = checked_control(
            self.control_cost.dp(p_arr),
            p_arr,
            reader="CongestionHamiltonian._dp",
            source=self.control_cost,
            m=m,
            method="dp",
        )
        if is_batch:
            return base_dp / c_m[:, np.newaxis]
        return base_dp / c_m

    def evaluate_H(self, state: HEvalState) -> NDArray:
        """The residual door's primitive: on `_takes_the_rows_path`, the library body with the terms reading the state's
        rows; otherwise ``__call__`` with ``state.m``."""
        if not _takes_the_rows_path(self, state):
            return super().evaluate_H(state)
        return np.asarray(self._value(state.t, _state_x(state), state.p, state.m, state.cross_density), dtype=float)

    def evaluate_dp(self, state: HEvalState) -> NDArray:
        """The Jacobian door's primitive: on `_takes_the_rows_path`, the library body with the congestion factor reading
        the state's rows; otherwise ``dp`` with ``state.m``."""
        if not _takes_the_rows_path(self, state):
            return super().evaluate_dp(state)
        return np.asarray(self._dp(state.p, state.m, state.cross_density), dtype=float)

    def evaluate_optimal_control(self, state: HEvalState) -> NDArray:
        """The FP velocity door's primitive: on `_takes_the_rows_path`, the library body's ``-dp`` with the congestion
        factor reading the state's rows; otherwise ``optimal_control`` with ``state.m``."""
        if not _takes_the_rows_path(self, state):
            return super().evaluate_optimal_control(state)
        return -np.asarray(self._dp(state.p, state.m, state.cross_density), dtype=float)

    def dm(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> float | NDArray:
        """
        dH/dm = -c'(m) * H_control(p) / c(m)^2 - f'(m), or finite differences of H where ``congestion_factor_dm`` is
        None.
        """
        p_arr = np.asarray(p)
        is_batch = p_arr.ndim == 2

        # Kinetic contribution, where congestion_factor_dm is given
        if self._congestion_factor_dm is not None:
            H_kin = self.control_cost.evaluate(p_arr)
            if not is_batch and isinstance(H_kin, np.ndarray):
                H_kin = float(H_kin.sum())

            if is_batch:
                c_m = _read_of_the_density(self, "_congestion_factor", m, _own_rows(m), p_arr.shape[0])
                c_dm = _read_of_the_density(self, "_congestion_factor_dm", m, _own_rows(m), p_arr.shape[0])

                kinetic_dm = -c_dm * H_kin / c_m**2
            else:
                c_m = _read_of_the_density(self, "_congestion_factor", m, _own_rows(m))
                c_dm = _read_of_the_density(self, "_congestion_factor_dm", m, _own_rows(m))
                kinetic_dm = -c_dm * H_kin / c_m**2

            # Coupling contribution f'(m)
            if self._coupling_dm is not None:
                if is_batch:
                    coupling_dm_val = _read_of_the_density(self, "_coupling_dm", m, _own_rows(m), p_arr.shape[0])
                else:
                    coupling_dm_val = _read_of_the_density(self, "_coupling_dm", m, _own_rows(m))
            else:
                coupling_dm_val = np.zeros(p_arr.shape[0]) if is_batch else 0.0

            result = kinetic_dm - coupling_dm_val
            if not is_batch:
                return float(result)
            return result

        # Fallback to finite differences
        if is_batch:
            m_points = _density_at_points(m, p_arr.shape[0], f"{type(self).__name__}.dm")
            return np.array(
                [self._finite_diff_dm(point_at(x, i), m_points[i], p_arr[i], t) for i in range(p_arr.shape[0])]
            )
        return self._finite_diff_dm(x, m, p, t)

    def optimal_control(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        The optimal control alpha* = -dH/dp, which depends on the density through c(m).
        """
        return -self.dp(x=x, m=m, p=p, t=t)

    def is_smooth(self) -> bool:
        """Delegates to control cost component."""
        return self.control_cost.is_smooth()

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> CongestionHamiltonian:
        """A copy of this Hamiltonian with its control cost regularized (`_with_its_cost_regularized`)."""
        return _with_its_cost_regularized(self, epsilon, method)


class QuadraticMFGHamiltonian(SeparableHamiltonian):
    """
    Quadratic Hamiltonian with a quadratic coupling: H = ½c|p|² - V(t, x) - m².

    - Quadratic control cost: H_control = ½c|p|²
    - Optional potential: V(t, x)
    - Quadratic density coupling (congestion, a cost): f(m) = m²

    Parameters
    ----------
    coupling_coefficient : float
        Coefficient c > 0 in ½c|p|² (default: 1.0). The control cost is λ = 1/c; c ≤ 0 describes no quadratic control
        cost and is refused.
    potential : Callable | None
        Potential V(t, x) (default: None, meaning V=0)

    Notes
    -----
    ∂H/∂m = -2m, and the optimal control is α* = -c·p.
    """

    def __init__(
        self,
        coupling_coefficient: float = 1.0,
        potential: callable | None = None,
    ):
        if not np.all(np.isfinite(np.asarray(coupling_coefficient, dtype=float))):
            raise ValueError(
                f"QuadraticMFGHamiltonian: coupling_coefficient must be finite, got {coupling_coefficient} (#2974)"
            )
        if not coupling_coefficient > 0:
            # c = 0 is no control cost, and c < 0 makes ½c|p|² concave in p.
            raise ValueError(
                f"QuadraticMFGHamiltonian: coupling_coefficient must be positive, got {coupling_coefficient}: c in "
                f"½c|p|² is 1/λ, the control cost's reciprocal, and no control cost has c ≤ 0 (#2980)"
            )
        super().__init__(
            control_cost=QuadraticControlCost(
                control_cost=1.0 / coupling_coefficient,
            ),
            potential=potential,
            coupling=lambda m: m**2,
            coupling_dm=lambda m: 2 * m,
        )
        self.coupling_coefficient = coupling_coefficient
        self._seal(QuadraticMFGHamiltonian)


# ============================================================================
# Factory and Utilities
# ============================================================================


def create_hamiltonian(
    hamiltonian_type: str = "quadratic",
    **kwargs,
) -> HamiltonianBase:
    """
    A Hamiltonian by the name of its type.

    Parameters
    ----------
    hamiltonian_type : str
        One of: "quadratic", "l1", "bounded", "default", "separable"
    **kwargs
        What the type reads. A keyword it does not read is ignored, and nothing says so.

        - "quadratic" and "l1": ``control_cost``, the weight lambda
        - "bounded": ``control_cost``, the weight lambda, and ``max_control``
        - "default", a ``QuadraticMFGHamiltonian``: ``coupling_coefficient`` and ``potential``
        - "separable": ``control_cost``, a ``ControlCostBase``, ``potential``, ``coupling`` and ``coupling_dm``

    Returns
    -------
    HamiltonianBase
        The created Hamiltonian

    Examples
    --------
    >>> H = create_hamiltonian("quadratic", control_cost=2.0)
    >>> H = create_hamiltonian("default", coupling_coefficient=0.5)
    """
    if hamiltonian_type == "quadratic":
        control_cost = kwargs.get("control_cost", 1.0)
        return SeparableHamiltonian(
            control_cost=QuadraticControlCost(control_cost=control_cost),
        )

    elif hamiltonian_type == "l1":
        control_cost = kwargs.get("control_cost", 1.0)
        return SeparableHamiltonian(
            control_cost=L1ControlCost(control_cost=control_cost),
        )

    elif hamiltonian_type == "bounded":
        control_cost = kwargs.get("control_cost", 1.0)
        max_control = kwargs.get("max_control", 1.0)
        return SeparableHamiltonian(
            control_cost=BoundedControlCost(control_cost=control_cost, max_control=max_control),
        )

    elif hamiltonian_type == "default":
        coupling_coefficient = kwargs.get("coupling_coefficient", 1.0)
        potential = kwargs.get("potential")
        return QuadraticMFGHamiltonian(
            coupling_coefficient=coupling_coefficient,
            potential=potential,
        )

    elif hamiltonian_type == "separable":
        control_cost = kwargs.get(
            "control_cost",
            QuadraticControlCost(),
        )
        potential = kwargs.get("potential")
        coupling = kwargs.get("coupling")
        coupling_dm = kwargs.get("coupling_dm")
        return SeparableHamiltonian(
            control_cost=control_cost,
            potential=potential,
            coupling=coupling,
            coupling_dm=coupling_dm,
        )

    else:
        raise ValueError(
            f"Unknown hamiltonian_type: {hamiltonian_type}. Valid types: quadratic, l1, bounded, default, separable"
        )


#: The doors the solvers read, each with the method it must agree with and a reader that hands it each form, at one
#: point and on a batch. None means the door is not compared in that form. The control door has other readers than the
#: one named: the FVM, particle, FEM and meshless Galerkin FP solvers. No solver reads the ``dH_dm`` door or
#: ``evaluate``.
_DOORS = (
    (
        "evaluate_H",
        "__call__",
        "HJB-SL's `_sl_value_update` reads it at one point",
        "The HJB batch paths read it on a batch",
    ),
    (
        "evaluate_dp",
        "dp",
        "HJB-SL's `_sl_value_update` reads it at one point",
        "The HJB batch paths read it on a batch",
    ),
    ("evaluate_optimal_control", "optimal_control", None, "`compute_fp_velocity_field` reads it on a batch"),
)

#: The order a batch's rows take the consistency check's six probes in, as indices into `_consistency_probes`' order (m
#: = 0.5 with the p scales 0, 0.4157 and -1.3691, then m = 1 with the same three): p runs a, b, c, b, c, a. Row i of
#: batch j reads probe ``_BATCH_PROBE_ORDER[(i + j) % 6]``, so every (node, probe) pair falls in exactly one batch, and
#: two nodes read different p in at least one batch. In the probes' own order, nodes 3 apart would read the same p in
#: every batch. It must be a permutation of 0 to 5, or some probe reaches no batch; nothing checks that.
_BATCH_PROBE_ORDER = (0, 1, 2, 4, 5, 3)


def refuse_a_hamiltonian_whose_reads_disagree(
    hamiltonian: HamiltonianBase, grid: NDArray, times: Sequence[float] = (0.0,), unwalled: Any = None
) -> None:
    """Refuse a Hamiltonian whose doors read another Hamiltonian than its methods.

    The solvers read the doors in the forms `_DOORS` names with their readers: HJB-SL's `_sl_value_update` hands
    ``evaluate_H`` and ``evaluate_dp`` one point, the HJB batch paths hand them a batch, and
    `compute_fp_velocity_field` hands ``evaluate_optimal_control`` a batch. A problem compares each door with its
    method, ``__call__``, ``dp`` and ``optimal_control``, read at each row alone as the consistency check reads it, at
    each of ``times``, in the forms its readers hand it:

    - the rows: x the consistency check's probe nodes of ``grid`` (`_probe_nodes`), with the node where the soft
      wall is largest when ``unwalled``, the Hamiltonian before the wall was composed, is given; (m, p) the check's
      six probes (`_consistency_probes`). Row i of batch j reads probe ``_BATCH_PROBE_ORDER[(i + j) % 6]``, so
      every (node, probe) pair falls in exactly one batch, and two nodes read different p in at least one batch.
      With more than six rows, two nodes whose indices differ by 6 read the same probe in every batch. A row at
      which the method cannot be read is left out, so a batch holds every probe node, three or more on every grid
      but a one-dimensional grid of two nodes, which gives two, less the rows left out. A batch left with fewer
      than two rows is not handed, so no batch of one is, and its readable pairs are not compared on a batch. Rows
      left out can also leave two nodes together only in batches where they read the same p;
    - a batch: each row of the door's read against the method at that row;
    - a point, for the value and dp doors: the door read alone at each row, ``p`` of shape ``(d,)`` and ``m`` a
      number, against the method there.

    A Hamiltonian written for one point gives a wrong solve on a batch path, and not always an error:
    ``0.5*p[0]**2`` reads node 0's momentum at every node, and Newton can converge to that wrong equation. A door
    overridden to read another Hamiltonian than its method makes the solvers read two.

    Every read goes through the checks' one reader, `_read_source`, and a return the owner of its shape refuses is
    refused. A disagreement is refused (`_refuse_unless_equal`). ``evaluate_H`` and ``__call__`` are one function,
    so nothing beyond roundoff is allowed between them. ``dp`` and the control may be finite differences of H, as
    ``HamiltonianBase``'s are, and then carry H's roundoff divided by the step. So their doors are compared above
    the consistency check's noise floor, row by row: ``_WITNESS_NOISE_SAFETY * eps * max(1, |H| at the row) /
    finite_diff_eps``, about 2.2e-6 at |H| ~ 1 and the default step, so a large H at one row loosens no other row.
    At a row, a door that differs from its method by less than that is not seen.

    A door that raises where its method reads is refused, naming the reader that hands it that form, except on a
    batch when the Hamiltonian declares ``reads_a_batch`` False: that is the declaration holding, and the batch
    paths will raise on it at solve time, so a batch read that raised is skipped. A batch read that returns a row
    disagreeing with its method is refused whatever the flag says, since no solver reads it. So is a refusal of a
    callable it holds (`CallableRefusedError`), which reaches the caller as raised, except a `SourceShapeError`:
    the clauses here that take it raise a ``ValueError`` holding it, or at the largest wall node leave it to
    `validate_composed_wall`.

    Rows at which the method cannot be read are warned about once per door; the consistency check reports the
    method. On a network geometry its caller does not call it: no grid probe applies there (`_has_a_grid_probe`).
    """
    import warnings

    from mfgarchon.utils.validation.functions import (
        _FD_STEP,
        _WITNESS_NOISE_SAFETY,
        SourceEvaluationError,
        SourceShapeError,
        _consistency_probes,
        _largest_wall_node,
        _probe_nodes,
        _read_source,
    )

    nodes = np.asarray(grid, dtype=float).reshape(np.shape(grid)[0], -1)
    probes = list(_consistency_probes(nodes.shape[1]))
    name = type(hamiltonian).__name__
    reader = "refuse_a_hamiltonian_whose_reads_disagree"
    guidance = (
        "A door the library ships reads its method on the batch: write the method to act row-wise, x a tuple with one "
        "entry per coordinate, p of shape (N, d) and m of shape (N,), such as 0.5*np.sum(p**2, axis=-1), reading x[0] as "
        "the coordinate. A door you override must return what its method returns at each row (#2875, #2901)."
    )
    unread: dict[str, list[str]] = {}
    # A Hamiltonian that never ran `MFGOperatorBase.__init__` has no `finite_diff_eps`. It cannot be using the base
    # class's finite-difference methods, which read it and raise without it, so its dp is its own and the consistency
    # check's step stands in.
    noise = _WITNESS_NOISE_SAFETY * float(np.finfo(float).eps) / getattr(hamiltonian, "finite_diff_eps", _FD_STEP)

    def floor(door_name: str, rows: list[tuple[int, int]], h_at: dict[tuple[int, int], float]) -> NDArray | None:
        """The absolute margin each row is compared within, one row per entry: roundoff for the value, and for the rest
        the differencing noise of H at that row, so a large H at one row loosens no other row."""
        if door_name == "evaluate_H":
            return None
        # A row whose H is not finite keeps the floor of |H| = 1: the NaN/inf rule of `_refuse_unless_equal` decides it.
        sizes = [h_at[row] if row in h_at and np.isfinite(h_at[row]) else 1.0 for row in rows]
        return noise * np.maximum(1.0, np.array(sizes))[:, None]

    def refused(e: BaseException, door_name: str, where: str, reads: str) -> ValueError:
        if isinstance(e, SourceShapeError):
            return ValueError(f"{e} At {where}.")
        return ValueError(
            f"{name}.{door_name} could not be evaluated at {where}, where its method could be read: {e}. "
            f"{reads}, so a solve through it would fail there. {guidance}"
        )

    for t in (float(s) for s in times):
        h_at: dict[tuple[int, int], float] = {}
        points = _probe_nodes(nodes)
        if unwalled is not None:
            try:
                largest = _largest_wall_node(hamiltonian, unwalled, nodes, t, reader)
            except (SourceShapeError, SourceEvaluationError):  # `validate_composed_wall` reports the potential's read
                largest = None
            if largest is not None and not any(np.array_equal(largest, q) for q in points):
                points.append(largest)
        for door_name, method_name, point_reader, batch_reader in _DOORS:
            door = getattr(hamiltonian, door_name)
            method = hamiltonian if method_name == "__call__" else getattr(hamiltonian, method_name)
            value: dict[tuple[int, int], NDArray] = {}
            for i, x in enumerate(points):
                for k, (m, p) in enumerate(probes):
                    where = f"t={t:.4g}, x={x.tolist()}, m={m:.4g}, p={p.tolist()}"
                    try:
                        value[i, k] = _read_source(method, t=t, x=x, p=p, m=m, method=method_name, reader=reader)
                    except SourceShapeError as e:
                        raise ValueError(f"{e} At {where}.") from e
                    except SourceEvaluationError as e:
                        unread.setdefault(door_name, [f"{name}.{method_name}", str(e)]).append(where)
                        continue
                    if method_name == "__call__":
                        h_at[i, k] = float(np.max(np.abs(value[i, k]), initial=0.0))
                    if point_reader is None:  # no solver hands this door one point
                        continue
                    try:
                        alone = _read_source(door, t=t, x=x, p=p, m=m, method=door_name, form="door", reader=reader)
                    except (SourceShapeError, SourceEvaluationError) as e:
                        raise refused(e, door_name, f"one point, {where}", point_reader) from e
                    _refuse_unless_equal(
                        alone,
                        value[i, k],
                        f"{name}.{door_name} at one point, {where}",
                        guidance,
                        margin=MARGIN_AT_A_POINT,
                        first=door_name,
                        second=method_name,
                        atol=floor(door_name, [(i, k)], h_at),
                    )
            for j in range(len(probes)):
                # Rows numbered by node, so every (node, probe) pair falls in exactly one batch whatever the method can
                # be read at; numbered by the rows left in, a pair could fall in none.
                rows = [(i, _BATCH_PROBE_ORDER[(i + j) % len(probes)]) for i in range(len(points))]
                rows = [row for row in rows if row in value]  # a row the method cannot be read at is left out
                if len(rows) < 2:
                    continue
                xs = np.stack([points[i] for i, _ in rows])
                ps = np.stack([probes[k][1] for _, k in rows])
                ms = np.array([probes[k][0] for _, k in rows])
                where = f"t={t:.4g}, a batch of {len(rows)} rows, x={xs.tolist()}, m={ms.tolist()}, p={ps.tolist()}"
                try:
                    together = _read_source(door, t=t, x=xs, p=ps, m=ms, method=door_name, form="door", reader=reader)
                except SourceShapeError as e:
                    raise refused(e, door_name, where, batch_reader) from e
                except SourceEvaluationError as e:
                    if hamiltonian.reads_a_batch:
                        raise refused(e, door_name, where, batch_reader) from e
                    continue  # the declaration holding: the batch paths will raise on it at solve time
                _refuse_unless_equal(
                    together,
                    np.vstack([value[row].reshape(1, -1) for row in rows]),
                    f"{name}.{door_name} at {where}",
                    guidance,
                    margin=MARGIN_ON_A_BATCH,
                    first=f"{door_name} on the batch",
                    second=f"{method_name} at each row alone",
                    atol=floor(door_name, rows, h_at),
                )
    for door_name, (source, first_error, *left_out) in unread.items():
        warnings.warn(
            f"{source} could not be evaluated at {len(left_out)} probe rows, first at {left_out[0]}: {first_error}. Those "
            f"rows are left out of {door_name}'s comparison with it: "
            f"{'; '.join(left_out[:6])}{' ...' if len(left_out) > 6 else ''} (#2901).",
            UserWarning,
            stacklevel=3,
        )
