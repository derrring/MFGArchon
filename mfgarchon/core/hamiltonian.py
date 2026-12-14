"""
Hamiltonian and Lagrangian abstractions for MFG optimal control.

Issues: #623 (original), #651 (duality), #667 (auto-diff), #673 (class-based API)

This module provides the mathematical foundation for coupling HJB and FP solvers
through a formal optimal control interface.

Mathematical Background
-----------------------
In MFG, agents minimize a cost functional:

    J[α] = E[∫₀ᵀ L(x, α, m) dt + g(x(T), m(T))]

where:
    - L(x, α, m): Running cost (Lagrangian)
    - α: Control (velocity/drift)
    - m: Population density

The HJB equation uses the Hamiltonian H, related to L via Legendre transform:

    H(x, p, m) = sup_α { -p·α - L(x, α, m) }

The optimal control satisfies:

    α* = argmax_α { -p·α - L(x, α, m) } = -∂H/∂p

Architecture (v0.17.2+)
-----------------------
Two complementary class hierarchies:

1. **Hamiltonian** (Issue #673): Full MFG Hamiltonian H(t, x, p, m)
   - Clean callable API: `H(t, x, p, m)`
   - Auto-computed derivatives via `dp()` and `dm()` (Issue #667)
   - Supports state-dependent terms (congestion, potential)

2. **ControlCostBase** (original): Pure control cost L(α) or H(p)
   - Simpler interface for control-only Hamiltonians
   - `optimal_control(p)`, `lagrangian(α)`, `hamiltonian(p)`
   - Can be composed into Hamiltonian

3. **Lagrangian** (Issue #651): Running cost L(t, x, α, m)
   - Legendre transform to Hamiltonian
   - Duality: L ↔ H via `to_hamiltonian()` and `to_lagrangian()`

Design Philosophy
-----------------
Users typically think in terms of **running cost** (Lagrangian), but solvers
need the **Hamiltonian** and **optimal control formula**. This module:

1. Accepts either Lagrangian or Hamiltonian specification
2. Provides `optimal_control(p)` - the single source of truth for drift
3. Minimisation only: the Hamiltonian is a cost-to-go and agents move downhill on u
4. Auto-computes derivatives when not provided (Issue #667)

For common cases (quadratic, L1), closed-form formulas are provided.
For a Lagrangian with no closed form, the numerical Legendre transform runs when it declares
``convex_in_alpha = True`` (#3092).
"""

from __future__ import annotations

import inspect
import math
import numbers
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import numpy as np

# Issue #700: Import HamiltonianJacobians for jacobian_fd() method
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
from mfgarchon.utils.exceptions import report_inner_failure

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from numpy.typing import NDArray
    from scipy.optimize import OptimizeResult


def _check_minimiser(res: OptimizeResult, where: str, routine: str, at: str) -> None:
    """Hand scipy's result to the one owner unless ``routine`` reports success; the owner raises (#2644 B2). A
    minimiser that stopped without success hands back a point that is not known to be the optimum, and the value or
    the argmax read off it was returned as if it were."""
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
    """The one place this module forms a central difference quotient.

    It was written out at seven sites -- twice inside `dp` alone (a vectorised branch and a
    per-point fallback), twice inside `dm`, and once each in `_finite_diff_dx`, `DualLagrangian.dm`
    and `SeparableHamiltonian.dx`. The loop shapes around it differ for real reasons (array ops
    over a stacked `p` versus scalar evaluations per point); the quotient does not, and a numerical
    quantity restated seven times does not crash when copies drift -- it converges to a
    self-consistent wrong answer.
    """
    return (f_plus - f_minus) / (2 * eps)


class ControlCostBase(ABC):
    """
    Kinetic/control cost component for MFG Hamiltonians.

    Internal component used by SeparableHamiltonian, CongestionHamiltonian, etc.
    NOT a standalone Hamiltonian -- use HamiltonianBase for full H(t, x, p, m).

    Subclasses must implement: optimal_control(), dp(), evaluate(), lagrangian().

    Issue #898: Redesigned interface. Key changes from pre-v0.19:
    - ``evaluate(p)`` replaces ``hamiltonian(p)`` -- always returns finite values
    - ``dp(p)`` added -- gradient/subdifferential of H w.r.t. p
    - ``lambda_`` replaces ``.control_cost`` attribute (naming collision fix)
    - ``regularize(epsilon)`` -- Moreau-Yosida smoothing
    - ``proximal(tau, z)`` -- proximal of Lagrangian for ADMM/variational solvers

    Parameters
    ----------
    control_cost : float
        Control cost weight lambda. Deprecated: use ``lambda_`` instead.
    lambda_ : float or None
        Control cost weight lambda. Preferred over ``control_cost``.
    """

    def __init__(
        self,
        control_cost: float | None = None,
        *,
        lambda_: float | None = None,
    ):
        # Handle lambda_ vs control_cost (Issue #898: deprecation)
        if lambda_ is not None and control_cost is not None:
            raise ValueError("Cannot specify both 'lambda_' and 'control_cost'. Use 'lambda_' only.")
        if lambda_ is not None:
            lam = lambda_
        elif control_cost is not None:
            lam = control_cost
        else:
            lam = 1.0  # default

        # The weight is validated here because REMOVING `sense` un-blocked a defect rather than
        # leaving one behind. `sense` used to occupy this first positional slot, so
        # `L1ControlCost(True)` hit the sense validator and was refused (#2341). With the parameter
        # gone, `True` lands on `control_cost` instead, and `lam <= 0` accepts it: bool is a
        # subclass of int, so `True <= 0` is False and the weight silently becomes `True`.
        # Measured before this guard: `L1ControlCost(True).lambda_` was `True`, of type bool.
        # A non-number was no better -- `L1ControlCost("abc")` raised from the comparison itself,
        # `'<=' not supported between instances of 'str' and 'int'`, which names neither the
        # parameter nor the class.
        # BOTH ARMS ARE LOAD-BEARING, and neither is redundant with the other -- they catch
        # DIFFERENT inputs, which is why this looks like belt-and-braces and is not:
        #   isinstance(True,            bool)         True   <- only the first arm refuses `True`,
        #   isinstance(True,            numbers.Real) True      because the ABC admits it
        #   isinstance(np.bool_(True),  bool)         False  <- only the second arm refuses this,
        #   isinstance(np.bool_(True),  numbers.Real) False     because `np.bool_` is not a `bool`
        # Delete either one and a boolean weight is accepted again by the path the other misses.
        if isinstance(lam, bool) or not isinstance(lam, numbers.Real):
            raise TypeError(
                f"{type(self).__name__}: the control cost weight must be a real number, got "
                f"{lam!r} of type {type(lam).__name__}. It is the first positional parameter, so "
                f"a value meant for something else lands here."
            )
        # `math.isfinite` BEFORE the sign test, because `nan <= 0` and `inf <= 0` are both False:
        # a non-finite weight passes `numbers.Real` and the positivity guard and then produces a
        # silent no-control solve. Measured: `L1ControlCost(inf)` and `L1ControlCost(nan)` both gave
        # `alpha* = [0, 0, 0]` with no nan anywhere to notice -- the same shape as the bool defect
        # this guard was written for, one type down.
        if not math.isfinite(lam):
            raise ValueError(f"lambda_ must be finite, got {lam}")
        if lam <= 0:
            raise ValueError(f"lambda_ must be positive, got {lam}")

        # `float(...)` and not a bare assignment. The guard above narrows `lam` to `numbers.Real`,
        # an abstract base with no concrete type, and mypy then cannot infer `_lambda` -- measured,
        # that produced 25 `Cannot determine type of "_lambda"` errors cascading to every reader of
        # it, `core` 136 -> 161. The coercion also makes the stored value match what the `lambda_`
        # property has always declared it to be, and it keeps numpy scalars working, which a guard
        # narrowed to `(int, float)` would not: `np.float32` is neither.
        self._lambda: float = float(lam)
        # Issue #1068: explicit None-init avoids hasattr() in regularize().
        # Subclasses (_MoreauYosidaControlCost) override this with the original base.
        self.base: ControlCostBase | None = None

    @property
    def lambda_(self) -> float:
        """Control cost weight lambda."""
        return self._lambda

    # === PRIMARY interface (solvers use these via HamiltonianBase delegation) ===

    @abstractmethod
    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """
        Compute optimal control alpha*(p). Single source of truth for drift.

        alpha* = -dH/dp. The library only minimises, so there is no other sign
        (docs/user/CONVENTIONS.md § The library minimises).

        Parameters
        ----------
        p : ndarray
            Momentum field (typically nabla U from HJB solution)

        Returns
        -------
        ndarray
            Optimal control field, same shape as p
        """
        ...

    @abstractmethod
    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """
        Evaluate H_control(p). Must return FINITE values for all p.

        This is the numerical evaluation used in the HJB equation.
        For non-smooth costs, returns the value obtained by substituting
        the optimal control: H(p) = -p * alpha*(p) - L(alpha*(p)) (#2375 ruling 5; identical to
        the old +p form for every cost in this module, all of which are even in alpha).

        Parameters
        ----------
        p : ndarray
            Momentum field

        Returns
        -------
        ndarray
            Hamiltonian value at each point (always finite)
        """
        ...

    @abstractmethod
    def dp(self, p: np.ndarray) -> np.ndarray:
        """
        Gradient dH/dp (or Clarke subdifferential selection for non-smooth H).

        Must return finite values for all p. For non-smooth H, return a
        well-defined selection from the subdifferential (e.g., 0 at kinks).

        Parameters
        ----------
        p : ndarray
            Momentum field

        Returns
        -------
        ndarray
            Gradient of H w.r.t. p, same shape as p
        """
        ...

    @abstractmethod
    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """
        Evaluate running cost L(alpha).

        Parameters
        ----------
        alpha : ndarray
            Control field

        Returns
        -------
        ndarray
            Running cost at each point
        """
        ...

    # === Admissible control set (Issue #1642, capability B3) ===

    def effective_domain(self) -> tuple[float, float] | None:
        """Admissible control set A = dom(L), i.e. where L(alpha) is finite.

        SINGLE OWNER of "which controls are admissible" (Issue #1642, B3).
        Every consumer that needs to bound a control -- optimization boxes,
        conjugate/Legendre sups, semi-Lagrangian control sweeps -- must read
        it from here rather than re-deriving it. ``SeparableLagrangian.control_bounds()``
        and ``HJBSemiLagrangianSolver._solve_timestep_dpp`` both delegate to this
        method; do not add a second isinstance ladder.

        Scope of that claim, stated exactly: consumers own how densely they
        SAMPLE A (a quadrature choice -- the DPP sweep still selects three points
        for a piecewise-linear L_ctrl against eleven for a quadratic one). What
        they may not do is decide what A IS. Narrowing that last sampling
        isinstance to a control-cost capability is Issue #1651.

        Returns
        -------
        tuple[float, float] | None
            ``(a_min, a_max)`` when A is a box, ``None`` when A = R^d.

        Notes
        -----
        ``lagrangian(alpha)`` does NOT enforce this domain: it evaluates the
        smooth branch everywhere and returns a FINITE value for infeasible
        alpha. ``BoundedControlCost(max_control=2).lagrangian(5.0)`` returns
        12.5 where the true L is +inf. Consumers that maximize
        ``-p*alpha - L(alpha)`` must therefore restrict the search to this
        domain, or they silently overshoot -- for ``L1ControlCost(lambda_=0.5)``
        at p=5 the unrestricted sup returns 225.0 against a true H of 4.5.
        Making ``lagrangian()`` itself fail loud outside A is deferred to
        Issue #1644 (capability B4), which owns the guarded conjugate helper.
        """
        return None

    # === REGULARIZATION ===

    def is_smooth(self) -> bool:
        """Whether H_control is C^1 in p. Default True, override for non-smooth."""
        return True

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> ControlCostBase:
        """Return a C^{1,1} smooth approximation of this control cost.

        Continuation-friendly: calling regularize() on an already-regularized
        cost re-regularizes the ORIGINAL base cost with the new epsilon.

        Parameters
        ----------
        epsilon : float
            Regularization parameter. Smaller = closer to original.
        method : str
            Regularization method. Currently: "moreau-yosida" (default).

        Returns
        -------
        ControlCostBase
            Smooth version. Returns self if already natively smooth.
        """
        # Issue #1068: use explicit None-init instead of hasattr().
        # self.base is None for plain costs; set to the original cost for wrappers.
        if self.is_smooth() and self.base is None:
            return self
        base = self.base if self.base is not None else self
        return _make_regularized(base, epsilon, method)

    # === VARIATIONAL / ADMM interface ===

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """Proximal of the Lagrangian: prox_{tau * L}(z).

        prox_{tau*L}(z) = argmin_alpha { L(alpha) + |alpha - z|^2 / (2*tau) }

        Required for ADMM and Chambolle-Pock variational solvers.
        Closed-form for standard costs. NotImplementedError for custom.

        NOTE: This is prox of L (Lagrangian), not prox of H (Hamiltonian).
        regularize() uses prox_H internally; ADMM uses prox_L.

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

    The most common choice in MFG:
    - Lagrangian: L(alpha) = lambda/2 * |alpha|^2
    - Hamiltonian: H(p) = |p|^2 / (2*lambda)
    - Optimal control: alpha* = -p/lambda

    Parameters
    ----------
    control_cost : float
        Deprecated, use ``lambda_`` instead.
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


class L1ControlCost(ControlCostBase):
    """
    Bounded bang-bang control: L(alpha) = lambda * |alpha| + I_{|alpha|<=1}.

    Models minimum fuel/effort with bounded control magnitude.
    The control is bang-bang: alpha* in {-1, 0, +1}.

    - Lagrangian: L(alpha) = lambda * |alpha| for |alpha| <= 1
    - Hamiltonian: H(p) = max(|p| - lambda, 0)  -- finite for all p
    - Optimal control: alpha* = -sign(p) if |p| > lambda, else 0

    NOTE: This models bounded bang-bang, not unbounded L1. The unbounded
    case (L = lambda*|alpha|, alpha in R) gives H = indicator (0 or +inf),
    which is numerically unusable. The bounded interpretation is consistent
    with optimal_control() returning +/-1.

    Parameters
    ----------
    control_cost : float
        Deprecated, use ``lambda_`` instead.
    lambda_ : float
        Control cost weight (activation threshold). Default 1.0.

    Examples
    --------
    >>> cost = L1ControlCost(lambda_=0.5)
    >>> cost.optimal_control(np.array([0.3, 0.7, -0.8]))
    array([ 0., -1.,  1.])
    >>> cost.evaluate(np.array([0.3, 0.7, -0.8]))  # 0.5 -- one total (Issue #1653)
    0.5
    """

    def optimal_control(self, p: np.ndarray) -> np.ndarray:
        """Bang-bang: alpha* = -sign(p) where |p| > lambda, else 0."""
        alpha = np.zeros_like(p)
        active = np.abs(p) > self._lambda
        alpha[active] = -np.sign(p[active])
        return alpha

    def evaluate(self, p: np.ndarray) -> np.ndarray:
        """H(p) = sum_i max(|p_i| - lambda, 0). Always finite.

        Issue #1653: reduced over the component axis, matching this class's own
        ``lagrangian`` (which already sums over ``axis=-1``) and ``QuadraticControlCost``.
        Returning one value per component made ``SeparableHamiltonian`` produce an ``(N, N)``
        matrix at ``d=1`` -- silently, since a square array is a plausible shape -- and raise a
        broadcast ``ValueError`` at ``d != 1``.
        """
        return np.sum(np.maximum(np.abs(np.atleast_1d(p)) - self._lambda, 0.0), axis=-1)

    def dp(self, p: np.ndarray) -> np.ndarray:
        """Clarke subdifferential: sign(p) where |p| > lambda, 0 otherwise."""
        p_arr = np.atleast_1d(p)
        result = np.zeros_like(p_arr, dtype=float)
        active = np.abs(p_arr) > self._lambda
        result[active] = np.sign(p_arr[active])
        return result

    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """L(alpha) = lambda * |alpha|."""
        return self._lambda * np.sum(np.abs(alpha), axis=-1)

    def effective_domain(self) -> tuple[float, float]:
        """A = [-1, 1]. The bang-bang bound, matching optimal_control()'s +/-1.

        This is the class's modelling choice (see the class docstring): the
        unbounded L1 cost has an indicator Hamiltonian and is numerically
        unusable, so A is normalized to the unit interval.
        """
        return (-1.0, 1.0)

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * L}(z): soft-threshold then clip to [-1, 1]."""
        soft = np.sign(z) * np.maximum(np.abs(z) - tau * self._lambda, 0.0)
        return np.clip(soft, -1.0, 1.0)

    def is_smooth(self) -> bool:
        return False


class BoundedControlCost(ControlCostBase):
    """
    Bounded control with quadratic cost: L(alpha) = lambda/2 * |alpha|^2, |alpha| <= alpha_max.

    Models speed-limited agents. Quadratic in the interior, saturates at bounds.

    - Lagrangian: L(alpha) = lambda/2 * |alpha|^2 for |alpha| <= alpha_max, else +inf
    - Hamiltonian: H(p) = |p|^2/(2*lambda) for |p| <= lambda*alpha_max,
                          alpha_max*|p| - lambda*alpha_max^2/2 beyond
    - Optimal control: alpha* = clip(-p/lambda, -alpha_max, alpha_max)

    Parameters
    ----------
    control_cost : float
        Deprecated, use ``lambda_`` instead.
    lambda_ : float
        Control cost weight. Default 1.0.
    max_control : float
        Maximum control magnitude alpha_max. Default 1.0. ``float("inf")`` means unbounded: the control is
        ``-p/lambda``, as ``QuadraticControlCost``'s. NaN is refused (#2974).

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
        """H(p) = sup_alpha { -p . alpha - L(alpha) }. Always finite.

        Uses the conjugate maximizer directly, without the negation `optimal_control`
        applies, since the Hamiltonian VALUE does not carry that sign.

        The closed form below is UNCHANGED by #2375 ruling 5's sign flip, and only
        because this L is even in alpha: sup{-p.a - L} = sup{+p.a - L} exactly when
        L(-a) = L(a). A non-even control cost subclass must re-derive it.
        """
        p_arr = np.atleast_1d(p)
        threshold = self._lambda * self.max_control
        # Quadratic region: H = |p|^2 / (2*lambda)
        h = 0.5 * p_arr**2 / self._lambda
        # Saturated region: H = alpha_max * |p| - lambda * alpha_max^2 / 2
        saturated = np.abs(p_arr) > threshold
        h[saturated] = self.max_control * np.abs(p_arr[saturated]) - 0.5 * self._lambda * self.max_control**2
        # Issue #1653: reduce over the component axis, as this class's own `lagrangian` does.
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
        """L(alpha) = lambda/2 * |alpha|^2. Finite everywhere; see effective_domain().

        The true L is +inf outside ``effective_domain()``. This method does NOT
        enforce that -- callers must restrict to the domain (Issue #1642, B3).
        """
        return 0.5 * self._lambda * np.sum(alpha**2, axis=-1)

    def effective_domain(self) -> tuple[float, float]:
        """A = [-max_control, max_control]."""
        return (-self.max_control, self.max_control)

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * L}(z) = clip(z / (1 + tau*lambda), -alpha_max, alpha_max)."""
        return np.clip(z / (1 + tau * self._lambda), -self.max_control, self.max_control)

    def is_smooth(self) -> bool:
        return False  # C^1 but not C^2 at saturation boundary


# ============================================================================
# Regularization: Internal implementation (Issue #898)
# ============================================================================


def _make_regularized(base: ControlCostBase, epsilon: float, method: str) -> ControlCostBase:
    """Factory for regularized control costs. Internal, not exported."""
    if method == "moreau-yosida":
        return _MoreauYosidaControlCost(base, epsilon)
    raise ValueError(f"Unknown regularization method: {method!r}. Supported: 'moreau-yosida'")


class _MoreauYosidaControlCost(ControlCostBase):
    """Moreau-Yosida envelope of a ControlCostBase. C^{1,1} smooth. Internal.

    H_eps(p) = inf_q { H(q) + |p-q|^2 / (2*epsilon) }
    dH_eps/dp = (p - prox_{eps*H}(p)) / epsilon

    For L1ControlCost: prox = clip to [-lambda, lambda] (projection).
    For QuadraticControlCost: prox = p * lambda / (lambda + epsilon).
    """

    def __init__(self, base: ControlCostBase, epsilon: float):
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        super().__init__(lambda_=base._lambda)
        self.base = base
        self.epsilon = epsilon

    def _prox_h(self, p: np.ndarray) -> np.ndarray:
        """Proximal of H (Hamiltonian), not L. Used for Moreau-Yosida."""
        p_arr = np.atleast_1d(p)
        if isinstance(self.base, L1ControlCost):
            # prox of max(|p|-lambda, 0): soft-threshold toward [-lambda, lambda]
            # For p > lambda: prox = p - epsilon * sign(p), but clamped
            # Actually: prox of H where H = max(|p|-lam, 0)
            # prox_{eps*H}(p) = p - eps * dH/dp if |p| > lam+eps, else clip
            lam = self.base._lambda
            result = np.copy(p_arr)
            above = p_arr > lam + self.epsilon
            below = p_arr < -(lam + self.epsilon)
            middle_pos = (p_arr > lam) & ~above
            middle_neg = (p_arr < -lam) & ~below
            result[above] = p_arr[above] - self.epsilon
            result[below] = p_arr[below] + self.epsilon
            result[middle_pos] = lam
            result[middle_neg] = -lam
            # |p| <= lam: prox = p (H=0, gradient=0)
            return result
        elif isinstance(self.base, QuadraticControlCost):
            lam = self.base._lambda
            return p_arr * lam / (lam + self.epsilon)
        elif isinstance(self.base, BoundedControlCost):
            # Proximal of bounded quadratic Hamiltonian
            lam = self.base._lambda
            a_max = self.base.max_control
            threshold = lam * a_max
            # Interior: prox of quadratic = rescale
            result = p_arr * lam / (lam + self.epsilon)
            # Saturated region: prox of linear = shift toward threshold
            sat_pos = p_arr > threshold + self.epsilon * a_max
            sat_neg = p_arr < -(threshold + self.epsilon * a_max)
            result[sat_pos] = p_arr[sat_pos] - self.epsilon * a_max
            result[sat_neg] = p_arr[sat_neg] + self.epsilon * a_max
            return result
        else:
            # General: pointwise scalar optimization
            from scipy.optimize import minimize_scalar

            result = np.empty_like(p_arr, dtype=float)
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

        The Moreau envelope is a functional of the whole momentum vector, so both terms are
        aggregated over the component axis. Every base cost now returns a total (Issue #1653
        aligned L1ControlCost and BoundedControlCost with QuadraticControlCost and with their own
        ``lagrangian``), so the base term is used as it comes.
        Summing it here as well would count it twice -- and would collapse a batch axis for a
        base that already reduces. See tests/unit/test_core/test_hamiltonian_classes.py
        ``TestMoreauYosidaPenaltyAggregation``.
        """
        p_arr = np.atleast_1d(p)
        q = self._prox_h(p_arr)
        base_total = self.base.evaluate(q)
        return base_total + np.sum((p_arr - q) ** 2, axis=-1) / (2 * self.epsilon)

    def dp(self, p: np.ndarray) -> np.ndarray:
        """dH_eps/dp = (p - prox(p)) / epsilon. Always Lipschitz."""
        p_arr = np.atleast_1d(p)
        return (p_arr - self._prox_h(p_arr)) / self.epsilon

    def lagrangian(self, alpha: np.ndarray) -> np.ndarray:
        """L_eps(alpha) = L(alpha) + epsilon/2 * |alpha|^2."""
        return self.base.lagrangian(alpha) + self.epsilon / 2 * np.sum(alpha**2, axis=-1)

    def effective_domain(self) -> tuple[float, float] | None:
        """Same domain as the wrapped cost.

        L_eps = L + (eps/2)|.|^2 adds a finite-everywhere term, so
        dom(L_eps) = dom(L). Moreau-Yosida smooths H, it does not enlarge A.
        """
        return self.base.effective_domain()

    def proximal(self, tau: float, z: np.ndarray) -> np.ndarray:
        """prox_{tau * L_eps}(z). L_eps = L + eps/2 |.|^2."""
        # prox of sum: for L + eps/2|.|^2, use Moreau decomposition or direct
        # For L1 base: L_eps = lambda|a| + eps/2|a|^2
        # prox_{tau*L_eps}(z) = soft_threshold(z/(1+tau*eps), tau*lambda/(1+tau*eps))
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
# MFGOperator: Common base for Hamiltonian and Lagrangian (Issue #651)
# ============================================================================


# #2375 ruling 8: time, then space, then the u-derivative slot (p, or its conjugate alpha), then the measure.
_ARGUMENT_RANK = {"t": 0, "x": 1, "p": 2, "alpha": 2, "m": 3}


def _ruling8_order_violation(member: object) -> tuple[str, ...] | None:
    """The ruling-8 arguments ``member`` takes, if they are out of order; ``None`` if it complies.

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
    """Whether ``member``, a family method, takes a parameter named ``cross_density``, which only a density term may
    (#2335)."""
    fn = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
    if not callable(fn):
        return False
    try:
        return "cross_density" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _out_of_ruling8_order(names: Iterable[str]) -> bool:
    """Whether the ranked names among ``names`` break ruling 8's relative order.

    The one statement of the rule: the class-creation check and the library-wide test both use it.
    """
    ranks = [_ARGUMENT_RANK[p] for p in names if p in _ARGUMENT_RANK]
    return ranks != sorted(ranks) or len(set(ranks)) != len(ranks)


def _bound_potential(owner: Any) -> BoundCallable:
    """``owner._potential`` bound to its slots (#2375 ruling 8), rebound whenever it is replaced."""
    return bound_attribute(owner, "_potential", POTENTIAL_SLOTS, role="potential")


def _read_of_the_potential(owner: Any, name: str, x: Any, t: float) -> NDArray:
    """``owner.<name>``, a function of t and x, read at them as the Hamiltonians' evaluation reads it: converted to floats
    as numpy converts, so an entry that holds no number (None) is NaN where the solver reads it. The construction
    check reads a held potential through it too (#2974)."""
    return np.asarray(bound_attribute(owner, name, POTENTIAL_SLOTS, role=name.lstrip("_"))(x=x, t=t), dtype=float)


def _unpaired_density(
    what: str, handed: int, count: int, *, returned: int | None = None, after: Exception | None = None
) -> str:
    """The refusal of a density whose values cannot be paired with ``count`` points, saying what was run (#2335)."""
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
    ``count`` values pair with the points in order. Any other count is refused, since nothing says which value is whose
    point's: a multi-population stack read this way gave every population the first one's density (#2335)."""
    values = np.asarray(m, dtype=float).ravel()
    if values.size == count:
        return values
    if values.size == 1:
        return np.full(count, values[0])
    raise ValueError(_unpaired_density(what, values.size, count, after=after))


def _read_of_the_density(owner: Any, name: str, m: Any, cross_density: NDArray, count: int | None = None) -> Any:
    """``owner.<name>``, a function of the density, read by name at ``m``, the own density, and at ``cross_density``, every
    population's rows, if it declares that slot (#2875, #2335): a float at one point, and on a batch of ``count`` points
    one value per point, a constant holding for all of them. The rows are always handed, the stack a door handed or the
    own row (`_own_rows`), so the reader has no ``None`` to read. A return of any other count is refused, as a
    `CallableRefusedError` (#2335, #3052).
    Nothing falls back to reading a batch one point at a time: a body that cannot read a batch raises, and the
    problem's check refuses it when it takes the Hamiltonian."""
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
    record the owner's density terms, which ``_terms_reading_every_population`` reads (#2335)."""
    for name in names:
        if getattr(owner, name) is not None:
            bound_attribute(owner, name, DENSITY_SLOTS, role=name.lstrip("_"))
    owner._density_terms = (*getattr(owner, "_density_terms", ()), *names)


def held_sources(owner: Any) -> dict[str, tuple[str, Slots]]:
    """``HELD_SOURCES`` merged along ``type(owner)``'s MRO, base first, so each class declares only what it adds: the
    constructor parameter of each caller-supplied source the operator holds, the attribute that holds it, and the slots
    it is read with (#2974)."""
    merged: dict[str, tuple[str, Slots]] = {}
    for klass in reversed(type(owner).__mro__):
        merged.update(vars(klass).get("HELD_SOURCES", {}))
    return merged


# What `_value_parameter` reads in a constructor parameter's annotation: a callable, an object holding its own sources,
# which its own class declares, and the marks of a number or an array.
_CALLABLE_MARKS = ("Callable", "callable")
_CONTAINER_MARKS = ("ControlCostBase", "LagrangianBase", "HamiltonianBase", "Regularizer", "Problem", "NetworkData")
_VALUE_MARKS = ("float", "int", "complex", "NDArray", "ndarray", "ArrayLike", "tuple")
_SAYS_NOTHING = {"Any", "None", "Optional", "typing"}


def _value_parameter(annotation: str, default: Any) -> bool:
    """Whether a constructor parameter, by its annotation's text and its default, takes a caller's number, array or
    callable: the classification test_a_non_finite_source_is_refused_where_it_enters_2974.py reads, so that a class
    which gains such a parameter must declare it in ``HELD_SOURCES`` or ``NOT_HELD`` (#2974).

    An annotation naming a callable is one, whatever it returns. One naming a container (a control cost, a Lagrangian,
    a Hamiltonian, a problem, the graph) is not: the container's own class declares its sources. One naming a number,
    an array or a tuple is. An annotation that says nothing of what it takes (none, or ``Any``, optionally with
    ``None``) is one unless its default is a string or a bool; any other is one when its default is a number."""
    if any(mark in annotation for mark in _CALLABLE_MARKS):
        return True
    if any(mark in annotation for mark in _CONTAINER_MARKS):
        return False
    if any(mark in annotation for mark in _VALUE_MARKS):
        return True
    if set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", annotation)) <= _SAYS_NOTHING:
        return not isinstance(default, (str, bool))
    return isinstance(default, (int, float)) and not isinstance(default, bool)


def _terms_reading_every_population(owner: Any) -> list[str]:
    """The density terms of ``owner`` that declare ``cross_density``: the ones a door must hand every population's rows
    (#2335)."""
    return [
        name.lstrip("_")
        for name in getattr(owner, "_density_terms", ())
        if getattr(owner, name) is not None
        and "cross_density" in bound_attribute(owner, name, DENSITY_SLOTS, role=name.lstrip("_")).passes
    ]


class MFGOperatorBase(ABC):
    """
    Abstract base class for MFG operators (Hamiltonian and Lagrangian).

    This provides a common interface for both H(t, x, p, m) and L(t, x, α, m),
    enabling symmetric treatment via Legendre transform duality.

    Mathematical Background (Issue #651)
    -------------------------------------
    In optimal control, Hamiltonian and Lagrangian are Legendre duals:

        H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }   (Legendre transform)
        L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }   (Inverse transform)

    Both carry the SAME sign on the pairing (#2375, ruling 5). Flipping one and not the
    other returns L(-α) from the round trip -- equal to L for every even L, and wrong for
    exactly the non-even ones the convention was changed for.

    This duality means:
    - Users can specify either H or L (whichever is more natural)
    - The other is automatically derived via Legendre transform
    - Both have equal mathematical status

    Sign convention for the potential V and the coupling f (Issue #1642, B1)
    ------------------------------------------------------------------------
    Write the control part as L_ctrl(alpha) and H_ctrl(p), which are Legendre
    conjugates of each other, and let W(x, m, t) collect every alpha-independent
    term of L. V and f are cost-signed (#2375 ruling 3): they are part of the running cost the
    agent pays, so

        L(t, x, alpha, m) = L_ctrl(alpha) + V(t, x) + f(m)

    Derivation. The dynamic programming principle gives

        (u^n - u^{n+1}) / dt = min_alpha { L(t, x, alpha, m) + p . alpha }

    so with L = L_ctrl + W the PDE reads  -d_t u + H_ctrl(p) - W = 0.  The
    residual assembled in ``alg/numerical/hjb_solvers/base_hjb.py`` is
    ``Phi_U += (u^n - u^{n+1})/dt`` then ``Phi_U += H`` with H = H_ctrl - V - f,
    i.e.  -d_t u + H_ctrl - V - f = 0.  Matching the two gives W = V + f.

    Equivalently, and this is the form the round-trip test asserts: since V and
    f do not depend on alpha,

        sup_alpha { -p . alpha - L(t, x, alpha, m) } = H_ctrl(p) - W = H(t, x, p, m)

    holds if and only if W = V + f. Giving V and f the same sign in H and in L breaks
    conjugacy by exactly 2(V + f), constant in p.

    ``canonical_cs`` (``hjb_semi_lagrangian.py``), the ``Dual*`` pair, and
    ``SeparableLagrangian.__call__`` all follow this convention. The last of
    those did not until Issue #1645 (B2): it gave V and f the same sign as its own
    ``evaluate_hamiltonian`` and was not self-conjugate against it, by exactly 2(V+f).

    Where this convention is actually pinned, named precisely, because a
    conjugate round trip only discriminates when the two sides source V and f
    INDEPENDENTLY -- a Lagrangian obtained from H via ``legendre_transform()``
    yields H** == H for every convex H whatever the signs are, which asserts
    convexity and not a convention:

    - ``TestSeparableRoundTrip.test_conjugate_of_lagrangian_recovers_hamiltonian``
      -- its 9 V + f != 0 rows (3 control costs x 3 non-zero (V, f) cells). These
      carried strict xfail until Issue #1645 (B2) closed the fork; they are now
      the primary discriminating pin. Its 3 V0_f0 rows are non-discriminating,
      the disputed term being identically zero there.
    - ``TestCongestionRoundTrip`` -- 12 tests, 3 control costs x 4 (V, f) cells,
      conjugating an analytic Lagrangian written out in the test module against
      ``CongestionHamiltonian``.
    - ``tests/unit/test_alg/test_sl_dpp_potential_sign_1645.py`` -- the numerical
      end of the same pin: on the semi-Lagrangian DPP path the pre-B2 error
      against HJB-FDM was V + O(h), mesh-independent and linear in the potential
      amplitude.

    Note on the alpha sign. This class documents H = sup_alpha { -p . alpha - L },
    while ``optimal_control`` returns the drift alpha* = -dH/dp (MINIMIZE). Under
    this pairing the two hold for EVERY L, which is what #2375 ruling 5 bought; the
    old ``+p . alpha`` form made them coincide only because each L_ctrl shipped here
    is even in alpha. The (V, f) conclusion above is independent of the choice, since
    V and f are alpha-independent either way.

    Parameters
    ----------
    finite_diff_eps : float
        Step size for finite difference derivatives (default: 1e-6)
    """

    def __init_subclass__(cls, **kwargs):
        """Refuse a subclass that overrides a family method out of ruling 8's argument order.

        The order is ``(t, x, p, m)`` for a Hamiltonian and ``(t, x, alpha, m)`` for a
        Lagrangian (#2375 ruling 8, #2378 phase 5); a method that uses only some of them keeps
        their relative order, and further parameters follow. The library calls its family
        methods by keyword, so an out-of-order override would still compute correctly when the
        library calls it, and silently wrongly when anyone calls it positionally. So it is
        refused here, at class creation, where the traceback points at the definition.

        Checked: every method the subclass defines under a public name, or ``__call__``, that a
        library family class already defines -- the family's API, read from the library's own
        classes rather than from a list, so a method the library adds is covered without an
        edit here. Not checked: a subclass's own helpers. The library calls some of those
        positionally in the old order today (a ``potential`` bound method, ``(x, t)``), so
        demanding the new order of them would make the fix silently wrong (#2400 review).
        The library's own classes are held to the rule by
        ``test_every_library_family_method_takes_ruling_8s_order``.
        """
        super().__init_subclass__(**kwargs)
        api = {
            name
            for base in cls.__mro__[1:]
            if isinstance(base, type) and issubclass(base, MFGOperatorBase) and base.__module__.startswith("mfgarchon.")
            for name in vars(base)
            if name == "__call__" or not name.startswith("_")
        }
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

    def __init__(
        self,
        finite_diff_eps: float = 1e-6,
        population_index: int = 0,
    ):
        # `sense` used to be first-positional here too, so the same slip that put a weight into it
        # now reaches `finite_diff_eps` and `population_index` instead (#2373). The deleted #2341
        # test pinned the refusal for the old parameter; this is its successor for the two that
        # inherited the positions. Measured before this guard:
        # `SeparableHamiltonian(cost, None, None, None, 0.5)` silently set population_index = 0.5.
        # Both arms load-bearing for different inputs, as on the weight guard above:
        # `isinstance(True, numbers.Integral)` is True, so the ABC does NOT refuse `True` and the
        # explicit `bool` arm is the only thing that does; `np.bool_(True)` is neither a `bool` nor
        # an `Integral`, so only the ABC arm refuses that one. Removing either reopens one of them.
        if isinstance(population_index, bool) or not isinstance(population_index, numbers.Integral):
            raise TypeError(
                f"{type(self).__name__}: population_index must be an integer, got "
                f"{population_index!r} of type {type(population_index).__name__}."
            )
        if population_index < 0:
            raise ValueError(f"population_index must be non-negative, got {population_index}")
        # TWO SEPARATE REASONS, and conflating them loses one. The ANNOTATIONS are for mypy:
        # `numbers.Integral` is an ABC, so mypy narrows to it and cannot type the attribute --
        # measured, the bare swap costs `core: 136 -> 142`, all six being `Cannot determine type
        # of "finite_diff_eps"`, the SIBLING assignment, and annotating only one leaves +6.
        # The `int(...)` CAST is for runtime: it normalises `np.int64` to `int` so the stored
        # attribute has the type the signature promises. mypy is satisfied without the cast, so
        # the ratchet does not protect it -- a test does, and only one.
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
# Hamiltonian: Full MFG Hamiltonian H(t, x, p, m) - Issue #673
# ============================================================================


@dataclass(frozen=True)
class HEvalState:
    """Pure evaluation state for the single-source Hamiltonian contract (Issue #1071).

    The minimal batch state the Hamiltonian needs to produce ``H``, ``∂H/∂p``, and
    ``∂H/∂m``. It carries physics inputs only — position, momentum, density, time —
    and deliberately holds NO discretization concern (no ``dt``, ``u``, grid, or
    boundary conditions); those stay solver-side. Single-point evaluation is the
    ``N=1`` case.

    Absorbs the former ``HamiltonianState`` (its ``x_idx`` grid-coupling field is
    dropped — operator assembly is the solver's responsibility, not the
    Hamiltonian's). Named ``HEvalState`` to avoid collision with the unrelated
    ``types/solver_types.SolverState`` alias.

    Attributes
    ----------
    t : float
        Time. Required, first (#2375 ruling 8).
    x : NDArray
        Position(s), shape ``(N, d)`` (or ``(d,)`` for a single point). The Hamiltonian reads them as a coordinate tuple,
        with ``d`` the last axis of ``p`` (#2875).
    p : NDArray
        Momentum ``p = ∇u``, shape ``(N, d)``. Exposed as ``grad_u`` alias.
    m : float | NDArray
        The population's own density, shape ``(N,)``, a scalar at one point. In a multi-population solve too (#2335).
    cross_density : NDArray | None
        Every population's density at the same points, its own included: shape ``(K, N)``, row ``j`` population ``j``'s,
        and ``(K,)`` at one point. A multi-population door hands it at two or more populations, and ``None`` means one
        population. It reaches a density term that declares ``cross_density`` through the primitive of a
        ``SeparableHamiltonian`` or ``CongestionHamiltonian`` as the library ships it (`_takes_the_rows_path`), never a
        family method (#2335).
    """

    t: float
    x: NDArray
    p: NDArray
    m: float | NDArray
    cross_density: NDArray | None = None

    @property
    def grad_u(self) -> NDArray:
        """Alias for ``p`` — the momentum is the value-function gradient ``∇u``."""
        return self.p


def _own_rows(m: Any) -> NDArray:
    """One population's rows: its own density alone, ``m[np.newaxis]``, at the same points as ``m`` (#2335)."""
    return np.asarray(m, dtype=float)[np.newaxis]


def _population_rows(stack: Any, count: int, where: str) -> NDArray:
    """A solver's flat multi-population stack, ``K * count`` values for ``count`` points, as ``(K, count)`` rows, one per
    population, which is how a density term reads ``cross_density`` (#2335)."""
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
    attributes standing in for what its class defines, a family method or anything else a reader reads (#3092)."""
    own = getattr(held, "__dict__", {})
    return sorted(name for name in own if any(name in vars(kind) for kind in type(held).__mro__))


def _why_the_cost_is_not_as_it_ships(held: Any, cost: type | tuple[type, ...]) -> str | None:
    """Why the control cost ``held`` is not one of ``cost`` as the library ships it, or ``None`` if it is: its type one of
    ``cost`` exactly, compared by identity, and no instance attribute that shadows its class (`_shadows`). A regularized cost
    (``regularize()``'s Moreau-Yosida envelope) is as shipped only when the cost it wraps is: a user's cost wrapped is
    still a user's cost (#2901). The cost half of `_why_not_as_it_ships`, which a reader that holds a cost and no
    Hamiltonian reads directly (#2901)."""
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
    """Why ``hamiltonian``'s control cost is not known to stand for it, or ``None`` when it is (#2901).

    A reader that takes a quantity from the cost, or from the Lagrangian derived from it, in place of the Hamiltonian's
    own methods reads it only for a ``SeparableHamiltonian`` or ``QuadraticMFGHamiltonian`` and a cost of ``cost``
    (default: every cost class the library ships), exactly as the library ships them (`_why_not_as_it_ships`). User
    ruling, 2026-11-11: the class rule, for the semi-Lagrangian DPP path, GFDM Howard and positive_qp_fan."""
    costs = (
        (QuadraticControlCost, L1ControlCost, BoundedControlCost, _MoreauYosidaControlCost) if cost is None else cost
    )
    return _why_not_as_it_ships(hamiltonian, classes=(SeparableHamiltonian, QuadraticMFGHamiltonian), cost=costs)


def _why_not_as_it_ships(
    hamiltonian: Any, classes: tuple[type, ...] | None = None, cost: type | tuple[type, ...] | None = None
) -> str | None:
    """Why ``hamiltonian`` is not one of ``classes`` as the library ships it, or ``None`` if it is one: the one owner of
    "as the library ships it" (#2335, #2914).

    A Hamiltonian ships as it is when its type is one of ``classes`` exactly, compared by identity, and its instance
    holds no attribute in its own ``__dict__`` that its class also defines (`_shadows`, #3092). With ``cost``, its
    control cost must also be of that type exactly, with no such attribute of its own (one type, or any of a tuple). ``classes`` defaults to ``SeparableHamiltonian`` and ``CongestionHamiltonian``,
    the set a library primitive reads its terms at a door's rows for (`_takes_the_rows_path`); `drift_is_the_control_costs`
    asks it with the classes whose drift is their control cost's. The check is by type, not by what a method reports,
    so a wrapper or a subclass reads as not shipped whatever it serves (#2915 review 1).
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
    (`_why_not_as_it_ships`, #2335)."""
    return _why_not_as_it_ships(hamiltonian) is None


def _takes_the_rows_path(hamiltonian: Any, state: HEvalState) -> bool:
    """Whether a library primitive reads its terms at the state's rows: the state carries a stack, and the Hamiltonian
    is `_as_it_ships`. Otherwise the primitive calls the public method with ``state.m`` (#2335). The library's own
    solves hand a stack at two or more populations only; a direct door call handed one at one population takes the
    rows path too."""
    return state.cross_density is not None and _as_it_ships(hamiltonian)


def _state_x(state: HEvalState) -> tuple[Any, ...]:
    """``state.x`` as a body reads it. Where ``p`` is one point's, of shape ``(d,)``, ``x`` is that one point, a tuple of
    scalars at ``d = 1`` too; otherwise a coordinate tuple, with ``d`` the last axis of ``p`` (#2875)."""
    if np.ndim(state.p) == 1 and np.ndim(state.x) <= 1:
        return point_tuple(state.x)
    return coordinate_tuple(state.x, np.shape(state.p)[-1])


@dataclass(frozen=True)
class HamiltonianValues:
    """Bundled Hamiltonian outputs for the convenience ``evaluate()`` pass (Issue #1071).

    Returned by :meth:`HamiltonianBase.evaluate` — a THIN convenience for explicit
    solvers (WENO/SL Lax-Friedrichs speed) and the future JAX spec that want ``H``
    and ``∂H/∂p`` (and σ) from one sweep. The implicit-Newton hot path does NOT use
    this; it calls the granular :meth:`HamiltonianBase.evaluate_H` /
    :meth:`HamiltonianBase.evaluate_dp` so the residual never computes ``∂H/∂p`` and
    the Jacobian never recomputes ``H``.

    ``∂H/∂m`` is deliberately NOT a field here — it is the separate
    :meth:`HamiltonianBase.dH_dm` (FP-coupling only), kept off this struct so the
    hot bundle stays a fixed-shape pytree.

    Attributes
    ----------
    H : NDArray
        Hamiltonian value, shape ``(N,)``.
    dH_dp : NDArray
        Momentum gradient ``∂H/∂p``, shape ``(N, d)``. Drift ``α* = -sign · ∂H/∂p``.
    volatility : NDArray
        PHYSICAL volatility σ, ALWAYS an array — shape ``(N,)`` (isotropic) or
        ``(N, d, d)`` (anisotropic). This is σ, NOT the diffusion coefficient
        ``D = σ²/2`` (folded at the stencil by ``diffusion_from_volatility``) and
        NOT a numerical viscosity (LLF/SUPG live at the solver level, never here).
    """

    H: NDArray
    dH_dp: NDArray
    volatility: NDArray


class Regularizer(Protocol):
    """Physics-only Hamiltonian regularizer (Issue #1071 scaffold).

    A value object that composes a *physical* regularization onto a Hamiltonian:
    Moreau–Yosida control-cost smoothing, anisotropic volatility, congestion
    mobility — terms whose strength ``epsilon`` vanishes on a chosen schedule, NOT
    with the mesh. Numerical viscosity (Local Lax–Friedrichs #1059, SUPG, SBP-SAT)
    is explicitly OUT of scope: it vanishes with the mesh, so it is a solver-level
    mixin consuming ``∂H/∂p`` + ``h``, never a Hamiltonian-level regularizer.

    Concrete regularizers land in later #1071 phases; this phase ships only the
    protocol + :meth:`HamiltonianBase.with_regularizer` composition hook.
    """

    epsilon: float

    def apply(self, h: HamiltonianBase) -> HamiltonianBase:
        """Return a NEW Hamiltonian with this regularization composed on."""
        ...


#: What each method's return is documented to be, for the refusals of ``checked_control`` and ``checked_value``
#: (#2875, #2901).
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
    """What ``source.<method>`` returned for ``p``, read only if it has p's shape (#2875).

    Every library read that uses what ``optimal_control``, ``evaluate_optimal_control``, ``dp`` or ``evaluate_dp``
    returns passes it through here, so no reader takes a return of another shape by reshaping, broadcasting or
    indexing it. Two construction checks read ``dp`` for other facts and are not readers here: the comparison of a
    batch read with its points, and the type check. Another shape is refused, naming the reader, the source and its
    method, the shapes of p and m handed, and the shape that came back; so is a return numpy cannot read as an array,
    and one of another shape that is not an array of numbers is named as such rather than as a shape. At a 0-d p such
    a return, ``None`` for instance, has p's shape () and passes; it fails at the reader's first arithmetic. One more
    form is admitted for now, a 0-d p answered with shape ``(1,)``, returned 0-d; the contract and why are in
    docs/user/CONVENTIONS.md, "What optimal_control and dp return".
    """
    return _checked_shape(alpha, np.shape(p), p=p, m=m, reader=reader, source=source, method=method, admit_1_at_0d=True)


def checked_value(value: Any, m: Any, *, reader: str, source: Any, p: Any = None, method: str = "__call__") -> NDArray:
    """What ``source.<method>`` returned for density ``m``, read only if it is one value per point, m's shape (#2901).

    ``checked_control``'s sibling for the methods whose return is one value per point, ``__call__`` and ``dm``: it shares
    that owner's contract table and the form of its refusal. A float m, one point, takes a value of shape (); an m of
    shape (N,), a batch, takes shape (N,). Another shape is refused, naming the reader, the source and its method, the
    shapes handed, and the shape that came back; so is a return numpy cannot read as an array. At a float m a return of
    shape () that is not a number, ``None`` for instance, passes here, and its reader decides: the one reader of
    ``validate_hamiltonian_consistency`` counts it as a probe the source could not be evaluated at.

    No other form is admitted. At the probes of ``validate_hamiltonian_consistency``, each of the library's own
    Hamiltonians returns a value of shape () for ``__call__`` and for ``dm`` (measured at 45fe3298 in #2901's stage 1c).
    In 1c only that check reads through here; the solvers' reads of the value come with #2875's stage 3.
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
    Abstract base for full MFG Hamiltonians H(t, x, p, m).

    This is the primary interface for class-based Hamiltonians in MFG.
    Unlike ControlCostBase (which handles only H(p)), Hamiltonian
    supports full state dependence including position x, density m, and time t.

    Key Features (Issue #673)
    -------------------------
    - Clean callable API: `H(t, x, p, m)` returns Hamiltonian value
    - Auto-differentiation: `dp()` and `dm()` computed automatically (#667)
    - Composable: Can wrap ControlCostBase for control cost component
    - Extensible: Subclass for custom state-dependent Hamiltonians
    - Symmetric duality: `to_lagrangian()` converts to Lagrangian (#651)

    Mathematical Background
    -----------------------
    The HJB equation in MFG is:

        -∂u/∂t + H(x, m, ∇u, t) = 0

    Where H typically has the form:

        H(t, x, p, m) = H_control(p) - V(t, x) - f(m)

    With:
    - H_control(p): Control cost term (e.g., ½|p|²/λ for quadratic)
    - V(t, x): Potential/running cost, cost-signed (#2375 ruling 3)
    - f(m): Density coupling (e.g., congestion)

    Parameters
    ----------
    finite_diff_eps : float
        Step size for finite difference derivatives (default: 1e-6)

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
    >>> H.dp(t, x, p, m)  # Get ∂H/∂p (auto-computed)
    >>> H.dm(t, x, p, m)  # Get ∂H/∂m (auto-computed)
    >>> L = H.legendre_transform()  # Convert to Lagrangian (Issue #651)

    See Also
    --------
    LagrangianBase : Running cost L(t, x, α, m)
    DualHamiltonian : Hamiltonian from Lagrangian via Legendre transform
    DualLagrangian : Lagrangian from Hamiltonian via inverse Legendre
    """

    # Whether this Hamiltonian's doors read a batch. No solver reads the flag: every batch path hands a batch whatever it
    # says, so a False Hamiltonian's batch read may raise, and the batch paths will raise on it at solve time. It changes
    # one thing, in `refuse_a_hamiltonian_whose_reads_disagree`: a door of a Hamiltonian that declares False and raises
    # on a batch is not compared there rather than refused. A batch read that disagrees with the method is refused either
    # way (#2901).
    reads_a_batch = True

    # The caller-supplied sources this class holds, by constructor parameter: the attribute that holds each and the
    # slots it is read with. `_refuse_a_non_finite_source` reads every one where a problem is built, and refuses a
    # non-finite value there by name (#2974). Each class declares what it adds; the reader merges the declarations along
    # the MRO (`held_sources`).
    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {}
    # The scalars this class's constructor refuses when NaN or infinite, by name ("<class>: <name> must be finite"),
    # which the owner therefore does not read (#2974).
    CHECKED_SCALARS: ClassVar[tuple[str, ...]] = ()
    # The constructor's other parameters that take a number, an array or a callable (`_value_parameter`), each with why
    # it is not read: a setting, or a source no solver reads (#2974). A parameter in none of the three declarations
    # fails test_a_non_finite_source_is_refused_where_it_enters_2974.py.
    NOT_HELD: ClassVar[dict[str, str]] = {
        "finite_diff_eps": "the step of the finite-difference derivatives: a setting",
        "population_index": "which population's rows a stacked density holds: an index, not a value",
    }

    @property
    def is_hamiltonian(self) -> bool:
        """Return True - this is a Hamiltonian operator."""
        return True

    @property
    def is_lagrangian(self) -> bool:
        """Return False - this is not a Lagrangian operator."""
        return False

    # === SINGLE-SOURCE CONTRACT (Issue #1071) ===

    def evaluate_H(self, state: HEvalState) -> NDArray:
        """Hamiltonian value ``H`` over a batch (Issue #1071 granular primitive).

        The single home for the batch ``H`` call that every HJB solver used to
        inline as ``np.asarray(H_class(t=t, x=x, p=p, m=m), dtype=float)``. This is the
        residual-path primitive: it computes ``H`` only and never touches
        ``∂H/∂p``. Returns a float ``ndarray`` shaped as ``__call__`` returns it
        (callers ``.ravel()`` / reshape as their assembly needs).
        """
        return np.asarray(self(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def evaluate_dp(self, state: HEvalState) -> NDArray:
        """Momentum gradient ``∂H/∂p`` over a batch (Issue #1071 granular primitive).

        The single home for the batch ``∂H/∂p`` call that HJB Jacobians used to
        inline as ``np.asarray(H_class.dp(t=t, x=x, p=p, m=m), dtype=float)``. This is the
        Jacobian-path primitive: it computes ``∂H/∂p`` only and never recomputes
        ``H``. Callers keep their own sign convention (drift ``α* = -∂H/∂p``).
        """
        return np.asarray(self.dp(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def evaluate_optimal_control(self, state: HEvalState) -> NDArray:
        """Optimal control ``α*`` over a batch: the FP velocity door's primitive, as :meth:`evaluate_dp` is the Jacobian's
        (#2335). This base reads ``optimal_control`` at the population's own density; a library family class whose terms
        may read every population's reads them here at the state's rows."""
        return np.asarray(self.optimal_control(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def dH_dm(self, state: HEvalState) -> NDArray:
        """Density derivative ``∂H/∂m`` over a batch (Issue #1071, FP-coupling only).

        Separate from the residual/Jacobian primitives — the FP source term, not the
        HJB hot path — so it stays off the :class:`HamiltonianValues` bundle.
        """
        return np.asarray(self.dm(x=_state_x(state), m=state.m, p=state.p, t=state.t), dtype=float)

    def evaluate(self, state: HEvalState, volatility: float | NDArray) -> HamiltonianValues:
        """Convenience: ``H``, ``∂H/∂p`` and the physical volatility σ in one bundle (Issue #1071).

        THIN wrapper composing :meth:`evaluate_H` + :meth:`evaluate_dp` + ``volatility``, for explicit solvers
        (WENO/SL Lax–Friedrichs speed) and the future JAX spec. NOT used by the implicit-Newton hot path, which calls
        the granular primitives so the residual never computes ``∂H/∂p`` and the Jacobian never recomputes ``H``.

        ``volatility`` is σ, a scalar, broadcast to one value per point of ``state``, or an array, returned as given. A
        non-finite value, ``None`` among them, is refused.
        """
        sig = np.asarray(volatility, dtype=float)
        if not np.all(np.isfinite(sig)):
            raise ValueError(f"HamiltonianBase.evaluate: volatility must be finite, got {volatility!r} (#3092)")
        if sig.ndim == 0:
            sig = np.full(int(np.asarray(state.x).shape[0]), float(sig))
        return HamiltonianValues(H=self.evaluate_H(state), dH_dp=self.evaluate_dp(state), volatility=sig)

    def with_regularizer(self, reg: Regularizer) -> HamiltonianBase:
        """Compose a PHYSICS-ONLY regularizer, returning a NEW Hamiltonian (Issue #1071).

        Functional composition scaffold for physical regularizers (Moreau–Yosida,
        anisotropic, congestion). Numerical viscosity (LLF/SUPG/SBP-SAT) is NOT a
        regularizer — it is a solver-level mixin (see :class:`Regularizer`). Concrete
        regularizers land in later #1071 phases.
        """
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
            Momentum ∇u at x, shape (d,)
        m : float | NDArray
            Density at x

        Returns
        -------
        float | NDArray
            The Hamiltonian's value, one per point and so of m's shape: shape () at a point, where m is a number, and
            shape (N,) for a batch of N (``checked_value``, #2901). A ``NetworkHamiltonian`` is read otherwise: its m
            is the density at every node, and it returns one value for the node it is handed.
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
        Compute ∂H/∂p (gradient w.r.t. momentum).

        This is used for:
        - Optimal control: α* = -sign * ∂H/∂p
        - Jacobian computation in Newton methods
        - Characteristic curves in semi-Lagrangian methods

        Default implementation uses finite differences (Issue #667).
        Override for analytic derivatives.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x, shape (d,)
        m : float | NDArray
            Density at x

        Returns
        -------
        NDArray
            Gradient ∂H/∂p, shape (d,) for single-point, (N, d) for batch
        """
        p_arr = np.asarray(p)
        if p_arr.ndim == 2:
            # Issue #929: Try vectorized batch FD first (2d batch evals),
            # fall back to per-point loop if __call__ doesn't support batch
            eps = self.finite_diff_eps
            N, d = p_arr.shape
            try:
                grad = np.zeros((N, d))
                for i in range(d):
                    p_plus = p_arr.copy()
                    p_plus[:, i] += eps
                    p_minus = p_arr.copy()
                    p_minus[:, i] -= eps
                    H_plus = np.asarray(self(x=x, m=m, p=p_plus, t=t), dtype=float).ravel()
                    H_minus = np.asarray(self(x=x, m=m, p=p_minus, t=t), dtype=float).ravel()
                    grad[:, i] = _central_difference(H_plus, H_minus, eps)
                return grad
            except (TypeError, ValueError) as batch_error:
                # __call__ doesn't support batch m — fall back to per-point loop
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
        Compute ∂H/∂m (derivative w.r.t. density).

        This appears in the FP equation source term and is needed
        for coupling the HJB-FP system correctly.

        Default implementation uses finite differences (Issue #667).
        Override for analytic derivatives.

        Supports both single-point and batch inputs (Issue #775).
        For batch: p.shape = (N, d), returns shape (N,).
        For single-point: p.shape = (d,), returns float.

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
            # Issue #929: Try vectorized batch FD first, fall back to per-point
            m_arr = np.asarray(m)
            eps = self.finite_diff_eps
            try:
                H_plus = np.asarray(self(x=x, m=m_arr + eps, p=p_arr, t=t), dtype=float).ravel()
                H_minus = np.asarray(self(x=x, m=m_arr - eps, p=p_arr, t=t), dtype=float).ravel()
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
        """Compute dH/dx (gradient w.r.t. position).

        Required for the full characteristic ODE system:
            dx/dt = dH/dp,  dp/dt = -dH/dx

        Default: central finite differences on __call__.
        Override for analytic (e.g., SeparableHamiltonian differentiates
        only the potential V(t, x)).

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
        Compute optimal control α* given state and momentum.

        The optimal control satisfies the first-order condition:
        - MINIMIZE: α* = -∂H/∂p (gradient descent on value)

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
        docs/user/CONVENTIONS.md, "What the Fokker–Planck solver receives" (#2903).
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
        Compute FD Jacobian components for Newton/policy iteration.

        Uses chain rule: ∂H/∂U_j = ∂H/∂p · ∂p/∂U_j

        This method connects the continuous derivative dp() with the discrete
        finite difference Jacobian used by HJB solvers for Newton iteration.

        Issue #700: Unifies Hamiltonian class with HamiltonianJacobians.

        Parameters
        ----------
        t : float
            Time
        x : tuple
            Position, a coordinate tuple: one entry per coordinate, each a scalar or an array
        p : NDArray
            Momentum ∇u at x (current gradient estimate)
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
            Dataclass with diagonal, lower, upper tridiagonal components

        Example
        -------
        >>> H = SeparableHamiltonian(control_cost=QuadraticControlCost(lambda_=1.0))
        >>> jac = H.jacobian_fd(t=0.0, x=x, p=p, m=m, dx=0.01, scheme="central")
        >>> # Use in Newton iteration:
        >>> A_diag = diffusion_diag + jac.diagonal
        >>> A_lower = diffusion_lower + jac.lower
        >>> A_upper = diffusion_upper + jac.upper
        """
        # Get ∂H/∂p from the class method
        dH_dp = checked_control(
            self.dp(x=x, m=m, p=p, t=t), p, reader="HamiltonianBase.jacobian_fd", source=self, m=m, method="dp"
        )
        # Issue #1068: use np.ndim() instead of hasattr(, "__len__") to detect arrays.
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

            H_plus = self(x=x, m=m, p=p_plus, t=t)
            H_minus = self(x=x, m=m, p=p_minus, t=t)
            grad[i] = _central_difference(H_plus, H_minus, eps)

        return grad

    def _finite_diff_dm(
        self,
        x: tuple[Any, ...],
        m: float | NDArray,
        p: NDArray,
        t: float,
    ) -> float:
        """Compute ∂H/∂m using central finite differences."""
        eps = self.finite_diff_eps
        m_scalar = float(m) if np.isscalar(m) else float(np.mean(m))

        H_plus = self(x=x, m=m_scalar + eps, p=p, t=t)
        H_minus = self(x=x, m=m_scalar - eps, p=p, t=t)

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

            H_plus = self(x=x_plus, m=m, p=p, t=t)
            H_minus = self(x=x_minus, m=m, p=p, t=t)
            grad[i] = _central_difference(H_plus, H_minus, eps)

        return grad

    # === REGULARIZATION (Issue #898) ===

    def is_smooth(self) -> bool:
        """Whether H is C^1 in p. Default True. Subclasses override."""
        return True

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> HamiltonianBase:
        """Return smoothed Hamiltonian. Subclasses with ControlCostBase override.

        Raises NotImplementedError for HamiltonianBase subclasses that don't
        have a control_cost component (e.g., DualHamiltonian, custom subclasses).
        SeparableHamiltonian and CongestionHamiltonian override this to smooth
        their control cost while preserving structure.

        Parameters
        ----------
        epsilon : float
            Regularization parameter.
        method : str
            Method name (default: "moreau-yosida").

        Returns
        -------
        HamiltonianBase
            Smoothed Hamiltonian. Returns self if already smooth.
        """
        if self.is_smooth():
            return self
        raise NotImplementedError(
            f"{type(self).__name__}.regularize() is not implemented. "
            "Hamiltonians with a control_cost component (SeparableHamiltonian, "
            "CongestionHamiltonian) support this out of the box."
        )

    # Issue #673: to_legacy_func() removed - use class-based API directly

    def legendre_transform(
        self,
        p_bounds: tuple[float, float] | None = None,
        n_search: int = 100,
    ) -> LagrangianBase:
        """
        Convert Hamiltonian to Lagrangian via Legendre transform.

        Computes L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }

        The Legendre transform is involutive: applying it twice recovers
        the original (up to convexification). This provides symmetric
        duality between H and L (Issue #651).

        Parameters
        ----------
        p_bounds : tuple[float, float] | None
            Bounds on momentum for numerical optimization.
            If None, uses (-10, 10) as default.
        n_search : int
            Number of points for grid search (default: 100)

        Returns
        -------
        LagrangianBase
            The Legendre-transformed Lagrangian (DualLagrangian)

        Examples
        --------
        >>> H = SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=2.0))
        >>> L = H.legendre_transform()
        >>> # L(α) = ½λ|α|² (recovered from H = ½|p|²/λ)
        >>> H_back = L.legendre_transform()  # Involutive: back to Hamiltonian
        """
        return DualLagrangian(
            hamiltonian=self,
            p_bounds=p_bounds or (-10.0, 10.0),
            n_search=n_search,
        )


# =============================================================================
# Lagrangian: Running cost L(t, x, α, m) with Legendre transform - Issue #651
# =============================================================================

#: Search box used by the numerical fallbacks when ``control_bounds()`` returns
#: None (A = R^d). It is a solver convenience, NOT a modelling statement: a
#: maximizer/minimizer landing on its edge means the box truncated the answer,
#: so the numerics raise rather than return a silently truncated value.
_FALLBACK_CONTROL_BOUNDS: tuple[float, float] = (-10.0, 10.0)


def search_box(declared: tuple[float, float] | None) -> tuple[tuple[float, float], bool]:
    """The box a numerical search over alpha runs on, and whether it is the fallback stand-in: ``declared``, the control
    set, or ``_FALLBACK_CONTROL_BOUNDS`` when it is ``None`` (A = R^d). The one owner of that decision, read by the
    numerical Legendre step and by HJB-SL's DPP (#3092)."""
    if declared is None:
        return _FALLBACK_CONTROL_BOUNDS, True
    return declared, False


#: The mark the constructor of a class that refuses writes once built sets on an instance of exactly that class (#3092).
_BUILT_AS_SHIPPED = "_built_as_shipped"


class _RefusesWritesOnceBuilt:
    """Refuses every attribute write once the constructor has returned, on an instance whose type is exactly the class
    whose constructor marked it (`_seal`): ``SeparableHamiltonian``, ``QuadraticMFGHamiltonian``, ``SeparableLagrangian``
    and ``DualHamiltonian`` (#3092). A problem's Hamiltonian and the Lagrangian a route prices beside it are built on one
    set of objects (`derive_the_hamiltonian_and_lagrangian`), and a write to one of them afterwards would change what
    some routes read and not others. A subclass's instances are never marked, since a subclass is not as the library
    ships it in any case. A copy or an unpickled instance carries the mark in its ``__dict__``."""

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get(_BUILT_AS_SHIPPED):
            raise TypeError(
                f"{type(self).__name__} refuses a write to {name} after construction (#3092): build a new "
                f"{type(self).__name__} with the value you want, and a new problem from it."
            )
        object.__setattr__(self, name, value)

    def _seal(self, cls: type) -> None:
        """Mark this instance as built, where its type is exactly ``cls``, the class whose constructor is returning."""
        if type(self) is cls:
            self.__dict__[_BUILT_AS_SHIPPED] = True


def _refuse_a_batch(lagrangian: Any, routine: str, name: str, value: NDArray) -> None:
    """Refuse ``value`` of two or more dimensions: the numerical Legendre step reads one point (#3092). Before #3092 the
    search ran at row 0 alone of a batch of shape (N, 1), with no error. A ``ValueError``, the class the batch readers meet
    from a Hamiltonian that does not read a batch (``reads_a_batch`` False)."""
    if value.ndim >= 2:
        raise ValueError(
            f"{type(lagrangian).__name__}.{routine} reads one point, and {name} has shape {value.shape}: its numerical "
            "Legendre step is one search per point (#3092)."
        )


class LagrangianBase(MFGOperatorBase):
    """
    Abstract base for Lagrangian (running cost) L(t, x, alpha, m).

    First-class MFG specification, parallel to HamiltonianBase.
    Users can specify either H or L; both provide optimal_control().

    Issue #904: Redesigned interface. Key additions:
    - ``optimal_control(t, x, p, m)`` -- same signature as HamiltonianBase
    - ``evaluate_hamiltonian(t, x, p, m)`` -- H value on-the-fly, no DualHamiltonian
    - ``proximal(tau, z)`` -- for ADMM/variational solvers
    - ``control_bounds()`` -- for semi-Lagrangian solver

    Duality: H(t, x, p, m) = sup_alpha { -p . alpha - L(t, x, alpha, m) }

    The numerical Legendre step, the default bodies of ``conjugate_argmax`` and ``proximal``, is a local search over
    alpha, which can stop at a local optimum unless L is convex in alpha. So it runs only for a subclass that declares
    ``convex_in_alpha = True``, on the class or on an instance; the declaration is its author's (#3092). A subclass
    that overrides ``conjugate_argmax`` with the closed form needs no declaration for ``DualHamiltonian``, and one that
    overrides ``proximal`` needs none for it. See docs/user/CONVENTIONS.md, "A Lagrangian's numerical Legendre step".

    Parameters
    ----------
    """

    #: Whether L is convex in alpha, the precondition of the numerical Legendre step (#3092). Only ``True`` or
    #: ``False`` is read: any other value is refused by name where the step would run.
    convex_in_alpha: bool = False

    # The caller-supplied sources this class holds, by constructor parameter: the attribute that holds each and the
    # slots it is read with. `_refuse_a_non_finite_source` reads every one where a problem is built, and refuses a
    # non-finite value there by name (#2974). Each class declares what it adds; the reader merges the declarations along
    # the MRO (`held_sources`).
    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {}
    # The scalars this class's constructor refuses when NaN or infinite, by name ("<class>: <name> must be finite"),
    # which the owner therefore does not read (#2974).
    CHECKED_SCALARS: ClassVar[tuple[str, ...]] = ()
    # The constructor's other parameters that take a number, an array or a callable (`_value_parameter`), each with why
    # it is not read: a setting, or a source no solver reads (#2974). A parameter in none of the three declarations
    # fails test_a_non_finite_source_is_refused_where_it_enters_2974.py.
    NOT_HELD: ClassVar[dict[str, str]] = {
        "finite_diff_eps": "the step of the finite-difference derivatives: a setting",
        "population_index": "which population's rows a stacked density holds: an index, not a value",
    }

    def __init_subclass__(cls, **kwargs):
        """Refuse a subclass that defines ``legendre_transform``: a problem's Hamiltonian is built by the derivation,
        which reads no ``legendre_transform`` (`the_hamiltonian_of`, #3092), so an override would be a Hamiltonian no
        route of a problem solves."""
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

    # === The precondition of the numerical Legendre step: one predicate (#3092) ===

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
        """Raise if a fallback-box search terminated on the box edge.

        When control_bounds() declares a real control set, hitting the edge is a
        genuine active constraint and is left alone. When the box is the
        _FALLBACK_CONTROL_BOUNDS stand-in, the edge carries no modelling meaning:
        the returned value is truncated, not optimal, so it must not be returned
        silently (Issue #1642 review).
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
        """∂H/∂p for H = sup_alpha { -p . alpha - L(t, x, alpha, m) } = L*(-p) -- MINUS its maximizer.

        **This is THE extension point for analytic subclasses.** Both
        optimal_control() and evaluate_hamiltonian() derive from it, so
        overriding it here supplies the closed form to both at once and keeps
        them on one sign convention. Overriding optimal_control() alone leaves
        evaluate_hamiltonian() on the numerical fallback.

        By the envelope theorem this equals dH/dp, which is NOT alpha*: the optimal
        control is alpha* = -dH/dp (Issue #1642, capability B5; #2375 ruling 5 dropped the
        direction factor, so the relation now holds for every L and not only even ones).
        Keeping the
        maximization in one place is what stops optimal_control() and
        evaluate_hamiltonian() from re-forking into private sign conventions --
        before #1642 they held opposite ones, and only the two errors cancelling
        made evaluate_hamiltonian() return the right number.

        Default: 1D scalar optimization via scipy, L-BFGS-B in nD. It runs only when the class declares
        ``convex_in_alpha = True`` (#3092), reads one point (a ``p`` of two or more dimensions is refused), and raises
        if the search terminates on the edge of the control_bounds() fallback box.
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
                return -(-p_val * a - float(self(x=x, alpha=alpha, m=m, t=t)))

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
            return -(-np.dot(p_arr.ravel(), alpha) - float(self(x=x, alpha=alpha, m=m, t=t)))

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
        """Compute the optimal control alpha*, the drift the agent applies.

        Same convention as HamiltonianBase.optimal_control() (Issue #1642):
        - MINIMIZE: alpha* = -dH/dp

        with dH/dp = -argmax_alpha { -p . alpha - L(t, x, alpha, m) } (#2375 ruling 5). Computed
        directly from L without constructing DualHamiltonian.

        Before #1642 this returned the bare argmax -- i.e. +p/lambda under
        MINIMIZE where HamiltonianBase and SeparableLagrangian both return
        -p/lambda -- so a subclass that did not override it got a drift of the
        wrong sign.

        Derives from conjugate_argmax(); **override that instead** for an
        analytic subclass. evaluate_hamiltonian() reads conjugate_argmax()
        directly, so an override placed here alone would not reach it.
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
        """H(t, x, p, m) = sup_alpha { -p . alpha - L(t, x, alpha, m) } = L*(-p).

        The convex conjugate, evaluated at its own maximizer. Matches
        DualHamiltonian.__call__ and the always-sup ControlCostBase.evaluate:
        the value is direction-free (Issue #1185).

        Evaluated at ``conjugate_argmax``, NOT at ``optimal_control`` -- those
        differ by the sense sign, so substituting one for the other flips the
        Hamiltonian's sign under MINIMIZE (Issue #1642). Analytic subclasses
        therefore override ``conjugate_argmax``, which both consumers read.

        Computes the Hamiltonian value on-the-fly without DualHamiltonian. It forms one number, so it refuses a ``p`` of
        two or more dimensions before it reads ``conjugate_argmax``, which a subclass may override with a closed form
        that reads a batch (#3092).
        """
        _refuse_a_batch(self, "evaluate_hamiltonian", "p", np.asarray(p))
        dH_dp = self.conjugate_argmax(x=x, m=m, p=p, t=t)
        # THE MAXIMISER IS -dH_dp, NOT dH_dp (#2375 ruling 5). H = sup{-p.a - L} is attained at
        # alpha* = -dH/dp, so L must be evaluated THERE. The pairing term is unaffected --
        # -p.alpha* = -p.(-dH_dp) = +p.dH_dp -- which is why only the second term moves and why a
        # careless port of this line stays green: for an even L, L(-dH_dp) == L(dH_dp) and the whole
        # expression is unchanged. `test_asymmetric_hamiltonian_is_conjugate_at_minus_p` is what
        # caught the half-done version, returning 1.265 where L*(-p) is 2.645.
        alpha_star = -dH_dp
        p_dot_alpha = float(np.sum(np.atleast_1d(p) * dH_dp))
        return p_dot_alpha - float(self(x=x, alpha=alpha_star, m=m, t=t))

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
        """Proximal of L: prox_{tau*L}(z) = argmin_alpha { L(alpha) + |alpha-z|^2/(2*tau) }.

        Required for ADMM and Chambolle-Pock variational solvers.
        Default: numerical (scipy). Override for closed-form.

        For separable L, only the control cost term matters (V, f don't
        depend on alpha), so x and m are unused.

        It runs only when the class declares ``convex_in_alpha = True`` (#3092): overriding ``conjugate_argmax`` does
        not admit it. It reads one point, so a ``z`` of two or more dimensions is refused. Raises if the search
        terminates on the edge of the control_bounds() fallback box -- the same truncation hazard as conjugate_argmax().
        """
        from scipy.optimize import minimize_scalar

        refusal = self._refusal_of_the_numerical_step("proximal")
        if refusal is not None:
            raise refusal
        z_arr = np.atleast_1d(z)
        _refuse_a_batch(self, "proximal", "z", z_arr)
        d = len(z_arr)
        bounds, used_fallback = self._resolve_search_bounds()

        # Dummy x, m if not provided
        if x is None:
            x = point_tuple(np.zeros(max(d, 1)))
        if m is None:
            m = 0.0

        if d == 1:
            z_val = float(z_arr.flat[0])

            def objective(a):
                alpha = np.array([a])
                return float(self(x=x, alpha=alpha, m=m, t=t)) + (a - z_val) ** 2 / (2 * tau)

            res = minimize_scalar(objective, bounds=bounds, method="bounded")
            _check_minimiser(
                res, f"{type(self).__name__}.proximal", "minimize_scalar (bounded)", f"z={z_val!r}, tau={tau!r}"
            )
            prox = np.array([res.x])
            self._reject_fallback_truncation(prox, used_fallback, "proximal")
            return prox

        from scipy.optimize import minimize as scipy_minimize

        def objective_nd(alpha):
            return float(self(x=x, alpha=alpha, m=m, t=t)) + np.sum((alpha - z_arr) ** 2) / (2 * tau)

        x0 = np.clip(z_arr, bounds[0], bounds[1])
        res = scipy_minimize(objective_nd, x0, bounds=[bounds] * d, method="L-BFGS-B")
        _check_minimiser(
            res, f"{type(self).__name__}.proximal", "minimize (L-BFGS-B)", f"z={z_arr.tolist()}, tau={tau!r}"
        )
        self._reject_fallback_truncation(res.x, used_fallback, "proximal")
        return res.x

    # === Semi-Lagrangian interface ===

    def control_bounds(self) -> tuple[float, float] | None:
        """Bounds on admissible control set A.

        Returns (a_min, a_max) or None if A = R^d (unbounded).
        Used by semi-Lagrangian solver and numerical optimization.
        """
        return None

    # === Legacy: Legendre transform ===

    def legendre_transform(self) -> HamiltonianBase:
        """The Hamiltonian of this Lagrangian, the one a problem described by it solves (`the_hamiltonian_of`, #3092):
        ``DualHamiltonian(self)``, which reads its ``evaluate_hamiltonian`` and ``conjugate_argmax``, the closed form
        where the subclass overrides ``conjugate_argmax`` and otherwise the numerical step, which needs
        ``convex_in_alpha = True``; for a ``SeparableLagrangian``, the ``SeparableHamiltonian`` on its control cost,
        potential and coupling."""
        return the_hamiltonian_of(self)


class SeparableLagrangian(_RefusesWritesOnceBuilt, LagrangianBase):
    """Separable Lagrangian: L(t, x, alpha, m) = L_control(alpha) + V(t, x) + f(m), V and f costs.

    The non-kinetic terms carry the OPPOSITE sign to the Hamiltonian's, so that this
    class is self-conjugate against its own ``evaluate_hamiltonian`` (Issue #1645).
    See the convention block on ``MFGOperatorBase`` for the derivation.

    Mirrors SeparableHamiltonian. Uses ControlCostBase for the control term,
    providing closed-form optimal_control, evaluate_hamiltonian, and proximal.

    Parameters
    ----------
    control_cost : ControlCostBase
        Control cost specification (Quadratic, L1, Bounded, etc.)
    potential : callable or None
        V(t, x). If None, V = 0.
    coupling : callable or None
        f(m). If None, f = 0.

    A problem described by it solves the ``SeparableHamiltonian`` built on its control cost, potential and coupling, and
    the routes that price a Lagrangian read one the library builds on that Hamiltonian's own objects
    (`derive_the_hamiltonian_and_lagrangian`, #3092). No method of this object is read on a problem's route, so a
    subclass is refused at class creation, and a write after construction is refused: subclass ``LagrangianBase`` with
    ``convex_in_alpha = True`` for a Lagrangian of your own, or give this class a control cost.
    """

    HELD_SOURCES: ClassVar[dict[str, tuple[str, Slots]]] = {
        "potential": ("_potential", POTENTIAL_SLOTS),
        "coupling": ("_coupling", DENSITY_SLOTS),
    }

    def __init_subclass__(cls, **kwargs):
        """Refuse every subclass (#3092): a problem reads no method of a ``SeparableLagrangian``, only its control cost,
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
        """L = L_control(alpha) + V(t, x) + f(m): V and f are costs (#2375 ruling 3).

        The non-kinetic terms carry the OPPOSITE sign to the Hamiltonian's (Issue #1645):
        H = sup_alpha { -p . alpha - L } (the form on ``MFGOperatorBase``), so if L = L_ctrl + W
        then H = H_ctrl - W, and the repo's HJB -d_t u + H_ctrl - V - f = 0 forces W = V + f.
        Giving V and f the same sign on both sides made this class non-self-conjugate against
        its own evaluate_hamiltonian by exactly 2(V+f).
        """
        L_ctrl = self.control_cost.lagrangian(np.atleast_1d(alpha))
        V = np.asarray(_bound_potential(self)(x=x, t=t)).item() if self._potential is not None else 0.0
        f_m = _read_of_the_density(self, "_coupling", m, _own_rows(m)) if self._coupling is not None else 0.0
        return L_ctrl + V + f_m

    def conjugate_argmax(self, t, x, p, m):
        """dH/dp = -alpha*, the control cost's closed form: minus ``control_cost.optimal_control(p)`` (#3092)."""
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
        """Admissible control set, owned by the control cost (Issue #1642, B3).

        Delegates to ``ControlCostBase.effective_domain()``. This replaced an
        isinstance ladder that re-derived the same answer -- a second owner of
        the admissible set. Do not re-introduce one here.
        """
        return self.control_cost.effective_domain()

    def as_hamiltonian(self) -> SeparableHamiltonian:
        """The ``SeparableHamiltonian`` on this Lagrangian's control cost, potential and coupling, the one a problem
        described by it solves (`the_hamiltonian_of`, #3092)."""
        return cast("SeparableHamiltonian", the_hamiltonian_of(self))


def the_hamiltonian_of(lagrangian: LagrangianBase) -> HamiltonianBase:
    """The Hamiltonian of ``lagrangian``, built by the library, the one every route of a problem described by it solves
    (#3092): for a ``SeparableLagrangian``, the ``SeparableHamiltonian`` on its control cost, potential and coupling; for
    any other ``LagrangianBase``, ``DualHamiltonian(lagrangian)``. It reads no method of ``lagrangian`` to build it, so
    ``legendre_transform`` and ``as_hamiltonian`` return what it returns."""
    if isinstance(lagrangian, SeparableLagrangian):
        return SeparableHamiltonian(
            control_cost=lagrangian.control_cost,
            potential=lagrangian._potential,
            coupling=lagrangian._coupling,
        )
    return DualHamiltonian(lagrangian)


class DualHamiltonian(_RefusesWritesOnceBuilt, HamiltonianBase):
    """
    The Hamiltonian of a Lagrangian, H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }   (#2375 ruling 5).

    It keeps no search of its own: ``__call__`` reads the Lagrangian's ``evaluate_hamiltonian`` and ``dp`` its
    ``conjugate_argmax``, the one owner of the Legendre step, over the Lagrangian's ``control_bounds()`` (#3092). It
    takes a ``LagrangianBase``. Where it is built, it refuses one that neither declares ``convex_in_alpha = True`` nor
    overrides ``conjugate_argmax``. An override that hands the call to the default body with ``super()`` is admitted
    there, and an undeclared Lagrangian is then refused at the first default body it reaches.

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

    # The owner's numerical step reads one point and refuses a batch (#3092), which a problem does not compare (#2901).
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
        """H(t, x, p, m) = sup_α { -p·α - L(t, x, α, m) }, the Lagrangian's ``evaluate_hamiltonian`` (#3092)."""
        return self.lagrangian.evaluate_hamiltonian(t=t, x=x, p=p, m=m)

    def dp(
        self,
        t: float,
        x: tuple[Any, ...],
        p: NDArray,
        m: float | NDArray,
    ) -> NDArray:
        """
        Compute ∂H/∂p = -α*, the Lagrangian's ``conjugate_argmax`` (#3092).

        By the envelope theorem applied to H = sup_α { -p·α - L }, ∂H/∂p is the NEGATIVE
        of the maximiser, so ``optimal_control`` (= -dp on ``HamiltonianBase``) returns α*.
        """
        return self.lagrangian.conjugate_argmax(t=t, x=x, p=p, m=m)


class DualLagrangian(LagrangianBase):
    """
    Lagrangian defined via inverse Legendre transform of a Hamiltonian.

    This class computes L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }   (#2375 ruling 5)
    numerically for general Hamiltonians. It is the "dual" of a given
    Hamiltonian in the sense of Legendre/convex duality.

    For separable quadratic Hamiltonians, the inverse transform gives
    back the quadratic Lagrangian analytically.

    Parameters
    ----------
    hamiltonian : HamiltonianBase
        The Hamiltonian to inverse-transform
    p_bounds : tuple[float, float]
        Bounds on momentum for optimization
    n_search : int
        Number of points for initial grid search

    See Also
    --------
    DualHamiltonian : Hamiltonian created from Lagrangian via Legendre transform
    HamiltonianBase.legendre_transform : Symmetric operation (H → L)
    """

    # A supremum over p of functions affine in alpha, so convex in alpha: its numerical Legendre step is admitted (#3092).
    # Its n-D search over p is the true supremum only where H is convex in p (#1644).
    convex_in_alpha = True

    NOT_HELD: ClassVar[dict[str, str]] = {
        "p_bounds": "a search interval of the numerical Legendre transform: a setting",
        "n_search": "the size of that search: a setting",
    }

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

        L(t, x, α, m) = sup_p { -p·α - H(t, x, p, m) }   (#2375 ruling 5)
        """
        d = alpha.shape[0] if alpha.ndim > 0 else 1
        alpha_flat = np.atleast_1d(alpha)

        # For 1D, use simple grid search
        if d == 1:
            p_grid = np.linspace(self.p_bounds[0], self.p_bounds[1], self.n_search)
            values = np.array(
                [
                    -float(p) * float(alpha_flat[0]) - float(self.hamiltonian(x=x, m=m, p=np.array([p]), t=t))
                    for p in p_grid
                ]
            )

            # L is the convex conjugate evaluated at -alpha: H*(-alpha) = sup_p { -p.alpha - H(p) },
            # direction-free (matches the d>1 branch below and
            # d_alpha's argmax). Issue #1185.
            return float(np.max(values))

        # For higher dimensions, use scipy if available
        try:
            from scipy.optimize import minimize as scipy_minimize

            def neg_objective(p):
                return -(-np.dot(p, alpha_flat) - float(self.hamiltonian(x=x, m=m, p=p, t=t)))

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
                val = -np.dot(p, alpha_flat) - float(self.hamiltonian(x=x, m=m, p=p, t=t))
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
        """Compute ∂L/∂m using finite differences."""
        eps = self.finite_diff_eps
        m_scalar = float(m) if np.isscalar(m) else float(np.mean(m))

        L_plus = self(x=x, alpha=alpha, m=m_scalar + eps, t=t)
        L_minus = self(x=x, alpha=alpha, m=m_scalar - eps, t=t)

        return float(_central_difference(L_plus, L_minus, eps))

    def _find_optimal_p(
        self,
        x: tuple[Any, ...],
        alpha: NDArray,
        m: float | NDArray,
        t: float,
    ) -> NDArray:
        """Return ∂L/∂α for L = sup_p { -p·α - H }, i.e. MINUS the maximising p (#2375 ruling 5)."""
        d = alpha.shape[0] if alpha.ndim > 0 else 1
        alpha_flat = np.atleast_1d(alpha)

        if d == 1:
            p_grid = np.linspace(self.p_bounds[0], self.p_bounds[1], self.n_search)
            values = np.array(
                [
                    -float(p) * float(alpha_flat[0]) - float(self.hamiltonian(x=x, m=m, p=np.array([p]), t=t))
                    for p in p_grid
                ]
            )
            best_idx = np.argmax(values)
            # The maximiser of a NaN value is undefined (#2975), so the argmax is NaN with it rather than a grid point.
            return -np.array([p_grid[best_idx] if np.isfinite(values[best_idx]) else np.nan])

        # Higher dimensions: scipy or grid
        try:
            from scipy.optimize import minimize as scipy_minimize

            def neg_objective(p):
                return -(-np.dot(p, alpha_flat) - float(self.hamiltonian(x=x, m=m, p=p, t=t)))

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
                val = -np.dot(p, alpha_flat) - float(self.hamiltonian(x=x, m=m, p=p, t=t))
                if val > best_val:
                    best_val = val
                    best_p = p

            return -best_p


# ============================================================================
# Concrete Implementations
# ============================================================================


class SeparableHamiltonian(_RefusesWritesOnceBuilt, HamiltonianBase):
    """
    Separable Hamiltonian: H(t, x, p, m) = H_control(p) - V(t, x) - f(m).

    This is the most common form in MFG, where:
    - H_control(p): Control cost (from ControlCostBase)
    - V(t, x): State cost (see sign-convention note below)
    - f(m): Density coupling term

    The separability allows efficient computation and analytic derivatives.

    Sign convention (#2375 ruling 3)
    --------------------------------
    Every term is cost-signed: ``V`` and ``f`` are what the agent pays, so they enter ``H`` with a
    minus sign and the HJB reads ``-d_t u + H_control(p) = V + f + S``. A positive ``V`` raises
    ``u`` and repels. The library is minimisation-only (#2373).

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
    potential : Callable[[NDArray, float], float] | None
        Potential V(t, x), a cost; it enters H as -V. If None, V = 0. See "Sign convention"
        above: a bowl with its minimum at x_c attracts.
    coupling : Callable[[float | NDArray], float | NDArray] | None
        Density coupling f(m), a cost; it enters H as -f. If None, f = 0.
    coupling_dm : Callable[[float | NDArray], float | NDArray] | None
        Derivative df/dm. If None, computed via finite differences.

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
    NOT_HELD: ClassVar[dict[str, str]] = {
        "coupling_dm": "read as dm, which no grid solver reads (#2901's census)",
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
        soft wall composed into a copy of the Hamiltonian it was given (`derive_the_hamiltonian_and_lagrangian`, #3092)."""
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

        Supports both single-point and batch inputs (Issue #775).
        For batch: p.shape = (N, d), returns shape (N,).
        For single-point: p.shape = (d,), returns float.
        """
        return self._value(t, x, p, m, _own_rows(m))

    def _value(self, t: float, x: tuple[Any, ...], p: NDArray, m: float | NDArray, rows: NDArray) -> float | NDArray:
        """``__call__``'s body, its coupling reading every population's density ``rows`` beside the own ``m``: the own
        row from ``__call__``, a door's stack from :meth:`evaluate_H` (#2335)."""
        p_arr = np.atleast_1d(p)
        is_batch = p_arr.ndim == 2

        # Control cost term: evaluate() always returns finite values (Issue #898)
        H_control = self.control_cost.evaluate(p_arr)
        if not is_batch and isinstance(H_control, np.ndarray):
            H_control = float(H_control.sum())

        # Potential term (Issue #929: auto-detect vectorized callable)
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
        state's rows (#2335); otherwise ``__call__`` with ``state.m``."""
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
        dH/dp from control cost component. No isinstance dispatch (Issue #898).

        For separable H, dH/dp depends only on p (not x, m, t).
        Delegates to control_cost.dp(p) which each subclass implements.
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

        Supports both single-point and batch inputs (Issue #775).
        For batch: p.shape = (N, d), returns shape (N,).
        For single-point: p.shape = (d,), returns float.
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
        """dH/dx = -grad_V(t, x) for separable H.

        Only the potential V(t, x) depends on x, and it enters H as -V. The control cost H_kin(p)
        and coupling f(m) are independent of x.

        Uses FD on the potential callable. Returns zero if no potential.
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
        Optimal control from the control cost specification.

        For separable Hamiltonians, optimal control depends only on p,
        not on x, m, or t.
        """
        return self.control_cost.optimal_control(np.atleast_1d(p))

    def is_smooth(self) -> bool:
        """Delegates to control cost component."""
        return self.control_cost.is_smooth()

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> SeparableHamiltonian:
        """Smooth the control cost, preserving separable structure."""
        if self.is_smooth():
            return self
        return SeparableHamiltonian(
            control_cost=self.control_cost.regularize(epsilon, method),
            potential=self._potential,
            coupling=self._coupling,
            coupling_dm=self._coupling_dm,
        )


class CongestionHamiltonian(HamiltonianBase):
    """
    Non-separable Hamiltonian with density-dependent kinetic cost (Issue #782).

    H(t, x, p, m) = |p|^2 / (2*lambda*c(m)) - V(t, x) - f(m)

    The congestion factor c(m) modifies the kinetic term, making movement
    costlier in high-density regions (multiplicative congestion). Unlike
    SeparableHamiltonian where the kinetic term |p|^2/(2*lambda) is independent
    of density, here c(m) couples density into the velocity cost.

    Congestion as Gomes, Pimentel and Voskanyan state it (*Regularity Theory for Mean-Field Game Systems*, p. 116),
    H = (m^alpha / gamma) * (|p| / m^alpha)^gamma with 1 <= gamma < 2 and 0 < alpha < 1, is this family at gamma = 2:
    ``congestion_factor=lambda m: m**alpha`` with a control cost of 1 gives |p|^2 / (2 m^alpha). gamma = 2 sits outside
    the hypotheses of the section cited.

    Parameters
    ----------
    control_cost : ControlCostBase
        Control cost specification (provides lambda for kinetic term)
    congestion_factor : callable
        c(m) -> float or ndarray. Must be positive for all valid densities.
        Example: ``lambda m: 1 + gamma * domain_volume * m``
    congestion_factor_dm : callable or None
        c'(m) -> float or ndarray. Derivative of congestion factor.
        If None, finite differences are used for dm().
    potential : callable or None
        V(t, x) -> float. Spatial potential term.
    coupling : callable or None
        f(m) -> float or ndarray. Additive density coupling term.
    coupling_dm : callable or None
        f'(m) -> float or ndarray. Derivative of coupling.

    Examples
    --------
    Standard multiplicative congestion (velocity reduction by crowd density):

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
    NOT_HELD: ClassVar[dict[str, str]] = {
        "congestion_factor_dm": "read as dm, which no grid solver reads (#2901's census)",
        "coupling_dm": "read as dm, which no grid solver reads (#2901's census)",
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
        Evaluate H = |p|^2 / (2*lambda*c(m)) - V(t, x) - f(m).

        Supports both single-point and batch inputs (Issue #775).
        For batch: p.shape = (N, d), returns shape (N,).
        For single-point: p.shape = (d,), returns float.
        """
        return self._value(t, x, p, m, _own_rows(m))

    def _value(self, t: float, x: tuple[Any, ...], p: NDArray, m: float | NDArray, rows: NDArray) -> float | NDArray:
        """``__call__``'s body, its congestion factor and coupling reading every population's density ``rows`` beside the
        own ``m``: the own row from ``__call__``, a door's stack from :meth:`evaluate_H` (#2335)."""
        p_arr = np.atleast_1d(p)
        is_batch = p_arr.ndim == 2

        # Kinetic term: H_control(p) / c(m).  evaluate() always finite (Issue #898)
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
        Compute dH/dp = p / (lambda * c(m)).

        For quadratic control cost H_kinetic = |p|^2/(2*lambda*c(m)),
        the derivative is p/(lambda*c(m)).

        Returns shape (d,) for single-point, (N, d) for batch.
        """
        return self._dp(p, m, _own_rows(m))

    def _dp(self, p: NDArray, m: float | NDArray, rows: NDArray) -> NDArray:
        """``dp``'s body, its congestion factor reading every population's density ``rows`` beside the own ``m`` (#2335)."""
        p_arr = np.atleast_1d(p)
        is_batch = p_arr.ndim == 2

        # Congestion factor c(m)
        if is_batch:
            c_m = _read_of_the_density(self, "_congestion_factor", m, rows, p_arr.shape[0])
        else:
            c_m = _read_of_the_density(self, "_congestion_factor", m, rows)

        # Delegate to control_cost.dp(), then divide by c(m) (Issue #898), its return checked before the division
        # broadcasts it (#2875)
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
        rows (#2335); otherwise ``__call__`` with ``state.m``."""
        if not _takes_the_rows_path(self, state):
            return super().evaluate_H(state)
        return np.asarray(self._value(state.t, _state_x(state), state.p, state.m, state.cross_density), dtype=float)

    def evaluate_dp(self, state: HEvalState) -> NDArray:
        """The Jacobian door's primitive: on `_takes_the_rows_path`, the library body with the congestion factor reading
        the state's rows (#2335); otherwise ``dp`` with ``state.m``."""
        if not _takes_the_rows_path(self, state):
            return super().evaluate_dp(state)
        return np.asarray(self._dp(state.p, state.m, state.cross_density), dtype=float)

    def evaluate_optimal_control(self, state: HEvalState) -> NDArray:
        """The FP velocity door's primitive: on `_takes_the_rows_path`, the library body's ``-dp`` with the congestion
        factor reading the state's rows (#2335); otherwise ``optimal_control`` with ``state.m``."""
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
        Compute dH/dm = -c'(m) * H_control(p) / c(m)^2 - f'(m).

        Uses control_cost.evaluate(p) instead of hardcoded |p|^2/(2*lambda).
        No isinstance dispatch (Issue #898).
        """
        p_arr = np.asarray(p)
        is_batch = p_arr.ndim == 2

        # Kinetic contribution to dm (requires congestion_factor_dm)
        if self._congestion_factor_dm is not None:
            # H_control(p) via evaluate() -- works for any ControlCostBase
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
        Optimal control: alpha* = -sign * dH/dp.

        For congestion Hamiltonian, the optimal control depends on density m
        (unlike separable case where it only depends on p).
        """
        return -self.dp(x=x, m=m, p=p, t=t)

    def is_smooth(self) -> bool:
        """Delegates to control cost component."""
        return self.control_cost.is_smooth()

    def regularize(self, epsilon: float, method: str = "moreau-yosida") -> CongestionHamiltonian:
        """Smooth the control cost, preserving congestion structure."""
        if self.is_smooth():
            return self
        return CongestionHamiltonian(
            control_cost=self.control_cost.regularize(epsilon, method),
            congestion_factor=self._congestion_factor,
            congestion_factor_dm=self._congestion_factor_dm,
            potential=self._potential,
            coupling=self._coupling,
            coupling_dm=self._coupling_dm,
        )


class QuadraticMFGHamiltonian(SeparableHamiltonian):
    """
    Standard quadratic MFG Hamiltonian: H = ½c|p|² - V(x) - m².

    This is the Hamiltonian used when no custom hamiltonian_func is provided
    in MFGComponents. It represents the most common form in MFG literature:

    - Quadratic control cost: H_control = ½c|p|²
    - Optional potential: V(t, x)
    - Quadratic density coupling (congestion, a cost): f(m) = m²

    Parameters
    ----------
    coupling_coefficient : float
        Coefficient c > 0 in ½c|p|² (default: 1.0). The control cost is λ = 1/c; c ≤ 0 describes no quadratic
        control cost and is refused (#2980).
    potential : Callable | None
        Potential V(t, x) (default: None, meaning V=0)

    Notes
    -----
    The default coupling f(m) = m² gives ∂H/∂m = -f'(m) = -2m.
    This Hamiltonian leads to the classical optimal control:
    α* = -c·p.
    """

    CHECKED_SCALARS: ClassVar[tuple[str, ...]] = ("coupling_coefficient",)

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
            # c = 0 is no control cost, and c < 0 makes ½c|p|² concave in p (#2980).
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
    Factory function to create Hamiltonians by type name.

    Parameters
    ----------
    hamiltonian_type : str
        One of: "quadratic", "l1", "bounded", "default", "separable"
    **kwargs
        Type-specific parameters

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


#: The doors the solvers read, each with the method it must agree with and the readers that hand it each form, at one
#: point and on a batch (#2901's plan revision, from the call sites at ad5a7726): HJB-SL's `_sl_value_update` reads the value
#: and dp doors at one point, and the HJB batch paths on a batch; only `compute_fp_velocity_field` reads the control door,
#: on a batch. None means no reader hands that form, and the door is not compared in it. No library caller reads the
#: ``dH_dm`` door or ``evaluate``.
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

#: The order a batch's rows take the consistency check's six probes in, as indices into `_consistency_probes`' order
#: (m = 0.5 with the p scales 0, 0.4157 and -1.3691, then m = 1 with the same three): p runs a, b, c, b, c, a. Row i of
#: batch j reads probe ``_BATCH_PROBE_ORDER[(i + j) % 6]``, so every (node, probe) pair falls in exactly one batch, and
#: two nodes read different p in at least one batch. In the probes' own order, nodes 3 apart would read the same p in
#: every batch (#2901's plan revision addendum). It must be a permutation of 0 to 5, or some probe reaches no batch;
#: nothing checks that.
_BATCH_PROBE_ORDER = (0, 1, 2, 4, 5, 3)


def refuse_a_hamiltonian_whose_reads_disagree(
    hamiltonian: HamiltonianBase, grid: NDArray, times: Sequence[float] = (0.0,), unwalled: Any = None
) -> None:
    """Refuse a Hamiltonian whose doors read another Hamiltonian than its methods (#1884, #2481, #2875, #2901).

    The solvers read the doors in the forms `_DOORS` names with their readers: HJB-SL's `_sl_value_update` hands
    ``evaluate_H`` and ``evaluate_dp`` one point, the HJB batch paths hand them a batch, and ``evaluate_optimal_control``'s
    one reader, `compute_fp_velocity_field`, hands it a batch. A problem compares each door with its method, ``__call__``,
    ``dp`` and ``optimal_control``, read at each row alone as the consistency check reads it, at each of ``times``, in the
    forms its readers hand it:

    - the rows: x the consistency check's probe nodes of ``grid`` (`_probe_nodes`), with the node where the soft wall is
      largest when ``unwalled``, the Hamiltonian before the wall was composed, is given; (m, p) the check's six probes
      (`_consistency_probes`). Row i of batch j reads probe ``_BATCH_PROBE_ORDER[(i + j) % 6]``, so every (node, probe)
      pair falls in exactly one batch, and two nodes read different p in at least one batch. With more than six rows,
      two nodes whose indices differ by 6 read the same probe in every batch. A row at which the method cannot be read
      is left out, so a batch holds every probe node, three or more on every grid but a one-dimensional grid of two
      nodes, which gives two, less the rows left out. A batch left with fewer than two rows is not handed, so no batch
      of one is, and its readable pairs are not compared on a batch. Rows left out can also leave two nodes together
      only in batches where they read the same p, which a sweep found in 3-D alone (#2968's review 3);
    - a batch: each row of the door's read against the method at that row;
    - a point, for the value and dp doors: the door read alone at each row, ``p`` of shape ``(d,)`` and ``m`` a number,
      against the method there.

    A Hamiltonian written for one point gives a wrong solve on a batch path, and not always an error: ``0.5*p[0]**2``
    reads node 0's momentum at every node, and Newton converges cleanly to that wrong equation (measured 0.962 off the
    per-point solve, with no inner failure). A door overridden to read another Hamiltonian than its method makes the
    solvers read two: a doubled control door moved M by 0.478 (#2901).

    Every read goes through the checks' one reader, `_read_source`, and a return the owner of its shape refuses is
    refused. A disagreement is refused (`_refuse_unless_equal`). ``evaluate_H`` and ``__call__`` are one function, so
    nothing beyond roundoff is allowed between them. ``dp`` and the control may be finite differences of H, as
    ``HamiltonianBase``'s are, and then carry H's roundoff divided by the step: measured 2.2e-10 between ``dp`` on a batch
    and at its rows, on values of order 1 (#2901). So their doors are compared above the consistency check's noise floor,
    row by row: ``_WITNESS_NOISE_SAFETY * eps * max(1, |H| at the row) / finite_diff_eps``, about 2.2e-6 at |H| ~ 1 and
    the default step, so a large H at one row loosens no other row. At a row, a door that differs from its method by less
    than that is not seen. A door that raises where its method reads is refused, naming the reader that hands it that
    form, except on a batch when the Hamiltonian declares ``reads_a_batch`` False: that is the declaration holding,
    and the batch paths will raise on it at solve time, so a batch read that raised is skipped. A batch read that
    returns a row disagreeing with its method is refused whatever the flag says, since no solver reads it; so is a
    refusal of a callable it holds (`CallableRefusedError`), which reaches the caller as raised, except a
    `SourceShapeError`: the clauses here that take it raise a ``ValueError`` holding it, or at the largest wall node
    leave it to `validate_composed_wall` (#3052's stage 1 leaves them; stage 2a's PR takes them). Rows at which the
    method cannot be read are warned about once per door; the consistency check reports the method. On a network
    geometry its caller does not call it: no grid probe applies there (`_has_a_grid_probe`).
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
        the differencing noise of H at that row, so a large H at one row loosens no other row (#2901)."""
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
                # be read at; numbered by the rows left in, a pair could fall in none (#2901's plan revision addendum).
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
