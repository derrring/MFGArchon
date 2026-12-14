"""#3092: a user Lagrangian's numerical Legendre step runs only on a Lagrangian that declares itself convex in alpha
(user ruling, 2026-12-11, #3088 comment 7615370272; #3092's plan v1.3, comment 7644610897, approved in 7644619303).

The step is a local search over alpha, which can stop at a local optimum on a non-convex L. Two ways in: override
``conjugate_argmax`` with the closed form, or declare ``convex_in_alpha = True``. Each test names its class
(AGENTS.md § *Admission*) and the source of its expected value.
"""

from __future__ import annotations

import logging
import warnings

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.core import hamiltonian as hm
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _problem(lagrangian: hm.LagrangianBase) -> MFGProblem:
    components = MFGComponents(
        lagrangian=lagrangian,
        m_initial=lambda x: 1.0 + 0.0 * np.asarray(x[0], dtype=float),
        u_terminal=lambda x: (np.asarray(x[0], dtype=float) - 0.5) ** 2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.CRITICAL)
        try:
            grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[21], boundary_conditions=no_flux_bc(dimension=1))
            return MFGProblem(geometry=grid, T=0.5, Nt=10, volatility=0.3, components=components)
        finally:
            logging.disable(logging.NOTSET)


class _CosineL(hm.LagrangianBase):
    """L(a) = a²/2 + 2 cos(3a) + 0.3 a on (-4, 4): not convex in a, and it does not declare itself so."""

    def __call__(self, t, x, alpha, m):
        a = np.atleast_1d(np.asarray(alpha, dtype=float))
        return float(0.5 * np.sum(a**2) + 2.0 * np.sum(np.cos(3.0 * a)) + 0.3 * np.sum(a))

    def control_bounds(self):
        return (-4.0, 4.0)


class _BoxedQuadraticL(hm.LagrangianBase):
    """L(a) = a²/2 on the control set (-1, 1), declared convex."""

    convex_in_alpha = True

    def __call__(self, t, x, alpha, m):
        return 0.5 * float(np.sum(np.asarray(alpha, dtype=float) ** 2))

    def control_bounds(self):
        return (-1.0, 1.0)


def test_a_problem_built_from_an_undeclared_non_convex_lagrangian_is_refused_by_name():
    """Class 1. Regression: the step runs on an undeclared L. The problem then builds, and its H is the local search's
    value, below the supremum where the search stops in another basin; the evidence comment on #3092 prints it against
    a dense scan. The refusal is a ``TypeError`` naming the Lagrangian's class."""
    with pytest.raises(TypeError, match="_CosineL"):
        _problem(_CosineL())


def test_a_declared_lagrangians_h_is_the_supremum_over_its_control_set():
    """Class 2. For L = a²/2 on (-1, 1), H(p) = sup_{|a|<1} {-p a - a²/2} is p²/2 for |p| <= 1 and |p| - 1/2 beyond:
    H(3) = 2.5 and H(0.2) = 0.02, a closed form. The fallback box (-10, 10), or any box containing -3, gives
    H(3) = 4.5. The tolerance is the bounded search's: it stops within its default ``xatol`` of the edge, and that
    moves H(3) by under 1e-4."""
    h = _problem(_BoxedQuadraticL()).hamiltonian_class
    x, m = (0.5,), 1.0
    assert h(t=0.0, x=x, p=np.array([3.0]), m=m) == pytest.approx(2.5, abs=1e-4)
    assert h(t=0.0, x=x, p=np.array([0.2]), m=m) == pytest.approx(0.02, abs=1e-8)


def test_the_numerical_step_refuses_a_batch_by_name():
    """Class 1. Regression: the step reads a batch. ``evaluate_hamiltonian`` on a ``p`` of shape (4, 1) then returns
    one number for the four rows, which is none of their H values, with no error; the evidence comment on #3092 prints
    it at 2c9e261c and with this check removed. The refusal is a ``ValueError`` naming the shape."""
    p = np.array([[0.1], [0.5], [2.0], [3.0]])
    with pytest.raises(ValueError, match=r"\(4, 1\)"):
        _BoxedQuadraticL().evaluate_hamiltonian(t=0.0, x=(0.5,), p=p, m=1.0)


def test_a_separable_lagrangian_subclass_overriding_call_is_refused_where_it_is_defined():
    """Class 1. Regression: the subclass builds. Its problem's H is then the one built on its control cost, potential
    and coupling, and the override changes no result; the evidence comment on #3092 prints that H against the
    override's conjugate. The refusal is a ``TypeError`` naming the class: every subclass is refused."""
    with pytest.raises(TypeError, match=r"_OwnCall"):

        class _OwnCall(hm.SeparableLagrangian):
            def __call__(self, t, x, alpha, m):
                return 2.0 * super().__call__(t=t, x=x, alpha=alpha, m=m)
