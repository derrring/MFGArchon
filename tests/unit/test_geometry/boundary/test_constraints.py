"""What a bound on a field does to a node short of it, at it and past it, from the definition of the constraint."""

import pytest

import numpy as np

from mfgarchon.geometry.boundary import BilateralConstraint, ObstacleConstraint

U, TOL = np.array([-2.0, -1.0 - 1e-6, -1.0, 0.0, 1.0, 1.0 + 1e-6, 2.0]), 1e-4
ONE = np.ones(7)
HERE = np.array([False, True, True, True, True, True, False])
CASES = {
    # the constraint, the projection of U, where it binds, and where U is not feasible
    "at least -1": (ObstacleConstraint(-ONE, "lower"), np.maximum(U, -1.0), [1, 1, 1, 0, 0, 0, 0], [0]),
    "at most 1": (ObstacleConstraint(ONE, "upper"), np.minimum(U, 1.0), [0, 0, 0, 0, 1, 1, 1], [6]),
    "between them": (BilateralConstraint(-ONE, ONE), np.clip(U, -1.0, 1.0), [1, 1, 1, 0, 1, 1, 1], [0, 6]),
    "no bound": (ObstacleConstraint(-np.inf * ONE, "lower"), U, [0, 0, 0, 0, 0, 0, 0], []),
    "between them, here": (
        BilateralConstraint(-ONE, ONE, HERE),
        np.where(HERE, np.clip(U, -1.0, 1.0), U),
        [0, 1, 1, 0, 1, 1, 0],
        [],
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_a_node_past_a_bound_binds_and_is_brought_to_it(name):
    """An active-set method reads iterates that are not feasible yet, so the node to bring back is in the active set."""
    constraint, projected, binds, infeasible = CASES[name]
    np.testing.assert_array_equal(constraint.project(U), projected)
    np.testing.assert_array_equal(constraint.get_active_set(U, TOL), np.array(binds, dtype=bool))
    assert constraint.is_feasible(U, TOL) == (not infeasible)
    assert constraint.is_feasible(np.where(np.isin(np.arange(7), infeasible), 0.0, U), TOL)
