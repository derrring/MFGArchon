"""A value function V(t, x, mu) held as one table per measure, or as the function that a user wrote."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.core.measure import ParticleMeasure
from mfgarchon.core.measure_field import FunctionalMeasureField, GridMeasureField

X = np.linspace(0.0, 1.0, 21)
T = np.linspace(0.0, 1.0, 6)


def at(place):
    return ParticleMeasure(np.array([place]))


def table(scale):
    return scale * (1.0 + T[:, None]) * X**2


def test_a_table_is_read_at_the_nearest_measure_and_time():
    """Two Dirac masses are as far apart as their points."""
    field, given = GridMeasureField(X, T), table(1.0)
    field.add_snapshot(at(0.2), given)
    field.add_snapshot(at(0.8), table(3.0))
    given[:] = np.nan
    for place, scale in ((0.25, 1.0), (0.75, 3.0)):
        np.testing.assert_array_equal(field.evaluate(0.55, X, at(place)), table(scale)[3])
        np.testing.assert_array_equal(field.restrict_to_density(at(place)), table(scale))
        np.testing.assert_allclose(field.spatial_gradient(0.55, X, at(place)), scale * 1.6 * 2.0 * X, atol=1e-13)
    np.testing.assert_allclose(field.lions_derivative_fd(at(0.2), 0.55, 0, 1), 2.0 * 1.6 * X**2 / 0.6, rtol=1e-13)
    assert field.wasserstein_continuity_estimate(0.55) == pytest.approx(2.0 * 1.6 / 0.6, rel=1e-13)
    with pytest.raises(ValueError, match=r"\(21, 6\)"):
        field.add_snapshot(at(0.5), table(1.0).T)


def test_a_functions_gradient_is_taken_along_each_axis():
    """A difference of a quadratic function is exact."""
    x = np.random.default_rng(0).uniform(size=(9, 2))
    line = FunctionalMeasureField(lambda t, x, mu: t * x[0] ** 2 + mu * x[0])
    np.testing.assert_allclose(line.spatial_gradient(2.0, X, 3.0), 4.0 * X + 3.0, atol=1e-11)
    plane = FunctionalMeasureField(lambda t, x, mu: t * x[0] ** 2 + mu * x[0] * x[1])
    exact = np.stack([4.0 * x[:, 0] + 3.0 * x[:, 1], 3.0 * x[:, 0]], axis=1)
    np.testing.assert_allclose(plane.spatial_gradient(2.0, x, 3.0), exact, atol=1e-11)
