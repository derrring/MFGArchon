r"""The finite-difference Jacobian must not straddle a kink (#1745).

An upwind HJB residual selects between two one-sided differences, so it is not differentiable where they tie, and
symmetric initial data put nodes exactly there. A one-sided quotient reports the branch on its own side alone. The line
search cuts the step that is built from it, and the solve creeps to its iteration budget instead of converging.

The system below is that structure in four unknowns, evaluated at the tie:

1. **Every row and every column separates the two quotients.** Rows 0 and 2 do it through a quadratic (forward reads
   ``2a + h``, central reads ``2a``), row 1 through the kink, and row 3 through ``u[1]**2`` in a column that is otherwise
   flat. So a Jacobian that is central on some rows or columns and one-sided on the rest shows.
2. **The entries run from 1e-4 to 2000,** so a bound that clips or a threshold that drops small entries shows.
3. **One entry depends on the step size.** The central quotient of a cubic is ``3a^2 + h^2`` exactly, so ``J[3, 3]`` reports
   the step in force. On a piecewise linear system every quotient is exact at every step.
4. **Each row's residual is of the size of its pinned entries,** since the cancellation in a quotient scales with ``|F_i|``.

A rule that reads the system's size or its bandwidth is not seen: four unknowns put every entry in the band.
"""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.utils.numerical.nonlinear_solvers import NewtonSolver

# u[0] and u[2] are equidistant from u[1], so the two candidate differences tie and the
# selection is a coin flip -- the configuration the 2-D solve reaches on its own.
TIE = np.array([1.0, 0.0, 1.0, 2.0])

# Analytic Jacobian at TIE, with the kink row carrying the mean of its two branch slopes.
# [3,3] is 3*u[3]**2 = 12, plus the central quotient's exact h**2 term.
EXPECTED = np.array(
    [
        [20.0, 0.0, 3.0, 0.0],
        [0.5, -1.0, 0.5, 1e-4],
        [0.0, 0.0, 2000.0, 0.0],
        [0.0, 0.0, 0.0, 12.0],
    ]
)


def _selecting(u: np.ndarray) -> np.ndarray:
    return np.array(
        [
            10.0 * u[0] ** 2 + 3.0 * u[2],
            max(u[0] - u[1], u[2] - u[1]) + 1e-4 * u[3],
            1000.0 * u[2] ** 2,
            u[3] ** 3 + u[1] ** 2,
        ]
    )


def _jacobian(sparse: bool, epsilon: float = 1e-7) -> np.ndarray:
    J = NewtonSolver(sparse=sparse, finite_diff_epsilon=epsilon, norm=np.linalg.norm)._finite_difference_jacobian(
        _selecting, TIE
    )
    return np.asarray(J.toarray() if sparse else J)


# The sparse assembly, the default, is a separate code path from the dense one.
@pytest.mark.parametrize("sparse", [False, True])
def test_the_jacobian_at_a_tie_reports_both_branches_not_one(sparse):
    """The kink row's two live columns must carry the mean of the branch slopes, 0.5.

    Perturbing u[0] upwards makes `u[0] - u[1]` the winner (slope 1 in that component);
    perturbing it downwards hands the max to `u[2] - u[1]`, whose slope in u[0] is 0. A
    forward quotient sees only the first and returns 1.
    """
    J = _jacobian(sparse)

    assert np.isclose(J[1, 0], 0.5, rtol=0, atol=1e-6), f"column 0 straddles the kink: {J[1, 0]} (forward gives 1.0)"
    assert np.isclose(J[1, 2], 0.5, rtol=0, atol=1e-6), f"column 2 straddles the kink: {J[1, 2]} (forward gives 1.0)"


@pytest.mark.parametrize("sparse", [False, True])
def test_every_entry_matches_the_analytic_jacobian(sparse):
    """Whole-matrix, not a handful of scalars: an unpinned entry is where a mutant lives.

    `atol` governs the structurally-zero entries, where the two evaluations are
    bit-identical and the quotient is exactly 0, so a one-sided value of order `h` shows
    up. `rtol` governs the large ones, whose realized error is set by `|F_i|` and not by
    the entry.
    """
    J = _jacobian(sparse)

    assert J.shape == EXPECTED.shape
    worst = int(np.argmax(np.abs(J - EXPECTED)))
    assert np.allclose(J, EXPECTED, rtol=1e-8, atol=1e-8), (
        f"entry {divmod(worst, 4)} is {J.flat[worst]}, expected {EXPECTED.flat[worst]}\ngot:\n{J}"
    )


def test_the_kink_columns_are_not_an_artefact_of_one_epsilon():
    """A truncation effect shrinks with epsilon. A kink does not: 0.5 at every step size."""
    for eps in (1e-4, 1e-6, 1e-8):
        J = _jacobian(sparse=False, epsilon=eps)
        assert np.isclose(J[1, 0], 0.5, rtol=0, atol=1e-6), f"eps={eps:g} gave {J[1, 0]}"


def test_the_step_size_used_is_the_one_it_was_given():
    """`J[3,3]` is 3*u[3]**2 + eps**2 exactly, so it reports the epsilon in force.

    The range stops at 1e-4 for DISCRIMINATION, not for noise: the signal being asserted
    is eps**2, so at eps = 1e-5 it is 1e-10, below this atol, and a solver ignoring
    `finite_diff_epsilon` would pass. Cancellation is the looser bound -- 8.9e-16/eps,
    still 5.6x under atol at 1e-5 -- and does not bind until 1e-6.
    """
    for eps in (1e-2, 1e-3, 1e-4):
        J = _jacobian(sparse=False, epsilon=eps)
        expected = 12.0 + eps**2
        assert np.isclose(J[3, 3], expected, rtol=0, atol=1e-9), (
            f"eps={eps:g}: J[3,3] = {J[3, 3]!r}, expected {expected!r} -- "
            "the solver is not using the epsilon it was handed"
        )


def test_a_step_no_halving_accepts_stops_the_solve_by_name():
    """The line search's failure value is 0.0, and NewtonSolver stops on it by name, on the iterate it was handed
    (#2858). A Jacobian of the wrong sign points uphill: on F(x) = x every trial x + a*d is (1 + a) x, and the smallest,
    at a = 2^-19, still has an Armijo ratio of 1 + 1.9e-6, far from round-off. Returning the last halving instead takes
    steps of 2^-20 and runs out the budget; stopping on the stepped iterate returns 2 x0."""
    x0 = np.array([1.0, -2.0, 0.5])
    with pytest.warns(RuntimeWarning, match="Newton stopped: line_search_failed"):
        x, info = NewtonSolver(max_iterations=10, tolerance=1e-12, norm=np.linalg.norm).solve(
            lambda x: x, x0, jacobian=lambda x: -np.eye(3)
        )
    assert info.extra["reason"] == "line_search_failed", info.extra
    assert info.iterations == 1, info.iterations
    assert np.array_equal(x, x0), x
