"""`MFGProblem` reports `m(0, .)`'s mass on the geometry's measure, and does not change it.

**The subject of this file changed with #1887.** It used to assert that the initial density
*integrates to 1*, because `MFGProblem` divided `m_initial` by its discrete integral. That rescale
is gone: normalising is the caller's job, and the library's job is to say what it received. So the
property under test is now *the mass is reported and the density is untouched*, and the old
assertion -- `== 1.0` -- would be wrong, since a caller may legitimately hand in a sub-probability
density or one population's share.

**What this file was, in its author's own words, and why that changes too.** It said:

    It is **not** an external oracle on the cell volume: the normaliser divides by `sum(m) * V` and
    this file multiplies by the same `V` from the same accessor, so `V` cancels and the assertion
    holds for any spacing the accessor returns. Verified -- monkeypatching `get_grid_spacing` to
    `L/n` leaves this file at 7 passed.

That was true and it is the reason the oracle below is written by hand. The reported mass now comes
from the grid's own weights, so computing the expected value the same way would be the identical
tautology one layer along. The weights are therefore spelled out here, from the coordinates. This is
the one place in the migration where a second derivation of the formula is the point rather than the
defect -- everywhere else, #2145's owner is called.

**Two things the original defect record should keep.** The fork it was written for -- an attribute
meaning the INTERVAL count from the constructor and the NODE count from a geometry, so the same
11x11 grid measured 1.0 one way and 1.21 the other -- is still pinned, by
`test_both_construction_paths_agree` below. And the reason 5943 tests missed it stands unchanged:
mass conservation is measured as *drift from the initial mass*, correctly, and a ratio is invariant
to the cell measure, so the whole mass-oracle family is blind to the initial value. This file is
where that blindness is covered.
"""

from __future__ import annotations

import re
import warnings

import pytest

import numpy as np

from mfgarchon import Conditions, MFGProblem, Model
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import Hyperrectangle, TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _gaussian(dimension: int):
    def m0(x):
        r2 = sum((np.asarray(xi) - 0.5) ** 2 for xi in x)
        return np.exp(-30 * r2)

    return m0


def _low_wall(x):
    """A soft wall over x < 0.15, which a construction composes into its own copy of the components."""
    return (np.asarray(x[0], dtype=float) < 0.15).astype(float)


def _problem(dimension: int, n: int, m0=None) -> MFGProblem:
    with warnings.catch_warnings():
        # Tier 3 fires on this fixture by construction -- a Gaussian's integral is not 1 -- and the
        # warning itself is asserted in `TestTheThreeTiers`, not incidentally here.
        warnings.filterwarnings("ignore", message="initial density mass")
        return MFGProblem(
            geometry=TensorProductGrid(
                bounds=[(0.0, 1.0)] * dimension,
                Nx_points=[n] * dimension,
                boundary_conditions=no_flux_bc(dimension=dimension),
            ),
            Nt=4,
            T=0.2,
            volatility=0.4,
            components=MFGComponents(
                m_initial=m0 or _gaussian(dimension),
                u_terminal=lambda x: 0.0,
                hamiltonian=SeparableHamiltonian(
                    control_cost=QuadraticControlCost(control_cost=1.0),
                    coupling=lambda m: m,
                    coupling_dm=lambda m: 1.0,
                ),
            ),
        )


def _mass_by_hand(problem: MFGProblem) -> float:
    """The trapezoid weights, written out, deliberately not taken from the owner.

    See the module docstring: the reported value comes from the grid's own weights, so an oracle that
    called it too would cancel exactly as the old `V` did and hold for any weights the grid returns.
    """
    m = np.asarray(problem.m_initial, dtype=float)
    weights = None
    for coords in problem.geometry.coordinates:
        x = np.asarray(coords, dtype=float)
        w = np.empty_like(x)
        w[0] = (x[1] - x[0]) / 2.0
        w[-1] = (x[-1] - x[-2]) / 2.0
        w[1:-1] = (x[2:] - x[:-2]) / 2.0
        weights = w if weights is None else np.multiply.outer(weights, w)
    return float((m * weights).sum())


class TestTheReportedMass:
    @pytest.mark.parametrize(("dimension", "n"), [(1, 11), (1, 21), (2, 11), (2, 15), (2, 21), (3, 9)])
    def test_it_matches_an_independently_derived_integral(self, dimension: int, n: int):
        """The 1-D rows are the control: they take a different measurement branch.

        Without them a regression that broke every branch equally would leave this file failing in
        the only way that reads as a bad fixture rather than as a defect.
        """
        problem = _problem(dimension, n)
        assert problem.initial_mass == pytest.approx(_mass_by_hand(problem), rel=1e-12)
        assert problem.initial_mass_measure == "grid"

    @pytest.mark.parametrize("dimension", [1, 2])
    def test_the_density_is_handed_back_unchanged(self, dimension: int):
        """#1887's subject in one assertion: the library must not substitute a nearby object.

        Mutation: restore `self.m_initial /= integral` and this goes red while every mass-drift
        oracle in the repository stays green, which is exactly how the rescale survived.
        """
        n = 11
        problem = _problem(dimension, n)
        axis = np.linspace(0.0, 1.0, n)
        expected = _gaussian(dimension)(tuple(np.meshgrid(*([axis] * dimension), indexing="ij")))
        assert np.allclose(np.asarray(problem.m_initial), expected, rtol=0, atol=0)
        assert problem.initial_mass != pytest.approx(1.0, rel=1e-6), (
            "this fixture's Gaussian does not integrate to 1; if it now does, the rescale is back"
        )

    def test_both_construction_paths_agree(self):
        """The #1888 fork was between two ways of building the same grid, so the pin compares them.

        It was 1.0 against 1.21 in 2-D and 1.0 against 1.4238 in 3-D on the revision before the fix.
        Reported mass rather than normalised mass now, but the same property.

        **d = 4 is here because the fork was still open there**, and this migration is what found it.
        `MFGProblem.__init__` set `spatial_shape` from `spatial_discretization` at d <= 3 and from
        `geometry.num_spatial_points` above it -- a count, not a shape -- so `spatial_bounds=` built
        a flat (14641,) density where `geometry=` built (11, 11, 11, 11). Nothing in the repository
        compared a field against the grid shape, so it went unseen; `geometry.integrate` was the
        first caller that did, and it refused. Both constructors now read `get_grid_shape()`.

        What this still discriminates after that consolidation: the interval-to-point conversion,
        `Nx_points = [n + 1 for n in spatial_discretization]`. Both paths reaching the same owner
        makes the SHAPE agreement structural, so the assertion that carries weight is that the two
        argument conventions describe the same grid. Mutation -- drop the `+ 1` -- and every
        dimension below fails on the spacing assertion.
        """
        for dimension, intervals in ((2, 10), (3, 8), (4, 6)):
            via_geometry = _problem(dimension, intervals + 1)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="initial density mass")
                via_bounds = MFGProblem(
                    spatial_bounds=[(0.0, 1.0)] * dimension,
                    spatial_discretization=[intervals] * dimension,
                    Nt=4,
                    T=0.2,
                    volatility=0.4,
                    components=via_geometry.components,
                )
            assert np.allclose(via_geometry.geometry.get_grid_spacing(), via_bounds.geometry.get_grid_spacing()), (
                "the two constructors were meant to describe the same grid"
            )
            expected_shape = (intervals + 1,) * dimension
            assert via_bounds.spatial_shape == expected_shape, (
                f"{dimension}-D: spatial_shape is a SHAPE, not a point count -- "
                f"a flat (prod,) here is the d >= 4 fork this row was added for"
            )
            assert via_geometry.spatial_shape == expected_shape
            assert via_geometry.initial_mass == pytest.approx(via_bounds.initial_mass, rel=1e-12)

    def test_a_problems_own_components_build_another_problem_and_both_stay_held(self):
        """#3018 stage 2, item 14 (7280183547), beside the shape above, which hands a built problem's own components to
        a second constructor: the second, with a soft wall its construction composes into its own copy of them, builds,
        and each problem's own copy refuses a field once it is built. Mutant: the mark carried into the second problem's
        copy (its construction then refuses its own write of the composed Hamiltonian)."""
        first = _problem(2, 11)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="initial density mass")
            second = MFGProblem(
                spatial_bounds=[(0.0, 1.0)] * 2, spatial_discretization=[10] * 2, Nt=4, T=0.2, volatility=0.4,
                components=first.components, state_penalty=_low_wall,
            )  # fmt: skip
        assert second.components is not first.components
        for problem in (first, second):
            with pytest.raises(NotImplementedError, match=re.escape("MFGComponents.description")):
                problem.components.description = "mine"


class TestTheThreeTiers:
    """#1887's decision. Only tier 3 presumes a target of 1, and only tier 3 is new.

    **Tier 1 owns ONE case, not three.** The first version of this class had a test per branch and
    all of them passed on the pre-#1887 tree, which means they pinned nothing about this change --
    found by independent review of #2174. The reason is not test weakness but duplication: the
    refusal ladder already had owners upstream, and tier 1 restated two of them.

    Measured, by constructing each case and reading which exception actually arrives:

        negative     ValueError       from Check 1, "m_initial contains negative values"
        non-finite   ValidationError  from _refuse_a_non_finite_source (#2974) -- not even a ValueError
        zero mass    ValueError       from tier 1

    So tier 1's negative and non-finite branches were unreachable, and the tests below now assert
    the real owner and the real exception type. Both still pass on the base branch, deliberately:
    they document a pre-existing ladder rather than claiming coverage of this change. The tests that
    discriminate #1887 are `test_the_density_is_handed_back_unchanged` and
    `test_tier_3_warns_off_one_and_says_how_to_silence_it`.
    """

    def test_a_negative_density_is_refused_by_check_1_not_by_tier_1(self):
        """Pre-existing owner, named so the duplicate does not come back.

        Mutation: disable Check 1 and this fails on the `match=` pattern, the minimum Check 1 reports,
        rather than on DID NOT RAISE -- measured. `x - 0.5` on [0, 1] integrates to exactly 0 by
        symmetry, so the density falls through to tier 1's mass check, which refuses it with no
        minimum. That is a property of THIS fixture, not of the ladder: a density that is negative
        somewhere but still has positive total mass has no owner once Check 1 is gone, which is why
        the check that survived is the one upstream and not the one this branch nearly kept.
        """
        with pytest.raises(ValueError, match=re.escape(f"min={-0.5:.6e}")):
            _problem(1, 11, m0=lambda x: np.asarray(x[0]) - 0.5)

    def test_a_non_finite_density_raises_ValidationError_and_not_ValueError(self):
        """The exception TYPE is the discriminating half, and it is not the obvious one.

        `_refuse_a_non_finite_source` raises `ValidationError`, whose MRO is [ValidationError, Exception] --
        it is not a `ValueError`. Any caller catching `ValueError` to mean "bad initial density" misses
        this case entirely, which is worth pinning independently of who raises it.
        """
        from mfgarchon.utils.validation import ValidationError

        assert not issubclass(ValidationError, ValueError)
        with pytest.raises(ValidationError, match=re.escape("m_initial")):
            _problem(1, 11, m0=lambda x: np.where(np.asarray(x) > 0.4, np.nan, 1.0))

    def test_tier_1_refuses_a_zero_mass_density(self):
        """The one case tier 1 actually owns, and the only one that reaches it."""
        with pytest.raises(ValueError, match=r"m_initial.*\bgrid\b"):
            _problem(1, 11, m0=lambda x: np.zeros_like(np.asarray(x[0], dtype=float)))

    def test_tier_3_warns_off_one_and_says_how_to_silence_it(self):
        """The message must name the measure. A bare "mass is not 1" recreates the invisible convention
        the report exists to remove (#2145)."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            MFGProblem(
                geometry=TensorProductGrid(
                    bounds=[(0.0, 1.0)],
                    Nx_points=[11],
                    boundary_conditions=no_flux_bc(dimension=1),
                ),
                Nt=4,
                T=0.2,
                volatility=0.4,
                components=MFGComponents(
                    m_initial=_gaussian(1),
                    u_terminal=lambda x: 0.0,
                    hamiltonian=SeparableHamiltonian(
                        control_cost=QuadraticControlCost(control_cost=1.0),
                        coupling=lambda m: m,
                        coupling_dm=lambda m: 1.0,
                    ),
                ),
            )
        messages = [str(w.message) for w in caught if "initial density mass" in str(w.message)]
        assert messages, "tier 3 did not fire on a density whose integral is not 1"
        assert "grid" in messages[0], "the warning must name the measure, not just the number"

        # Where the measure is a point average there is no mass to compare with 1 (#3065): the density 1 on a box of side
        # 2 has mass 4 and averages 1. The user is told that at this level, and given the average as an average.
        with pytest.warns(
            UserWarning, match=r"initial density mass is not known: this Hyperrectangle has no measure.* is 1, which"
        ):
            box = MFGProblem(
                model=Model(hamiltonian=SeparableHamiltonian(control_cost=QuadraticControlCost(control_cost=1.0))),
                domain=Hyperrectangle(np.array([[0.0, 2.0], [0.0, 2.0]])),
                conditions=Conditions(m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0, T=0.2),
                Nt=2,
            )
        assert (box.initial_mass, box.initial_mass_measure) == (pytest.approx(1.0), "point-average")

    def test_tier_3_is_silent_on_a_density_that_already_integrates_to_one(self):
        """The tolerance is not a licence: a correctly normalised density must warn zero times, or
        the warning becomes noise and gets filtered along with the tiers that matter."""
        n = 11
        axis = np.linspace(0.0, 1.0, n)
        grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[n], boundary_conditions=no_flux_bc(dimension=1))
        raw = _gaussian(1)((axis,))
        normalised = raw / grid.integrate(raw)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            problem = MFGProblem(
                geometry=grid,
                Nt=4,
                T=0.2,
                volatility=0.4,
                components=MFGComponents(
                    m_initial=lambda x: np.interp(np.asarray(x[0]), axis, normalised),
                    u_terminal=lambda x: 0.0,
                    hamiltonian=SeparableHamiltonian(
                        control_cost=QuadraticControlCost(control_cost=1.0),
                        coupling=lambda m: m,
                        coupling_dm=lambda m: 1.0,
                    ),
                ),
            )
        assert problem.initial_mass == pytest.approx(1.0, rel=1e-12)
        assert not [w for w in caught if "initial density mass" in str(w.message)]
