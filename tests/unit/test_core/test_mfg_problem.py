#!/usr/bin/env python3
"""
Unit tests for mfgarchon/core/mfg_problem.py

Tests MFG problem base class including:
- MFGComponents dataclass
- MFGProblem initialization and defaults
- Default mathematical functions
- Custom components handling
- Hamiltonian methods
- Boundary conditions
- Getter methods
"""

import re

import pytest

import numpy as np

from mfgarchon.core.mfg_problem import MFGComponents, MFGProblem
from mfgarchon.core.model import Conditions, Model, derive_the_hamiltonian_and_lagrangian
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import BoundaryConditions, dirichlet_bc, no_flux_bc

# ===========================================================================
# Test Helpers - Issue #670: m_initial/u_final now required in MFGComponents
# ===========================================================================


def default_geometry(bounds=None, Nx_points=None, dimension=1):
    """Create a default geometry with explicit boundary conditions."""
    if bounds is None:
        bounds = [(0.0, 1.0)] if dimension == 1 else [(0.0, 1.0)] * dimension
    if Nx_points is None:
        Nx_points = [11] if dimension == 1 else [11] * dimension
    return TensorProductGrid(
        bounds=bounds,
        Nx_points=Nx_points,
        boundary_conditions=no_flux_bc(dimension=dimension),
    )


def default_hamiltonian():
    """Create a default class-based Hamiltonian for testing.

    Issue #673: Hamiltonian required (no default in MFGComponents)

    Returns:
        SeparableHamiltonian: H = ½|p|²/λ - m²
    """
    from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian

    return SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: -(m**2),
        coupling_dm=lambda m: -2 * m,
    )


def default_components():
    """Create default MFGComponents with Hamiltonian, m_initial, and u_final.

    Issue #670: m_initial/u_final required
    Issue #673: Hamiltonian required (no default)
    """
    return MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),  # Gaussian at center
        u_terminal=lambda x: x[0] ** 2,  # Quadratic terminal cost
    )


def create_test_problem(**kwargs):
    """Create a test MFGProblem with required m_initial/u_final (Issue #670).

    Uses default geometry and components if not provided.
    """
    if "geometry" not in kwargs:
        kwargs["geometry"] = default_geometry()
    if "components" not in kwargs:
        kwargs["components"] = default_components()
    return MFGProblem(**kwargs)


# ===================================================================
# Test MFGComponents Dataclass
# ===================================================================


@pytest.mark.unit
def test_mfg_components_defaults():
    """Test MFGComponents with required Hamiltonian."""
    # Issue #673: Hamiltonian is now required
    H = default_hamiltonian()
    components = MFGComponents(hamiltonian=H)

    # Required: Hamiltonian must be set. A problem built from these derives it from the field as given (#3028)
    assert derive_the_hamiltonian_and_lagrangian(components.hamiltonian, components.lagrangian)[0] is H
    assert components.hamiltonian is H


@pytest.mark.unit
def test_mfg_components_custom_values():
    """Test MFGComponents with custom values (class-based Hamiltonian)."""
    # Issue #673: Class-based Hamiltonian API only
    H = default_hamiltonian()

    components = MFGComponents(
        hamiltonian=H,
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
        parameters={"param1": 1.0},
        description="Custom Problem",
        problem_type="custom",
    )

    # Issue #673: Class-based Hamiltonian stored directly (no legacy func wrappers), and derived as given (#3028)
    assert derive_the_hamiltonian_and_lagrangian(components.hamiltonian, components.lagrangian)[0] is H
    assert components.parameters == {"param1": 1.0}
    assert components.description == "Custom Problem"
    assert components.problem_type == "custom"


# ===================================================================
# Test MFGProblem Initialization
# ===================================================================


@pytest.mark.unit
def test_mfg_problem_custom_domain():
    """Test MFGProblem with custom domain parameters."""
    geometry = default_geometry(bounds=[(-1.0, 2.0)], Nx_points=[101])  # Nx=100 intervals
    problem = create_test_problem(geometry=geometry)

    bounds = problem.geometry.get_bounds()
    assert bounds[0][0] == -1.0
    assert bounds[1][0] == 2.0
    assert problem._get_domain_length() == 3.0
    assert problem.geometry.get_grid_spacing()[0] == pytest.approx(3.0 / 100)


@pytest.mark.unit
def test_mfg_problem_custom_time():
    """Test MFGProblem with custom time parameters."""
    problem = create_test_problem(T=2.0, Nt=100)

    assert problem.T == 2.0
    assert problem.Nt == 100
    assert problem.dt == pytest.approx(2.0 / 100)


@pytest.mark.unit
def test_mfg_problem_custom_coefficients():
    """Test MFGProblem with custom coefficients (Issue #811 convention)."""
    # volatility= provides the SDE volatility directly
    problem = create_test_problem(volatility=0.5)

    assert problem.volatility == 0.5


@pytest.mark.unit
def test_mfg_problem_spatial_grid():
    """Test MFGProblem spatial grid generation."""
    geometry = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[11])  # Nx=10 intervals
    problem = create_test_problem(geometry=geometry)

    x_grid = problem.geometry.get_spatial_grid()
    assert x_grid[0] == 0.0
    assert x_grid[-1] == 1.0
    # Check uniform spacing
    spacing = np.diff(x_grid)
    assert np.allclose(spacing, spacing[0])


@pytest.mark.unit
def test_mfg_problem_temporal_grid():
    """Test MFGProblem temporal grid generation."""
    problem = create_test_problem(T=1.0, Nt=10)

    assert problem.tSpace[0] == 0.0
    assert problem.tSpace[-1] == 1.0
    # Check uniform spacing
    spacing = np.diff(problem.tSpace)
    assert np.allclose(spacing, spacing[0])


# ===================================================================
# Test Default Functions
# ===================================================================


# ===================================================================
# Test Custom Components
# ===================================================================


@pytest.mark.unit
def test_mfg_problem_with_custom_initial_density():
    """The custom density reaches the problem UNCHANGED, and its mass is reported (#1887).

    This asserted that `m_initial` came back divided by `sum(m) * dx`, computing that normaliser the
    same way the constructor did. It was therefore a restatement of the constructor's arithmetic, not
    a check on it: any quadrature the accessor returned satisfied both sides. #1887 removed the
    rescale -- normalising is the caller's job, and a caller may legitimately hand over a
    sub-probability density -- so the property is now that nothing was substituted.
    """

    def custom_initial(x):
        return np.exp(-10 * (x[0] - 0.5) ** 2)

    geometry = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[11])
    # Issue #670: must provide both m_initial and u_final
    # Issue #673: Hamiltonian required
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=custom_initial,
        u_terminal=lambda x: 0.0,  # Zero terminal cost
    )
    problem = MFGProblem(geometry=geometry, components=components)

    expected = np.exp(-10 * (problem.geometry.get_spatial_grid() - 0.5) ** 2)
    assert np.allclose(np.ravel(problem.m_initial), np.ravel(expected), rtol=0, atol=0), (
        "m_initial was altered on the way in; #1887 removed the rescale"
    )
    assert problem.initial_mass != pytest.approx(1.0, rel=1e-6), (
        "this Gaussian does not integrate to 1 -- if it now does, something rescaled it"
    )
    assert problem.initial_mass_measure == "grid"


@pytest.mark.unit
def test_mfg_problem_with_custom_final_value():
    """Test MFGProblem with custom final value function."""

    def custom_final(x):
        return np.sin(x[0] * np.pi)

    geometry = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[11])
    # Issue #670: must provide both m_initial and u_final
    # Issue #673: Hamiltonian required
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        u_terminal=custom_final,
        m_initial=lambda x: 1.0,  # Uniform
    )
    problem = MFGProblem(geometry=geometry, components=components)

    # Check final value was set using custom function
    expected = np.sin(problem.geometry.get_spatial_grid() * np.pi)
    # Flatten both arrays for comparison (problem stores as 2D column vector)
    assert np.allclose(np.ravel(problem.u_terminal), np.ravel(expected))


@pytest.mark.unit
def test_mfg_problem_with_custom_initial_density_2d():
    """Test MFGProblem with callable m_initial in 2D (Issue #777)."""

    def gaussian_2d(x):
        x_arr = np.stack(x, axis=-1)
        return np.exp(-5 * np.sum(x_arr**2, axis=-1))

    geometry = default_geometry(
        bounds=[(-1.0, 1.0), (-1.0, 1.0)],
        Nx_points=[11, 11],
        dimension=2,
    )
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=gaussian_2d,
        u_terminal=lambda x: 0.5 * sum(xi**2 for xi in x),
    )
    problem = MFGProblem(geometry=geometry, components=components)

    m_init = problem.get_m_initial()
    assert m_init.shape == (11, 11)
    # Center (origin) should have highest density
    assert m_init[5, 5] == m_init.max()
    # Corner should have lowest density
    assert m_init[0, 0] == m_init.min()
    # Symmetry: radially symmetric IC should produce symmetric density
    assert np.allclose(m_init, np.flip(m_init, axis=0))
    assert np.allclose(m_init, np.flip(m_init, axis=1))


@pytest.mark.unit
def test_mfg_problem_with_custom_final_value_2d():
    """Test MFGProblem with callable u_terminal in 2D."""

    def quadratic_2d(x):
        x_arr = np.stack(x, axis=-1)
        return 0.5 * np.sum(x_arr**2, axis=-1)

    geometry = default_geometry(
        bounds=[(-1.0, 1.0), (-1.0, 1.0)],
        Nx_points=[11, 11],
        dimension=2,
    )
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: 1.0,  # Uniform
        u_terminal=quadratic_2d,
    )
    problem = MFGProblem(geometry=geometry, components=components)

    u_term = problem.u_terminal
    grid_shape = problem.geometry.get_grid_shape()
    assert u_term.shape == grid_shape
    # Center (origin) should have lowest terminal cost
    assert u_term[5, 5] == u_term.min()
    assert np.isclose(u_term[5, 5], 0.0, atol=1e-10)
    # Corner should have highest terminal cost
    assert np.isclose(u_term[0, 0], 0.5 * (1.0 + 1.0), atol=1e-10)


@pytest.mark.unit
def test_mfg_problem_validates_zero_mass_m_initial():
    """A zero-mass density is still refused (#672), and the refusal now names its measure (#2145).

    The regex moved with #1887's tier 1. It pins the measure the message names rather than the old
    wording, because a number with no named measure is the invisible convention the three tiers
    exist to remove.
    """
    geometry = default_geometry()
    # Invalid: zero everywhere
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: 0.0,  # Zero mass
        u_terminal=lambda x: 0.0,
    )

    with pytest.raises(ValueError, match=r"m_initial.*\bgrid\b"):
        MFGProblem(geometry=geometry, components=components)


@pytest.mark.unit
def test_mfg_problem_rejects_negative_volatility():
    """Issue #1077 (case 3): a negative scalar volatility is nonsensical -> fail fast. A `Model` whose volatility is None
    states none (#3218), class 1: it was solved with no noise, where a `Model` given no volatility has 0.1.

    A 0-d array is a scalar too: it once skipped the sign check, which tested Python and NumPy
    scalar types only, and was stored as a 0-d array (#2378 review).
    """
    with pytest.raises(ValueError, match=re.escape("volatility")):
        create_test_problem(volatility=-1.0)
    with pytest.raises(ValueError, match=re.escape("volatility")):
        create_test_problem(volatility=np.array(-1.0))
    with pytest.raises(TypeError, match=re.escape("volatility")):
        Model(hamiltonian=default_hamiltonian(), volatility=None)
    assert isinstance(create_test_problem(volatility=np.array(0.3)).volatility, float)


@pytest.mark.unit
def test_mfg_problem_zero_volatility_is_allowed_and_reconstruction_safe():
    """Issue #1077 (case 3): the negative-volatility guard leaves a positive volatility as given."""
    assert create_test_problem(volatility=0.3).volatility == 0.3


# ===================================================================
# Test Hamiltonian Methods
# ===================================================================


@pytest.mark.unit
def test_hamiltonian_h_default():
    """Test default Hamiltonian H computation."""
    problem = create_test_problem(volatility=1.0)

    x_idx = 5
    m_at_x = 1.0
    # Issue #673: Use derivs with tuple notation (p_values was removed before 1.0)
    derivs = {(1,): 0.1}  # 1D gradient = 0.1
    t_idx = 5

    H_val = problem.H(x_idx=x_idx, m_at_x=m_at_x, derivs=derivs, t_idx=t_idx)

    assert isinstance(H_val, (float, np.floating))


@pytest.mark.unit
def test_hamiltonian_dh_dm_default():
    """Test default Hamiltonian derivative dH/dm."""
    problem = create_test_problem()

    x_idx = 5
    m_at_x = 1.0
    # Issue #673: Use derivs with tuple notation (p_values was removed before 1.0)
    derivs = {(1,): 0.1}  # 1D gradient = 0.1
    t_idx = 5

    dH_val = problem.dH_dm(x_idx=x_idx, m_at_x=m_at_x, derivs=derivs, t_idx=t_idx)

    assert isinstance(dH_val, (float, np.floating))


@pytest.mark.unit
def test_mfg_problem_custom_hamiltonian():
    """Test MFGProblem with custom Hamiltonian (class-based API)."""
    from mfgarchon.core.hamiltonian import HamiltonianBase

    # Issue #673: Use class-based Hamiltonian (function-based no longer supported)
    class CustomHamiltonian(HamiltonianBase):
        """Custom Hamiltonian: H = |p|² + m²"""

        def __call__(self, t, x, p, m):
            return np.sum(np.asarray(p) ** 2, axis=-1) + np.asarray(m) ** 2

        def dp(self, t, x, p, m):
            # dH/dp = 2p
            import numpy as np

            return 2.0 * np.atleast_1d(p)

        def dm(self, t, x, p, m):
            # dH/dm = 2m
            return 2.0 * m

    custom_H = CustomHamiltonian()

    # Issue #670: must provide m_initial and u_final
    components = MFGComponents(
        hamiltonian=custom_H,
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    problem = create_test_problem(components=components)

    # Should use custom Hamiltonian
    # Issue #673: Use derivs with tuple notation (p_values no longer supported)
    # derivs={(1,): 0.15} means p = 0.15
    # H = p² + m² = 0.15² + 0.5² = 0.0225 + 0.25 = 0.2725
    H_value = problem.H(x_idx=10, m_at_x=0.5, derivs={(1,): 0.15}, t_idx=0)
    assert isinstance(H_value, float)
    assert H_value == pytest.approx(0.15**2 + 0.5**2)  # = 0.2725


# ===================================================================
# Test Boundary Conditions
# ===================================================================


@pytest.mark.unit
def test_get_boundary_conditions_default():
    """Test get_boundary_conditions returns default no_flux BC from geometry."""
    problem = create_test_problem()

    bc = problem.get_boundary_conditions()

    # Default BC from geometry is no_flux (mass-conserving)
    assert isinstance(bc, BoundaryConditions)
    assert bc.type == "no_flux"


@pytest.mark.unit
def test_get_boundary_conditions_custom():
    """A components BC beside the geometry's is a second declaration of one shared BC (#2530, row B9).

    It used to lose to the geometry's silently (Issue #674's order), while FP-FDM read it first, so the HJB and the
    FP of one problem solved different walls. Two that differ are now refused by name; the same BC on both is
    the geometry's.
    """
    # Issue #670: must provide m_initial and u_final
    # Issue #673: Hamiltonian required
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        boundary_conditions=dirichlet_bc(value=0.0, dimension=1),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    # create_test_problem uses default_geometry, which carries no_flux_bc
    problem = create_test_problem(components=components)

    with pytest.raises(ValueError, match=re.escape("components.boundary_conditions")):
        problem.get_boundary_conditions()

    problem.components.boundary_conditions = problem.geometry.get_boundary_conditions()
    bc = problem.get_boundary_conditions()
    assert isinstance(bc, BoundaryConditions)
    assert bc is problem.geometry.get_boundary_conditions()


# ===================================================================
# Test Getter Methods
# ===================================================================


@pytest.mark.unit
def test_get_problem_info():
    """Test get_problem_info returns comprehensive info dict."""
    geometry = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[51])  # Nx=50 intervals
    problem = create_test_problem(geometry=geometry, T=1.0, Nt=100, volatility=0.5)

    info = problem.get_problem_info()

    assert isinstance(info, dict)
    # Check key fields are present
    assert "domain" in info
    assert "time" in info
    assert "coefficients" in info
    assert "problem_type" in info

    # Check values
    assert info["domain"]["Nx"] == 50  # Intervals, from legacy info
    assert info["time"]["Nt"] == 100
    assert info["coefficients"] == {"volatility": 0.5}


# ===================================================================
# Test Edge Cases
# ===================================================================


@pytest.mark.unit
def test_a_number_of_time_steps_that_is_no_positive_integer_is_refused():
    """The contract of `docs/user/CONVENTIONS.md` § Counts (#3212), in both constructor forms and at `solve(Nt=)`. Class 1:
    0 was solved, converged, with the terminal condition for U and the initial density for M, and True as one step."""
    model = Model(hamiltonian=default_hamiltonian(), volatility=0.3)
    conditions = Conditions(m_initial=lambda x: 1.0 + 0.0 * x[0], u_terminal=lambda x: x[0] ** 2, T=1.0)

    def in_the_model_form(Nt):
        return MFGProblem(model=model, domain=default_geometry(), conditions=conditions, Nt=Nt)

    problem = in_the_model_form(1)
    doors = (in_the_model_form, lambda Nt: create_test_problem(Nt=Nt), lambda Nt: problem.solve(Nt=Nt, verbose=False))
    for door in doors:
        for Nt, refusal in ((0, ValueError), (-1, ValueError), (True, TypeError), (1.0, TypeError)):
            with pytest.raises(refusal, match=rf"\bNt\b.*{re.escape(repr(Nt))}"):
                door(Nt)


@pytest.mark.unit
def test_mfg_problem_rejects_nonpositive_T():
    """Issue #1077: T <= 0 is a degenerate time horizon (dt = T/Nt = 0 -> all-zero
    integration) and must fail fast, consistent with MFGGridConfig's T-positive validation."""
    for bad_T in (0.0, -1.0):
        with pytest.raises(ValueError, match=rf"\bT\b.*{re.escape(str(bad_T))}"):
            create_test_problem(T=bad_T)


# ===================================================================
# Test Module Exports
# ===================================================================


@pytest.mark.unit
def test_module_exports_are_classes():
    """Test exported objects are actually classes."""
    assert isinstance(MFGComponents, type)
    assert isinstance(MFGProblem, type)


# ===================================================================
# Test Dual Geometry Support (Issue #257 Phase 3)
# ===================================================================


@pytest.mark.unit
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Issue #1765: MFGProblem accepted two geometries, built a GeometryProjector and then "
        "discarded the distinction -- nothing under mfgarchon/alg/ reads it, so the FP solve ran "
        "on the HJB grid and returned a plausible answer on a grid the caller did not choose. "
        "Differing geometries are now refused. These tests describe the capability as it should "
        "work once the projector is wired into the coupling loop, so they are kept rather than "
        "deleted: strict=True means wiring it makes them XPASS and fails the build until the "
        "marker goes."
    ),
)
def test_dual_geometry_specification():
    """Test MFGProblem with separate HJB and FP geometries (Issue #257)."""
    # Create two different 2D grids with BC
    hjb_grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[51, 51],
        boundary_conditions=no_flux_bc(dimension=2),
    )
    fp_grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[21, 21],
        boundary_conditions=no_flux_bc(dimension=2),
    )

    # Create 2D components
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    # Create problem with dual geometries
    problem = MFGProblem(
        hjb_geometry=hjb_grid,
        fp_geometry=fp_grid,
        time_domain=(1.0, 50),
        volatility=0.1,
        components=components,
    )

    # Check that both geometries are stored
    assert problem.hjb_geometry is hjb_grid
    assert problem.fp_geometry is fp_grid

    # Check that geometry projector was created
    assert problem.geometry_projector is not None
    assert problem.geometry_projector.hjb_geometry is hjb_grid
    assert problem.geometry_projector.fp_geometry is fp_grid


@pytest.mark.unit
def test_dual_geometry_backward_compatibility():
    """Test that unified geometry mode still works (backward compatibility)."""
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[31, 31],
        boundary_conditions=no_flux_bc(dimension=2),
    )

    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    # Create problem with unified geometry (old API)
    problem = MFGProblem(geometry=grid, time_domain=(1.0, 50), volatility=0.1, components=components)

    # Check that both hjb_geometry and fp_geometry point to the same geometry
    assert problem.hjb_geometry is grid
    assert problem.fp_geometry is grid

    # Check that no projector is created for unified mode
    assert problem.geometry_projector is None


@pytest.mark.unit
def test_dual_geometry_error_on_partial_specification():
    """Test that specifying only one of hjb_geometry/fp_geometry raises error."""
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[31, 31],
        boundary_conditions=no_flux_bc(dimension=2),
    )

    components = MFGComponents(hamiltonian=default_hamiltonian(), m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0)
    # Test with only hjb_geometry
    with pytest.raises(ValueError, match=re.escape("'fp_geometry'")):
        MFGProblem(hjb_geometry=grid, time_domain=(1.0, 50), components=components)

    # Test with only fp_geometry
    with pytest.raises(ValueError, match=re.escape("'hjb_geometry'")):
        MFGProblem(fp_geometry=grid, time_domain=(1.0, 50), components=components)


@pytest.mark.unit
def test_dual_geometry_error_on_conflict():
    """Test that specifying both geometry and dual geometries raises error."""
    grid1 = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[31, 31],
        boundary_conditions=no_flux_bc(dimension=2),
    )
    grid2 = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[21, 21],
        boundary_conditions=no_flux_bc(dimension=2),
    )
    grid3 = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[11, 11],
        boundary_conditions=no_flux_bc(dimension=2),
    )

    components = MFGComponents(hamiltonian=default_hamiltonian(), m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0)
    # Test conflict: can't specify both geometry and dual geometries
    with pytest.raises(ValueError, match=re.escape("'hjb_geometry'")):
        MFGProblem(geometry=grid1, hjb_geometry=grid2, fp_geometry=grid3, time_domain=(1.0, 50), components=components)


@pytest.mark.unit
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Issue #1765: MFGProblem accepted two geometries, built a GeometryProjector and then "
        "discarded the distinction -- nothing under mfgarchon/alg/ reads it, so the FP solve ran "
        "on the HJB grid and returned a plausible answer on a grid the caller did not choose. "
        "Differing geometries are now refused. These tests describe the capability as it should "
        "work once the projector is wired into the coupling loop, so they are kept rather than "
        "deleted: strict=True means wiring it makes them XPASS and fails the build until the "
        "marker goes."
    ),
)
def test_dual_geometry_projector_attributes():
    """Test that geometry projector has correct attributes."""
    hjb_grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[51, 51],
        boundary_conditions=no_flux_bc(dimension=2),
    )
    fp_grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[31, 31],
        boundary_conditions=no_flux_bc(dimension=2),
    )

    components = MFGComponents(hamiltonian=default_hamiltonian(), m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0)
    problem = MFGProblem(hjb_geometry=hjb_grid, fp_geometry=fp_grid, time_domain=(1.0, 50), components=components)

    projector = problem.geometry_projector

    # Check that projector has the right geometries
    assert projector.hjb_geometry is hjb_grid
    assert projector.fp_geometry is fp_grid

    # Check that projector has selected appropriate methods
    assert projector.hjb_to_fp_method in ["grid_interpolation", "interpolation", "registry"]
    assert projector.fp_to_hjb_method in ["grid_restriction", "nearest", "registry"]


@pytest.mark.unit
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Issue #1765: MFGProblem accepted two geometries, built a GeometryProjector and then "
        "discarded the distinction -- nothing under mfgarchon/alg/ reads it, so the FP solve ran "
        "on the HJB grid and returned a plausible answer on a grid the caller did not choose. "
        "Differing geometries are now refused. These tests describe the capability as it should "
        "work once the projector is wired into the coupling loop, so they are kept rather than "
        "deleted: strict=True means wiring it makes them XPASS and fails the build until the "
        "marker goes."
    ),
)
def test_dual_geometry_with_1d_grids():
    """Test dual geometry with 1D grids."""
    # Create two 1D grids with different resolutions
    hjb_grid = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[101])  # Fine grid
    fp_grid = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[51])  # Coarse grid

    components = MFGComponents(hamiltonian=default_hamiltonian(), m_initial=lambda x: 1.0, u_terminal=lambda x: 0.0)
    problem = MFGProblem(
        hjb_geometry=hjb_grid, fp_geometry=fp_grid, time_domain=(1.0, 50), volatility=0.1, components=components
    )

    # Verify dual geometry setup
    assert problem.hjb_geometry is hjb_grid
    assert problem.fp_geometry is fp_grid
    assert problem.geometry_projector is not None


@pytest.mark.unit
def test_dual_geometry_legacy_mode_compatibility():
    """Test that legacy 1D mode sets hjb_geometry and fp_geometry correctly."""
    # Legacy mode creates its own grid internally
    geometry = default_geometry(bounds=[(0.0, 1.0)], Nx_points=[101])  # Nx=100 intervals
    problem = create_test_problem(geometry=geometry, T=1.0, Nt=50)

    # Check that hjb_geometry and fp_geometry are set (to the same unified geometry)
    assert problem.hjb_geometry is not None
    assert problem.fp_geometry is not None
    assert problem.hjb_geometry is problem.fp_geometry  # Unified mode
    assert problem.geometry_projector is None  # No projector for unified mode


# ===================================================================
# Test DiffusionField Support (Feature: diffusion-field-support)
# ===================================================================


@pytest.mark.unit
def test_volatility_none_is_deterministic():
    """No volatility and no diffusion: deterministic."""
    problem = create_test_problem(diffusion=None)

    assert not problem.has_state_dependent_coefficients()


@pytest.mark.unit
def test_diffusion_input_implies_the_volatility():
    """diffusion=D is the PDE coefficient; the problem holds the volatility it implies (#811)."""
    # diffusion=0.125 means D=0.125, so sigma = sqrt(2*0.125) = 0.5
    problem = create_test_problem(diffusion=0.125)

    assert problem.volatility == pytest.approx(0.5)
    assert problem.diffusion == pytest.approx(0.125)
    assert not problem.has_state_dependent_coefficients()


@pytest.mark.unit
def test_array_volatility_is_held_as_supplied():
    """#2376: an array volatility is held verbatim and never collapsed to its mean.

    Before, problem.sigma was mean(array) and every scalar reader of it silently solved at the mean.
    Now no scalar view exists, and a consumer that can only use a scalar refuses, naming itself.
    The problem holds its build's copy of the array (#3092), so it is compared by value.
    """
    from mfgarchon.utils.pde_coefficients import scalar_volatility

    sigma_array = np.linspace(0.1, 1.0, 11)  # 11 points from default_geometry
    problem = create_test_problem(volatility=sigma_array, volatility_kind="field")

    np.testing.assert_array_equal(problem.volatility, sigma_array)
    assert problem.volatility_kind == "field"
    np.testing.assert_array_equal(problem.diffusion, 0.5 * sigma_array**2)
    with pytest.raises(NotImplementedError, match=r"\bSomeSolver\b"):
        scalar_volatility(problem.volatility, consumer="SomeSolver")
    assert not problem.has_state_dependent_coefficients()


@pytest.mark.unit
def test_array_volatility_needs_a_kind():
    """A (d, d) tensor and a d x d field have the same shape, so an array states its kind."""
    with pytest.raises(ValueError, match=re.escape("volatility_kind")):
        create_test_problem(volatility=np.linspace(0.1, 1.0, 11))
    with pytest.raises(ValueError, match=re.escape("volatility_kind")):
        create_test_problem(diffusion=np.linspace(0.1, 1.0, 11))
    with pytest.raises(ValueError, match=re.escape("volatility_kind")):
        create_test_problem(volatility=0.3, volatility_kind="field")
    with pytest.raises(ValueError, match=re.escape("'diagonal'")):
        create_test_problem(volatility=np.linspace(0.1, 1.0, 11), volatility_kind="diagonal")


@pytest.mark.unit
def test_a_list_volatility_is_validated_like_an_array():
    """A list is held as a float array, so the shape and finiteness checks see it (#2378 review).

    It was held as a list, which the ndarray-keyed validation skipped: a wrong-length list was
    accepted at construction, and every solver then failed at solve time on the type.
    """
    from mfgarchon.utils.validation import ValidationError

    problem = create_test_problem(volatility=[0.2] * 11, volatility_kind="field")
    assert isinstance(problem.volatility, np.ndarray)
    assert problem.volatility.dtype == np.float64
    with pytest.raises(ValidationError, match=r"volatility.*\(7,\)"):
        create_test_problem(volatility=[0.2] * 7, volatility_kind="field")
    with pytest.raises(ValidationError, match=r"volatility.*\(7,\)"):
        create_test_problem(diffusion=[0.02] * 7, volatility_kind="field")


@pytest.mark.unit
def test_tensor_volatility_shape_is_checked_against_the_problem():
    """kind='tensor' is (d, k) or (*spatial_shape, d, k); a 1-D problem has no tensor reader."""
    grid_2d = default_geometry(bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[5, 4], dimension=2)
    components_2d = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: np.exp(-sum((xi - 0.5) ** 2 for xi in x)),
        u_terminal=lambda x: np.zeros(np.shape(x[0])),
    )

    def build(volatility):
        return create_test_problem(
            geometry=grid_2d, components=components_2d, volatility=volatility, volatility_kind="tensor"
        )

    S = np.array([[0.3, 0.1], [0.1, 0.2]])
    np.testing.assert_allclose(build(S).diffusion, 0.5 * S @ S.T)
    build(np.broadcast_to(S, (5, 4, 2, 2)).copy())
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        build(np.eye(3))
    with pytest.raises(ValueError, match=r"\(3, 4, 2, 2\)"):
        build(np.zeros((3, 4, 2, 2)))
    with pytest.raises(ValueError, match=re.escape("volatility_kind='tensor'")):
        create_test_problem(volatility=np.array([[0.3]]), volatility_kind="tensor")
    # k != d is admitted by the (d, k) shape but read by no solver: refused (#2378 review).
    with pytest.raises(ValueError, match=re.escape("volatility_kind='tensor'") + r".*\b3\b"):
        build(np.full((2, 3), 0.1))
    with pytest.raises(ValueError, match=re.escape("volatility_kind='tensor'") + r".*\b3\b"):
        build(np.full((5, 4, 2, 3), 0.1))


@pytest.mark.unit
def test_a_legacy_pickled_array_volatility_is_a_field():
    """A problem pickled before #2375 ruling 6 held its array on `volatility_field`.

    The old constructor admitted only grid-shaped fields, so the restored kind is "field"; left at
    None, the restored problem could not convert its own volatility (#2378 review). The state is what a
    pickle carries, `__getstate__`'s, which has no mark (#3092).
    """
    sigma_array = np.linspace(0.1, 1.0, 11)
    state = dict(create_test_problem(volatility=sigma_array, volatility_kind="field").__getstate__())
    state["volatility_field"] = state.pop("_volatility")
    del state["_volatility_kind"]
    state["sigma"] = float(np.mean(sigma_array))  # the collapsed scalar, which is not carried over

    restored = MFGProblem.__new__(MFGProblem)
    restored.__setstate__(state)

    np.testing.assert_array_equal(restored.volatility, sigma_array)
    assert restored.volatility_kind == "field"
    np.testing.assert_array_equal(restored.diffusion, 0.5 * sigma_array**2)

    scalar_state = dict(create_test_problem(volatility=0.3).__getstate__())
    scalar_state["volatility_field"] = scalar_state.pop("_volatility")
    del scalar_state["_volatility_kind"]
    restored_scalar = MFGProblem.__new__(MFGProblem)
    restored_scalar.__setstate__(scalar_state)
    assert restored_scalar.volatility_kind is None


@pytest.mark.unit
def test_a_callable_s_array_output_is_per_point_unless_declared_a_tensor():
    """A callable's array output is a per-point field by default, as every solver evaluating one reads it.

    Before, a callable diffusion= returning an array raised on its first evaluation, naming a kind=
    the problem does not take -- and it had solved at 0f937601 (#2378 review).
    """
    x = np.linspace(0.0, 1.0, 11)
    D_of_x = 0.02 + 0.1 * x

    from_diffusion = create_test_problem(diffusion=lambda t, x, m: 0.02 + 0.1 * np.asarray(x[0]))
    np.testing.assert_allclose(from_diffusion.volatility(0.0, (x,), None), np.sqrt(2.0 * D_of_x), rtol=1e-15)

    from_volatility = create_test_problem(volatility=lambda t, x, m: np.sqrt(2.0 * (0.02 + 0.1 * np.asarray(x[0]))))
    np.testing.assert_allclose(from_volatility.diffusion(0.0, (x,), None), D_of_x, rtol=1e-14)


@pytest.mark.unit
def test_a_callable_s_d_by_d_output_needs_a_declared_kind():
    """A (d, d) output is what a per-point field on a d x d grid and a tensor share: not guessed.

    Read per point by default, a kind-less callable returning a (2, 2) Sigma gave problem.diffusion
    = Sigma^2/2 elementwise, which is not A = 1/2 Sigma Sigma^T (#2378 re-review). Declared, the
    same callable converts either way.
    """
    grid_2d = default_geometry(bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[5, 4], dimension=2)
    components_2d = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: np.exp(-sum((xi - 0.5) ** 2 for xi in x)),
        u_terminal=lambda x: np.zeros(np.shape(x[0])),
    )
    S = np.array([[0.3, 0.1], [0.1, 0.2]])

    def build(**kind):
        return create_test_problem(geometry=grid_2d, components=components_2d, volatility=lambda t, x, m: S, **kind)

    with pytest.raises(ValueError, match=r"\(2, 2\)"):
        build().diffusion(0.0, tuple(np.zeros((2, 4))), None)
    np.testing.assert_allclose(
        build(volatility_kind="tensor").diffusion(0.0, tuple(np.zeros((2, 4))), None), 0.5 * S @ S.T
    )
    np.testing.assert_allclose(build(volatility_kind="field").diffusion(0.0, tuple(np.zeros((2, 4))), None), 0.5 * S**2)
    # A (N,) output from N points is per point, declared or not.
    per_point = create_test_problem(
        geometry=grid_2d, components=components_2d, volatility=lambda t, x, m: np.full(np.shape(x[0]), 0.3)
    )
    np.testing.assert_allclose(per_point.diffusion(0.0, tuple(np.zeros((2, 4))), None), np.full(4, 0.045))

    with pytest.raises(ValueError, match=r"\(2, 2\)"):
        create_test_problem(
            geometry=grid_2d, components=components_2d, diffusion=lambda t, x, m: 0.5 * S @ S.T
        ).volatility(0.0, tuple(np.zeros((2, 4))), None)

    # On a 2 x 2 grid a (2, 2) output from the grid's own points is either reading: still refused.
    grid_2x2 = default_geometry(bounds=[(0.0, 1.0), (0.0, 1.0)], Nx_points=[2, 2], dimension=2)
    per_point_2x2 = create_test_problem(
        geometry=grid_2x2, components=components_2d, volatility=lambda t, x, m: np.full(np.shape(m), 0.3)
    )
    with pytest.raises(ValueError, match=r"\(2, 2\)"):
        per_point_2x2.diffusion(0.0, tuple(np.zeros((2, 2, 2))), np.ones((2, 2)))


@pytest.mark.unit
def test_a_per_point_callable_on_a_grid_ending_in_d_by_d_is_read_per_point():
    """A 3-D grid shaped (Nx, 3, 3) gives one value per point with trailing (3, 3) axes.

    The (d, d) refusal must key on the evaluation points, not on the output alone: d4c7351f refused
    this mid-solve, where 928bfa8d solved it (#2378 re-review, D2). The oracle is the scalar: a
    constant per-point diffusion is the scalar one, and FP-FDM must solve it to the same density.
    """
    from mfgarchon.alg.numerical.fp_solvers import FPFDMSolver

    grid_3d = default_geometry(bounds=[(0.0, 1.0)] * 3, Nx_points=[4, 3, 3], dimension=3)
    components_3d = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: np.exp(-10 * sum((xi - 0.5) ** 2 for xi in x)),
        u_terminal=lambda x: np.zeros(np.shape(x[0])),
    )
    x, y, z = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 3), np.linspace(0, 1, 3), indexing="ij")
    m0 = np.exp(-10 * ((x - 0.5) ** 2 + (y - 0.3) ** 2 + (z - 0.6) ** 2))

    def solve(diffusion):
        problem = create_test_problem(geometry=grid_3d, components=components_3d, T=0.1, Nt=2, diffusion=diffusion)
        return FPFDMSolver(problem).solve_fp_system(m0)

    np.testing.assert_array_equal(solve(lambda t, x, m: np.full(np.shape(m), 0.02)), solve(0.02))

    # Called directly with no density, the points are read from x: a meshgrid tuple is the grid's
    # points, so its per-point output is accepted; x in any other form is refused (#2875).
    per_point = create_test_problem(
        geometry=grid_3d, components=components_3d, diffusion=lambda t, x, m: np.full((4, 3, 3), 0.02)
    )
    np.testing.assert_allclose(per_point.volatility(0.0, (x, y, z), None), np.full((4, 3, 3), 0.2))
    with pytest.raises(TypeError, match=r"\blist\b"):
        per_point.volatility(0.0, [np.linspace(0, 1, 4), np.linspace(0, 1, 3), np.linspace(0, 1, 3)], None)


@pytest.mark.unit
def test_callable_volatility_is_held_as_supplied():
    """#2376: a callable volatility is held as the same object, never replaced by 1.0.

    Before, problem.sigma was the literal 1.0 for any callable -- for sigma = 0.05 a factor of 400
    in D. The diffusion is the callable's own value, converted per call.
    """
    from mfgarchon.utils.pde_coefficients import scalar_volatility

    def sigma_func(t, x, m):
        """State-dependent volatility: more noise in high-density regions."""
        return 0.1 + 0.5 * m

    problem = create_test_problem(volatility=sigma_func)

    assert problem.volatility is sigma_func
    assert problem.diffusion(0.0, (0.3,), 0.4) == pytest.approx(0.5 * (0.1 + 0.5 * 0.4) ** 2)
    with pytest.raises(NotImplementedError, match=r"\bSomeSolver\b"):
        scalar_volatility(problem.volatility, consumer="SomeSolver")
    assert problem.has_state_dependent_coefficients()


@pytest.mark.unit
def test_diffusion_primary_parameter():
    """'diffusion' converts D -> the volatility sqrt(2D) (Issue #811)."""
    import math

    problem = create_test_problem(diffusion=0.3)

    assert problem.volatility == pytest.approx(math.sqrt(2 * 0.3))
    assert problem.diffusion == pytest.approx(0.3)


@pytest.mark.unit
def test_volatility_is_the_sde_volatility():
    """volatility= is the SDE volatility, held without conversion; diffusion is sigma^2/2 (#811)."""
    problem = create_test_problem(volatility=0.4)

    assert problem.volatility == 0.4
    assert problem.diffusion == pytest.approx(0.4**2 / 2.0)


@pytest.mark.unit
def test_sigma_is_retired():
    """#2375 ruling 6: sigma= is gone (the removal before 1.0): Python's own error names it."""
    with pytest.raises(TypeError, match=re.escape("'sigma'")):
        create_test_problem(sigma=0.5)

    import dataclasses

    from mfgarchon.core.model import Model

    model = Model(hamiltonian=default_hamiltonian(), volatility=0.2)
    with pytest.raises(TypeError, match=re.escape("'sigma'")):
        Model(hamiltonian=default_hamiltonian(), sigma=0.2)
    with pytest.raises(TypeError, match=re.escape("'sigma'")):
        dataclasses.replace(model, sigma=0.3)
    assert dataclasses.replace(model, volatility=0.3).volatility == 0.3


@pytest.mark.unit
def test_diffusion_volatility_mutual_exclusion():
    """diffusion= and volatility= are mutually exclusive."""
    with pytest.raises(ValueError, match=re.escape("diffusion=, volatility=")):
        create_test_problem(diffusion=0.1, volatility=0.5)


@pytest.mark.unit
def test_diffusion_volatility_equivalence():
    """diffusion=D and volatility=sqrt(2D) describe one problem (Issue #811)."""
    import math

    D = 0.125  # PDE coefficient
    p1 = create_test_problem(diffusion=D)
    p2 = create_test_problem(volatility=math.sqrt(2 * D))

    assert p1.volatility == pytest.approx(p2.volatility)
    assert p1.diffusion == pytest.approx(p2.diffusion)


@pytest.mark.unit
def test_get_diffusion_coefficient_field():
    """Test get_diffusion_coefficient_field returns CoefficientField wrapper."""
    problem = create_test_problem(volatility=0.5)

    coeff_field = problem.get_diffusion_coefficient_field()

    # Should return a CoefficientField instance
    from mfgarchon.utils.pde_coefficients import CoefficientField

    assert isinstance(coeff_field, CoefficientField)


@pytest.mark.unit
def test_get_diffusion_coefficient_field_override_precedence():
    """Issue #1412: the factory resolves override > problem.volatility.

    A per-solve override wins; with no override the FULL array volatility is used -- there is no
    scalar fallback to fall to (#2376)."""
    sigma_arr = np.linspace(0.2, 0.8, 11)
    problem = create_test_problem(volatility=sigma_arr, volatility_kind="field")

    # override given -> override wins
    assert problem.get_diffusion_coefficient_field(override=0.9).field == 0.9

    # override None -> the full array volatility
    field = problem.get_diffusion_coefficient_field(override=None)
    np.testing.assert_array_equal(field.field, sigma_arr)


@pytest.mark.unit
def test_get_diffusion_coefficient_field_scalar_is_byte_identical():
    """Issue #1412: for a scalar problem an override=None resolution is the scalar itself."""
    problem = create_test_problem(volatility=0.3)
    field = problem.get_diffusion_coefficient_field(override=None)
    assert field.field == pytest.approx(0.3)


@pytest.mark.unit
def test_get_diffusion_coefficient_field_name_and_dimension_params():
    """Issue #1412: solvers pass field_name 'volatility_field'."""
    problem = create_test_problem(volatility=0.3)
    f = problem.get_diffusion_coefficient_field(field_name="volatility_field", dimension=1)
    assert f.name == "volatility_field"


@pytest.mark.unit
def test_has_state_dependent_coefficients_mixed():
    """has_state_dependent_coefficients is False for a scalar volatility."""
    problem3 = create_test_problem(volatility=0.5)
    assert not problem3.has_state_dependent_coefficients()


@pytest.mark.unit
def test_volatility_field_with_geometry():
    """Test DiffusionField support works with geometry-based API."""
    grid = TensorProductGrid(
        bounds=[(0.0, 1.0), (0.0, 1.0)],
        Nx_points=[21, 21],
        boundary_conditions=no_flux_bc(dimension=2),
    )

    def sigma_func(t, x, m):
        """2D state-dependent diffusion."""
        return 0.1 + 0.1 * sum(xi**2 for xi in x)

    # Issue #670: must provide m_initial and u_final
    components = MFGComponents(
        hamiltonian=default_hamiltonian(),
        m_initial=lambda x: 1.0,
        u_terminal=lambda x: 0.0,
    )
    problem = MFGProblem(geometry=grid, time_domain=(1.0, 50), volatility=sigma_func, components=components)

    assert problem.volatility is sigma_func
    assert problem.has_state_dependent_coefficients()
    assert problem.dimension == 2
