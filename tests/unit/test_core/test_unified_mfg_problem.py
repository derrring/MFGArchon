"""
Unit tests for unified MFGProblem (Phase 3.1).

Tests all 5 initialization modes:
1. Legacy 1D mode (backward compatible)
2. N-D grid mode
3. Complex geometry mode
4. Network MFG mode
5. Custom components mode

Also tests:
- Solver compatibility detection
- Parameter aliases
- Mode detection and validation
- Backward compatibility
"""

from __future__ import annotations

import re
import warnings

import pytest

import numpy as np

from mfgarchon import MFGProblem
from mfgarchon.core.hamiltonian import QuadraticControlCost, SeparableHamiltonian
from mfgarchon.core.mfg_components import MFGComponents
from mfgarchon.geometry import TensorProductGrid
from mfgarchon.geometry.boundary import no_flux_bc


def _default_hamiltonian():
    """Default Hamiltonian for testing (Issue #670: explicit specification required)."""
    return SeparableHamiltonian(
        control_cost=QuadraticControlCost(control_cost=1.0),
        coupling=lambda m: m,
        coupling_dm=lambda m: 1.0,
    )


def _default_components():
    """Default MFGComponents for 1D testing (Issue #670: explicit specification required)."""
    return MFGComponents(
        m_initial=lambda x: np.exp(-10 * (x[0] - 0.5) ** 2),
        u_terminal=lambda x: 0.0,
        hamiltonian=_default_hamiltonian(),
    )


def _default_components_nd(dimension: int):
    """Default MFGComponents for N-D testing (Issue #670: explicit specification required)."""

    def m_initial_nd(x):
        x_arr = np.stack(x, axis=-1)
        return np.exp(-10 * np.sum((x_arr - 0.5) ** 2, axis=-1))

    return MFGComponents(
        m_initial=m_initial_nd,
        u_terminal=lambda x: 0.0,
        hamiltonian=_default_hamiltonian(),
    )


class TestLegacy1DMode:
    """Test Mode 1: Legacy 1D initialization."""

    def test_basic_1d_problem(self):
        """Test basic 1D problem creation."""
        problem = MFGProblem(
            geometry=TensorProductGrid(
                bounds=[(0, 1)], Nx_points=[100 + 1], boundary_conditions=no_flux_bc(dimension=1)
            ),
            T=1.0,
            Nt=50,
            volatility=0.1,
            components=_default_components(),
        )

        assert problem.Nt == 50
        assert problem.volatility == 0.1

    def test_1d_with_Lx_alias(self):
        """Test 1D problem with Lx parameter (alternative to xmin/xmax)."""
        # Note: Lx alias is specified in design but not yet implemented
        # For now, test the standard xmin/xmax interface
        problem = MFGProblem(
            geometry=TensorProductGrid(
                bounds=[(0, 2.0)], Nx_points=[100 + 1], boundary_conditions=no_flux_bc(dimension=1)
            ),
            T=1.0,
            Nt=50,
            volatility=0.1,
            components=_default_components(),
        )

        bounds = problem.geometry.get_bounds()
        assert bounds[1][0] == 2.0
        assert bounds[1][0] - bounds[0][0] == 2.0  # domain length (formerly Lx)


class TestNDGridMode:
    """Test Mode 2: N-D grid initialization."""

    def test_2d_grid_problem(self):
        """Test 2D grid problem creation."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            T=1.0,
            Nt=100,
            volatility=0.1,
            components=_default_components_nd(2),
        )

        assert problem.dimension == 2
        assert problem.spatial_bounds == ((0, 1), (0, 1))  # held as a tuple (#3092)
        assert problem.geometry.Nx == [50, 50]
        assert problem.Nt == 100
        assert problem.volatility == 0.1

    def test_3d_grid_problem(self):
        """Test 3D grid problem creation."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1), (0, 1)],
            spatial_discretization=[30, 30, 30],
            T=1.0,
            Nt=50,
            volatility=0.1,
            components=_default_components_nd(3),
        )

        assert problem.dimension == 3

    def test_4d_grid_problem(self):
        """Test 4D grid problem creation with warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            problem = MFGProblem(
                spatial_bounds=[(0, 1), (0, 1), (0, 1), (0, 1)],
                spatial_discretization=[10, 10, 10, 10],
                T=1.0,
                Nt=50,
                volatility=0.1,  # SDE volatility (Issue #811)
                components=_default_components_nd(4),
            )

            # Should warn about high-dimensional complexity
            # Filter for UserWarning (not DeprecationWarning)
            user_warnings = [
                x for x in w if issubclass(x.category, UserWarning) and not issubclass(x.category, DeprecationWarning)
            ]
            assert len(user_warnings) >= 1

        assert problem.dimension == 4

    def test_non_uniform_grid(self):
        """Test non-uniform grid resolution."""
        problem = MFGProblem(
            spatial_bounds=[(0, 2), (0, 1)],
            spatial_discretization=[100, 50],
            T=1.0,
            Nt=100,
            volatility=0.05,
            components=_default_components_nd(2),
        )

        assert problem.geometry.Nx == [100, 50]
        assert problem.dimension == 2

    def test_time_domain_alias(self):
        """Test time_domain parameter alias."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            time_domain=(2.0, 200),
            volatility=0.1,
            components=_default_components_nd(2),
        )

        assert problem.T == 2.0
        assert problem.Nt == 200

    def test_diffusion_converts_to_volatility(self):
        """Test diffusion= D implies the volatility sqrt(2D) (Issue #811)."""
        import math

        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            T=1.0,
            Nt=100,
            diffusion=0.2,
            components=_default_components_nd(2),
        )

        # diffusion=0.2 means D=0.2, so the volatility is sqrt(2*0.2) ~ 0.6325
        assert problem.volatility == pytest.approx(math.sqrt(2 * 0.2))
        assert problem.diffusion == pytest.approx(0.2)


class TestModeDetection:
    """Test mode detection and validation."""

    def test_unambiguous_nd_mode(self):
        """Test that N-D mode is detected correctly."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            T=1.0,
            Nt=50,
            volatility=0.1,
            components=_default_components_nd(2),
        )
        assert problem.dimension == 2

    def test_ambiguous_mode_raises_error(self):
        """Test that ambiguous initialization raises error."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[101], boundary_conditions=no_flux_bc(dimension=1))
        with pytest.raises(ValueError, match=re.escape("spatial_bounds")):
            MFGProblem(
                geometry=geometry,
                spatial_bounds=[(0, 1)],
                spatial_discretization=[50],
                T=1.0,
                Nt=50,
                volatility=0.1,
                components=_default_components(),
            )

    def test_missing_required_params_uses_defaults(self):
        """Test that missing parameters use defaults (no error)."""
        # MFGProblem has defaults for parameters, including default 1D domain
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            problem = MFGProblem(T=1.0, Nt=50, volatility=0.1, components=_default_components())

            # Should warn about using default domain

        # Should create valid 1D problem with defaults
        assert problem.Nt == 50


class TestSolverCompatibility:
    """Test solver compatibility detection."""

    def test_get_solver_info(self):
        """Test get_solver_info() method."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            T=1.0,
            Nt=50,
            volatility=0.1,
            components=_default_components_nd(2),
        )

        info = problem.get_solver_info()

        assert "compatible" in info
        assert "recommendations" in info
        assert "dimension" in info
        assert "domain_type" in info
        assert "complexity" in info
        assert "default_solver" in info

        assert info["dimension"] == 2
        assert isinstance(info["compatible"], list)
        assert isinstance(info["recommendations"], dict)

    def test_validate_solver_type_incompatible(self):
        """Test validate_solver_type with incompatible solver."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            T=1.0,
            Nt=50,
            volatility=0.1,
            components=_default_components_nd(2),
        )

        # Network solver should be incompatible with grid problems
        with pytest.raises(ValueError, match="incompatible"):
            problem.validate_solver_type("network_solver")


class TestComplexityEstimation:
    """Test computational complexity estimation."""

    def test_1d_complexity(self):
        """Test 1D problem complexity estimation."""
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[101], boundary_conditions=no_flux_bc(dimension=1))
        problem = MFGProblem(geometry=geometry, T=1.0, Nt=50, volatility=0.1, components=_default_components())
        info = problem.get_solver_info()

        assert "complexity" in info
        # Complexity should reference grid size (101 points from 100 intervals)

    def test_2d_complexity(self):
        """Test 2D problem complexity estimation."""
        problem = MFGProblem(
            spatial_bounds=[(0, 1), (0, 1)],
            spatial_discretization=[50, 50],
            T=1.0,
            Nt=100,
            volatility=0.1,
            components=_default_components_nd(2),
        )
        info = problem.get_solver_info()

        assert "complexity" in info


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_zero_dimension_raises_error(self):
        """Test that zero-dimension raises error."""
        with pytest.raises(ValueError):
            MFGProblem(
                spatial_bounds=[],
                spatial_discretization=[],
                T=1.0,
                Nt=50,
                volatility=0.1,
                components=_default_components(),
            )

    def test_mismatched_dimensions_raises_error(self):
        """Test that mismatched dimensions raise error."""
        with pytest.raises(ValueError):
            MFGProblem(
                spatial_bounds=[(0, 1), (0, 1)],  # 2D
                spatial_discretization=[50, 50, 50],  # 3D
                T=1.0,
                Nt=50,
                volatility=0.1,
                components=_default_components_nd(2),
            )

    def test_negative_diffusion_raises_error(self):
        """Test that negative diffusion D raises ValueError (Issue #811)."""
        # Negative D is non-physical — sqrt(2*D) is imaginary
        geometry = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[101], boundary_conditions=no_flux_bc(dimension=1))
        with pytest.raises(ValueError, match=re.escape("iffusion")):
            MFGProblem(geometry=geometry, T=1.0, Nt=50, diffusion=-0.1, components=_default_components())


class TestCustomComponentExceptionPropagation:
    """Test that custom component exceptions propagate to user (not silently return NaN).

    Verifies fix for issue #420: Silent failures in custom component evaluation.
    Updated for Issue #673: Class-based Hamiltonian API.
    """

    def test_custom_hamiltonian_exception_propagates(self):
        """Test that exceptions in custom Hamiltonian propagate to caller."""
        from mfgarchon.core.hamiltonian import HamiltonianBase
        from mfgarchon.core.mfg_problem import MFGComponents

        # Custom Hamiltonian class that raises an exception
        class BrokenHamiltonian(HamiltonianBase):
            def __call__(self, t, x, p, m):
                raise ValueError("Intentional error in custom Hamiltonian")

            def dp(self, t, x, p, m):
                return 0.0

            def dm(self, t, x, p, m):
                return 0.0

        domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
        components = MFGComponents(
            hamiltonian=BrokenHamiltonian(),
            m_initial=lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2).squeeze(),
            u_terminal=lambda x: 0.0,
            problem_type="custom",
        )

        # A problem reads the Hamiltonian when it takes it (#2875), and the error is not silently caught. Since #2901 an
        # H that raises at every probe is refused at construction by the consistency check, which names the error.
        from mfgarchon.utils.validation import ValidationError

        with pytest.raises(
            ValidationError,
            match=r"The Hamiltonian could not be evaluated at any of the \d+ probes.*ValueError: Intentional error",
        ):
            MFGProblem(geometry=domain, T=1.0, Nt=10, volatility=0.1, components=components)

    def test_custom_hamiltonian_dm_exception_propagates(self):
        """Test that exceptions in custom dH/dm propagate to caller."""
        from mfgarchon.core.hamiltonian import HamiltonianBase
        from mfgarchon.core.mfg_problem import MFGComponents

        # Custom Hamiltonian class with broken dm() method
        class BrokenDmHamiltonian(HamiltonianBase):
            def __call__(self, t, x, p, m):
                # One value per point, m's shape, as the doors' check reads it on a batch (#2901)
                return np.zeros_like(np.asarray(m, dtype=float))

            def dp(self, t, x, p, m):
                # p's shape, as the owner of dp's shape reads it (#2875); the consistency check reads it (#2901)
                return np.zeros_like(np.asarray(p, dtype=float))

            def dm(self, t, x, p, m):
                raise RuntimeError("Intentional error in dH/dm")

        domain = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
        components = MFGComponents(
            hamiltonian=BrokenDmHamiltonian(),
            m_initial=lambda x: np.exp(-10 * (np.asarray(x[0]) - 0.5) ** 2).squeeze(),
            u_terminal=lambda x: 0.0,
            problem_type="custom",
        )

        problem = MFGProblem(geometry=domain, T=1.0, Nt=10, volatility=0.1, components=components)

        # Exception should propagate, not be silently caught
        with pytest.raises(RuntimeError, match="Intentional error"):
            problem.dH_dm(
                x_idx=5,
                m_at_x=1.0,
                derivs={(1,): 0.5},
                t_idx=0,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
