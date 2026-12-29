"""Which Hamiltonian a problem derives from the components it is given, by what they can do (#1068)."""

from __future__ import annotations

import numpy as np

from mfgarchon.core.model import derive_the_hamiltonian_and_lagrangian


def _problem(components):
    """A problem around ``components``: ``MFGProblem.hamiltonian_class`` is the public accessor for the Hamiltonian a
    Lagrangian-defined MFGComponents derives (#2901)."""
    import warnings

    from mfgarchon.core.mfg_problem import MFGProblem
    from mfgarchon.geometry import TensorProductGrid
    from mfgarchon.geometry.boundary import no_flux_bc

    grid = TensorProductGrid(bounds=[(0.0, 1.0)], Nx_points=[11], boundary_conditions=no_flux_bc(dimension=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MFGProblem(geometry=grid, T=0.5, Nt=5, volatility=0.3, components=components)


# ---------------------------------------------------------------------------
# Behavioral tests — capability dispatch must still work identically
# ---------------------------------------------------------------------------


class TestCapabilityDispatchBehavior:
    """Verify that the refactored dispatch routes the same as the old hasattr dispatch."""

    def test_separable_lagrangian_yields_separable_hamiltonian(self):
        """MFGComponents with SeparableLagrangian → H via as_hamiltonian() (analytic path)."""
        from mfgarchon.core.hamiltonian import (
            QuadraticControlCost,
            SeparableHamiltonian,
            SeparableLagrangian,
        )
        from mfgarchon.core.mfg_components import MFGComponents

        L = SeparableLagrangian(
            control_cost=QuadraticControlCost(lambda_=2.0),
            coupling=lambda m: -(m**2),
        )
        comp = MFGComponents(
            lagrangian=L,
            m_initial=lambda x: np.ones_like(x[0]) / 10.0,
            u_terminal=lambda x: np.zeros_like(x[0]),
        )
        # Must have derived a SeparableHamiltonian (not a DualHamiltonian). The derived H is read through the problem,
        # its public accessor; the components' own field stays as given, None (#2901).
        derived = _problem(comp).hamiltonian_class
        assert comp.hamiltonian is None
        assert isinstance(derived, SeparableHamiltonian), (
            f"Expected SeparableHamiltonian, got {type(derived).__name__}. "
            "The analytic as_hamiltonian() path was not taken."
        )

    def test_separable_hamiltonian_derives_lagrangian(self):
        """The derivation from a SeparableHamiltonian gives a SeparableLagrangian (#3028)."""
        from mfgarchon.core.hamiltonian import (
            QuadraticControlCost,
            SeparableHamiltonian,
            SeparableLagrangian,
        )
        from mfgarchon.core.mfg_components import MFGComponents

        H = SeparableHamiltonian(
            control_cost=QuadraticControlCost(lambda_=1.0),
            coupling=lambda m: -m,
        )
        comp = MFGComponents(
            hamiltonian=H,
            m_initial=lambda x: np.ones_like(x[0]) / 10.0,
            u_terminal=lambda x: np.zeros_like(x[0]),
        )
        # Must have derived a SeparableLagrangian from the separable hamiltonian
        lagrangian = derive_the_hamiltonian_and_lagrangian(comp.hamiltonian, comp.lagrangian)[1]
        assert isinstance(lagrangian, SeparableLagrangian), (
            f"Expected the derived Lagrangian to be a SeparableLagrangian, got {type(lagrangian).__name__}."
        )

    def test_non_separable_hamiltonian_no_lagrangian_derived(self):
        """The derivation from a non-separable Hamiltonian gives no Lagrangian (#3028)."""
        from mfgarchon.core.hamiltonian import (
            HamiltonianBase,
        )
        from mfgarchon.core.mfg_components import MFGComponents

        class _MinimalH(HamiltonianBase):
            """Minimal concrete Hamiltonian without control_cost/_potential."""

            def __call__(self, t, x, p, m):
                return np.zeros(1)

            def dp(self, t, x, p, m):
                return np.zeros_like(np.atleast_1d(p))

            def dm(self, t, x, p, m):
                return 0.0

            def optimal_control(self, t, x, p, m):
                return np.zeros_like(np.atleast_1d(p))

        H = _MinimalH()
        comp = MFGComponents(
            hamiltonian=H,
            m_initial=lambda x: np.ones_like(x[0]) / 10.0,
            u_terminal=lambda x: np.zeros_like(x[0]),
        )
        lagrangian = derive_the_hamiltonian_and_lagrangian(comp.hamiltonian, comp.lagrangian)[1]
        assert lagrangian is None, f"Expected no derived Lagrangian for a non-separable H, got {lagrangian!r}."

    def test_control_cost_regularize_smooth_no_base(self):
        """Smooth ControlCostBase with base=None → returns self (no re-wrap)."""
        from mfgarchon.core.hamiltonian import QuadraticControlCost

        cc = QuadraticControlCost(lambda_=1.0)
        # QuadraticControlCost is smooth; base is None → regularize returns self
        result = cc.regularize(epsilon=0.1)
        # Smooth + no base: returns self
        assert result is cc, "Smooth QuadraticControlCost.regularize() should return self when not already wrapped."

    def test_control_cost_regularize_l1_wraps(self):
        """Non-smooth L1ControlCost → regularize returns a Moreau-Yosida wrapper."""
        from mfgarchon.core.hamiltonian import L1ControlCost

        cc = L1ControlCost(lambda_=1.0)
        result = cc.regularize(epsilon=0.1)
        # Non-smooth: must be a distinct wrapped object
        assert result is not cc
        # The wrapper's base must be the original
        assert result.base is cc  # type: ignore[attr-defined]

    def test_control_cost_regularize_strips_epsilon_and_re_wraps(self):
        """Regularizing an already-regularized cost re-wraps the ORIGINAL base."""
        from mfgarchon.core.hamiltonian import L1ControlCost

        cc = L1ControlCost(lambda_=1.0)
        wrapped1 = cc.regularize(epsilon=0.5)
        wrapped2 = wrapped1.regularize(epsilon=0.1)
        # wrapped2 must wrap the original cc, not wrapped1
        assert wrapped2.base is cc, (  # type: ignore[attr-defined]
            "Re-regularization must re-wrap the original base, not the previous wrapper."
        )
