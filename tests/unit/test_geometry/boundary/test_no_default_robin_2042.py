"""A ``default_bc`` of ROBIN states no alpha and no beta, and is refused for a face that no segment governs (#2042); and a
uniform condition that is read face by face is the same condition."""

from __future__ import annotations

import pytest

import numpy as np

from mfgarchon.geometry.boundary import dirichlet_bc, neumann_bc, no_flux_bc, robin_bc
from mfgarchon.geometry.boundary.applicator_fdm import pad_array_with_ghosts
from mfgarchon.geometry.boundary.conditions import BoundaryConditions
from mfgarchon.geometry.boundary.types import BCSegment, BCType, BoundaryFace

_FIELD = np.array([1.0, 2.0, 3.0])
_DX = 0.05


def _pad(bc):
    # `lambda t: 2.0` declares t, and since 2b-iv a ghost padding given no time refuses it (#2512 row B2).
    return np.asarray(pad_array_with_ghosts(_FIELD, bc, ghost_depth=1, spacing=_DX, time=0.0)).ravel()


def _mixed_with_default(default_bc, default_value=0.0):
    """One claimed face, one unclaimed — the only way to reach the `__default__` branch."""
    claimed = BCSegment(name="exit", bc_type=BCType.DIRICHLET, value=5.0, boundary=BoundaryFace(0, "min"))
    return BoundaryConditions(dimension=1, segments=[claimed], default_bc=default_bc, default_value=default_value)


def test_a_defaulted_robin_is_refused():
    """With a beta of 0 in place of the one left out, the wall would be a Dirichlet one."""
    # ValueError: the face owner's one refusal for it (#2512 row B1), the type `get_bc_at_point` already used; the
    # ghost path raised NotImplementedError for the same BC before the two readers shared an owner.
    with pytest.raises(ValueError) as excinfo:
        _pad(_mixed_with_default(BCType.ROBIN))

    message = str(excinfo.value)
    assert "alpha" in message, "must name what is missing"
    assert "beta" in message


@pytest.mark.parametrize(
    "bc",
    [
        pytest.param(robin_bc(dimension=1, alpha=1.0, beta=1.0, value=3.0), id="robin"),
        pytest.param(neumann_bc(dimension=1, value=lambda t: 2.0), id="neumann-callable"),
        pytest.param(neumann_bc(dimension=1, value=2.0), id="neumann-scalar"),
        pytest.param(dirichlet_bc(dimension=1, value=5.0), id="dirichlet"),
        pytest.param(no_flux_bc(dimension=1), id="no-flux"),
    ],
)
def test_a_uniform_bc_gives_the_same_answer_on_either_path(bc, monkeypatch):
    """A Robin condition read face by face lost its alpha and beta, and a Neumann one its value where that is a function."""
    from mfgarchon.geometry.boundary import applicator_fdm

    expected = _pad(bc)

    # Force the per-face path for a BC the dispatch would send down the uniform one.
    original = applicator_fdm.PreallocatedGhostBuffer.update_ghosts

    def forced(self, time=0.0):
        self._update_ghosts_mixed(self._boundary_conditions, time)

    monkeypatch.setattr(applicator_fdm.PreallocatedGhostBuffer, "update_ghosts", forced)
    via_per_face = _pad(bc)
    monkeypatch.setattr(applicator_fdm.PreallocatedGhostBuffer, "update_ghosts", original)

    np.testing.assert_allclose(
        via_per_face,
        expected,
        rtol=0,
        atol=0,
        err_msg="the per-face path disagrees with the uniform path for a BC that has one segment",
    )
