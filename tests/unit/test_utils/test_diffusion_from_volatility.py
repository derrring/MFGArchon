"""The one converter from the volatility to the diffusion, D = Sigma Sigma^T / 2 (CONVENTIONS, *Volatility and
diffusion*)."""

from __future__ import annotations

from fractions import Fraction

import pytest

import numpy as np

from mfgarchon.utils.numerical.volatility import diffusion_from_volatility, diffusion_from_volatility_torch


@pytest.mark.parametrize("sigma", [0.3, 1.509, 1.991, 3.018])
def test_one_volatility_has_one_diffusion_however_it_is_given(sigma):
    """sigma^2 / 2 rounded once: a number, a field and a tensor of one value agree to the last bit. In some C libraries
    ``sigma**2`` of a float is another number for the last three."""
    exact = float(Fraction(sigma) ** 2 / 2)
    assert diffusion_from_volatility(sigma) == exact
    assert diffusion_from_volatility_torch(sigma) == exact
    np.testing.assert_array_equal(
        diffusion_from_volatility(np.full((5, 7), sigma), kind="field"), np.full((5, 7), exact)
    )
    np.testing.assert_array_equal(diffusion_from_volatility(np.array([[sigma]]), kind="tensor"), [[exact]])


def test_a_tensor_is_the_noise_matrix_at_each_point():
    """Sigma^T Sigma would be [[1, 2], [2, 5]] for the first."""
    square, wide = np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[1.0, 2.0, 2.0], [0.0, 1.0, 3.0]])
    for Sigma, twice in ((square, [[5.0, 2.0], [2.0, 1.0]]), (wide, [[9.0, 8.0], [8.0, 10.0]])):
        D = diffusion_from_volatility(np.stack([Sigma, 2.0 * Sigma]), kind="tensor")
        np.testing.assert_array_equal(2.0 * D, [twice, 4.0 * np.array(twice)])


@pytest.mark.parametrize(
    ("shape", "kind"), [((2, 2), None), ((3,), None), ((2,), "tensor"), ((2,), "diagonal")], ids=str
)
def test_an_array_whose_reading_is_not_said_is_refused(shape, kind):
    with pytest.raises(ValueError, match="kind"):
        diffusion_from_volatility(np.full(shape, 0.3), kind=kind)


def test_the_torch_reading_can_be_differentiated():
    torch = pytest.importorskip("torch")
    sigma = torch.tensor(0.3, requires_grad=True, dtype=torch.float64)
    (slope,) = torch.autograd.grad(diffusion_from_volatility_torch(sigma), sigma)
    assert float(slope) == pytest.approx(0.3, rel=1e-10)
