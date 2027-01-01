"""The backend-aware helpers read ``hasattr(x, "device")`` as "a torch tensor"; NumPy >= 2 arrays have it (#2825).

Mutation-verified pins for the owner ``compat._is_torch_tensor`` and the two sites that ask it: putting the
old predicate back at ``backend_aware_zeros_like`` or ``backend_aware_ones_like`` turns a test here red, and so does the
module-name predicate at either.
"""

import pytest

import numpy as np

from mfgarchon.backends.compat import backend_aware_ones_like, backend_aware_zeros_like, to_numpy


def test_numpy_arrays_keep_numpy_for_ones_and_zeros_like():
    template = np.array([1.0, 2.0])

    zeros = backend_aware_zeros_like(template)
    ones = backend_aware_ones_like(template)

    assert type(zeros) is np.ndarray
    assert type(ones) is np.ndarray
    np.testing.assert_array_equal(zeros, np.array([0.0, 0.0]))
    np.testing.assert_array_equal(ones, np.array([1.0, 1.0]))


def test_with_torch_loaded_an_outside_subclass_stays_a_tensor_and_an_ndarray_stays_numpy():
    torch = pytest.importorskip("torch")

    class OutsideTensor(torch.Tensor):  # its module is this file's, as torchvision's tensors carry torchvision's
        pass

    template = torch.ones(2).as_subclass(OutsideTensor)
    zeros = backend_aware_zeros_like(template)
    ones = backend_aware_ones_like(template)

    assert type(zeros) is OutsideTensor
    assert type(ones) is OutsideTensor
    assert zeros.tolist() == [0.0, 0.0]
    assert ones.tolist() == [1.0, 1.0]
    assert type(backend_aware_zeros_like(np.ones(2))) is np.ndarray
    assert type(backend_aware_ones_like(np.ones(2))) is np.ndarray


@pytest.mark.parametrize("named", [True, False])
def test_a_write_into_the_numpy_copy_leaves_the_jax_array(named):
    """Its arrays do not change, and JAX counts on it (#1924)."""
    jnp = pytest.importorskip("jax.numpy")
    from mfgarchon.backends import create_backend

    held = jnp.ones(3)
    copy = to_numpy(held, create_backend("jax") if named else None)
    copy[0] = 2.0
    assert held.tolist() == [1.0, 1.0, 1.0]
