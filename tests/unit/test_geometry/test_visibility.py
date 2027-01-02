"""Line of sight past an obstacle."""

import pytest

import numpy as np

from mfgarchon.geometry.implicit import Hypersphere
from mfgarchon.geometry.visibility import segments_clear


@pytest.mark.parametrize("margin", [0.0, 0.02])
def test_a_line_is_clear_of_a_disc_where_it_passes_it(margin):
    """Lines that pass the disc's centre at a distance c are blocked where c is below its radius and the margin. The line
    that only just cuts it has a chord of less than a hundredth of its length, between two of the first samples."""
    c = 0.1 + margin + np.array([-0.05, -1e-4, 1e-4, 0.05])
    start, end = (np.column_stack([np.full(4, x), c]) for x in (0.0, 1.0))
    clear = segments_clear(start, end, Hypersphere([0.41, 0.0], 0.1).signed_distance, margin=margin)
    assert clear.tolist() == [False, False, True, True]
