import numpy as np
import pytest

from eval import sample_start_rows


@pytest.mark.parametrize("valid_rows", [[2], [0, 3, 5]])
def test_can_sample_every_valid_start(valid_rows):
    mask = np.zeros(7, dtype=bool)
    mask[valid_rows] = True

    rows = sample_start_rows(mask, len(valid_rows), np.random.default_rng(42))

    np.testing.assert_array_equal(rows, valid_rows)


def test_rejects_more_evaluations_than_valid_starts():
    with pytest.raises(ValueError, match="only 2 valid starting points"):
        sample_start_rows([True, False, True], 3, np.random.default_rng(42))
