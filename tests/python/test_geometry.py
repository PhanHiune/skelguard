import numpy as np
import pytest

import skelguard
from skelguard.reference import geometry as ref


def boxes(rng, n):
    xy = rng.uniform(0, 100, (n, 2))
    return np.hstack([xy, xy + rng.uniform(0, 50, (n, 2))]).astype(np.float32)


@pytest.mark.parametrize("n,m", [(0, 3), (3, 0), (1, 1), (50, 70)])
def test_iou_matches_reference(n, m):
    rng = np.random.default_rng(0)
    a, b = boxes(rng, n), boxes(rng, m)
    out = skelguard.iou_matrix(a, b)
    assert out.shape == (n, m)
    np.testing.assert_allclose(out, ref.iou_matrix(a, b), atol=1e-5)


def test_bad_shape_rejected():
    with pytest.raises(TypeError):
        skelguard.iou_matrix(np.zeros((2, 3), np.float32), np.zeros((2, 4), np.float32))
