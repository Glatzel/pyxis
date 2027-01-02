import numpy as np
import pytest
import pyxis


def test_fit_helmert():
    pytest.importorskip("scipy")
    src = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 100.0],
            [50.0, 50.0, 50.0],
        ],
        dtype=np.float64,
    )
    p3 = pyxis.fit_helmert3(src, src + np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(p3, [1.0, -2.0, 3.0], atol=1e-9)

    p6 = pyxis.fit_helmert6(src, src + np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(p6[:3], [1.0, -2.0, 3.0], atol=1e-9)

    p7 = pyxis.fit_helmert7(src, 1.001 * src + np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(p7[:3], [1.0, -2.0, 3.0], atol=1e-9)
    assert p7[6] == pytest.approx(0.001, abs=1e-9)
