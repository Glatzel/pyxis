import numpy as np
import pytest
import pyxis


def test_root_exports():
    assert set(pyxis.__all__) == {
        "FitError",
        "ProjError",
        "PyxisError",
        "angle",
        "crypto",
        "geodetic",
        "migrate",
        "proj",
        "residuals",
        "space",
    }


def test_angle_dms_scalar_and_array():
    d, m, s = pyxis.angle.angle_to_dms(30.76)
    assert (int(d), int(m), s) == (30, 45, pytest.approx(36.0))
    assert pyxis.angle.dms_to_angle(30, 45, 36) == pytest.approx(30.76)

    angles = np.array([30.76, 45.5], dtype=np.float64)
    da, ma, sa = pyxis.angle.angle_to_dms(angles)
    back = pyxis.angle.dms_to_angle(da, ma, sa)
    np.testing.assert_allclose(back, angles)
