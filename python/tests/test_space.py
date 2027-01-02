import numpy as np
import pytest
import pyxis
from pyxis.space import CoordSpace

CARTESIAN = (1.2, 3.4, -5.6)
CYLINDRICAL = (3.60555127546399, 1.23150371234085, -5.6)
SPHERICAL = (1.23150371234085, 2.5695540653144073, 6.66033032213868)


@pytest.mark.parametrize(
    ("src", "dst", "inp", "expected"),
    [
        (CoordSpace.CARTESIAN, CoordSpace.CYLINDRICAL, CARTESIAN, CYLINDRICAL),
        (CoordSpace.CARTESIAN, CoordSpace.SPHERICAL, CARTESIAN, SPHERICAL),
        (CoordSpace.CYLINDRICAL, CoordSpace.CARTESIAN, CYLINDRICAL, CARTESIAN),
        (CoordSpace.CYLINDRICAL, CoordSpace.SPHERICAL, CYLINDRICAL, SPHERICAL),
        (CoordSpace.SPHERICAL, CoordSpace.CARTESIAN, SPHERICAL, CARTESIAN),
        (CoordSpace.SPHERICAL, CoordSpace.CYLINDRICAL, SPHERICAL, CYLINDRICAL),
    ],
)
def test_space_3d_and_polar(src, dst, inp, expected):
    out = pyxis.space.convert_space(inp[0], inp[1], inp[2], src, dst)
    assert out == pytest.approx(expected)

    r, theta = pyxis.space.cartesian_to_polar(3.0, 4.0)
    assert r == pytest.approx(5.0)
    x, y = pyxis.space.polar_to_cartesian(r, theta)
    assert (x, y) == pytest.approx((3.0, 4.0))


def test_space_arrays_and_errors():
    x = np.array([3.0, 0.0], dtype=np.float64)
    y = np.array([4.0, 1.0], dtype=np.float64)
    r, _ = pyxis.space.cartesian_to_polar(x, y, copy=False)
    assert np.shares_memory(r, x)
    np.testing.assert_allclose(r, [5.0, 1.0])

    with pytest.raises(pyxis.PyxisError):
        pyxis.space.convert_space(1.0, 2.0, 3.0, "CARTESIAN", "CARTESIAN")
