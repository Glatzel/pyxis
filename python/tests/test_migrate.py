import numpy as np
import pytest
import pyxis


@pytest.mark.parametrize("angle", np.linspace(30.0, 390.0, 4))
def test_migrate_roundtrip(angle):
    ox, oy = 10.0, 20.0
    rx, ry = 2.0, -1.0
    ax, ay = pyxis.migrate.abs_2d(ox, oy, rx, ry, float(angle))
    rx2, ry2 = pyxis.migrate.rel_2d(ox, oy, ax, ay, float(angle))
    ox2, oy2 = pyxis.migrate.origin_2d(ax, ay, rx, ry, float(angle))
    assert (rx2, ry2) == pytest.approx((rx, ry), abs=1e-12)
    assert (ox2, oy2) == pytest.approx((ox, oy), abs=1e-12)


def test_rotation2d():
    rot = pyxis.migrate.Rotation2D.from_degrees(90.0)
    x, y = rot.rotate(1.0, 0.0)
    assert (x, y) == pytest.approx((0.0, 1.0), abs=1e-12)
    rx, ry = rot.rotate_inverse(x, y)
    assert (rx, ry) == pytest.approx((1.0, 0.0), abs=1e-12)
