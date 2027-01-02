import numpy as np
import pytest
import pyxis


def test_datum_compensate_scalar_and_class():
    expected_x, expected_y = 469_706.56912942487, 2_821_763.831232311
    tx, ty = pyxis.geodetic.datum_compensate(
        469_704.6693, 2_821_940.796, hb=400.0, radius=6_378_137.0, x0=500_000.0, y0=0.0
    )
    assert tx == pytest.approx(expected_x)
    assert ty == pytest.approx(expected_y)

    dc = pyxis.geodetic.DatumCompensate(400.0, 6_378_137.0, 500_000.0, 0.0)
    rx, ry = dc.inverse(tx, ty)
    assert rx == pytest.approx(469_704.6693, abs=1e-9)
    assert ry == pytest.approx(2_821_940.796, abs=1e-9)


def test_datum_compensate_arrays_and_validation():
    x = np.array([[469_704.6693, 469_704.6693]], dtype=np.float64)
    y = np.array([[2_821_940.796, 2_821_940.796]], dtype=np.float64)
    ox, _oy = pyxis.geodetic.datum_compensate(x, y, 400.0, 6_378_137.0, 500_000.0, 0.0, copy=True)
    assert not np.shares_memory(ox, x)
    assert ox[0, 0] == pytest.approx(469_706.56912942487)

    ox2, oy2 = pyxis.geodetic.datum_compensate(x, y, 400.0, 6_378_137.0, 500_000.0, 0.0, copy=False)
    assert np.shares_memory(ox2, x)
    assert np.shares_memory(oy2, y)

    # Non-contiguous slice fails copy=False
    big = np.zeros(10, dtype=np.float64)
    with pytest.raises(ValueError, match="C-contiguous"):
        pyxis.geodetic.datum_compensate(big[::2], big[1::2], 400.0, 6_378_137.0, 500_000.0, 0.0, copy=False)

    # Mismatched shapes fail
    with pytest.raises(ValueError, match="mismatched array shapes"):
        pyxis.geodetic.datum_compensate(np.zeros(2), np.zeros(3), 400.0, 6_378_137.0, 500_000.0, 0.0)
