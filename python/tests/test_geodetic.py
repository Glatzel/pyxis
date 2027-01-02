import numpy as np
import pytest
import pyxis


def test_geodetic_ecef_scalar_and_roundtrip():
    x, y, z = pyxis.geodetic.geodetic_to_ecef(48.8566, 2.3522, 35.0)
    assert x == pytest.approx(4_192_979.6198897623, abs=1e-9)
    assert y == pytest.approx(4_799_159.563725418, abs=1e-9)
    assert z == pytest.approx(260_022.66015989496, abs=1e-9)

    lon, lat, h = pyxis.geodetic.ecef_to_geodetic(x, y, z)
    assert lon == pytest.approx(48.8566, abs=1e-12)
    assert lat == pytest.approx(2.3522, abs=1e-12)
    assert h == pytest.approx(35.0, abs=1e-9)


def test_geodetic_ecef_arrays_and_errors():
    lons = np.array([120.0, 48.8566], dtype=np.float64)
    lats = np.array([30.0, 2.3522], dtype=np.float64)
    hs = np.array([10.0, 35.0], dtype=np.float64)

    x, y, z = pyxis.geodetic.geodetic_to_ecef(lons, lats, hs, copy=False)
    assert np.shares_memory(x, lons)
    rlon, rlat, rh = pyxis.geodetic.ecef_to_geodetic(x, y, z)
    np.testing.assert_allclose(rlon, [120.0, 48.8566], atol=1e-12)
    np.testing.assert_allclose(rlat, [30.0, 2.3522], atol=1e-12)
    np.testing.assert_allclose(rh, [10.0, 35.0], atol=1e-9)

    with pytest.raises(pyxis.PyxisError):
        pyxis.geodetic.ecef_to_geodetic(4_000_000.0, 4_000_000.0, 4_000_000.0, threshold=1e-30, max_iter=1)
