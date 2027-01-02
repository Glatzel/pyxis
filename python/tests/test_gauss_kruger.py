import numpy as np
import pytest
import pyxis


def test_gauss_kruger_scalar_and_factors():
    gk = pyxis.geodetic.GaussKruger(pyxis.geodetic.Ellipsoid.grs80(), 118.5, 500_000.0, 0.0)
    e, n = gk.forward(118.19868034481004, 25.502591181714727)
    assert e == pytest.approx(469_706.56912942487, abs=1e-8)
    assert n == pytest.approx(2_821_763.831232311, abs=1e-8)

    lon, lat = gk.inverse(e, n)
    assert lon == pytest.approx(118.19868034481004, abs=1e-11)
    assert lat == pytest.approx(25.502591181714727, abs=1e-11)

    res = gk.forward_with_factors(118.5, 30.0)
    assert res.easting == pytest.approx(500_000.0, abs=1e-9)
    assert res.convergence == pytest.approx(0.0, abs=1e-12)
    assert res.scale == pytest.approx(1.0, abs=1e-12)


def test_gauss_kruger_zones_and_arrays():
    assert pyxis.geodetic.zone_from_lon_3deg(117.0) == 39
    assert pyxis.geodetic.zone_from_lon_6deg(117.0) == 20

    gk3 = pyxis.geodetic.GaussKruger.zone_3deg(pyxis.geodetic.Ellipsoid.cgcs2000(), 39)
    assert gk3.central_meridian_deg == pytest.approx(117.0)

    gk6 = pyxis.geodetic.GaussKruger.zone_6deg(pyxis.geodetic.Ellipsoid.cgcs2000(), 20, with_zone_prefix=True)
    assert gk6.false_easting == pytest.approx(20_500_000.0)

    lons = np.array([[117.0, 117.5], [116.5, 118.0]], dtype=np.float64)
    lats = np.array([[30.0, 31.0], [29.0, 32.0]], dtype=np.float64)
    e, n = gk3.forward(lons, lats, copy=True)
    assert e.shape == (2, 2)
    assert lons[0, 0] == 117.0

    e_mut = lons.copy()
    n_mut = lats.copy()
    e_out, n_out = gk3.forward(e_mut, n_mut, copy=False)
    assert np.shares_memory(e_out, e_mut)
    assert np.shares_memory(n_out, n_mut)
    np.testing.assert_allclose(e_out, e)
    np.testing.assert_allclose(n_out, n)
