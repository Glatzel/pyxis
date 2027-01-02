import numpy as np
import pytest
import pyxis


def test_ellipsoid_presets_and_properties():
    wgs84 = pyxis.geodetic.Ellipsoid.wgs84()
    assert wgs84.semi_major_axis == pytest.approx(6_378_137.0)
    assert wgs84.inverse_flattening == pytest.approx(298.257223563)
    assert wgs84.semi_minor_axis == pytest.approx(6_356_752.314245, abs=1e-6)
    assert wgs84.eccentricity == pytest.approx(0.081819190842622, abs=1e-12)
    assert wgs84.eccentricity2 == pytest.approx(wgs84.eccentricity**2, abs=1e-15)
    assert wgs84.second_eccentricity2 > wgs84.eccentricity2
    assert wgs84.flattening == pytest.approx(1.0 / 298.257223563)

    assert pyxis.geodetic.Ellipsoid.cgcs2000() == pyxis.geodetic.Ellipsoid.grs80()
    assert pyxis.geodetic.Ellipsoid.krasovsky_1940().semi_major_axis == pytest.approx(6_378_245.0)
    assert pyxis.geodetic.Ellipsoid.iag75().semi_major_axis == pytest.approx(6_378_140.0)
    assert pyxis.geodetic.Ellipsoid.wgs72().semi_major_axis == pytest.approx(6_378_135.0)


def test_ellipsoid_constructors_and_radii():
    e = pyxis.geodetic.Ellipsoid.from_semi_axes(6_378_137.0, 6_356_752.314245)
    assert e.eccentricity == pytest.approx(0.081819190842622, abs=1e-6)

    s = pyxis.geodetic.Ellipsoid.sphere(6_371_000.0)
    assert s.eccentricity == 0.0
    assert s.flattening == 0.0

    assert e.prime_vertical_radius(0.0) == pytest.approx(6_378_137.0)
    lats = np.array([0.0, np.pi / 4.0])
    radii = e.meridian_radius(lats)
    assert radii.shape == (2,)
    assert radii[0] < e.semi_major_axis

    with pytest.raises(pyxis.PyxisError):
        pyxis.geodetic.Ellipsoid(0.0, 298.257)
