import numpy as np
import pytest
import pyxis
from pyxis.crypto import CryptoSpace


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        (CryptoSpace.WGS84, CryptoSpace.GCJ02),
        (CryptoSpace.GCJ02, CryptoSpace.BD09),
        (CryptoSpace.WGS84, CryptoSpace.BD09),
    ],
)
def test_crypto_roundtrip_and_arrays(src, dst):
    lon, lat = 120.0, 30.0
    enc_lon, enc_lat = pyxis.crypto.convert_crypto(lon, lat, src, dst)
    rec_lon, rec_lat = pyxis.crypto.convert_crypto(enc_lon, enc_lat, dst, src, exact=True)
    assert rec_lon == pytest.approx(lon, abs=1e-12)
    assert rec_lat == pytest.approx(lat, abs=1e-12)

    arr_lon = np.array([120.0, 121.0], dtype=np.float64)
    arr_lat = np.array([30.0, 31.0], dtype=np.float64)
    out_lon, out_lat = pyxis.crypto.convert_crypto(arr_lon, arr_lat, src, dst, copy=False)
    assert np.shares_memory(out_lon, arr_lon)
    assert np.shares_memory(out_lat, arr_lat)
    assert out_lon[0] == pytest.approx(enc_lon)
    assert out_lat[0] == pytest.approx(enc_lat)


def test_crypto_helpers_and_errors():
    assert pyxis.crypto.wgs84_to_gcj02(120.0, 30.0) == pyxis.crypto.convert_crypto(120.0, 30.0, "WGS84", "GCJ02")
    assert pyxis.crypto.gcj02_to_wgs84(120.0, 30.0) == pyxis.crypto.convert_crypto(120.0, 30.0, "GCJ02", "WGS84")
    assert pyxis.crypto.gcj02_to_bd09(120.0, 30.0) == pyxis.crypto.convert_crypto(120.0, 30.0, "GCJ02", "BD09")
    assert pyxis.crypto.bd09_to_gcj02(120.0, 30.0) == pyxis.crypto.convert_crypto(120.0, 30.0, "BD09", "GCJ02")
    assert pyxis.crypto.wgs84_to_bd09(120.0, 30.0) == pyxis.crypto.convert_crypto(120.0, 30.0, "WGS84", "BD09")
    assert pyxis.crypto.bd09_to_wgs84(120.0, 30.0) == pyxis.crypto.convert_crypto(120.0, 30.0, "BD09", "WGS84")

    assert pyxis.crypto.is_in_china(120.0, 30.0) is True
    assert pyxis.crypto.is_in_china(0.0, 0.0) is False
    assert pyxis.crypto.haversine_distance(0.0, 0.0, 180.0, 0.0) == pytest.approx(np.pi * 6_378_137.0, abs=1e-6)

    with pytest.raises(pyxis.PyxisError):
        pyxis.crypto.convert_crypto(120.0, 30.0, "WGS84", "WGS84")
    with pytest.raises(pyxis.PyxisError):
        pyxis.crypto.convert_crypto(120.0, 30.0, "INVALID", "GCJ02")
