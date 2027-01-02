import numpy as np
import pytest
import pyxis


def test_transformer_crs_and_always_xy():
    t_latlon = pyxis.proj.Transformer.from_crs("EPSG:4326", "EPSG:3857")
    t_xy = pyxis.proj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    assert t_xy.src_crs == "EPSG:4326"
    assert t_xy.dst_crs == "EPSG:3857"
    assert t_xy.always_xy is True

    x1, y1 = t_latlon.transform(30.0, 120.0)
    x2, y2 = t_xy.transform(120.0, 30.0)
    assert (x1, y1) == (x2, y2)

    lon, lat = t_xy.inverse(x2, y2)
    assert (lon, lat) == pytest.approx((120.0, 30.0), abs=1e-11)


def test_transformer_zero_copy_batch_and_3d():
    t_gk = pyxis.proj.Transformer.from_crs("EPSG:4326", "EPSG:4496", always_xy=True)
    xs = np.array([120.0, 121.0], dtype=np.float64)
    ys = np.array([30.0, 31.0], dtype=np.float64)

    ox, oy = t_gk.transform(xs, ys, copy=False)
    assert np.shares_memory(ox, xs)
    assert np.shares_memory(oy, ys)
    assert ox[0] == pytest.approx(19_955_590.73888901, abs=1e-6)
    assert oy[0] == pytest.approx(3_416_780.562127255, abs=1e-6)

    # Aliasing guard on copy=False
    a = np.array([120.0, 121.0], dtype=np.float64)
    with pytest.raises(ValueError, match="alias"):
        t_gk.transform(a, a, copy=False)

    # 3D ECEF
    t_ecef = pyxis.proj.Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
    x, y, z = t_ecef.transform(120.0, 30.0, 10.0)
    assert (x, y, z) == pytest.approx((-2_764_132.649773435, 4_787_618.188267582, 3_170_378.735383637), abs=1e-6)


def test_pipeline_and_registry():
    pipe = pyxis.proj.Pipeline.from_proj_str(
        "+proj=pipeline +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 "
        "+step +proj=cart +inv +ellps=WGS84 +step +proj=pop +v_3"
    )
    assert len(pipe) == 4
    lon, lat, h = pipe.transform(np.radians(120.0), np.radians(30.0), 50.0)
    assert (lon, lat, h) == pytest.approx((np.radians(120.0), np.radians(30.0), 50.0), abs=1e-11)

    assert "tmerc" in pyxis.proj.supported_operations()
    assert "WGS84" in pyxis.proj.supported_ellipsoids()
    assert "us-ft" in pyxis.proj.supported_units()
    assert "greenwich" in pyxis.proj.supported_prime_meridians()

    with pytest.raises(pyxis.ProjError):
        pyxis.proj.Transformer.from_crs("EPSG:9999999", "EPSG:4326")
