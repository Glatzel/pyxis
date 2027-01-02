import numpy as np
import pytest
import pyxis


def test_fit_helmert():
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
    r3 = pyxis.residuals.fit_helmert3(src, src + np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(r3.params, [1.0, -2.0, 3.0], atol=1e-9)
    assert r3.residuals.shape == src.shape
    assert r3.rmse < 1e-12
    assert r3.max_residual < 1e-12
    assert r3.evaluations >= 1

    r6 = pyxis.residuals.fit_helmert6(src, src + np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(r6.params[:3], [1.0, -2.0, 3.0], atol=1e-9)
    assert r6.rmse < 1e-12

    r7 = pyxis.residuals.fit_helmert7(src, 1.001 * src + np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(r7.params[:3], [1.0, -2.0, 3.0], atol=1e-9)
    assert r7.params[6] == pytest.approx(0.001, abs=1e-9)
    assert r7.rmse < 1e-12


def test_fit_helmert_exact_and_coordinate_frame():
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
    rx, ry, rz = np.radians(10.0), np.radians(-5.0), np.radians(15.0)
    # CoordinateFrame flips rotation signs
    srx, sry, srz = -rx, -ry, -rz
    sx, cx = np.sin(srx), np.cos(srx)
    sy, cy = np.sin(sry), np.cos(sry)
    sz, cz = np.sin(srz), np.cos(srz)
    rot = np.array(
        [
            [cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz],
            [-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz],
            [sy, -sx * cy, cx * cy],
        ],
        dtype=np.float64,
    )
    tr = np.array([10.0, -20.0, 30.0])
    scale = 0.002
    dst = (1.0 + scale) * (src @ rot.T) + tr

    res = pyxis.residuals.fit_helmert7(
        src,
        dst,
        convention=pyxis.residuals.HelmertConvention.COORDINATE_FRAME,
        exact=True,
    )
    np.testing.assert_allclose(res.params, [10.0, -20.0, 30.0, rx, ry, rz, scale], atol=1e-8)
    assert res.rmse < 1e-9


def test_fit_helmert_errors_and_ecef():
    base = np.array([-2_764_000.0, 4_787_000.0, 3_170_000.0])
    src = base + np.array(
        [
            [0.0, 0.0, 0.0],
            [10_000.0, 0.0, 0.0],
            [0.0, 10_000.0, 0.0],
            [0.0, 0.0, 10_000.0],
            [5_000.0, 7_000.0, -3_000.0],
        ],
        dtype=np.float64,
    )
    dst = 1.000002 * src + np.array([25.0, -12.0, 8.5])
    res = pyxis.residuals.fit_helmert7(src, dst, exact=True, center_points=True)
    np.testing.assert_allclose(res.params[:3], [25.0, -12.0, 8.5], atol=1e-4)
    assert res.params[6] == pytest.approx(2e-6, abs=1e-10)

    with pytest.raises(pyxis.residuals.FitError):
        pyxis.residuals.fit_helmert3(src, src[:3])

    with pytest.raises(pyxis.residuals.FitError):
        pyxis.residuals.fit_helmert7(src[:2], src[:2])

    bad = src.copy()
    bad[0, 0] = np.nan
    with pytest.raises(pyxis.residuals.FitError):
        pyxis.residuals.fit_helmert3(bad, src)
