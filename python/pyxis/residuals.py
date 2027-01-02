"""Least-squares 3D Helmert transformation parameter fitting (requires ``scipy``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    FloatArray = NDArray[np.float64]


def _least_squares():
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        msg = "scipy is required for pyxis.residuals (install with `pip install pyxis[fit]`)"
        raise ImportError(msg) from exc
    return least_squares


def _residuals(
    tx: float,
    ty: float,
    tz: float,
    rx: float,
    ry: float,
    rz: float,
    s: float,
    source_points: FloatArray,
    target_points: FloatArray,
) -> FloatArray:
    rot = np.array([[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]], dtype=np.float64)
    transformed = (1.0 + s) * (source_points @ rot.T) + np.array([tx, ty, tz], dtype=np.float64)
    return (transformed - target_points).ravel()


def fit_helmert3(
    source_points: ArrayLike,
    target_points: ArrayLike,
    initial_guess: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> FloatArray:
    """Fit 3-parameter translation ``(tx, ty, tz)`` between 3D point sets."""
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)
    ls = _least_squares()
    res = ls(lambda p: _residuals(p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0, src, dst), initial_guess)
    return np.asarray(res.x, dtype=np.float64)


def fit_helmert6(
    source_points: ArrayLike,
    target_points: ArrayLike,
    initial_guess: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> FloatArray:
    """Fit 6-parameter rigid transform ``(tx, ty, tz, rx, ry, rz)`` between 3D point sets."""
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)
    ls = _least_squares()
    res = ls(lambda p: _residuals(p[0], p[1], p[2], p[3], p[4], p[5], 0.0, src, dst), initial_guess)
    return np.asarray(res.x, dtype=np.float64)


def fit_helmert7(
    source_points: ArrayLike,
    target_points: ArrayLike,
    initial_guess: tuple[float, float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> FloatArray:
    """Fit 7-parameter Helmert transform ``(tx, ty, tz, rx, ry, rz, s)`` between 3D point sets."""
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)
    ls = _least_squares()
    res = ls(lambda p: _residuals(p[0], p[1], p[2], p[3], p[4], p[5], p[6], src, dst), initial_guess)
    return np.asarray(res.x, dtype=np.float64)


__all__ = [
    "fit_helmert3",
    "fit_helmert6",
    "fit_helmert7",
]
