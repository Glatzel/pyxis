"""Conversions between decimal degrees and degrees-minutes-seconds (DMS)."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    FloatArray = NDArray[np.float64]


@overload
def angle_to_dms(angle: float) -> tuple[float, float, float]: ...
@overload
def angle_to_dms(angle: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]: ...
def angle_to_dms(
    angle: float | ArrayLike,
) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]:
    """Convert decimal degrees into ``(degrees, minutes, seconds)``.

    Parameters
    ----------
    angle : float or ArrayLike
        Angle in decimal degrees.

    Returns
    -------
    tuple[float, float, float] or tuple[NDArray[np.float64], ...]
        Signed ``(deg, min, sec)`` components.
    """
    deg = np.trunc(angle)
    minutes = np.trunc((angle - deg) * 60.0)
    sec = (angle - deg - minutes / 60.0) * 3600.0
    if np.ndim(angle) == 0:
        return float(deg), float(minutes), float(sec)
    return (
        np.asarray(deg, dtype=np.float64),
        np.asarray(minutes, dtype=np.float64),
        np.asarray(sec, dtype=np.float64),
    )


@overload
def dms_to_angle(deg: float, minutes: float, sec: float) -> float: ...
@overload
def dms_to_angle(deg: ArrayLike, minutes: ArrayLike, sec: ArrayLike) -> FloatArray: ...
def dms_to_angle(
    deg: float | ArrayLike,
    minutes: float | ArrayLike,
    sec: float | ArrayLike,
) -> float | FloatArray:
    """Convert ``(degrees, minutes, seconds)`` into decimal degrees.

    Parameters
    ----------
    deg, minutes, sec : float or ArrayLike
        Degree, minute, and second components.

    Returns
    -------
    float or NDArray[np.float64]
        Angle in decimal degrees.
    """
    out = (
        np.asarray(deg, dtype=np.float64)
        + np.asarray(minutes, dtype=np.float64) / 60.0
        + np.asarray(sec, dtype=np.float64) / 3600.0
    )
    if np.ndim(deg) == 0 and np.ndim(minutes) == 0 and np.ndim(sec) == 0:
        return float(out)
    return out


__all__ = [
    "angle_to_dms",
    "dms_to_angle",
]
