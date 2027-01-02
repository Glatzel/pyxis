"""Conversions between decimal degrees and degrees-minutes-seconds (DMS)."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from ._core import angle_to_dms as _angle_to_dms
from ._core import dms_to_angle as _dms_to_angle

if TYPE_CHECKING:
    import numpy as np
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
    return _angle_to_dms(angle)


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
    return _dms_to_angle(deg, minutes, sec)


__all__ = [
    "angle_to_dms",
    "dms_to_angle",
]
