"""Chinese coordinate obfuscation conversions (WGS84, GCJ02, BD09)."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, overload

from ._core import bd09_to_gcj02 as _bd09_to_gcj02
from ._core import bd09_to_wgs84 as _bd09_to_wgs84
from ._core import convert_crypto as _convert_crypto
from ._core import gcj02_to_bd09 as _gcj02_to_bd09
from ._core import gcj02_to_wgs84 as _gcj02_to_wgs84
from ._core import (
    haversine_distance,
    is_in_china,
)
from ._core import wgs84_to_bd09 as _wgs84_to_bd09
from ._core import wgs84_to_gcj02 as _wgs84_to_gcj02

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

    FloatArray = NDArray[np.float64]


class CryptoSpace(StrEnum):
    """Supported Chinese coordinate obfuscation spaces."""

    WGS84 = "WGS84"
    GCJ02 = "GCJ02"
    BD09 = "BD09"


@overload
def convert_crypto(
    lon: float,
    lat: float,
    src: CryptoSpace | str,
    dst: CryptoSpace | str,
    *,
    exact: bool = False,
    copy: bool = True,
) -> tuple[float, float]: ...
@overload
def convert_crypto(
    lon: ArrayLike,
    lat: ArrayLike,
    src: CryptoSpace | str,
    dst: CryptoSpace | str,
    *,
    exact: bool = False,
    copy: bool = True,
) -> tuple[FloatArray, FloatArray]: ...
def convert_crypto(
    lon: float | ArrayLike,
    lat: float | ArrayLike,
    src: CryptoSpace | str,
    dst: CryptoSpace | str,
    *,
    exact: bool = False,
    copy: bool = True,
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert coordinates between ``WGS84``, ``GCJ02``, and ``BD09``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    src, dst : CryptoSpace or str
        Source and target coordinate spaces.
    exact : bool, default False
        Use iterative inversion (~1e-13 deg precision) for reverse directions.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.

    Raises
    ------
    PyxisError
        If ``src`` or ``dst`` is unknown or ``src == dst``.
    """
    return _convert_crypto(lon, lat, str(src), str(dst), exact=exact, copy=copy)


@overload
def wgs84_to_gcj02(lon: float, lat: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def wgs84_to_gcj02(lon: ArrayLike, lat: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def wgs84_to_gcj02(
    lon: float | ArrayLike, lat: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert ``WGS84`` ``(lon, lat)`` coordinates in degrees to ``GCJ02``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.
    """
    return _wgs84_to_gcj02(lon, lat, copy=copy)


@overload
def gcj02_to_wgs84(lon: float, lat: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def gcj02_to_wgs84(lon: ArrayLike, lat: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def gcj02_to_wgs84(
    lon: float | ArrayLike, lat: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert ``GCJ02`` ``(lon, lat)`` coordinates in degrees to ``WGS84``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.
    """
    return _gcj02_to_wgs84(lon, lat, copy=copy)


@overload
def gcj02_to_bd09(lon: float, lat: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def gcj02_to_bd09(lon: ArrayLike, lat: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def gcj02_to_bd09(
    lon: float | ArrayLike, lat: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert ``GCJ02`` ``(lon, lat)`` coordinates in degrees to ``BD09``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.
    """
    return _gcj02_to_bd09(lon, lat, copy=copy)


@overload
def bd09_to_gcj02(lon: float, lat: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def bd09_to_gcj02(lon: ArrayLike, lat: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def bd09_to_gcj02(
    lon: float | ArrayLike, lat: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert ``BD09`` ``(lon, lat)`` coordinates in degrees to ``GCJ02``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.
    """
    return _bd09_to_gcj02(lon, lat, copy=copy)


@overload
def wgs84_to_bd09(lon: float, lat: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def wgs84_to_bd09(lon: ArrayLike, lat: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def wgs84_to_bd09(
    lon: float | ArrayLike, lat: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert ``WGS84`` ``(lon, lat)`` coordinates in degrees to ``BD09``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.
    """
    return _wgs84_to_bd09(lon, lat, copy=copy)


@overload
def bd09_to_wgs84(lon: float, lat: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def bd09_to_wgs84(lon: ArrayLike, lat: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def bd09_to_wgs84(
    lon: float | ArrayLike, lat: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert ``BD09`` ``(lon, lat)`` coordinates in degrees to ``WGS84``.

    Parameters
    ----------
    lon, lat : float or ArrayLike
        Input longitude and latitude in degrees.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(lon, lat)`` coordinates in degrees.
    """
    return _bd09_to_wgs84(lon, lat, copy=copy)


__all__ = [
    "CryptoSpace",
    "bd09_to_gcj02",
    "bd09_to_wgs84",
    "convert_crypto",
    "gcj02_to_bd09",
    "gcj02_to_wgs84",
    "haversine_distance",
    "is_in_china",
    "wgs84_to_bd09",
    "wgs84_to_gcj02",
]
