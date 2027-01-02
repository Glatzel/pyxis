"""2D and 3D coordinate space conversions (Cartesian, Polar, Cylindrical, Spherical)."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, overload

from ._core import cartesian_to_polar as _cartesian_to_polar
from ._core import convert_space as _convert_space
from ._core import polar_to_cartesian as _polar_to_cartesian

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

    FloatArray = NDArray[np.float64]


class CoordSpace(StrEnum):
    """Supported 3D coordinate spaces."""

    CARTESIAN = "CARTESIAN"
    CYLINDRICAL = "CYLINDRICAL"
    SPHERICAL = "SPHERICAL"


@overload
def convert_space(
    x: float,
    y: float,
    z: float,
    src: CoordSpace | str,
    dst: CoordSpace | str,
    *,
    copy: bool = True,
) -> tuple[float, float, float]: ...
@overload
def convert_space(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    src: CoordSpace | str,
    dst: CoordSpace | str,
    *,
    copy: bool = True,
) -> tuple[FloatArray, FloatArray, FloatArray]: ...
def convert_space(
    x: float | ArrayLike,
    y: float | ArrayLike,
    z: float | ArrayLike,
    src: CoordSpace | str,
    dst: CoordSpace | str,
    *,
    copy: bool = True,
) -> tuple[float, float, float] | tuple[FloatArray, FloatArray, FloatArray]:
    """Convert 3D coordinates between ``CARTESIAN``, ``CYLINDRICAL``, and ``SPHERICAL``.

    Parameters
    ----------
    x, y, z : float or ArrayLike
        Input 3D coordinate components (angles in radians).
    src, dst : CoordSpace or str
        Source and target coordinate spaces.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float, float] or tuple[NDArray[np.float64], ...]
        Converted 3D coordinates.
    """
    return _convert_space(x, y, z, str(src), str(dst), copy=copy)


@overload
def cartesian_to_polar(x: float, y: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def cartesian_to_polar(x: ArrayLike, y: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def cartesian_to_polar(
    x: float | ArrayLike, y: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert 2D Cartesian ``(x, y)`` coordinates to polar ``(r, theta_rad)``.

    Parameters
    ----------
    x, y : float or ArrayLike
        Input 2D Cartesian coordinates.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(r, theta_rad)`` polar coordinates.
    """
    return _cartesian_to_polar(x, y, copy=copy)


@overload
def polar_to_cartesian(r: float, theta: float, *, copy: bool = True) -> tuple[float, float]: ...
@overload
def polar_to_cartesian(r: ArrayLike, theta: ArrayLike, *, copy: bool = True) -> tuple[FloatArray, FloatArray]: ...
def polar_to_cartesian(
    r: float | ArrayLike, theta: float | ArrayLike, *, copy: bool = True
) -> tuple[float, float] | tuple[FloatArray, FloatArray]:
    """Convert 2D polar ``(r, theta_rad)`` coordinates to Cartesian ``(x, y)``.

    Parameters
    ----------
    r, theta : float or ArrayLike
        Input radius and angle in radians.
    copy : bool, default True
        If ``True``, return newly allocated ``float64`` arrays; if ``False``,
        mutate contiguous writable ``float64`` NumPy arrays in place.

    Returns
    -------
    tuple[float, float] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Converted ``(x, y)`` Cartesian coordinates.
    """
    return _polar_to_cartesian(r, theta, copy=copy)


__all__ = [
    "CoordSpace",
    "cartesian_to_polar",
    "convert_space",
    "polar_to_cartesian",
]
