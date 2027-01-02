"""Least-squares 3D Helmert transformation fitting (backed by ``pyxis-fit``)."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from ._core import FitError, HelmertFitResult
from ._core import fit_helmert3 as _fit_helmert3
from ._core import fit_helmert6 as _fit_helmert6
from ._core import fit_helmert7 as _fit_helmert7

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike


class HelmertConvention(StrEnum):
    """Rotation sign convention for 3D Helmert transformations."""

    POSITION_VECTOR = "position_vector"
    COORDINATE_FRAME = "coordinate_frame"


def fit_helmert3(
    source_points: ArrayLike,
    target_points: ArrayLike,
    initial_guess: Sequence[float] | ArrayLike | None = None,
    *,
    convention: HelmertConvention | str = HelmertConvention.POSITION_VECTOR,
    exact: bool = False,
    ftol: float = 1e-12,
    xtol: float = 1e-12,
    gtol: float = 1e-12,
    max_iterations: int | None = None,
    center_points: bool = True,
) -> HelmertFitResult:
    """Fit 3-parameter translation ``(tx, ty, tz)`` between 3D point sets.

    Parameters
    ----------
    source_points, target_points : ArrayLike
        Matching 3D point arrays of shape ``(N, 3)``.
    initial_guess : Sequence[float] or ArrayLike or None, optional
        Initial parameter guess ``(tx, ty, tz)``; defaults to zeros.
    convention : HelmertConvention or str, default HelmertConvention.POSITION_VECTOR
        Rotation sign convention (EPSG 9606 ``position_vector`` or EPSG 9607 ``coordinate_frame``).
    exact : bool, default False
        Use exact ``SO(3)`` rotation matrix instead of small-angle linearization.
    ftol, xtol, gtol : float, default 1e-12
        Relative cost, step, and scaled gradient convergence tolerances.
    max_iterations : int or None, optional
        Maximum number of outer Levenberg-Marquardt iterations.
    center_points : bool, default True
        Shift source points by their centroid during optimization for ECEF conditioning.

    Returns
    -------
    HelmertFitResult
        Fitted parameters together with residuals and convergence diagnostics.
    """
    return _fit_helmert3(
        source_points,
        target_points,
        initial_guess,
        convention=str(convention),
        exact=exact,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_iterations=max_iterations,
        center_points=center_points,
    )


def fit_helmert6(
    source_points: ArrayLike,
    target_points: ArrayLike,
    initial_guess: Sequence[float] | ArrayLike | None = None,
    *,
    convention: HelmertConvention | str = HelmertConvention.POSITION_VECTOR,
    exact: bool = False,
    ftol: float = 1e-12,
    xtol: float = 1e-12,
    gtol: float = 1e-12,
    max_iterations: int | None = None,
    center_points: bool = True,
) -> HelmertFitResult:
    """Fit 6-parameter rigid transform ``(tx, ty, tz, rx, ry, rz)`` between 3D point sets.

    Parameters
    ----------
    source_points, target_points : ArrayLike
        Matching 3D point arrays of shape ``(N, 3)``.
    initial_guess : Sequence[float] or ArrayLike or None, optional
        Initial parameter guess ``(tx, ty, tz, rx, ry, rz)`` with rotations in radians; defaults to zeros.
    convention : HelmertConvention or str, default HelmertConvention.POSITION_VECTOR
        Rotation sign convention (EPSG 9606 ``position_vector`` or EPSG 9607 ``coordinate_frame``).
    exact : bool, default False
        Use exact ``SO(3)`` rotation matrix instead of small-angle linearization.
    ftol, xtol, gtol : float, default 1e-12
        Relative cost, step, and scaled gradient convergence tolerances.
    max_iterations : int or None, optional
        Maximum number of outer Levenberg-Marquardt iterations.
    center_points : bool, default True
        Shift source points by their centroid during optimization for ECEF conditioning.

    Returns
    -------
    HelmertFitResult
        Fitted parameters together with residuals and convergence diagnostics.
    """
    return _fit_helmert6(
        source_points,
        target_points,
        initial_guess,
        convention=str(convention),
        exact=exact,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_iterations=max_iterations,
        center_points=center_points,
    )


def fit_helmert7(
    source_points: ArrayLike,
    target_points: ArrayLike,
    initial_guess: Sequence[float] | ArrayLike | None = None,
    *,
    convention: HelmertConvention | str = HelmertConvention.POSITION_VECTOR,
    exact: bool = False,
    ftol: float = 1e-12,
    xtol: float = 1e-12,
    gtol: float = 1e-12,
    max_iterations: int | None = None,
    center_points: bool = True,
) -> HelmertFitResult:
    """Fit 7-parameter Helmert transform ``(tx, ty, tz, rx, ry, rz, scale)`` between 3D point sets.

    Parameters
    ----------
    source_points, target_points : ArrayLike
        Matching 3D point arrays of shape ``(N, 3)``.
    initial_guess : Sequence[float] or ArrayLike or None, optional
        Initial parameter guess ``(tx, ty, tz, rx, ry, rz, scale)`` with rotations in radians; defaults to zeros.
    convention : HelmertConvention or str, default HelmertConvention.POSITION_VECTOR
        Rotation sign convention (EPSG 9606 ``position_vector`` or EPSG 9607 ``coordinate_frame``).
    exact : bool, default False
        Use exact ``SO(3)`` rotation matrix instead of small-angle linearization.
    ftol, xtol, gtol : float, default 1e-12
        Relative cost, step, and scaled gradient convergence tolerances.
    max_iterations : int or None, optional
        Maximum number of outer Levenberg-Marquardt iterations.
    center_points : bool, default True
        Shift source points by their centroid during optimization for ECEF conditioning.

    Returns
    -------
    HelmertFitResult
        Fitted parameters together with residuals and convergence diagnostics.
    """
    return _fit_helmert7(
        source_points,
        target_points,
        initial_guess,
        convention=str(convention),
        exact=exact,
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_iterations=max_iterations,
        center_points=center_points,
    )


__all__ = [
    "FitError",
    "HelmertConvention",
    "HelmertFitResult",
    "fit_helmert3",
    "fit_helmert6",
    "fit_helmert7",
]
