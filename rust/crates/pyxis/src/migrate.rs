//! Converts 2D coordinates between absolute and rotated local frames ([`rel_2d`], [`abs_2d`], [`origin_2d`]).
//!
//! # Examples
//!
//! ```
//! use pyxis::{Rotation2D, migrate};
//!
//! let r = Rotation2D::from_degrees(90.0_f64);
//! let rel = migrate::rel_2d(10.0, 20.0, 10.0, 25.0, r);
//! assert!((rel.0 - 5.0).abs() < 1e-14);
//! assert!(rel.1.abs() < 1e-14);
//! ```

use crate::{GeoFloat, Rotation2D};

/// Converts absolute coordinates `(abs_x, abs_y)` into local coordinates relative to `(origin_x, origin_y)`.
///
/// # Arguments
///
/// * `origin_x` - Origin X coordinate in the absolute frame.
/// * `origin_y` - Origin Y coordinate in the absolute frame.
/// * `abs_x` - Target X coordinate in the absolute frame.
/// * `abs_y` - Target Y coordinate in the absolute frame.
/// * `rotation` - Orientation of the local frame relative to the absolute frame.
///
/// # Returns
///
/// A tuple `(rel_x, rel_y)` in the local frame.
///
/// # See also
///
/// * [`abs_2d`], [`origin_2d`]
///
/// # Examples
///
/// ```
/// use pyxis::{Rotation2D, migrate::rel_2d};
///
/// let r = Rotation2D::from_degrees(150.0_f64);
/// let (rx, ry) = rel_2d(10.0, 20.0, 2.0, -1.0, r);
/// assert!((rx + 3.5717967697244886).abs() < 1e-14);
/// assert!((ry - 22.186533479473212).abs() < 1e-14);
/// ```
pub fn rel_2d<T: GeoFloat>(
    origin_x: T,
    origin_y: T,
    abs_x: T,
    abs_y: T,
    rotation: Rotation2D<T>,
) -> (T, T) {
    rotation.rotate_inverse(abs_x - origin_x, abs_y - origin_y)
}

/// Converts local relative coordinates `(rel_x, rel_y)` into absolute coordinates.
///
/// # Arguments
///
/// * `origin_x` - Origin X coordinate in the absolute frame.
/// * `origin_y` - Origin Y coordinate in the absolute frame.
/// * `rel_x` - X coordinate in the local frame.
/// * `rel_y` - Y coordinate in the local frame.
/// * `rotation` - Orientation of the local frame relative to the absolute frame.
///
/// # Returns
///
/// A tuple `(abs_x, abs_y)` in the absolute frame.
///
/// # See also
///
/// * [`rel_2d`], [`origin_2d`]
///
/// # Examples
///
/// ```
/// use pyxis::{Rotation2D, migrate::abs_2d};
///
/// let r = Rotation2D::from_degrees(150.0_f64);
/// let (ax, ay) = abs_2d(10.0, 20.0, 2.0, -1.0, r);
/// assert!((ax - 8.767949192431123).abs() < 1e-14);
/// assert!((ay - 21.866025403784437).abs() < 1e-14);
/// ```
pub fn abs_2d<T: GeoFloat>(
    origin_x: T,
    origin_y: T,
    rel_x: T,
    rel_y: T,
    rotation: Rotation2D<T>,
) -> (T, T) {
    let (dx, dy) = rotation.rotate(rel_x, rel_y);
    (dx + origin_x, dy + origin_y)
}

/// Computes the frame origin `(origin_x, origin_y)` from an absolute point and its local coordinates.
///
/// # Arguments
///
/// * `abs_x` - Point X coordinate in the absolute frame.
/// * `abs_y` - Point Y coordinate in the absolute frame.
/// * `rel_x` - Point X coordinate in the local frame.
/// * `rel_y` - Point Y coordinate in the local frame.
/// * `rotation` - Orientation of the local frame relative to the absolute frame.
///
/// # Returns
///
/// A tuple `(origin_x, origin_y)` in the absolute frame.
///
/// # See also
///
/// * [`rel_2d`], [`abs_2d`]
///
/// # Examples
///
/// ```
/// use pyxis::{Rotation2D, migrate::origin_2d};
///
/// let r = Rotation2D::from_degrees(150.0_f64);
/// let (ox, oy) = origin_2d(10.0, 20.0, 2.0, -1.0, r);
/// assert!((ox - 11.232050807568877).abs() < 1e-14);
/// assert!((oy - 18.133974596215563).abs() < 1e-14);
/// ```
pub fn origin_2d<T: GeoFloat>(
    abs_x: T,
    abs_y: T,
    rel_x: T,
    rel_y: T,
    rotation: Rotation2D<T>,
) -> (T, T) {
    let (dx, dy) = rotation.rotate(rel_x, rel_y);
    (abs_x - dx, abs_y - dy)
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn test_migrate_2d_roundtrip(
            ox in -1e4_f64..1e4,
            oy in -1e4_f64..1e4,
            ax in -1e4_f64..1e4,
            ay in -1e4_f64..1e4,
            angle in -10.0_f64..10.0,
        ) {
            let r = Rotation2D::from_radians(angle);
            let (rx, ry) = rel_2d(ox, oy, ax, ay, r);
            let (back_ax, back_ay) = abs_2d(ox, oy, rx, ry, r);
            assert_approx_eq!(f64, back_ax, ax, epsilon = 1e-9);
            assert_approx_eq!(f64, back_ay, ay, epsilon = 1e-9);

            let (back_ox, back_oy) = origin_2d(ax, ay, rx, ry, r);
            assert_approx_eq!(f64, back_ox, ox, epsilon = 1e-9);
            assert_approx_eq!(f64, back_oy, oy, epsilon = 1e-9);
        }
    }
}
