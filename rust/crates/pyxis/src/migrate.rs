use crate::{GeoFloat, Rotation2D};

/// Converts absolute coordinates `(abs_x, abs_y)` into local coordinates
/// relative to `(origin_x, origin_y)` rotated by `rotation`.
///
/// # Examples
/// ```
/// use float_cmp::assert_approx_eq;
/// let r = pyxis::Rotation2D::from_degrees(150.0_f64);
/// let result = pyxis::migrate::rel_2d(10.0, 20.0, 2.0, -1.0, r);
/// assert_approx_eq!(f64, result.0, -3.5717967697244886, epsilon = 1e-14);
/// assert_approx_eq!(f64, result.1, 22.186533479473212, epsilon = 1e-14);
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

/// Converts local relative coordinates `(rel_x, rel_y)` into absolute
/// coordinates given `(origin_x, origin_y)` and `rotation`.
///
/// # Examples
/// ```
/// use float_cmp::assert_approx_eq;
/// let r = pyxis::Rotation2D::from_degrees(150.0_f64);
/// let result = pyxis::migrate::abs_2d(10.0, 20.0, 2.0, -1.0, r);
/// assert_approx_eq!(f64, result.0, 8.767949192431123, epsilon = 1e-14);
/// assert_approx_eq!(f64, result.1, 21.866025403784437, epsilon = 1e-14);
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

/// Computes the origin `(origin_x, origin_y)` from an absolute point
/// `(abs_x, abs_y)`, its local coordinates `(rel_x, rel_y)`, and `rotation`.
///
/// # Examples
/// ```
/// use float_cmp::assert_approx_eq;
/// let r = pyxis::Rotation2D::from_degrees(150.0_f64);
/// let result = pyxis::migrate::origin_2d(10.0, 20.0, 2.0, -1.0, r);
/// assert_approx_eq!(f64, result.0, 11.232050807568877, epsilon = 1e-14);
/// assert_approx_eq!(f64, result.1, 18.133974596215563, epsilon = 1e-14);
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
