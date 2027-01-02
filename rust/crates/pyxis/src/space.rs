use crate::GeoFloat;

/// Converts polar coordinates `(r, theta)` to Cartesian coordinates `(x, y)`.
///
/// # Arguments
/// - `r`: The radial distance.
/// - `theta`: The azimuthal angle (in radians).
///
/// # Returns
/// A tuple `(x, y)` representing the Cartesian coordinates.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (x, y) = pyxis::polar_to_cartesian(3.605551275463989, 1.2315037123408519);
/// assert_approx_eq!(f64, x, 1.2, epsilon = 1e-15);
/// assert_approx_eq!(f64, y, 3.4, epsilon = 1e-15);
/// ```
pub fn polar_to_cartesian<T: GeoFloat>(r: T, theta: T) -> (T, T) {
    let (sin_t, cos_t) = theta.sin_cos();
    (r * cos_t, r * sin_t)
}

/// Converts Cartesian coordinates `(x, y)` to polar coordinates `(r, theta)`.
///
/// # Arguments
/// - `x`: The x-coordinate in Cartesian space.
/// - `y`: The y-coordinate in Cartesian space.
///
/// # Returns
/// A tuple `(r, theta)` representing the polar coordinates (`theta` in radians).
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (r, theta) = pyxis::cartesian_to_polar(1.2, 3.4);
/// assert_approx_eq!(f64, r, 3.605551275463989, epsilon = 1e-15);
/// assert_approx_eq!(f64, theta, 1.2315037123408519, epsilon = 1e-15);
/// ```
pub fn cartesian_to_polar<T: GeoFloat>(x: T, y: T) -> (T, T) { (x.hypot(y), y.atan2(x)) }

/// Converts Cartesian coordinates `(x, y, z)` to cylindrical coordinates
/// `(r, u, z)`.
///
/// # Arguments
/// - `x`: The x-coordinate in Cartesian space.
/// - `y`: The y-coordinate in Cartesian space.
/// - `z`: The z-coordinate in Cartesian space.
///
/// # Returns
/// A tuple `(r, u, z)` representing the cylindrical coordinates:
/// - `r`: The radial distance from the z-axis in the x-y plane.
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `z`: The same z-coordinate as input.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (r, u, z) = pyxis::cartesian_to_cylindrical(1.2, 3.4, -5.6);
/// assert_approx_eq!(f64, r, 3.605551275463989, epsilon = 1e-15);
/// assert_approx_eq!(f64, u, 1.2315037123408519, epsilon = 1e-15);
/// assert_approx_eq!(f64, z, -5.6, epsilon = 1e-15);
/// ```
pub fn cartesian_to_cylindrical<T: GeoFloat>(x: T, y: T, z: T) -> (T, T, T) {
    (x.hypot(y), y.atan2(x), z)
}

/// Converts Cartesian coordinates `(x, y, z)` to spherical coordinates
/// `(u, v, r)`.
///
/// # Arguments
/// - `x`: The x-coordinate in Cartesian space.
/// - `y`: The y-coordinate in Cartesian space.
/// - `z`: The z-coordinate in Cartesian space.
///
/// # Returns
/// A tuple `(u, v, r)` representing the spherical coordinates:
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `v`: The polar angle from the +z-axis (in radians).
/// - `r`: The radial distance from the origin.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (u, v, r) = pyxis::cartesian_to_spherical(1.2, 3.4, -5.6);
/// assert_approx_eq!(f64, u, 1.2315037123408519, epsilon = 1e-15);
/// assert_approx_eq!(f64, v, 2.5695540653144073, epsilon = 1e-15);
/// assert_approx_eq!(f64, r, 6.660330322138685, epsilon = 1e-15);
/// ```
pub fn cartesian_to_spherical<T: GeoFloat>(x: T, y: T, z: T) -> (T, T, T) {
    let rho = x.hypot(y);
    let r = rho.hypot(z);
    (y.atan2(x), rho.atan2(z), r)
}

/// Converts cylindrical coordinates `(r, u, z)` to Cartesian coordinates
/// `(x, y, z)`.
///
/// # Arguments
/// - `r`: The radial distance from the z-axis in the x-y plane.
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `z`: The z-coordinate.
///
/// # Returns
/// A tuple `(x, y, z)` representing the Cartesian coordinates.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (x, y, z) =
///     pyxis::cylindrical_to_cartesian(3.605551275463989, 1.2315037123408519, -5.6);
/// assert_approx_eq!(f64, x, 1.2, epsilon = 1e-15);
/// assert_approx_eq!(f64, y, 3.4, epsilon = 1e-15);
/// assert_approx_eq!(f64, z, -5.6, epsilon = 1e-15);
/// ```
pub fn cylindrical_to_cartesian<T: GeoFloat>(r: T, u: T, z: T) -> (T, T, T) {
    let (sin_u, cos_u) = u.sin_cos();
    (r * cos_u, r * sin_u, z)
}

/// Converts cylindrical coordinates `(r, u, z)` to spherical coordinates
/// `(u, v, r)`.
///
/// # Arguments
/// - `r`: The radial distance in the x-y plane.
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `z`: The z-coordinate.
///
/// # Returns
/// A tuple `(u, v, r)` representing the spherical coordinates:
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `v`: The polar angle from the +z-axis (in radians).
/// - `r`: The 3D radial distance from the origin.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (u, v, r) =
///     pyxis::cylindrical_to_spherical(3.605551275463989, 1.2315037123408519, -5.6);
/// assert_approx_eq!(f64, u, 1.2315037123408519, epsilon = 1e-15);
/// assert_approx_eq!(f64, v, 2.5695540653144073, epsilon = 1e-15);
/// assert_approx_eq!(f64, r, 6.660330322138685, epsilon = 1e-15);
/// ```
pub fn cylindrical_to_spherical<T: GeoFloat>(r: T, u: T, z: T) -> (T, T, T) {
    (u, r.atan2(z), r.hypot(z))
}

/// Converts spherical coordinates `(u, v, r)` to Cartesian coordinates
/// `(x, y, z)`.
///
/// # Arguments
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `v`: The polar angle from the +z-axis (in radians).
/// - `r`: The radial distance from the origin.
///
/// # Returns
/// A tuple `(x, y, z)` representing the Cartesian coordinates.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (x, y, z) =
///     pyxis::spherical_to_cartesian(1.2315037123408519, 2.5695540653144073, 6.660330322138685);
/// assert_approx_eq!(f64, x, 1.2, epsilon = 1e-15);
/// assert_approx_eq!(f64, y, 3.4, epsilon = 1e-15);
/// assert_approx_eq!(f64, z, -5.6, epsilon = 1e-15);
/// ```
pub fn spherical_to_cartesian<T: GeoFloat>(u: T, v: T, r: T) -> (T, T, T) {
    let (sin_v, cos_v) = v.sin_cos();
    let (sin_u, cos_u) = u.sin_cos();
    (r * sin_v * cos_u, r * sin_v * sin_u, r * cos_v)
}

/// Converts spherical coordinates `(u, v, r)` to cylindrical coordinates
/// `(r, u, z)`.
///
/// # Arguments
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `v`: The polar angle from the +z-axis (in radians).
/// - `r`: The radial distance from the origin.
///
/// # Returns
/// A tuple `(r, u, z)` representing the cylindrical coordinates:
/// - `r`: The radial distance from the z-axis in the x-y plane.
/// - `u`: The azimuthal angle in the x-y plane (in radians).
/// - `z`: The z-coordinate.
///
/// # Example
/// ```
/// use float_cmp::assert_approx_eq;
/// let (r, u, z) =
///     pyxis::spherical_to_cylindrical(1.2315037123408519, 2.5695540653144073, 6.660330322138685);
/// assert_approx_eq!(f64, r, 3.605551275463989, epsilon = 1e-15);
/// assert_approx_eq!(f64, u, 1.2315037123408519, epsilon = 1e-15);
/// assert_approx_eq!(f64, z, -5.6, epsilon = 1e-15);
/// ```
pub fn spherical_to_cylindrical<T: GeoFloat>(u: T, v: T, r: T) -> (T, T, T) {
    let (sin_v, cos_v) = v.sin_cos();
    (r * sin_v, u, r * cos_v)
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_origin_and_axes() {
        assert_eq!(cartesian_to_spherical(0.0_f64, 0.0, 0.0), (0.0, 0.0, 0.0));
        assert_eq!(
            cartesian_to_spherical(0.0_f64, 0.0, -5.0),
            (0.0, core::f64::consts::PI, 5.0)
        );
        assert_eq!(cartesian_to_polar(0.0_f64, 0.0), (0.0, 0.0));
    }

    proptest! {
        #[test]
        fn test_polar_roundtrip(x in -1e6_f64..1e6, y in -1e6_f64..1e6) {
            let (r, theta) = cartesian_to_polar(x, y);
            let (ox, oy) = polar_to_cartesian(r, theta);
            assert_approx_eq!(f64, ox, x, epsilon = 1e-8);
            assert_approx_eq!(f64, oy, y, epsilon = 1e-8);
        }

        #[test]
        fn test_3d_space_roundtrips(x in -1e4_f64..1e4, y in -1e4_f64..1e4, z in -1e4_f64..1e4) {
            let (cr, cu, cz) = cartesian_to_cylindrical(x, y, z);
            let (cx, cy, cz2) = cylindrical_to_cartesian(cr, cu, cz);
            assert_approx_eq!(f64, cx, x, epsilon = 1e-9);
            assert_approx_eq!(f64, cy, y, epsilon = 1e-9);
            assert_approx_eq!(f64, cz2, z, epsilon = 1e-9);

            let (su, sv, sr) = cartesian_to_spherical(x, y, z);
            let (sx, sy, sz) = spherical_to_cartesian(su, sv, sr);
            assert_approx_eq!(f64, sx, x, epsilon = 1e-9);
            assert_approx_eq!(f64, sy, y, epsilon = 1e-9);
            assert_approx_eq!(f64, sz, z, epsilon = 1e-9);

            let (su2, sv2, sr2) = cylindrical_to_spherical(cr, cu, cz);
            let (cr2, cu2, cz3) = spherical_to_cylindrical(su2, sv2, sr2);
            assert_approx_eq!(f64, cr2, cr, epsilon = 1e-9);
            assert_approx_eq!(f64, cu2, cu, epsilon = 1e-9);
            assert_approx_eq!(f64, cz3, cz, epsilon = 1e-9);
        }
    }
}
