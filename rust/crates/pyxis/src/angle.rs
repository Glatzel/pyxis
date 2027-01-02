//! Conversions between decimal degrees and degrees-minutes-seconds (DMS).
//!
//! # Examples
//!
//! ```
//! use pyxis::{angle_to_dms, dms_to_angle};
//!
//! let (deg, min, sec) = angle_to_dms(30.76_f64);
//! assert_eq!(deg, 30.0);
//! assert_eq!(min, 45.0);
//! assert!((sec - 36.0).abs() < 1e-11);
//! assert!((dms_to_angle(deg, min, sec) - 30.76).abs() < 1e-14);
//! ```

use num_traits::Float as _;

use crate::GeoFloat;
use crate::primitive::num;

/// Converts decimal degrees into signed `(degrees, minutes, seconds)`
/// components.
///
/// Calculations promote `f32` inputs to [`crate::GeoWorkFloat`] (`f64`)
/// internally to preserve precision.
///
/// # Arguments
///
/// * `angle` - Angle in decimal degrees.
///
/// # Returns
///
/// A tuple `(deg, minutes, sec)` where `deg` and `minutes` are truncated toward
/// zero.
///
/// # Examples
///
/// ```
/// use pyxis::angle_to_dms;
///
/// let (d, m, s) = angle_to_dms(-30.76_f64);
/// assert_eq!((d, m), (-30.0, -45.0));
/// assert!((s + 36.0).abs() < 1e-11);
/// ```
pub fn angle_to_dms<T: GeoFloat>(angle: T) -> (T, T, T) {
    let a = angle.to_work();
    let deg = a.trunc();
    let sixty = num!(T::Work, 60.0);
    let minutes = ((a - deg) * sixty).trunc();
    let sec = (a - deg - minutes / sixty) * num!(T::Work, 3600.0);
    (T::from_work(deg), T::from_work(minutes), T::from_work(sec))
}

/// Converts `(degrees, minutes, seconds)` components into decimal degrees.
///
/// Calculations promote `f32` inputs to [`crate::GeoWorkFloat`] (`f64`)
/// internally to preserve precision.
///
/// # Arguments
///
/// * `deg` - Degrees component.
/// * `minutes` - Minutes component.
/// * `sec` - Seconds component.
///
/// # Returns
///
/// The combined angle in decimal degrees.
///
/// # Examples
///
/// ```
/// use pyxis::dms_to_angle;
///
/// let deg = dms_to_angle(30.0_f64, 45.0, 36.0);
/// assert!((deg - 30.76).abs() < 1e-14);
/// ```
pub fn dms_to_angle<T: GeoFloat>(deg: T, minutes: T, sec: T) -> T {
    let out = deg.to_work()
        + minutes.to_work() / num!(T::Work, 60.0)
        + sec.to_work() / num!(T::Work, 3600.0);
    T::from_work(out)
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_angle_dms_positive_negative_zero() {
        let (d, m, s) = angle_to_dms(30.76_f64);
        assert_eq!((d, m), (30.0, 45.0));
        assert_approx_eq!(f64, s, 36.0, epsilon = 1e-11);
        assert_approx_eq!(
            f64,
            dms_to_angle(30.0_f64, 45.0, 36.0),
            30.76,
            epsilon = 1e-14
        );

        let (d, m, s) = angle_to_dms(-30.76_f64);
        assert_eq!((d, m), (-30.0, -45.0));
        assert_approx_eq!(f64, s, -36.0, epsilon = 1e-11);
        assert_approx_eq!(f64, dms_to_angle(d, m, s), -30.76, epsilon = 1e-14);

        assert_eq!(angle_to_dms(0.0_f64), (0.0, 0.0, 0.0));
        assert_eq!(dms_to_angle(0.0_f64, 0.0, 0.0), 0.0);
    }

    #[test]
    fn test_angle_dms_f32() {
        let (d, m, s) = angle_to_dms(30.76_f32);
        assert_eq!((d, m), (30.0_f32, 45.0_f32));
        assert_approx_eq!(f32, dms_to_angle(d, m, s), 30.76_f32, epsilon = 1e-5);
    }

    proptest! {
        #[test]
        fn test_angle_dms_roundtrip(angle in -360.0_f64..360.0) {
            let (d, m, s) = angle_to_dms(angle);
            let back = dms_to_angle(d, m, s);
            assert_approx_eq!(f64, back, angle, epsilon = 1e-11);
        }
    }
}
