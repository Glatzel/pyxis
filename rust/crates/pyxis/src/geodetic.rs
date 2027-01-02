use crate::primitive::num;
use crate::{Ellipsoid, GeoFloat, GeoWorkFloat, PyxisError};

/// Converts geodetic coordinates `(lon, lat, height)` to ECEF Cartesian
/// coordinates `(x, y, z)`.
///
/// Intermediate calculations are performed in `T::Work` (`f64` for `f32`,
/// native for `f64`/future `f128`).
///
/// # Arguments
///
/// - `lon`: Geodetic longitude in degrees.
/// - `lat`: Geodetic latitude in degrees.
/// - `height`: Ellipsoidal height in meters.
/// - `ellipsoid`: Reference ellipsoid parameters.
///
/// # Returns
///
/// A tuple `(x, y, z)` of ECEF Cartesian coordinates in meters.
///
/// # Examples
///
/// ```
/// use float_cmp::assert_approx_eq;
/// use pyxis::Ellipsoid;
/// let ellipsoid = Ellipsoid::wgs84();
/// let (x, y, z) = pyxis::geodetic_to_ecef(48.8566, 2.3522, 35.0, &ellipsoid);
/// assert_approx_eq!(f64, x, 4192979.6198897623, epsilon = 1e-9);
/// assert_approx_eq!(f64, y, 4799159.563725418, epsilon = 1e-9);
/// assert_approx_eq!(f64, z, 260022.66015989496, epsilon = 1e-9);
/// ```
fn geodetic_to_ecef_work<W: GeoWorkFloat>(
    lon: W,
    lat: W,
    height: W,
    ellipsoid: &Ellipsoid<W>,
) -> (W, W, W) {
    let a = ellipsoid.semi_major_axis();
    let e2 = ellipsoid.eccentricity2();

    let (sin_lat, cos_lat) = lat.to_radians().sin_cos();
    let (sin_lon, cos_lon) = lon.to_radians().sin_cos();

    let n = a / (W::ONE - e2 * sin_lat * sin_lat).sqrt();
    let x = (n + height) * cos_lat * cos_lon;
    let y = (n + height) * cos_lat * sin_lon;
    let z = ((W::ONE - e2) * n + height) * sin_lat;
    (x, y, z)
}

pub fn geodetic_to_ecef<T: GeoFloat>(
    lon: T,
    lat: T,
    height: T,
    ellipsoid: &Ellipsoid<T::Work>,
) -> (T, T, T) {
    let (x, y, z) = geodetic_to_ecef_work(lon.to_work(), lat.to_work(), height.to_work(), ellipsoid);
    (T::from_work(x), T::from_work(y), T::from_work(z))
}

/// Alias for [`geodetic_to_ecef`].
pub fn lbh2xyz<T: GeoFloat>(
    lon: T,
    lat: T,
    height: T,
    ellipsoid: &Ellipsoid<T::Work>,
) -> (T, T, T) {
    geodetic_to_ecef(lon, lat, height, ellipsoid)
}

fn ecef_to_geodetic_work<W: GeoWorkFloat>(
    x: W,
    y: W,
    z: W,
    ellipsoid: &Ellipsoid<W>,
    threshold: W,
    max_iter: usize,
) -> ((W, W, W), bool) {
    let a = ellipsoid.semi_major_axis();
    let e2 = ellipsoid.eccentricity2();
    let p = x.hypot(y);

    if p == W::zero() && z == W::zero() {
        return ((W::zero(), W::zero(), -a), true);
    }

    if p <= W::epsilon() * a {
        let lat = if z >= W::zero() {
            num!(W, 90.0)
        } else {
            num!(W, -90.0)
        };
        let height = z.abs() - ellipsoid.semi_minor_axis();
        return ((W::zero(), lat, height), true);
    }

    let longitude = y.atan2(x);
    let mut latitude = z.atan2(p * (W::ONE - e2));

    let height_from_lat = |lat_rad: W, n_val: W| -> W {
        let (sin_l, cos_l) = lat_rad.sin_cos();
        if sin_l.abs() > cos_l.abs() {
            z / sin_l - n_val * (W::ONE - e2)
        } else {
            p / cos_l - n_val
        }
    };

    for _ in 0..max_iter {
        let sin_lat = latitude.sin();
        let n = a / (W::ONE - e2 * sin_lat * sin_lat).sqrt();
        let height = height_from_lat(latitude, n);
        let new_latitude = z.atan2(p * (W::ONE - e2 * n / (n + height)));

        if (new_latitude - latitude).abs().to_degrees() < threshold {
            let final_sin = new_latitude.sin();
            let final_n = a / (W::ONE - e2 * final_sin * final_sin).sqrt();
            let final_height = height_from_lat(new_latitude, final_n);
            return (
                (
                    longitude.to_degrees(),
                    new_latitude.to_degrees(),
                    final_height,
                ),
                true,
            );
        }
        latitude = new_latitude;
    }

    let sin_lat = latitude.sin();
    let n = a / (W::ONE - e2 * sin_lat * sin_lat).sqrt();
    let height = height_from_lat(latitude, n);
    (
        (longitude.to_degrees(), latitude.to_degrees(), height),
        false,
    )
}

/// Converts ECEF Cartesian coordinates `(x, y, z)` to geodetic coordinates
/// `(lon, lat, height)` in `(degrees, degrees, meters)`.
///
/// # Examples
/// ```
/// use float_cmp::assert_approx_eq;
/// use pyxis::Ellipsoid;
///
/// let ellipsoid = Ellipsoid::wgs84();
/// let (lon, lat, h) = pyxis::ecef_to_geodetic(
///     4192979.6198897623,
///     4799159.563725418,
///     260022.66015989496,
///     &ellipsoid,
///     1e-12,
///     25,
/// );
/// assert_approx_eq!(f64, lon, 48.8566, epsilon = 1e-12);
/// assert_approx_eq!(f64, lat, 2.3522, epsilon = 1e-12);
/// assert_approx_eq!(f64, h, 35.0, epsilon = 1e-9);
/// ```
pub fn ecef_to_geodetic<T: GeoFloat>(
    x: T,
    y: T,
    z: T,
    ellipsoid: &Ellipsoid<T::Work>,
    threshold: T,
    max_iter: usize,
) -> (T, T, T) {
    let ((lon, lat, h), _) = ecef_to_geodetic_work(
        x.to_work(),
        y.to_work(),
        z.to_work(),
        ellipsoid,
        threshold.to_work(),
        max_iter,
    );
    (T::from_work(lon), T::from_work(lat), T::from_work(h))
}

/// Fallible variant of [`ecef_to_geodetic`] that returns
/// [`PyxisError::ConvergenceFailed`] if the solver does not converge within
/// `max_iter` iterations.
pub fn try_ecef_to_geodetic<T: GeoFloat>(
    x: T,
    y: T,
    z: T,
    ellipsoid: &Ellipsoid<T::Work>,
    threshold: T,
    max_iter: usize,
) -> Result<(T, T, T), PyxisError> {
    let ((lon, lat, h), converged) = ecef_to_geodetic_work(
        x.to_work(),
        y.to_work(),
        z.to_work(),
        ellipsoid,
        threshold.to_work(),
        max_iter,
    );
    if converged {
        Ok((T::from_work(lon), T::from_work(lat), T::from_work(h)))
    } else {
        Err(PyxisError::ConvergenceFailed { max_iter })
    }
}

/// Alias for [`ecef_to_geodetic`].
pub fn xyz2lbh<T: GeoFloat>(
    x: T,
    y: T,
    z: T,
    ellipsoid: &Ellipsoid<T::Work>,
    threshold: T,
    max_iter: usize,
) -> (T, T, T) {
    ecef_to_geodetic(x, y, z, ellipsoid, threshold, max_iter)
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_poles_and_origin() {
        let e = Ellipsoid::wgs84();

        let (lon, lat, h) = ecef_to_geodetic(0.0, 0.0, e.semi_minor_axis(), &e, 1e-12, 25);
        assert_eq!(lon, 0.0);
        assert_eq!(lat, 90.0);
        assert_approx_eq!(f64, h, 0.0, epsilon = 1e-9);

        let (lon, lat, h) = ecef_to_geodetic(0.0, 0.0, -e.semi_minor_axis() - 120.0, &e, 1e-12, 25);
        assert_eq!(lon, 0.0);
        assert_eq!(lat, -90.0);
        assert_approx_eq!(f64, h, 120.0, epsilon = 1e-9);

        let (lon, lat, h) = ecef_to_geodetic(0.0, 0.0, 0.0, &e, 1e-12, 25);
        assert_eq!((lon, lat, h), (0.0, 0.0, -e.semi_major_axis()));
    }

    #[test]
    fn test_equator_and_antimeridian() {
        let e = Ellipsoid::wgs84();
        let (x, y, z) = geodetic_to_ecef(180.0_f64, 0.0, 100.0, &e);
        let (lon, lat, h) = ecef_to_geodetic(x, y, z, &e, 1e-12, 25);
        assert_approx_eq!(f64, lon.abs(), 180.0, epsilon = 1e-12);
        assert_approx_eq!(f64, lat, 0.0, epsilon = 1e-12);
        assert_approx_eq!(f64, h, 100.0, epsilon = 1e-8);
    }

    #[test]
    fn test_f32_roundtrip() {
        let e = Ellipsoid::wgs84();
        let (x, y, z) = geodetic_to_ecef(120.0_f32, 30.0_f32, 50.0_f32, &e);
        let (lon, lat, h) = ecef_to_geodetic(x, y, z, &e, 1e-6_f32, 25);
        assert_approx_eq!(f32, lon, 120.0, epsilon = 1e-4);
        assert_approx_eq!(f32, lat, 30.0, epsilon = 1e-4);
        assert_approx_eq!(f32, h, 50.0, epsilon = 1.0);
    }

    #[test]
    fn test_try_ecef_to_geodetic_non_convergence() {
        let e = Ellipsoid::wgs84();
        let err = try_ecef_to_geodetic(4192979.0, 4799159.0, 260022.0, &e, 1e-12, 0).unwrap_err();
        assert_eq!(err, PyxisError::ConvergenceFailed { max_iter: 0 });
    }

    proptest! {
        #[test]
        fn test_geodetic_ecef_roundtrip(
            lon in -180.0_f64..=180.0,
            lat in -89.999_f64..=89.999,
            height in -1000.0_f64..50_000.0,
        ) {
            let e = Ellipsoid::wgs84();
            let (x, y, z) = geodetic_to_ecef(lon, lat, height, &e);
            let (out_lon, out_lat, out_h) = try_ecef_to_geodetic(x, y, z, &e, 1e-12, 30).unwrap();
            assert_approx_eq!(f64, out_lon, lon, epsilon = 1e-10);
            assert_approx_eq!(f64, out_lat, lat, epsilon = 1e-10);
            assert_approx_eq!(f64, out_h, height, epsilon = 1e-7);
        }
    }
}
