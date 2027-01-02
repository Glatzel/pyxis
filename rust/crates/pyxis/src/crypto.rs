//! Provides Chinese coordinate obfuscation conversions (`WGS84`, `GCJ02`,
//! `BD09`) and haversine distance.
//!
//! # References
//!
//! * <https://github.com/googollee/eviltransform/blob/master/rust/src/lib.rs>
//! * <https://github.com/billtian/wgtochina_lb-php/tree/master>
//! * <https://github.com/Leask/EvilTransform>
//! * <https://github.com/wandergis/coordtransform>
//! * <https://blog.csdn.net/coolypf/article/details/8569813>
//! * <https://github.com/Artoria2e5/PRCoords/blob/master/js/PRCoords.js>
//!
//! # Examples
//!
//! ```
//! use pyxis::crypto::CryptoSpace;
//!
//! let gcj = CryptoSpace::WGS84.convert(CryptoSpace::GCJ02, 120.0_f64, 30.0, false);
//! let wgs = CryptoSpace::GCJ02.convert(CryptoSpace::WGS84, gcj.0, gcj.1, true);
//! assert!((wgs.0 - 120.0).abs() < 1e-12);
//! assert!((wgs.1 - 30.0).abs() < 1e-12);
//! ```

use core::fmt;
use core::str::FromStr;

use crate::PyxisError;
use crate::primitive::{GeoFloat, GeoWorkFloat, num};

/// Identifies supported Chinese coordinate systems for nonlinear coordinate
/// obfuscation.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::CryptoSpace;
///
/// let space: CryptoSpace = "gcj02".parse()?;
/// assert_eq!(space, CryptoSpace::GCJ02);
/// # Ok::<(), pyxis::PyxisError>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CryptoSpace {
    /// Baidu Maps coordinate system (`BD09`).
    BD09,
    /// Chinese national obfuscated coordinate system (`GCJ02`, Mars
    /// coordinates).
    GCJ02,
    /// World Geodetic System 1984 (`WGS84`).
    WGS84,
}

impl CryptoSpace {
    /// Converts `(lon, lat)` from `self` to `to`.
    ///
    /// # Arguments
    ///
    /// * `to` - Target coordinate system.
    /// * `lon` - Input longitude in degrees.
    /// * `lat` - Input latitude in degrees.
    /// * `exact` - When `true`, inverse conversions (`GCJ02 -> WGS84`, `BD09 ->
    ///   GCJ02`, `BD09 -> WGS84`) use fixed-point iteration for
    ///   near-machine-epsilon round-trip accuracy.
    ///
    /// # Returns
    ///
    /// A tuple `(lon, lat)` in the target coordinate system in degrees.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::crypto::CryptoSpace;
    ///
    /// let (lon, lat) = CryptoSpace::WGS84.convert(CryptoSpace::BD09, 120.0_f64, 30.0, false);
    /// let back = CryptoSpace::BD09.convert(CryptoSpace::WGS84, lon, lat, true);
    /// assert!((back.0 - 120.0).abs() < 1e-12);
    /// assert!((back.1 - 30.0).abs() < 1e-12);
    /// ```
    pub fn convert<T: GeoFloat>(self, to: Self, lon: T, lat: T, exact: bool) -> (T, T) {
        match (self, to, exact) {
            (Self::BD09, Self::GCJ02, false) => bd09_to_gcj02(lon, lat),
            (Self::BD09, Self::GCJ02, true) => bd09_to_gcj02_exact(lon, lat),
            (Self::BD09, Self::WGS84, false) => bd09_to_wgs84(lon, lat),
            (Self::BD09, Self::WGS84, true) => bd09_to_wgs84_exact(lon, lat),
            (Self::GCJ02, Self::BD09, _) => gcj02_to_bd09(lon, lat),
            (Self::GCJ02, Self::WGS84, false) => gcj02_to_wgs84(lon, lat),
            (Self::GCJ02, Self::WGS84, true) => gcj02_to_wgs84_exact(lon, lat),
            (Self::WGS84, Self::BD09, _) => wgs84_to_bd09(lon, lat),
            (Self::WGS84, Self::GCJ02, _) => wgs84_to_gcj02(lon, lat),
            (Self::BD09, Self::BD09, _)
            | (Self::GCJ02, Self::GCJ02, _)
            | (Self::WGS84, Self::WGS84, _) => (lon, lat),
        }
    }
}

impl FromStr for CryptoSpace {
    type Err = PyxisError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("BD09") {
            Ok(Self::BD09)
        } else if s.eq_ignore_ascii_case("GCJ02") {
            Ok(Self::GCJ02)
        } else if s.eq_ignore_ascii_case("WGS84") {
            Ok(Self::WGS84)
        } else {
            Err(PyxisError::InvalidCryptoSpace { input: s.into() })
        }
    }
}

impl fmt::Display for CryptoSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BD09 => write!(f, "BD09"),
            Self::GCJ02 => write!(f, "GCJ02"),
            Self::WGS84 => write!(f, "WGS84"),
        }
    }
}

/// Specifies the convergence criterion for [`crypto_exact`] and
/// [`try_crypto_exact`].
///
/// # Examples
///
/// ```
/// use pyxis::crypto::CryptoThresholdMode;
///
/// let mode = CryptoThresholdMode::Distance {
///     semi_major_axis: 6_378_137.0,
/// };
/// assert_eq!(mode.to_string(), "Distance{semi_major_axis: 6378137}");
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CryptoThresholdMode<T> {
    /// Terminates when step displacement via [`haversine_distance`] is below
    /// `threshold` in meters.
    Distance {
        /// Reference semi-major axis in meters.
        semi_major_axis: T,
    },
    /// Terminates when both longitude and latitude residuals are below
    /// `threshold` in degrees.
    LonLat,
}

impl<T: fmt::Display> fmt::Display for CryptoThresholdMode<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Distance { semi_major_axis } => {
                write!(f, "Distance{{semi_major_axis: {semi_major_axis}}}")
            }
            Self::LonLat => write!(f, "LonLat"),
        }
    }
}

/// Returns `true` if `(lon, lat)` falls inside the approximate bounding box of
/// China.
///
/// # Arguments
///
/// * `lon` - Longitude in degrees.
/// * `lat` - Latitude in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::is_in_china;
///
/// assert!(is_in_china(120.0, 30.0));
/// assert!(!is_in_china(-74.0, 40.7));
/// ```
pub fn is_in_china<T: GeoFloat>(lon: T, lat: T) -> bool {
    lon >= num!(72.004) && lon <= num!(137.8347) && lat >= num!(0.8293) && lat <= num!(55.8271)
}

fn transform_work<W: GeoWorkFloat>(x: W, y: W) -> (W, W) {
    let xy = x * y;
    let abs_x = x.abs().sqrt();
    let x_pi = x * W::PI();
    let y_pi = y * W::PI();
    let d: W = num!(W, 20.0) * (num!(W, 6.0) * x_pi).sin() + num!(W, 20.0) * (W::TWO * x_pi).sin();

    let mut lat = d;
    let mut lon = d;

    lat += num!(W, 20.0) * y_pi.sin()
        + num!(W, 40.0) * (y_pi / num!(W, 3.0)).sin()
        + num!(W, 160.0) * (y_pi / num!(W, 12.0)).sin()
        + num!(W, 320.0) * (y_pi / num!(W, 30.0)).sin();
    lon += num!(W, 20.0) * x_pi.sin()
        + num!(W, 40.0) * (x_pi / num!(W, 3.0)).sin()
        + num!(W, 150.0) * (x_pi / num!(W, 12.0)).sin()
        + num!(W, 300.0) * (x_pi / num!(W, 30.0)).sin();

    lat *= num!(W, 2.0) / num!(W, 3.0);
    lon *= num!(W, 2.0) / num!(W, 3.0);

    lat += num!(W, -100.0)
        + W::TWO * x
        + num!(W, 3.0) * y
        + num!(W, 0.2) * y.powi(2)
        + num!(W, 0.1) * xy
        + num!(W, 0.2) * abs_x;
    lon += num!(W, 300.0)
        + x
        + W::TWO * y
        + num!(W, 0.1) * x.powi(2)
        + num!(W, 0.1) * xy
        + num!(W, 0.1) * abs_x;

    (lon, lat)
}

fn delta_work<W: GeoWorkFloat>(lon: W, lat: W) -> (W, W) {
    let (mut d_lon, mut d_lat) = transform_work(lon - num!(W, 105.0), lat - num!(W, 35.0));
    let rad_lat = lat / num!(W, 180.0) * W::PI();
    let mut magic = rad_lat.sin();
    let ee = num!(W, 0.006_694_380_022_900_787);
    let earth_r = num!(W, 6378137.0);

    magic = W::ONE - ee * magic * magic;
    let sqrt_magic = magic.sqrt();
    d_lat = (d_lat * num!(W, 180.0)) / ((earth_r * (W::ONE - ee)) / (magic * sqrt_magic) * W::PI());
    d_lon = (d_lon * num!(W, 180.0)) / (earth_r / sqrt_magic * rad_lat.cos() * W::PI());
    (d_lon, d_lat)
}

fn delta<T: GeoFloat>(lon: T, lat: T) -> (T, T) {
    let (d_lon, d_lat) = delta_work(lon.to_work(), lat.to_work());
    (T::from_work(d_lon), T::from_work(d_lat))
}

fn bd09_to_gcj02_work<W: GeoWorkFloat>(bd09_lon: W, bd09_lat: W) -> (W, W) {
    let x_pi = W::PI() * num!(W, 3000.0) / num!(W, 180.0);
    let x = bd09_lon - num!(W, 0.0065);
    let y = bd09_lat - num!(W, 0.006);
    let z = (x.powi(2) + y.powi(2)).sqrt() - num!(W, 0.00002) * (y * x_pi).sin();
    let theta = y.atan2(x) - num!(W, 0.000003) * (x * x_pi).cos();
    (z * theta.cos(), z * theta.sin())
}

/// Converts coordinates from `BD09` to `GCJ02`.
///
/// # Arguments
///
/// * `bd09_lon` - Longitude in `BD09` in degrees.
/// * `bd09_lat` - Latitude in `BD09` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `GCJ02` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::bd09_to_gcj02;
///
/// let (lon, lat) = bd09_to_gcj02(120.0_f64, 30.0);
/// assert!((lon - 119.9935908161529).abs() < 1e-12);
/// assert!((lat - 29.99366216605467).abs() < 1e-12);
/// ```
pub fn bd09_to_gcj02<T: GeoFloat>(bd09_lon: T, bd09_lat: T) -> (T, T) {
    let (lon, lat) = bd09_to_gcj02_work(bd09_lon.to_work(), bd09_lat.to_work());
    (T::from_work(lon), T::from_work(lat))
}

/// Converts coordinates from `GCJ02` to `WGS84`.
///
/// # Arguments
///
/// * `gcj02_lon` - Longitude in `GCJ02` in degrees.
/// * `gcj02_lat` - Latitude in `GCJ02` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `WGS84` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::gcj02_to_wgs84;
///
/// let (lon, lat) = gcj02_to_wgs84(120.0_f64, 30.0);
/// assert!((lon - 119.99533947604732).abs() < 1e-12);
/// assert!((lat - 30.002465711546083).abs() < 1e-12);
/// ```
pub fn gcj02_to_wgs84<T: GeoFloat>(gcj02_lon: T, gcj02_lat: T) -> (T, T) {
    let (d_lon, d_lat) = delta(gcj02_lon, gcj02_lat);
    (gcj02_lon - d_lon, gcj02_lat - d_lat)
}

/// Converts coordinates from `BD09` to `WGS84`.
///
/// # Arguments
///
/// * `bd09_lon` - Longitude in `BD09` in degrees.
/// * `bd09_lat` - Latitude in `BD09` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `WGS84` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::bd09_to_wgs84;
///
/// let (lon, lat) = bd09_to_wgs84(120.0_f64, 30.0);
/// assert!((lon - 119.98894740039006).abs() < 1e-12);
/// assert!((lat - 29.996147375193637).abs() < 1e-12);
/// ```
pub fn bd09_to_wgs84<T: GeoFloat>(bd09_lon: T, bd09_lat: T) -> (T, T) {
    let (gcj_lon, gcj_lat) = bd09_to_gcj02(bd09_lon, bd09_lat);
    gcj02_to_wgs84(gcj_lon, gcj_lat)
}

fn gcj02_to_bd09_work<W: GeoWorkFloat>(gcj02_lon: W, gcj02_lat: W) -> (W, W) {
    let x_pi = W::PI() * num!(W, 3000.0) / num!(W, 180.0);
    let z = (gcj02_lon.powi(2) + gcj02_lat.powi(2)).sqrt()
        + num!(W, 0.00002) * (gcj02_lat * x_pi).sin();
    let theta = gcj02_lat.atan2(gcj02_lon) + num!(W, 0.000003) * (gcj02_lon * x_pi).cos();
    (
        z * theta.cos() + num!(W, 0.0065),
        z * theta.sin() + num!(W, 0.006),
    )
}

/// Converts coordinates from `GCJ02` to `BD09`.
///
/// # Arguments
///
/// * `gcj02_lon` - Longitude in `GCJ02` in degrees.
/// * `gcj02_lat` - Latitude in `GCJ02` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `BD09` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::gcj02_to_bd09;
///
/// let (lon, lat) = gcj02_to_bd09(120.0_f64, 30.0);
/// assert!((lon - 120.00640999946).abs() < 1e-12);
/// assert!((lat - 30.006359999864998).abs() < 1e-12);
/// ```
pub fn gcj02_to_bd09<T: GeoFloat>(gcj02_lon: T, gcj02_lat: T) -> (T, T) {
    let (lon, lat) = gcj02_to_bd09_work(gcj02_lon.to_work(), gcj02_lat.to_work());
    (T::from_work(lon), T::from_work(lat))
}

/// Converts coordinates from `WGS84` to `GCJ02`.
///
/// # Arguments
///
/// * `wgs84_lon` - Longitude in `WGS84` in degrees.
/// * `wgs84_lat` - Latitude in `WGS84` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `GCJ02` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::wgs84_to_gcj02;
///
/// let (lon, lat) = wgs84_to_gcj02(120.0_f64, 30.0);
/// assert!((lon - 120.00466052395268).abs() < 1e-12);
/// assert!((lat - 29.997534288453917).abs() < 1e-12);
/// ```
pub fn wgs84_to_gcj02<T: GeoFloat>(wgs84_lon: T, wgs84_lat: T) -> (T, T) {
    let (d_lon, d_lat) = delta(wgs84_lon, wgs84_lat);
    (wgs84_lon + d_lon, wgs84_lat + d_lat)
}

/// Converts coordinates from `WGS84` to `BD09`.
///
/// # Arguments
///
/// * `wgs84_lon` - Longitude in `WGS84` in degrees.
/// * `wgs84_lat` - Latitude in `WGS84` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `BD09` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::wgs84_to_bd09;
///
/// let (lon, lat) = wgs84_to_bd09(120.0_f64, 30.0);
/// assert!((lon - 120.01107069895308).abs() < 1e-12);
/// assert!((lat - 30.003883011903074).abs() < 1e-12);
/// ```
pub fn wgs84_to_bd09<T: GeoFloat>(wgs84_lon: T, wgs84_lat: T) -> (T, T) {
    let (gcj_lon, gcj_lat) = wgs84_to_gcj02(wgs84_lon, wgs84_lat);
    gcj02_to_bd09(gcj_lon, gcj_lat)
}

/// Converts coordinates from `GCJ02` to `WGS84` using fixed-point iteration.
///
/// # Arguments
///
/// * `gcj02_lon` - Longitude in `GCJ02` in degrees.
/// * `gcj02_lat` - Latitude in `GCJ02` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `WGS84` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::{gcj02_to_wgs84_exact, wgs84_to_gcj02};
///
/// let gcj = wgs84_to_gcj02(120.0_f64, 30.0);
/// let wgs = gcj02_to_wgs84_exact(gcj.0, gcj.1);
/// assert!((wgs.0 - 120.0).abs() < 1e-12);
/// assert!((wgs.1 - 30.0).abs() < 1e-12);
/// ```
pub fn gcj02_to_wgs84_exact<T: GeoFloat>(gcj02_lon: T, gcj02_lat: T) -> (T, T) {
    use num_traits::Float as _;
    let (lon, lat) = crypto_exact(
        gcj02_lon.to_work(),
        gcj02_lat.to_work(),
        wgs84_to_gcj02::<T::Work>,
        gcj02_to_wgs84::<T::Work>,
        T::Work::epsilon() * num!(T::Work, 16.0),
        &CryptoThresholdMode::LonLat,
        100,
    );
    (T::from_work(lon), T::from_work(lat))
}

/// Converts coordinates from `BD09` to `GCJ02` using fixed-point iteration.
///
/// # Arguments
///
/// * `bd09_lon` - Longitude in `BD09` in degrees.
/// * `bd09_lat` - Latitude in `BD09` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `GCJ02` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::{bd09_to_gcj02_exact, gcj02_to_bd09};
///
/// let bd = gcj02_to_bd09(120.0_f64, 30.0);
/// let gcj = bd09_to_gcj02_exact(bd.0, bd.1);
/// assert!((gcj.0 - 120.0).abs() < 1e-12);
/// assert!((gcj.1 - 30.0).abs() < 1e-12);
/// ```
pub fn bd09_to_gcj02_exact<T: GeoFloat>(bd09_lon: T, bd09_lat: T) -> (T, T) {
    use num_traits::Float as _;
    let (lon, lat) = crypto_exact(
        bd09_lon.to_work(),
        bd09_lat.to_work(),
        gcj02_to_bd09::<T::Work>,
        bd09_to_gcj02::<T::Work>,
        T::Work::epsilon() * num!(T::Work, 16.0),
        &CryptoThresholdMode::LonLat,
        100,
    );
    (T::from_work(lon), T::from_work(lat))
}

/// Converts coordinates from `BD09` to `WGS84` using fixed-point iteration.
///
/// # Arguments
///
/// * `bd09_lon` - Longitude in `BD09` in degrees.
/// * `bd09_lat` - Latitude in `BD09` in degrees.
///
/// # Returns
///
/// A tuple `(lon, lat)` in `WGS84` in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::{bd09_to_wgs84_exact, wgs84_to_bd09};
///
/// let bd = wgs84_to_bd09(120.0_f64, 30.0);
/// let wgs = bd09_to_wgs84_exact(bd.0, bd.1);
/// assert!((wgs.0 - 120.0).abs() < 1e-12);
/// assert!((wgs.1 - 30.0).abs() < 1e-12);
/// ```
pub fn bd09_to_wgs84_exact<T: GeoFloat>(bd09_lon: T, bd09_lat: T) -> (T, T) {
    use num_traits::Float as _;
    let (lon, lat) = crypto_exact(
        bd09_lon.to_work(),
        bd09_lat.to_work(),
        wgs84_to_bd09::<T::Work>,
        bd09_to_wgs84::<T::Work>,
        T::Work::epsilon() * num!(T::Work, 16.0),
        &CryptoThresholdMode::LonLat,
        100,
    );
    (T::from_work(lon), T::from_work(lat))
}

fn crypto_exact_impl<T, F, FI>(
    src_lon: T,
    src_lat: T,
    forward_fn: F,
    approx_inverse_fn: FI,
    threshold: T,
    threshold_mode: &CryptoThresholdMode<T>,
    max_iter: usize,
) -> ((T, T), bool)
where
    T: GeoFloat,
    F: Fn(T, T) -> (T, T),
    FI: Fn(T, T) -> (T, T),
{
    let (mut dst_lon, mut dst_lat) = approx_inverse_fn(src_lon, src_lat);
    for _ in 0..max_iter {
        let (tmp_src_lon, tmp_src_lat) = forward_fn(dst_lon, dst_lat);
        let (d_lon, d_lat) = (src_lon - tmp_src_lon, src_lat - tmp_src_lat);

        let tmp_lon = dst_lon + d_lon;
        let tmp_lat = dst_lat + d_lat;
        match threshold_mode {
            CryptoThresholdMode::Distance { semi_major_axis }
                if haversine_distance(tmp_lon, tmp_lat, dst_lon, dst_lat, *semi_major_axis)
                    < threshold =>
            {
                return ((tmp_lon, tmp_lat), true);
            }
            CryptoThresholdMode::LonLat if d_lon.abs() < threshold && d_lat.abs() < threshold => {
                return ((tmp_lon, tmp_lat), true);
            }
            _ => (),
        }
        (dst_lon, dst_lat) = (tmp_lon, tmp_lat);
    }
    ((dst_lon, dst_lat), false)
}

/// Refines an approximate inverse coordinate conversion using fixed-point
/// iteration.
///
/// # Arguments
///
/// * `src_lon` - Source longitude in degrees.
/// * `src_lat` - Source latitude in degrees.
/// * `forward_fn` - Forward mapping from `dst -> src` (e.g. [`wgs84_to_bd09`]
///   when inverting `BD09 -> WGS84`).
/// * `approx_inverse_fn` - Approximate inverse mapping from `src -> dst` (e.g.
///   [`bd09_to_wgs84`]).
/// * `threshold` - Convergence threshold in meters or degrees according to
///   `threshold_mode`.
/// * `threshold_mode` - Convergence criterion ([`CryptoThresholdMode`]).
/// * `max_iter` - Maximum number of fixed-point iterations.
///
/// # Returns
///
/// The refined `(lon, lat)` tuple in the destination coordinate system.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::{CryptoThresholdMode, bd09_to_wgs84, crypto_exact, wgs84_to_bd09};
///
/// let bd = wgs84_to_bd09(120.0_f64, 30.0);
/// let wgs = crypto_exact(
///     bd.0,
///     bd.1,
///     wgs84_to_bd09,
///     bd09_to_wgs84,
///     1e-13,
///     &CryptoThresholdMode::LonLat,
///     100,
/// );
/// assert!((wgs.0 - 120.0).abs() < 1e-12);
/// assert!((wgs.1 - 30.0).abs() < 1e-12);
/// ```
pub fn crypto_exact<T, F, FI>(
    src_lon: T,
    src_lat: T,
    forward_fn: F,
    approx_inverse_fn: FI,
    threshold: T,
    threshold_mode: &CryptoThresholdMode<T>,
    max_iter: usize,
) -> (T, T)
where
    T: GeoFloat,
    F: Fn(T, T) -> (T, T),
    FI: Fn(T, T) -> (T, T),
{
    crypto_exact_impl(
        src_lon,
        src_lat,
        forward_fn,
        approx_inverse_fn,
        threshold,
        threshold_mode,
        max_iter,
    )
    .0
}

/// Refines an approximate inverse coordinate conversion using fixed-point
/// iteration fallibly.
///
/// # Arguments
///
/// * `src_lon` - Source longitude in degrees.
/// * `src_lat` - Source latitude in degrees.
/// * `forward_fn` - Forward mapping from `dst -> src`.
/// * `approx_inverse_fn` - Approximate inverse mapping from `src -> dst`.
/// * `threshold` - Convergence threshold in meters or degrees according to
///   `threshold_mode`.
/// * `threshold_mode` - Convergence criterion ([`CryptoThresholdMode`]).
/// * `max_iter` - Maximum number of fixed-point iterations.
///
/// # Returns
///
/// The refined `(lon, lat)` tuple in the destination coordinate system.
///
/// # Errors
///
/// Returns [`PyxisError::ConvergenceFailed`] if the requested `threshold` is
/// not reached within `max_iter` iterations.
///
/// # Examples
///
/// Basic usage:
///
/// ```
/// use pyxis::crypto::{CryptoThresholdMode, gcj02_to_wgs84, try_crypto_exact, wgs84_to_gcj02};
///
/// let gcj = wgs84_to_gcj02(120.0_f64, 30.0);
/// let wgs = try_crypto_exact(
///     gcj.0,
///     gcj.1,
///     wgs84_to_gcj02,
///     gcj02_to_wgs84,
///     1e-13,
///     &CryptoThresholdMode::LonLat,
///     100,
/// )?;
/// assert!((wgs.0 - 120.0).abs() < 1e-12);
/// # Ok::<(), pyxis::PyxisError>(())
/// ```
///
/// Zero iterations returns an error:
///
/// ```
/// use pyxis::PyxisError;
/// use pyxis::crypto::{CryptoThresholdMode, gcj02_to_wgs84, try_crypto_exact, wgs84_to_gcj02};
///
/// let err = try_crypto_exact(
///     120.0,
///     30.0,
///     wgs84_to_gcj02,
///     gcj02_to_wgs84,
///     1e-13,
///     &CryptoThresholdMode::LonLat,
///     0,
/// )
/// .unwrap_err();
/// assert_eq!(err, PyxisError::ConvergenceFailed { max_iter: 0 });
/// ```
pub fn try_crypto_exact<T, F, FI>(
    src_lon: T,
    src_lat: T,
    forward_fn: F,
    approx_inverse_fn: FI,
    threshold: T,
    threshold_mode: &CryptoThresholdMode<T>,
    max_iter: usize,
) -> Result<(T, T), PyxisError>
where
    T: GeoFloat,
    F: Fn(T, T) -> (T, T),
    FI: Fn(T, T) -> (T, T),
{
    let (coord, converged) = crypto_exact_impl(
        src_lon,
        src_lat,
        forward_fn,
        approx_inverse_fn,
        threshold,
        threshold_mode,
        max_iter,
    );
    if converged {
        Ok(coord)
    } else {
        Err(PyxisError::ConvergenceFailed { max_iter })
    }
}

fn haversine_distance_work<W: GeoWorkFloat>(
    lon_a: W,
    lat_a: W,
    lon_b: W,
    lat_b: W,
    semi_major_axis: W,
) -> W {
    let lat1_rad = lat_a.to_radians();
    let lon1_rad = lon_a.to_radians();
    let lat2_rad = lat_b.to_radians();
    let lon2_rad = lon_b.to_radians();

    let delta_lat = lat2_rad - lat1_rad;
    let delta_lon = lon2_rad - lon1_rad;

    let a = ((delta_lat / W::TWO).sin().powi(2)
        + lat1_rad.cos() * lat2_rad.cos() * (delta_lon / W::TWO).sin().powi(2))
    .max(W::zero())
    .min(W::ONE);
    let c = W::TWO * a.sqrt().atan2((W::ONE - a).sqrt());

    semi_major_axis * c
}

/// Calculates the great-circle haversine distance between two points in meters.
///
/// # Arguments
///
/// * `lon_a` - First point longitude in degrees.
/// * `lat_a` - First point latitude in degrees.
/// * `lon_b` - Second point longitude in degrees.
/// * `lat_b` - Second point latitude in degrees.
/// * `semi_major_axis` - Sphere radius (or ellipsoid semi-major axis) in
///   meters.
///
/// # Returns
///
/// Great-circle distance in meters.
///
/// # Examples
///
/// ```
/// use pyxis::crypto::haversine_distance;
///
/// let d = haversine_distance(0.0_f64, 0.0, 180.0, 0.0, 6_378_137.0);
/// assert!((d - core::f64::consts::PI * 6_378_137.0).abs() < 1e-6);
/// ```
pub fn haversine_distance<T: GeoFloat>(
    lon_a: T,
    lat_a: T,
    lon_b: T,
    lat_b: T,
    semi_major_axis: T,
) -> T {
    T::from_work(haversine_distance_work(
        lon_a.to_work(),
        lat_a.to_work(),
        lon_b.to_work(),
        lat_b.to_work(),
        semi_major_axis.to_work(),
    ))
}

#[cfg(test)]
mod test {
    extern crate std;

    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[rstest::rstest]
    #[case("wgs84", "gcj02", wgs84_to_gcj02)]
    #[case("gcj02", "wgs84", gcj02_to_wgs84)]
    #[case("gcj02", "bd09", gcj02_to_bd09)]
    #[case("wgs84", "bd09", wgs84_to_bd09)]
    #[case("bd09", "gcj02", bd09_to_gcj02)]
    #[case("bd09", "wgs84", bd09_to_wgs84)]
    fn test_crypto(
        #[case] from: &str,
        #[case] to: &str,
        #[case] f: impl Fn(f64, f64) -> (f64, f64),
    ) {
        let lon = 120.0;
        let lat = 30.0;
        let p = f(lon, lat);
        insta::assert_debug_snapshot!(std::format!("test_crypto-{from}-{to}"), p);
    }

    #[test]
    fn test_crypto_space_from_str() {
        assert_eq!("bd09".parse::<CryptoSpace>(), Ok(CryptoSpace::BD09));
        assert_eq!("GCJ02".parse::<CryptoSpace>(), Ok(CryptoSpace::GCJ02));
        assert_eq!("WgS84".parse::<CryptoSpace>(), Ok(CryptoSpace::WGS84));
        let err = "EPSG:4326".parse::<CryptoSpace>().unwrap_err();
        assert_eq!(
            err,
            PyxisError::InvalidCryptoSpace {
                input: "EPSG:4326".into()
            }
        );
    }

    #[test]
    fn test_crypto_space_convert_all_pairs() {
        let wgs = (120.0_f64, 30.0_f64);
        let gcj = CryptoSpace::WGS84.convert(CryptoSpace::GCJ02, wgs.0, wgs.1, true);
        let bd = CryptoSpace::WGS84.convert(CryptoSpace::BD09, wgs.0, wgs.1, true);

        let wgs_from_gcj = CryptoSpace::GCJ02.convert(CryptoSpace::WGS84, gcj.0, gcj.1, true);
        assert_approx_eq!(f64, wgs_from_gcj.0, wgs.0, epsilon = 1e-13);
        assert_approx_eq!(f64, wgs_from_gcj.1, wgs.1, epsilon = 1e-13);

        let wgs_from_bd = CryptoSpace::BD09.convert(CryptoSpace::WGS84, bd.0, bd.1, true);
        assert_approx_eq!(f64, wgs_from_bd.0, wgs.0, epsilon = 1e-13);
        assert_approx_eq!(f64, wgs_from_bd.1, wgs.1, epsilon = 1e-13);

        let gcj_from_bd = CryptoSpace::BD09.convert(CryptoSpace::GCJ02, bd.0, bd.1, true);
        assert_approx_eq!(f64, gcj_from_bd.0, gcj.0, epsilon = 1e-13);
        assert_approx_eq!(f64, gcj_from_bd.1, gcj.1, epsilon = 1e-13);

        assert_eq!(
            CryptoSpace::WGS84.convert(CryptoSpace::WGS84, wgs.0, wgs.1, false),
            wgs
        );
    }

    #[test]
    fn test_crypto_space_convert_f32() {
        let wgs = (120.0_f32, 30.0_f32);
        let bd = CryptoSpace::WGS84.convert(CryptoSpace::BD09, wgs.0, wgs.1, true);
        let recovered = CryptoSpace::BD09.convert(CryptoSpace::WGS84, bd.0, bd.1, true);
        assert_approx_eq!(f32, recovered.0, wgs.0, epsilon = 1e-5);
        assert_approx_eq!(f32, recovered.1, wgs.1, epsilon = 1e-5);
    }

    #[test]
    fn test_try_crypto_exact_non_convergence() {
        let err = try_crypto_exact(
            120.0_f64,
            30.0_f64,
            wgs84_to_gcj02,
            gcj02_to_wgs84,
            1e-20,
            &CryptoThresholdMode::LonLat,
            0,
        )
        .unwrap_err();
        assert_eq!(err, PyxisError::ConvergenceFailed { max_iter: 0 });
    }

    #[test]
    fn test_haversine_distance_antipodal_and_zero() {
        let r = 6_378_137.0_f64;
        assert_eq!(haversine_distance(120.0, 30.0, 120.0, 30.0, r), 0.0);
        let antipodal = haversine_distance(0.0, 0.0, 180.0, 0.0, r);
        assert!(antipodal.is_finite());
        assert_approx_eq!(f64, antipodal, core::f64::consts::PI * r, epsilon = 1e-8);
    }

    #[test]
    fn test_is_in_china() {
        assert!(is_in_china(120.0_f64, 30.0_f64));
        assert!(!is_in_china(-74.0_f64, 40.7_f64));
    }

    proptest! {
        #[test]
        fn test_wgs84_gcj02(lon in 72.004..137.8347f64, lat in 0.8293..55.8271f64) {
            let gcj = wgs84_to_gcj02(lon, lat);
            let out = crypto_exact(gcj.0, gcj.1, wgs84_to_gcj02, gcj02_to_wgs84, 1e-20, &CryptoThresholdMode::LonLat, 100);
            assert_approx_eq!(f64, out.0, lon, epsilon = 1e-13);
            assert_approx_eq!(f64, out.1, lat, epsilon = 1e-13);
        }
        #[test]
        fn test_wgs84_bd09(lon in 72.004..137.8347f64, lat in 0.8293..55.8271f64) {
            let bd = wgs84_to_bd09(lon, lat);
            let out = crypto_exact(bd.0, bd.1, wgs84_to_bd09, bd09_to_wgs84, 1e-20, &CryptoThresholdMode::LonLat, 100);
            assert_approx_eq!(f64, out.0, lon, epsilon = 1e-13);
            assert_approx_eq!(f64, out.1, lat, epsilon = 1e-13);
        }
        #[test]
        fn test_gcj02_bd09(lon in 72.004..137.8347f64, lat in 0.8293..55.8271f64) {
            let bd = gcj02_to_bd09(lon, lat);
            let out = crypto_exact(bd.0, bd.1, gcj02_to_bd09, bd09_to_gcj02, 1e-20, &CryptoThresholdMode::LonLat, 100);
            assert_approx_eq!(f64, out.0, lon, epsilon = 1e-13);
            assert_approx_eq!(f64, out.1, lat, epsilon = 1e-13);
        }
    }
}
