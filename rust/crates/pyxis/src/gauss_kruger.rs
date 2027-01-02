//! Projects geodetic coordinates using the Gauss-Krüger (Transverse Mercator)
//! projection.
//!
//! # Notes
//!
//! * Coordinates follow `(easting, northing)` = `(x, y)` order, matching PROJ
//!   (`+proj=tmerc`), [`crate::DatumCompensate`], and `pyxis-cli`.
//! * Chinese surveying literature often writes `(X = Northing, Y = Easting)`.
//!
//! # References
//!
//! * Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few
//!   nanometers. Journal of Geodesy, 85(8), 475–485.
//!
//! # Examples
//!
//! ```
//! use pyxis::{Ellipsoid, GaussKruger};
//!
//! let gk = GaussKruger::new(Ellipsoid::grs80(), 118.5_f64, 500_000.0, 0.0)?;
//! let (e, n) = gk.forward(118.19868034481004_f64, 25.502591181714727);
//! assert!((e - 469706.56912942487).abs() < 1e-8);
//! assert!((n - 2821763.831232311).abs() < 1e-8);
//! # Ok::<(), pyxis::PyxisError>(())
//! ```

use crate::primitive::num;
use crate::{Ellipsoid, GeoFloat, GeoWorkFloat, PyxisError};

/// Holds projected coordinates and local distortion factors returned by
/// [`GaussKruger::forward_with_factors`].
///
/// # Examples
///
/// ```
/// use pyxis::{Ellipsoid, GaussKruger};
///
/// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
/// let res = gk.forward_with_factors(120.0, 0.0);
/// assert_eq!(res.convergence, 0.0);
/// assert_eq!(res.scale, 1.0);
/// # Ok::<(), pyxis::PyxisError>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionResult<T> {
    /// Easting (`x`, in meters).
    pub easting: T,
    /// Northing (`y`, in meters).
    pub northing: T,
    /// Meridian convergence `γ` in degrees.
    pub convergence: T,
    /// Point scale factor `k` (dimensionless; equals `scale_factor` on the
    /// central meridian).
    pub scale: T,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct GaussKrugerParams<W: GeoWorkFloat> {
    ellipsoid: Ellipsoid<W>,
    central_meridian_deg: W,
    false_easting: W,
    false_northing: W,
    scale_factor: W,
}

#[cfg(feature = "serde")]
impl<W: GeoWorkFloat> From<GaussKruger<W>> for GaussKrugerParams<W> {
    fn from(value: GaussKruger<W>) -> Self {
        Self {
            ellipsoid: value.ellipsoid,
            central_meridian_deg: value.central_meridian_deg,
            false_easting: value.false_easting,
            false_northing: value.false_northing,
            scale_factor: value.scale_factor,
        }
    }
}

#[cfg(feature = "serde")]
impl<W: GeoWorkFloat> TryFrom<GaussKrugerParams<W>> for GaussKruger<W> {
    type Error = PyxisError;

    fn try_from(value: GaussKrugerParams<W>) -> Result<Self, Self::Error> {
        Self::with_scale(
            value.ellipsoid,
            value.central_meridian_deg,
            value.false_easting,
            value.false_northing,
            value.scale_factor,
        )
    }
}

/// Projects coordinates using the 6th-order Krüger `n`-series Gauss-Krüger
/// (Transverse Mercator) projection.
///
/// # Notes
///
/// * Output coordinates use `(easting, northing)` = `(x, y)` order, matching
///   PROJ (`+proj=tmerc`), [`crate::DatumCompensate`], and `pyxis-cli`.
/// * Chinese surveying literature often writes `(X = Northing, Y = Easting)`.
/// * All series coefficients and intermediate math run in `W: GeoWorkFloat`
///   (`f64` by default; designed for future `f128`), while [`Self::forward`],
///   [`Self::forward_with_factors`], and [`Self::inverse`] accept any `T:
///   GeoFloat<Work = W>`.
///
/// # References
///
/// * Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few
///   nanometers. Journal of Geodesy, 85(8), 475–485.
///
/// # Examples
///
/// ```
/// use pyxis::{Ellipsoid, GaussKruger};
///
/// let gk = GaussKruger::zone_3deg(Ellipsoid::cgcs2000(), 39, false)?;
/// let (e, n) = gk.forward(117.0_f64, 30.0);
/// assert!((e - 500_000.0).abs() < 1e-9);
/// let (lon, lat) = gk.inverse(e, n);
/// assert!((lon - 117.0).abs() < 1e-11);
/// assert!((lat - 30.0).abs() < 1e-11);
/// # Ok::<(), pyxis::PyxisError>(())
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        bound(
            serialize = "W: GeoWorkFloat + serde::Serialize",
            deserialize = "W: GeoWorkFloat + serde::Deserialize<'de>"
        ),
        try_from = "GaussKrugerParams<W>",
        into = "GaussKrugerParams<W>"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussKruger<W: GeoWorkFloat = f64> {
    ellipsoid: Ellipsoid<W>,
    central_meridian_deg: W,
    false_easting: W,
    false_northing: W,
    scale_factor: W,
    rectifying_radius: W,
    alpha: [W; 6],
    beta: [W; 6],
}

fn wrap_lon_deg<W: GeoWorkFloat>(lon_deg: W) -> W {
    let full = num!(W, 360.0);
    let half = num!(W, 180.0);
    let mut wrapped = ((lon_deg + half) % full + full) % full - half;
    if wrapped <= -half {
        wrapped += full;
    }
    wrapped
}

fn krueger_series<W: GeoWorkFloat>(ellipsoid: &Ellipsoid<W>) -> (W, [W; 6], [W; 6]) {
    let f = ellipsoid.flattening();
    let n = f / (W::TWO - f);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;

    let rectifying_radius = (ellipsoid.semi_major_axis() / (W::ONE + n))
        * (W::ONE + n2 / num!(W, 4) + n4 / num!(W, 64) + n6 / num!(W, 256));

    let alpha = [
        n * num!(W, 1) / num!(W, 2) - n2 * num!(W, 2) / num!(W, 3)
            + n3 * num!(W, 5) / num!(W, 16)
            + n4 * num!(W, 41) / num!(W, 180)
            - n5 * num!(W, 127) / num!(W, 288)
            + n6 * num!(W, 7891) / num!(W, 37800),
        n2 * num!(W, 13) / num!(W, 48) - n3 * num!(W, 3) / num!(W, 5)
            + n4 * num!(W, 557) / num!(W, 1440)
            + n5 * num!(W, 281) / num!(W, 630)
            - n6 * num!(W, 1_983_433) / num!(W, 1_935_360),
        n3 * num!(W, 61) / num!(W, 240) - n4 * num!(W, 103) / num!(W, 140)
            + n5 * num!(W, 15061) / num!(W, 26880)
            + n6 * num!(W, 167_603) / num!(W, 181_440),
        n4 * num!(W, 49561) / num!(W, 161_280) - n5 * num!(W, 179) / num!(W, 168)
            + n6 * num!(W, 6_601_661) / num!(W, 7_257_600),
        n5 * num!(W, 34729) / num!(W, 80640) - n6 * num!(W, 3_418_889) / num!(W, 1_995_840),
        n6 * num!(W, 212_378_941) / num!(W, 319_334_400),
    ];

    let beta = [
        n * num!(W, 1) / num!(W, 2) - n2 * num!(W, 2) / num!(W, 3) + n3 * num!(W, 37) / num!(W, 96)
            - n4 / num!(W, 360)
            - n5 * num!(W, 81) / num!(W, 512)
            + n6 * num!(W, 96199) / num!(W, 604_800),
        n2 / num!(W, 48) + n3 / num!(W, 15) - n4 * num!(W, 437) / num!(W, 1440)
            + n5 * num!(W, 46) / num!(W, 105)
            - n6 * num!(W, 1_118_711) / num!(W, 3_870_720),
        n3 * num!(W, 17) / num!(W, 480)
            - n4 * num!(W, 37) / num!(W, 840)
            - n5 * num!(W, 209) / num!(W, 4480)
            + n6 * num!(W, 5569) / num!(W, 90720),
        n4 * num!(W, 4397) / num!(W, 161_280)
            - n5 * num!(W, 11) / num!(W, 504)
            - n6 * num!(W, 830_251) / num!(W, 7_257_600),
        n5 * num!(W, 4583) / num!(W, 161_280) - n6 * num!(W, 108_847) / num!(W, 3_991_680),
        n6 * num!(W, 20_648_693) / num!(W, 638_668_800),
    ];

    (rectifying_radius, alpha, beta)
}

impl<W: GeoWorkFloat> GaussKruger<W> {
    /// Creates a [`GaussKruger`] projection (`scale_factor = 1.0`).
    ///
    /// # Arguments
    ///
    /// * `ellipsoid` - Reference [`Ellipsoid`].
    /// * `central_meridian_deg` - Central meridian longitude in degrees.
    /// * `false_easting` - False easting in meters (typically `500_000.0`).
    /// * `false_northing` - False northing in meters (`0.0` in Northern
    ///   Hemisphere).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidGaussKruger`] if any parameter is
    /// non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 117.0, 500_000.0, 0.0)?;
    /// assert_eq!(gk.scale_factor(), 1.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn new(
        ellipsoid: Ellipsoid<W>,
        central_meridian_deg: W,
        false_easting: W,
        false_northing: W,
    ) -> Result<Self, PyxisError> {
        Self::with_scale(
            ellipsoid,
            central_meridian_deg,
            false_easting,
            false_northing,
            W::ONE,
        )
    }

    /// Creates a Transverse Mercator / Gauss-Krüger projection with a custom
    /// central-meridian `scale_factor`.
    ///
    /// # Arguments
    ///
    /// * `ellipsoid` - Reference [`Ellipsoid`].
    /// * `central_meridian_deg` - Central meridian longitude in degrees.
    /// * `false_easting` - False easting in meters.
    /// * `false_northing` - False northing in meters.
    /// * `scale_factor` - Scale factor on the central meridian (`1.0` for
    ///   Gauss-Krüger, `0.9996` for UTM).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidGaussKruger`] if any parameter is
    /// non-finite or `scale_factor <= 0`.
    ///
    /// # Examples
    ///
    /// Basic usage:
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let utm = GaussKruger::with_scale(Ellipsoid::wgs84(), 153.0, 500_000.0, 10_000_000.0, 0.9996)?;
    /// assert_eq!(utm.scale_factor(), 0.9996);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    ///
    /// Non-positive scale factor returns an error:
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger, PyxisError};
    ///
    /// let err = GaussKruger::with_scale(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0, 0.0).unwrap_err();
    /// assert!(matches!(err, PyxisError::InvalidGaussKruger { .. }));
    /// ```
    pub fn with_scale(
        ellipsoid: Ellipsoid<W>,
        central_meridian_deg: W,
        false_easting: W,
        false_northing: W,
        scale_factor: W,
    ) -> Result<Self, PyxisError> {
        if !central_meridian_deg.is_finite()
            || !false_easting.is_finite()
            || !false_northing.is_finite()
            || !scale_factor.is_finite()
        {
            return Err(PyxisError::InvalidGaussKruger {
                reason: "parameters must be finite",
            });
        }
        if scale_factor <= W::zero() {
            return Err(PyxisError::InvalidGaussKruger {
                reason: "scale_factor must be positive",
            });
        }

        let (rectifying_radius, alpha, beta) = krueger_series(&ellipsoid);
        Ok(Self {
            ellipsoid,
            central_meridian_deg,
            false_easting,
            false_northing,
            scale_factor,
            rectifying_radius,
            alpha,
            beta,
        })
    }

    /// Creates a standard 3-degree Gauss-Krüger zone projection.
    ///
    /// # Arguments
    ///
    /// * `ellipsoid` - Reference [`Ellipsoid`].
    /// * `zone` - 3-degree zone number in `1..=120`.
    /// * `with_zone_prefix` - Prepends `zone * 1_000_000` to `false_easting`
    ///   when `true`.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidGaussKruger`] if `zone` is outside
    /// `1..=120`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::zone_3deg(Ellipsoid::<f64>::cgcs2000(), 39, true)?;
    /// assert_eq!(gk.central_meridian_deg(), 117.0);
    /// assert_eq!(gk.false_easting(), 39_500_000.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn zone_3deg(
        ellipsoid: Ellipsoid<W>,
        zone: u16,
        with_zone_prefix: bool,
    ) -> Result<Self, PyxisError> {
        if !(1..=120).contains(&zone) {
            return Err(PyxisError::InvalidGaussKruger {
                reason: "3-degree zone must be in 1..=120",
            });
        }
        let central_meridian_deg = wrap_lon_deg(num!(W, 3_u32 * u32::from(zone)));
        let prefix = if with_zone_prefix {
            u64::from(zone) * 1_000_000
        } else {
            0
        };
        let false_easting = num!(W, 500_000_u64 + prefix);
        Self::new(ellipsoid, central_meridian_deg, false_easting, W::zero())
    }

    /// Creates a standard 6-degree Gauss-Krüger zone projection.
    ///
    /// # Arguments
    ///
    /// * `ellipsoid` - Reference [`Ellipsoid`].
    /// * `zone` - 6-degree zone number in `1..=60`.
    /// * `with_zone_prefix` - Prepends `zone * 1_000_000` to `false_easting`
    ///   when `true`.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidGaussKruger`] if `zone` is outside
    /// `1..=60`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::zone_6deg(Ellipsoid::<f64>::cgcs2000(), 20, false)?;
    /// assert_eq!(gk.central_meridian_deg(), 117.0);
    /// assert_eq!(gk.false_easting(), 500_000.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn zone_6deg(
        ellipsoid: Ellipsoid<W>,
        zone: u16,
        with_zone_prefix: bool,
    ) -> Result<Self, PyxisError> {
        if !(1..=60).contains(&zone) {
            return Err(PyxisError::InvalidGaussKruger {
                reason: "6-degree zone must be in 1..=60",
            });
        }
        let central_meridian_deg = wrap_lon_deg(num!(W, 6_i32 * i32::from(zone) - 3));
        let prefix = if with_zone_prefix {
            u64::from(zone) * 1_000_000
        } else {
            0
        };
        let false_easting = num!(W, 500_000_u64 + prefix);
        Self::new(ellipsoid, central_meridian_deg, false_easting, W::zero())
    }

    /// Returns the reference [`Ellipsoid`].
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
    /// assert_eq!(gk.ellipsoid().semi_major_axis(), 6_378_137.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub const fn ellipsoid(&self) -> &Ellipsoid<W> { &self.ellipsoid }

    /// Returns the central meridian in degrees.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
    /// assert_eq!(gk.central_meridian_deg(), 120.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub const fn central_meridian_deg(&self) -> W { self.central_meridian_deg }

    /// Returns the false easting in meters.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
    /// assert_eq!(gk.false_easting(), 500_000.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub const fn false_easting(&self) -> W { self.false_easting }

    /// Returns the false northing in meters.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
    /// assert_eq!(gk.false_northing(), 0.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub const fn false_northing(&self) -> W { self.false_northing }

    /// Returns the central-meridian scale factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
    /// assert_eq!(gk.scale_factor(), 1.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub const fn scale_factor(&self) -> W { self.scale_factor }

    fn tau_prime_from_tau(&self, tau: W) -> W {
        let e = self.ellipsoid.eccentricity();
        if e == W::zero() {
            return tau;
        }
        let t1 = (W::ONE + tau * tau).sqrt();
        let sigma = (e * (e * tau / t1).atanh()).sinh();
        tau * (W::ONE + sigma * sigma).sqrt() - sigma * t1
    }

    fn forward_work(&self, lon_deg: W, lat_deg: W) -> ProjectionResult<W> {
        let a = self.ellipsoid.semi_major_axis();
        let e2 = self.ellipsoid.eccentricity2();
        let k0_a = self.scale_factor * self.rectifying_radius;

        let dlon_deg = wrap_lon_deg(lon_deg - self.central_meridian_deg);
        let dlon = dlon_deg.to_radians();

        if lat_deg.abs() >= num!(W, 90.0) {
            let sign = if lat_deg >= W::zero() {
                W::ONE
            } else {
                -W::ONE
            };
            let xi_p = sign * W::FRAC_PI_2();
            let mut xi = xi_p;
            let mut p = W::ONE;
            for (idx, &a_j) in self.alpha.iter().enumerate() {
                let two_j = num!(W, 2 * (idx + 1));
                let arg = two_j * xi_p;
                xi += a_j * arg.sin();
                p += two_j * a_j * arg.cos();
            }
            let easting = self.false_easting;
            let northing = self.false_northing + k0_a * xi;
            let convergence = sign * dlon_deg;
            let scale = self.scale_factor;
            return ProjectionResult {
                easting,
                northing,
                convergence,
                scale,
            };
        }

        let phi = lat_deg.to_radians();
        let (sin_phi, cos_phi) = phi.sin_cos();
        let (sin_dlon, cos_dlon) = dlon.sin_cos();
        let tau = sin_phi / cos_phi;
        let tau_p = self.tau_prime_from_tau(tau);

        let hypot_p = tau_p.hypot(cos_dlon);
        let xi_p = tau_p.atan2(cos_dlon);
        let eta_p = (sin_dlon / hypot_p).asinh();

        let mut xi = xi_p;
        let mut eta = eta_p;
        let mut p = W::ONE;
        let mut q = W::zero();

        for (idx, &a_j) in self.alpha.iter().enumerate() {
            let two_j = num!(W, 2 * (idx + 1));
            let (sin_2j_xi, cos_2j_xi) = (two_j * xi_p).sin_cos();
            let sinh_2j_eta = (two_j * eta_p).sinh();
            let cosh_2j_eta = (two_j * eta_p).cosh();

            xi += a_j * sin_2j_xi * cosh_2j_eta;
            eta += a_j * cos_2j_xi * sinh_2j_eta;
            p += two_j * a_j * cos_2j_xi * cosh_2j_eta;
            q += two_j * a_j * sin_2j_xi * sinh_2j_eta;
        }

        let easting = self.false_easting + k0_a * eta;
        let northing = self.false_northing + k0_a * xi;

        let gamma_p = (sin_dlon * tau_p).atan2(cos_dlon * (W::ONE + tau_p * tau_p).sqrt());
        let gamma_pp = q.atan2(p);
        let convergence = (gamma_p + gamma_pp).to_degrees();

        let k_p = (W::ONE - e2 * sin_phi * sin_phi).sqrt() * (W::ONE + tau * tau).sqrt() / hypot_p;
        let k_pp = (self.rectifying_radius / a) * p.hypot(q);
        let scale = self.scale_factor * k_p * k_pp;

        ProjectionResult {
            easting,
            northing,
            convergence,
            scale,
        }
    }

    /// Projects geodetic `(lon_deg, lat_deg)` to `(easting, northing)`.
    ///
    /// # Arguments
    ///
    /// * `lon_deg` - Geodetic longitude in degrees.
    /// * `lat_deg` - Geodetic latitude in degrees.
    ///
    /// # Returns
    ///
    /// A tuple `(easting, northing)` in meters.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::grs80(), 118.5_f64, 500_000.0, 0.0)?;
    /// let (e, n) = gk.forward(118.19868034481004_f64, 25.502591181714727);
    /// assert!((e - 469706.56912942487).abs() < 1e-8);
    /// assert!((n - 2821763.831232311).abs() < 1e-8);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn forward<T: GeoFloat<Work = W>>(&self, lon_deg: T, lat_deg: T) -> (T, T) {
        let res = self.forward_work(lon_deg.to_work(), lat_deg.to_work());
        (T::from_work(res.easting), T::from_work(res.northing))
    }

    /// Projects geodetic `(lon_deg, lat_deg)` and computes meridian convergence
    /// and point scale factor.
    ///
    /// # Arguments
    ///
    /// * `lon_deg` - Geodetic longitude in degrees.
    /// * `lat_deg` - Geodetic latitude in degrees.
    ///
    /// # Returns
    ///
    /// A [`ProjectionResult`] containing easting, northing, convergence
    /// (degrees), and point scale factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0)?;
    /// let res = gk.forward_with_factors(120.0, 0.0);
    /// assert_eq!(res.convergence, 0.0);
    /// assert_eq!(res.scale, 1.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn forward_with_factors<T: GeoFloat<Work = W>>(
        &self,
        lon_deg: T,
        lat_deg: T,
    ) -> ProjectionResult<T> {
        let res = self.forward_work(lon_deg.to_work(), lat_deg.to_work());
        ProjectionResult {
            easting: T::from_work(res.easting),
            northing: T::from_work(res.northing),
            convergence: T::from_work(res.convergence),
            scale: T::from_work(res.scale),
        }
    }

    fn inverse_work(&self, easting: W, northing: W) -> (W, W) {
        let e = self.ellipsoid.eccentricity();
        let e2 = self.ellipsoid.eccentricity2();
        let k0_a = self.scale_factor * self.rectifying_radius;

        let xi = (northing - self.false_northing) / k0_a;
        let eta = (easting - self.false_easting) / k0_a;

        let mut xi_p = xi;
        let mut eta_p = eta;
        for (idx, &b_j) in self.beta.iter().enumerate() {
            let two_j = num!(W, 2 * (idx + 1));
            let (sin_2j_xi, cos_2j_xi) = (two_j * xi).sin_cos();
            let sinh_2j_eta = (two_j * eta).sinh();
            let cosh_2j_eta = (two_j * eta).cosh();

            xi_p -= b_j * sin_2j_xi * cosh_2j_eta;
            eta_p -= b_j * cos_2j_xi * sinh_2j_eta;
        }

        let sinh_eta_p = eta_p.sinh();
        let (sin_xi_p, cos_xi_p) = xi_p.sin_cos();

        if sinh_eta_p == W::zero() && cos_xi_p.abs() <= W::epsilon() {
            let lat_deg = if xi_p >= W::zero() {
                num!(W, 90.0)
            } else {
                num!(W, -90.0)
            };
            return (wrap_lon_deg(self.central_meridian_deg), lat_deg);
        }

        let dlon = sinh_eta_p.atan2(cos_xi_p);
        let tau_p = sin_xi_p / sinh_eta_p.hypot(cos_xi_p);

        let tau = if e == W::zero() {
            tau_p
        } else {
            let mut tau = tau_p;
            let one_minus_e2 = W::ONE - e2;
            for _ in 0..10 {
                let tau_p_i = self.tau_prime_from_tau(tau);
                let dtau = (tau_p - tau_p_i) / (W::ONE + tau_p_i * tau_p_i).sqrt()
                    * (W::ONE + one_minus_e2 * tau * tau)
                    / (one_minus_e2 * (W::ONE + tau * tau).sqrt());
                tau += dtau;
                if dtau.abs() <= W::epsilon() * (W::ONE + tau.abs()) {
                    break;
                }
            }
            tau
        };

        let lat_deg = tau.atan().to_degrees();
        let lon_deg = wrap_lon_deg(self.central_meridian_deg + dlon.to_degrees());
        (lon_deg, lat_deg)
    }

    /// Inverse-projects `(easting, northing)` back to geodetic `(lon_deg,
    /// lat_deg)`.
    ///
    /// # Arguments
    ///
    /// * `easting` - Projected easting (`x`) in meters.
    /// * `northing` - Projected northing (`y`) in meters.
    ///
    /// # Returns
    ///
    /// A tuple `(lon_deg, lat_deg)` in degrees.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::{Ellipsoid, GaussKruger};
    ///
    /// let gk = GaussKruger::new(Ellipsoid::grs80(), 118.5_f64, 500_000.0, 0.0)?;
    /// let (lon, lat) = gk.inverse(469706.56912942487_f64, 2821763.831232311);
    /// assert!((lon - 118.19868034481004).abs() < 1e-11);
    /// assert!((lat - 25.502591181714727).abs() < 1e-11);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn inverse<T: GeoFloat<Work = W>>(&self, easting: T, northing: T) -> (T, T) {
        let (lon, lat) = self.inverse_work(easting.to_work(), northing.to_work());
        (T::from_work(lon), T::from_work(lat))
    }
}

fn zone_from_lon_3deg_work<W: GeoWorkFloat>(lon_deg: W) -> u16 {
    let lon = wrap_lon_deg(lon_deg);
    let lon_pos = if lon < W::zero() {
        lon + num!(W, 360.0)
    } else {
        lon
    };
    let shifted = (lon_pos + num!(W, 1.5)) / num!(W, 3.0);
    let idx = num_traits::ToPrimitive::to_u16(&shifted.floor()).unwrap_or(1);
    if idx == 0 {
        120
    } else if idx > 120 {
        idx - 120
    } else {
        idx
    }
}

/// Returns the 3-degree Gauss-Krüger zone number (`1..=120`) containing
/// `lon_deg`.
///
/// # Arguments
///
/// * `lon_deg` - Geodetic longitude in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::zone_from_lon_3deg;
///
/// assert_eq!(zone_from_lon_3deg(118.19868_f64), 39);
/// ```
pub fn zone_from_lon_3deg<T: GeoFloat>(lon_deg: T) -> u16 {
    zone_from_lon_3deg_work(lon_deg.to_work())
}

fn zone_from_lon_6deg_work<W: GeoWorkFloat>(lon_deg: W) -> u16 {
    let lon = wrap_lon_deg(lon_deg);
    let lon_pos = if lon < W::zero() {
        lon + num!(W, 360.0)
    } else {
        lon
    };
    let idx = num_traits::ToPrimitive::to_u16(&(lon_pos / num!(W, 6.0)).floor()).unwrap_or(0) + 1;
    if idx > 60 { 60 } else { idx }
}

/// Returns the 6-degree Gauss-Krüger zone number (`1..=60`) containing
/// `lon_deg`.
///
/// # Arguments
///
/// * `lon_deg` - Geodetic longitude in degrees.
///
/// # Examples
///
/// ```
/// use pyxis::zone_from_lon_6deg;
///
/// assert_eq!(zone_from_lon_6deg(118.19868_f64), 20);
/// ```
pub fn zone_from_lon_6deg<T: GeoFloat>(lon_deg: T) -> u16 {
    zone_from_lon_6deg_work(lon_deg.to_work())
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_proj_reference_points() {
        // 1. Dehua (GRS80, lon_0=118.5, k=1, E0=500000, N0=0)
        let gk_dehua = GaussKruger::new(Ellipsoid::grs80(), 118.5, 500_000.0, 0.0).unwrap();
        let (e, n) = gk_dehua.forward(118.19868034481004, 25.502591181714727);
        assert_approx_eq!(f64, e, 469706.56912942487, epsilon = 1e-8);
        assert_approx_eq!(f64, n, 2821763.831232311, epsilon = 1e-8);
        let (lon, lat) = gk_dehua.inverse(e, n);
        assert_approx_eq!(f64, lon, 118.19868034481004, epsilon = 1e-11);
        assert_approx_eq!(f64, lat, 25.502591181714727, epsilon = 1e-11);

        // 2. Sydney UTM Zone 56S (WGS84, lon_0=153, k=0.9996, E0=500000,
        //    N0=10000000)
        let utm_56s =
            GaussKruger::with_scale(Ellipsoid::wgs84(), 153.0, 500_000.0, 10_000_000.0, 0.9996)
                .unwrap();
        let (e, n) = utm_56s.forward(151.2093, -33.8688);
        assert_approx_eq!(f64, e, 334368.633648097, epsilon = 1e-8);
        assert_approx_eq!(f64, n, 6250948.345385009, epsilon = 1e-8);
        let (lon, lat) = utm_56s.inverse(e, n);
        assert_approx_eq!(f64, lon, 151.2093, epsilon = 1e-11);
        assert_approx_eq!(f64, lat, -33.8688, epsilon = 1e-11);

        // 3. Krasovsky 1940 (lon_0=120, k=1, E0=500000, N0=0)
        let gk_krass =
            GaussKruger::new(Ellipsoid::krasovsky_1940(), 120.0, 500_000.0, 0.0).unwrap();
        let (e, n) = gk_krass.forward(121.5, 31.2);
        assert_approx_eq!(f64, e, 642966.5622101967, epsilon = 1e-8);
        assert_approx_eq!(f64, n, 3454179.4887111792, epsilon = 1e-8);
        let (lon, lat) = gk_krass.inverse(e, n);
        assert_approx_eq!(f64, lon, 121.5, epsilon = 1e-11);
        assert_approx_eq!(f64, lat, 31.2, epsilon = 1e-11);

        // 4. Wide longitude offset (dlon=18 deg, WGS84, lon_0=117)
        let gk_wide = GaussKruger::new(Ellipsoid::wgs84(), 117.0, 500_000.0, 0.0).unwrap();
        let (e, n) = gk_wide.forward(135.0, 45.0);
        assert_approx_eq!(f64, e, 1918924.1869148703, epsilon = 1e-7);
        assert_approx_eq!(f64, n, 5145198.241625738, epsilon = 1e-7);
        let (lon, lat) = gk_wide.inverse(e, n);
        assert_approx_eq!(f64, lon, 135.0, epsilon = 1e-10);
        assert_approx_eq!(f64, lat, 45.0, epsilon = 1e-10);
    }

    #[test]
    fn test_poles_equator_central_meridian_and_sphere() {
        let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0).unwrap();

        let eq = gk.forward_with_factors(120.0, 0.0);
        assert_approx_eq!(f64, eq.easting, 500_000.0, epsilon = 1e-12);
        assert_approx_eq!(f64, eq.northing, 0.0, epsilon = 1e-12);
        assert_approx_eq!(f64, eq.convergence, 0.0, epsilon = 1e-12);
        assert_approx_eq!(f64, eq.scale, 1.0, epsilon = 1e-12);

        let np = gk.forward_with_factors(125.0, 90.0);
        assert_approx_eq!(f64, np.easting, 500_000.0, epsilon = 1e-9);
        assert_approx_eq!(f64, np.convergence, 5.0, epsilon = 1e-9);
        assert_approx_eq!(f64, np.scale, 1.0, epsilon = 1e-9);
        let (_, np_lat) = gk.inverse(np.easting, np.northing);
        assert_approx_eq!(f64, np_lat, 90.0, epsilon = 1e-11);

        let sp = gk.forward_with_factors(125.0, -90.0);
        assert_approx_eq!(f64, sp.northing, -np.northing, epsilon = 1e-8);
        let (_, sp_lat) = gk.inverse(sp.easting, sp.northing);
        assert_approx_eq!(f64, sp_lat, -90.0, epsilon = 1e-11);

        let gk_sphere =
            GaussKruger::new(Ellipsoid::sphere(6_371_000.0).unwrap(), 0.0, 0.0, 0.0).unwrap();
        let (se, sn) = gk_sphere.forward(3.0, 45.0);
        let (slon, slat) = gk_sphere.inverse(se, sn);
        assert_approx_eq!(f64, slon, 3.0, epsilon = 1e-11);
        assert_approx_eq!(f64, slat, 45.0, epsilon = 1e-11);
    }

    #[test]
    fn test_zones_and_f32_api() {
        assert_eq!(zone_from_lon_3deg(118.19868_f64), 39);
        assert_eq!(zone_from_lon_6deg(118.19868_f64), 20);

        let z3 = GaussKruger::zone_3deg(Ellipsoid::<f64>::cgcs2000(), 39, true).unwrap();
        assert_eq!(z3.central_meridian_deg(), 117.0);
        assert_eq!(z3.false_easting(), 39_500_000.0);

        let z6 = GaussKruger::zone_6deg(Ellipsoid::cgcs2000(), 20, false).unwrap();
        assert_eq!(z6.central_meridian_deg(), 117.0);
        assert_eq!(z6.false_easting(), 500_000.0);

        let (e, n) = z6.forward(118.2_f32, 25.5_f32);
        let (lon, lat) = z6.inverse(e, n);
        assert_approx_eq!(f32, lon, 118.2_f32, epsilon = 1e-4);
        assert_approx_eq!(f32, lat, 25.5_f32, epsilon = 1e-4);
    }

    #[test]
    fn test_validation_errors() {
        assert!(matches!(
            GaussKruger::with_scale(Ellipsoid::wgs84(), 120.0, 500_000.0, 0.0, 0.0),
            Err(PyxisError::InvalidGaussKruger { .. })
        ));
        assert!(matches!(
            GaussKruger::new(Ellipsoid::wgs84(), f64::NAN, 500_000.0, 0.0),
            Err(PyxisError::InvalidGaussKruger { .. })
        ));
        assert!(matches!(
            GaussKruger::zone_3deg(Ellipsoid::<f64>::wgs84(), 0, false),
            Err(PyxisError::InvalidGaussKruger { .. })
        ));
        assert!(matches!(
            GaussKruger::zone_6deg(Ellipsoid::<f64>::wgs84(), 61, false),
            Err(PyxisError::InvalidGaussKruger { .. })
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_serde_roundtrip() {
        let gk = GaussKruger::new(Ellipsoid::wgs84(), 117.0, 500_000.0, 0.0).unwrap();
        let json = serde_json::to_string(&gk).unwrap();
        let decoded: GaussKruger<f64> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.central_meridian_deg(), 117.0);
        assert_eq!(decoded.false_easting(), 500_000.0);

        let (e1, n1) = gk.forward(118.0, 30.0);
        let (e2, n2) = decoded.forward(118.0, 30.0);
        assert_approx_eq!(f64, e1, e2, epsilon = 1e-9);
        assert_approx_eq!(f64, n1, n2, epsilon = 1e-9);

        let invalid = r#"{"ellipsoid":{"semi_major_axis":6378137.0,"semi_minor_axis":6356752.314245},"central_meridian_deg":117.0,"false_easting":500000.0,"false_northing":0.0,"scale_factor":0.0}"#;
        assert!(serde_json::from_str::<GaussKruger<f64>>(invalid).is_err());
    }

    proptest! {
        #[test]
        fn test_roundtrip_wide(
            dlon in -30.0_f64..=30.0,
            lat in -85.0_f64..=85.0,
            lon0 in -180.0_f64..=180.0,
        ) {
            let gk = GaussKruger::new(Ellipsoid::wgs84(), lon0, 500_000.0, 0.0).unwrap();
            let lon = wrap_lon_deg(lon0 + dlon);
            let (e, n) = gk.forward(lon, lat);
            let (out_lon, out_lat) = gk.inverse(e, n);
            assert_approx_eq!(f64, wrap_lon_deg(out_lon - lon), 0.0, epsilon = 1e-9);
            assert_approx_eq!(f64, out_lat, lat, epsilon = 1e-9);
        }
    }
}
