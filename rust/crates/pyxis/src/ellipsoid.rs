//! Defines reference ellipsoid geometry, standard presets, and curvature radii.
//!
//! # Examples
//!
//! ```
//! use pyxis::Ellipsoid;
//!
//! let wgs84 = Ellipsoid::<f64>::wgs84();
//! assert_eq!(wgs84.semi_major_axis(), 6_378_137.0);
//! ```

use crate::primitive::num;
use crate::{GeoFloat, GeoWorkFloat, PyxisError};

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct EllipsoidParams<W> {
    semi_major_axis: W,
    semi_minor_axis: W,
}

#[cfg(feature = "serde")]
impl<W: GeoWorkFloat> From<Ellipsoid<W>> for EllipsoidParams<W> {
    fn from(value: Ellipsoid<W>) -> Self {
        Self {
            semi_major_axis: value.semi_major_axis,
            semi_minor_axis: value.semi_minor_axis,
        }
    }
}

#[cfg(feature = "serde")]
impl<W: GeoWorkFloat> TryFrom<EllipsoidParams<W>> for Ellipsoid<W> {
    type Error = PyxisError;

    fn try_from(value: EllipsoidParams<W>) -> Result<Self, Self::Error> {
        Self::from_semi_axis(value.semi_major_axis, value.semi_minor_axis)
    }
}

/// Represents a reference ellipsoid with semi-major axis `a`, semi-minor axis `b`, eccentricity `e`, squared eccentricity `e²`, flattening `f`, and inverse flattening `1/f`.
///
/// # Notes
///
/// Defaults to `f64` working precision ([`GeoWorkFloat`]) so radii and
/// flattening parameters do not suffer `f32` precision loss, while remaining
/// extensible to future `f128`.
///
/// # Examples
///
/// ```
/// use pyxis::Ellipsoid;
///
/// let ellipsoid = Ellipsoid::<f64>::wgs84();
/// assert_eq!(ellipsoid.semi_major_axis(), 6_378_137.0);
/// assert!((ellipsoid.eccentricity() - 0.081819190842622).abs() < 1e-12);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(
        bound(
            serialize = "W: GeoWorkFloat + serde::Serialize",
            deserialize = "W: GeoWorkFloat + serde::Deserialize<'de>"
        ),
        try_from = "EllipsoidParams<W>",
        into = "EllipsoidParams<W>"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid<W: GeoWorkFloat = f64> {
    semi_major_axis: W,
    semi_minor_axis: W,
    eccentricity: W,
    eccentricity2: W,
    flattening: W,
    inverse_flattening: W,
}

impl<W: GeoWorkFloat> Ellipsoid<W> {
    /// Creates a new [`Ellipsoid`] from semi-major axis (`a`) and inverse flattening (`1/f`).
    ///
    /// Pass `W::infinity()` for `inverse_flattening` to construct a sphere.
    ///
    /// # Arguments
    ///
    /// * `semi_major_axis` - Semi-major axis `a` in meters; must be finite and positive.
    /// * `inverse_flattening` - Inverse flattening `1/f`; must be `> 1.0` or `+inf`.
    ///
    /// # Returns
    ///
    /// A validated [`Ellipsoid`] instance.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidEllipsoid`] if `semi_major_axis` is not
    /// finite and positive, or if `inverse_flattening` is neither `+inf` nor
    /// finite and greater than `1.0`.
    ///
    /// # Examples
    ///
    /// Basic usage:
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let ellipsoid = Ellipsoid::from_semi_major_and_invf(6_378_137.0, 298.257223563)?;
    /// assert!((ellipsoid.eccentricity() - 0.081819190842622).abs() < 1e-12);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    ///
    /// Non-positive axis returns an error:
    ///
    /// ```
    /// use pyxis::{Ellipsoid, PyxisError};
    ///
    /// let err = Ellipsoid::from_semi_major_and_invf(0.0, 298.257).unwrap_err();
    /// assert!(matches!(err, PyxisError::InvalidEllipsoid { .. }));
    /// ```
    pub fn from_semi_major_and_invf(
        semi_major_axis: W,
        inverse_flattening: W,
    ) -> Result<Self, PyxisError> {
        if !semi_major_axis.is_finite() || semi_major_axis <= W::zero() {
            return Err(PyxisError::InvalidEllipsoid {
                reason: "semi_major_axis must be finite and positive",
            });
        }

        if inverse_flattening.is_infinite() && inverse_flattening.is_sign_positive() {
            return Ok(Self {
                semi_major_axis,
                semi_minor_axis: semi_major_axis,
                eccentricity: W::zero(),
                eccentricity2: W::zero(),
                flattening: W::zero(),
                inverse_flattening,
            });
        }

        if !inverse_flattening.is_finite() || inverse_flattening <= W::ONE {
            return Err(PyxisError::InvalidEllipsoid {
                reason: "inverse_flattening must be > 1.0 or +inf",
            });
        }

        let flattening = W::ONE / inverse_flattening;
        let semi_minor_axis = semi_major_axis * (W::ONE - flattening);
        let eccentricity2 = W::TWO * flattening - flattening * flattening;
        let eccentricity = eccentricity2.sqrt();

        Ok(Self {
            semi_major_axis,
            semi_minor_axis,
            eccentricity,
            eccentricity2,
            flattening,
            inverse_flattening,
        })
    }

    /// Creates an [`Ellipsoid`] from semi-major axis (`a`) and semi-minor axis (`b`).
    ///
    /// # Arguments
    ///
    /// * `semi_major_axis` - Semi-major axis `a` in meters; must be finite and positive.
    /// * `semi_minor_axis` - Semi-minor axis `b` in meters; must be finite, positive, and `<= semi_major_axis`.
    ///
    /// # Returns
    ///
    /// A validated [`Ellipsoid`] instance.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidEllipsoid`] if either axis is not finite
    /// and positive, or if `semi_minor_axis > semi_major_axis`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let ellipsoid = Ellipsoid::from_semi_axis(6_378_137.0, 6_356_752.314245)?;
    /// assert!((ellipsoid.eccentricity() - 0.081819190842622).abs() < 1e-6);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn from_semi_axis(semi_major_axis: W, semi_minor_axis: W) -> Result<Self, PyxisError> {
        if !semi_major_axis.is_finite() || semi_major_axis <= W::zero() {
            return Err(PyxisError::InvalidEllipsoid {
                reason: "semi_major_axis must be finite and positive",
            });
        }
        if !semi_minor_axis.is_finite() || semi_minor_axis <= W::zero() {
            return Err(PyxisError::InvalidEllipsoid {
                reason: "semi_minor_axis must be finite and positive",
            });
        }
        if semi_minor_axis > semi_major_axis {
            return Err(PyxisError::InvalidEllipsoid {
                reason: "semi_minor_axis must not exceed semi_major_axis",
            });
        }

        if semi_minor_axis == semi_major_axis {
            return Ok(Self {
                semi_major_axis,
                semi_minor_axis,
                eccentricity: W::zero(),
                eccentricity2: W::zero(),
                flattening: W::zero(),
                inverse_flattening: W::infinity(),
            });
        }

        let flattening = (semi_major_axis - semi_minor_axis) / semi_major_axis;
        let inverse_flattening = W::ONE / flattening;
        let eccentricity2 = W::TWO * flattening - flattening.powi(2);
        let eccentricity = eccentricity2.sqrt();

        Ok(Self {
            semi_major_axis,
            semi_minor_axis,
            eccentricity,
            eccentricity2,
            flattening,
            inverse_flattening,
        })
    }

    /// Creates a spherical reference surface with the given `radius`.
    ///
    /// # Arguments
    ///
    /// * `radius` - Sphere radius in meters; must be finite and positive.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidEllipsoid`] if `radius` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let s = Ellipsoid::sphere(6_371_000.0)?;
    /// assert_eq!(s.eccentricity(), 0.0);
    /// # Ok::<(), pyxis::PyxisError>(())
    /// ```
    pub fn sphere(radius: W) -> Result<Self, PyxisError> {
        Self::from_semi_major_and_invf(radius, W::infinity())
    }

    /// Creates the `WGS84` reference ellipsoid (`a = 6378137.0`, `1/f = 298.257223563`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::wgs84();
    /// assert_eq!(e.semi_major_axis(), 6_378_137.0);
    /// ```
    pub fn wgs84() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_137),
            num!(W, 298_257_223_563_i64) / num!(W, 1_000_000_000_i64),
        )
        .expect("valid WGS84 constants")
    }

    /// Creates the `CGCS2000` reference ellipsoid (`a = 6378137.0`, `1/f = 298.257222101`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::cgcs2000();
    /// assert_eq!(e.semi_major_axis(), 6_378_137.0);
    /// ```
    pub fn cgcs2000() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_137),
            num!(W, 298_257_222_101_i64) / num!(W, 1_000_000_000_i64),
        )
        .expect("valid CGCS2000 constants")
    }

    /// Creates the `GRS80` reference ellipsoid (`a = 6378137.0`, `1/f = 298.257222101`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::grs80();
    /// assert_eq!(e.semi_major_axis(), 6_378_137.0);
    /// ```
    pub fn grs80() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_137),
            num!(W, 298_257_222_101_i64) / num!(W, 1_000_000_000_i64),
        )
        .expect("valid GRS80 constants")
    }

    /// Creates the Krasovsky 1940 reference ellipsoid (`a = 6378245.0`, `1/f = 298.3`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::krasovsky_1940();
    /// assert_eq!(e.semi_major_axis(), 6_378_245.0);
    /// ```
    pub fn krasovsky_1940() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_245),
            num!(W, 2_983_i64) / num!(W, 10_i64),
        )
        .expect("valid Krasovsky 1940 constants")
    }

    /// Creates the `IAG75` reference ellipsoid (`a = 6378140.0`, `1/f = 298.257`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::iag75();
    /// assert_eq!(e.semi_major_axis(), 6_378_140.0);
    /// ```
    pub fn iag75() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_140),
            num!(W, 298_257_i64) / num!(W, 1_000_i64),
        )
        .expect("valid IAG75 constants")
    }

    /// Creates the `WGS72` reference ellipsoid (`a = 6378135.0`, `1/f = 298.26`).
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::wgs72();
    /// assert_eq!(e.semi_major_axis(), 6_378_135.0);
    /// ```
    pub fn wgs72() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_135),
            num!(W, 29_826_i64) / num!(W, 100_i64),
        )
        .expect("valid WGS72 constants")
    }

    /// Returns the semi-major axis `a` in meters.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// assert_eq!(Ellipsoid::<f64>::wgs84().semi_major_axis(), 6_378_137.0);
    /// ```
    pub const fn semi_major_axis(&self) -> W { self.semi_major_axis }

    /// Returns the semi-minor axis `b` in meters.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// assert!((Ellipsoid::<f64>::wgs84().semi_minor_axis() - 6_356_752.314245).abs() < 1e-6);
    /// ```
    pub const fn semi_minor_axis(&self) -> W { self.semi_minor_axis }

    /// Returns the first eccentricity `e`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// assert!((Ellipsoid::<f64>::wgs84().eccentricity() - 0.081819190842622).abs() < 1e-12);
    /// ```
    pub const fn eccentricity(&self) -> W { self.eccentricity }

    /// Returns the squared first eccentricity `e²`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::wgs84();
    /// assert!((e.eccentricity2() - e.eccentricity().powi(2)).abs() < 1e-15);
    /// ```
    pub const fn eccentricity2(&self) -> W { self.eccentricity2 }

    /// Returns the squared second eccentricity `e'² = e² / (1 - e²)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::wgs84();
    /// assert!(e.second_eccentricity2() > e.eccentricity2());
    /// ```
    pub fn second_eccentricity2(&self) -> W { self.eccentricity2 / (W::ONE - self.eccentricity2) }

    /// Returns the flattening `f = (a - b) / a`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// assert!((Ellipsoid::<f64>::wgs84().flattening() - 1.0 / 298.257223563).abs() < 1e-15);
    /// ```
    pub const fn flattening(&self) -> W { self.flattening }

    /// Returns the inverse flattening `1/f`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// assert_eq!(Ellipsoid::<f64>::wgs84().inverse_flattening(), 298.257223563);
    /// ```
    pub const fn inverse_flattening(&self) -> W { self.inverse_flattening }

    /// Computes the radius of curvature in the prime vertical `N(lat_rad)` in meters.
    ///
    /// # Arguments
    ///
    /// * `lat_rad` - Geodetic latitude in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::wgs84();
    /// assert_eq!(e.prime_vertical_radius(0.0), e.semi_major_axis());
    /// ```
    pub fn prime_vertical_radius<T: GeoFloat<Work = W>>(&self, lat_rad: T) -> T {
        let sin_lat = lat_rad.to_work().sin();
        T::from_work(
            self.semi_major_axis / (W::ONE - self.eccentricity2 * sin_lat * sin_lat).sqrt(),
        )
    }

    /// Computes the radius of curvature in the meridian `M(lat_rad)` in meters.
    ///
    /// # Arguments
    ///
    /// * `lat_rad` - Geodetic latitude in radians.
    ///
    /// # Examples
    ///
    /// ```
    /// use pyxis::Ellipsoid;
    ///
    /// let e = Ellipsoid::<f64>::wgs84();
    /// assert!(e.meridian_radius(0.0) < e.semi_major_axis());
    /// ```
    pub fn meridian_radius<T: GeoFloat<Work = W>>(&self, lat_rad: T) -> T {
        let sin_lat = lat_rad.to_work().sin();
        let denom = W::ONE - self.eccentricity2 * sin_lat * sin_lat;
        T::from_work(
            self.semi_major_axis * (W::ONE - self.eccentricity2) / (denom * denom.sqrt()),
        )
    }
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;

    use super::*;

    #[test]
    fn test_presets_and_sphere() {
        let wgs84 = Ellipsoid::<f64>::wgs84();
        let cgcs = Ellipsoid::<f64>::cgcs2000();
        let grs80 = Ellipsoid::<f64>::grs80();
        let kras = Ellipsoid::<f64>::krasovsky_1940();
        let iag75 = Ellipsoid::<f64>::iag75();
        let wgs72 = Ellipsoid::<f64>::wgs72();

        assert_eq!(wgs84.semi_major_axis(), 6378137.0);
        assert_eq!(cgcs.inverse_flattening(), grs80.inverse_flattening());
        assert_eq!(kras.semi_major_axis(), 6378245.0);
        assert_eq!(iag75.semi_major_axis(), 6378140.0);
        assert_eq!(wgs72.semi_major_axis(), 6378135.0);

        let sphere = Ellipsoid::sphere(6371000.0_f64).unwrap();
        assert_eq!(sphere.semi_minor_axis(), 6371000.0);
        assert_eq!(sphere.eccentricity(), 0.0);
        assert_eq!(sphere.flattening(), 0.0);
        assert!(sphere.inverse_flattening().is_infinite());
    }

    #[test]
    fn test_validation_errors() {
        assert!(matches!(
            Ellipsoid::from_semi_major_and_invf(0.0_f64, 298.257),
            Err(PyxisError::InvalidEllipsoid { .. })
        ));
        assert!(matches!(
            Ellipsoid::from_semi_major_and_invf(6378137.0_f64, 0.0),
            Err(PyxisError::InvalidEllipsoid { .. })
        ));
        assert!(matches!(
            Ellipsoid::from_semi_major_and_invf(6378137.0_f64, 1.0),
            Err(PyxisError::InvalidEllipsoid { .. })
        ));
        assert!(matches!(
            Ellipsoid::from_semi_axis(6356752.0_f64, 6378137.0),
            Err(PyxisError::InvalidEllipsoid { .. })
        ));
        assert!(matches!(
            Ellipsoid::from_semi_axis(f64::NAN, 6356752.0),
            Err(PyxisError::InvalidEllipsoid { .. })
        ));
    }

    #[test]
    fn test_radii_and_f32_promotion() {
        let e = Ellipsoid::wgs84();
        assert_approx_eq!(f64, e.prime_vertical_radius(0.0), e.semi_major_axis());
        assert_approx_eq!(
            f32,
            e.prime_vertical_radius(0.0_f32),
            e.semi_major_axis() as f32
        );
        assert_approx_eq!(
            f64,
            e.meridian_radius(0.0),
            e.semi_major_axis() * (1.0 - e.eccentricity2())
        );
        assert_approx_eq!(
            f64,
            e.second_eccentricity2(),
            e.eccentricity2() / (1.0 - e.eccentricity2())
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_serde_roundtrip_and_validation() {
        let wgs = Ellipsoid::wgs84();
        let json = serde_json::to_string(&wgs).unwrap();
        let decoded: Ellipsoid<f64> = serde_json::from_str(&json).unwrap();
        assert_approx_eq!(f64, decoded.semi_major_axis(), wgs.semi_major_axis());
        assert_approx_eq!(f64, decoded.semi_minor_axis(), wgs.semi_minor_axis());
        assert_approx_eq!(
            f64,
            decoded.eccentricity2(),
            wgs.eccentricity2(),
            epsilon = 1e-14
        );

        let sphere = Ellipsoid::sphere(6371000.0_f64).unwrap();
        let s_json = serde_json::to_string(&sphere).unwrap();
        let s_decoded: Ellipsoid<f64> = serde_json::from_str(&s_json).unwrap();
        assert_eq!(s_decoded.semi_major_axis(), 6371000.0);
        assert_eq!(s_decoded.eccentricity(), 0.0);

        let invalid = r#"{"semi_major_axis": 6350000.0, "semi_minor_axis": 6378137.0}"#;
        assert!(serde_json::from_str::<Ellipsoid<f64>>(invalid).is_err());
    }
}
