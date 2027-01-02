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

/// Represents a reference ellipsoid with semi-major axis `a`, semi-minor axis
/// `b`, eccentricity `e`, squared eccentricity `e²`, flattening `f`, and
/// inverse flattening `1/f`.
///
/// Defaults to `f64` working precision (`GeoWorkFloat`) so radii and flattening
/// parameters do not suffer `f32` precision loss, while remaining extensible to
/// future `f128`.
///
/// # Examples
///
/// ```
/// use float_cmp::assert_approx_eq;
/// use pyxis::Ellipsoid;
///
/// let ellipsoid = Ellipsoid::wgs84();
///
/// assert_eq!(ellipsoid.semi_major_axis(), 6378137.0);
/// assert_eq!(ellipsoid.inverse_flattening(), 298.257223563);
/// assert_approx_eq!(
///     f64,
///     ellipsoid.eccentricity(),
///     0.081819190842622,
///     epsilon = 1e-12
/// );
/// assert_approx_eq!(
///     f64,
///     ellipsoid.flattening(),
///     0.0033528106647474805,
///     epsilon = 1e-12
/// );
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
    /// Creates a new `Ellipsoid` from semi-major axis (`a`) and inverse
    /// flattening (`1/f`).
    ///
    /// Pass `W::infinity()` for `inverse_flattening` to construct a sphere.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidEllipsoid`] if `semi_major_axis` is not
    /// finite and positive, or if `inverse_flattening` is neither `+inf` nor
    /// finite and greater than `1.0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use float_cmp::assert_approx_eq;
    /// use pyxis::Ellipsoid;
    ///
    /// let ellipsoid = Ellipsoid::from_semi_major_and_invf(6378137.0, 298.257223563).unwrap();
    /// assert_eq!(ellipsoid.semi_major_axis(), 6378137.0);
    /// assert_approx_eq!(
    ///     f64,
    ///     ellipsoid.eccentricity(),
    ///     0.081819190842622,
    ///     epsilon = 1e-12
    /// );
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

    /// Creates an `Ellipsoid` from semi-major axis (`a`) and semi-minor axis
    /// (`b`).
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
    /// let ellipsoid = Ellipsoid::from_semi_axis(6378137.0, 6356752.314245).unwrap();
    /// assert_eq!(ellipsoid.semi_major_axis(), 6378137.0);
    /// assert_eq!(ellipsoid.semi_minor_axis(), 6356752.314245);
    /// float_cmp::assert_approx_eq!(
    ///     f64,
    ///     ellipsoid.eccentricity(),
    ///     0.081819190842622,
    ///     epsilon = 1e-6
    /// );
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
    pub fn sphere(radius: W) -> Result<Self, PyxisError> {
        Self::from_semi_major_and_invf(radius, W::infinity())
    }

    /// WGS 84 reference ellipsoid (`a = 6378137.0`, `1/f = 298.257223563`).
    pub fn wgs84() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_137),
            num!(W, 298_257_223_563_i64) / num!(W, 1_000_000_000_i64),
        )
        .expect("valid WGS84 constants")
    }

    /// CGCS2000 reference ellipsoid (`a = 6378137.0`, `1/f = 298.257222101`).
    pub fn cgcs2000() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_137),
            num!(W, 298_257_222_101_i64) / num!(W, 1_000_000_000_i64),
        )
        .expect("valid CGCS2000 constants")
    }

    /// GRS 80 reference ellipsoid (`a = 6378137.0`, `1/f = 298.257222101`).
    pub fn grs80() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_137),
            num!(W, 298_257_222_101_i64) / num!(W, 1_000_000_000_i64),
        )
        .expect("valid GRS80 constants")
    }

    /// Krasovsky 1940 reference ellipsoid (`a = 6378245.0`, `1/f = 298.3`).
    pub fn krasovsky_1940() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_245),
            num!(W, 2_983_i64) / num!(W, 10_i64),
        )
        .expect("valid Krasovsky 1940 constants")
    }

    /// IAG 75 reference ellipsoid (`a = 6378140.0`, `1/f = 298.257`).
    pub fn iag75() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_140),
            num!(W, 298_257_i64) / num!(W, 1_000_i64),
        )
        .expect("valid IAG75 constants")
    }

    /// WGS 72 reference ellipsoid (`a = 6378135.0`, `1/f = 298.26`).
    pub fn wgs72() -> Self {
        Self::from_semi_major_and_invf(
            num!(W, 6_378_135),
            num!(W, 29_826_i64) / num!(W, 100_i64),
        )
        .expect("valid WGS72 constants")
    }

    /// Returns the semi-major axis of the ellipsoid.
    pub const fn semi_major_axis(&self) -> W { self.semi_major_axis }

    /// Returns the semi-minor axis of the ellipsoid.
    pub const fn semi_minor_axis(&self) -> W { self.semi_minor_axis }

    /// Returns the first eccentricity (`e`) of the ellipsoid.
    pub const fn eccentricity(&self) -> W { self.eccentricity }

    /// Returns the squared first eccentricity (`e²`) of the ellipsoid.
    pub const fn eccentricity2(&self) -> W { self.eccentricity2 }

    /// Returns the squared second eccentricity (`e'² = e² / (1 - e²)`).
    pub fn second_eccentricity2(&self) -> W { self.eccentricity2 / (W::ONE - self.eccentricity2) }

    /// Returns the flattening (`f`) of the ellipsoid.
    pub const fn flattening(&self) -> W { self.flattening }

    /// Returns the inverse flattening (`1/f`) of the ellipsoid.
    pub const fn inverse_flattening(&self) -> W { self.inverse_flattening }

    /// Returns the radius of curvature in the prime vertical `N(lat_rad)`.
    pub fn prime_vertical_radius<T: GeoFloat<Work = W>>(&self, lat_rad: T) -> T {
        let sin_lat = lat_rad.to_work().sin();
        T::from_work(
            self.semi_major_axis / (W::ONE - self.eccentricity2 * sin_lat * sin_lat).sqrt(),
        )
    }

    /// Returns the radius of curvature in the meridian `M(lat_rad)`.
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
