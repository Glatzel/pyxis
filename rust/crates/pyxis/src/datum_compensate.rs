use crate::{GeoFloat, GeoWorkFloat, PyxisError};

/// Converts projected XY coordinates between the height compensation plane and
/// the sea level plane.
///
/// # References
/// - 杨元兴. (2008). 抵偿高程面的选择与计算. 城市勘测 (02), 72-74.
///
/// # Examples
/// ```
/// use float_cmp::assert_approx_eq;
/// let p = (469704.6693, 2821940.796);
/// let processor = pyxis::DatumCompensate::new(400.0, 6_378_137.0, 500_000.0, 0.0).unwrap();
/// let sea = processor.transform(p.0, p.1);
/// assert_approx_eq!(f64, sea.0, 469706.56912942487, epsilon = 1e-17);
/// assert_approx_eq!(f64, sea.1, 2821763.831232311, epsilon = 1e-17);
/// let back = processor.inverse(sea.0, sea.1);
/// assert_approx_eq!(f64, back.0, p.0, epsilon = 1e-9);
/// assert_approx_eq!(f64, back.1, p.1, epsilon = 1e-9);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatumCompensate<W: GeoWorkFloat = f64> {
    x0: W,
    y0: W,
    factor: W,
    ratio: W,
}

impl<W: GeoWorkFloat> DatumCompensate<W> {
    /// Creates a new `DatumCompensate` processor.
    ///
    /// # Arguments
    ///
    /// - `hb`: Elevation of the height compensation plane (in meters).
    /// - `radius`: Radius of the Earth (in meters).
    /// - `x0`, `y0`: Coordinate system origin (in meters).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisError::InvalidDatumCompensate`] if any parameter is
    /// non-finite, `radius <= 0`, or `radius + hb <= 0`.
    pub fn new(hb: W, radius: W, x0: W, y0: W) -> Result<Self, PyxisError> {
        if !hb.is_finite() || !radius.is_finite() || !x0.is_finite() || !y0.is_finite() {
            return Err(PyxisError::InvalidDatumCompensate {
                reason: "parameters must be finite",
            });
        }
        if radius <= W::zero() {
            return Err(PyxisError::InvalidDatumCompensate {
                reason: "radius must be positive",
            });
        }
        if radius + hb <= W::zero() {
            return Err(PyxisError::InvalidDatumCompensate {
                reason: "radius + hb must be positive",
            });
        }
        let ratio = hb / radius;
        let factor = ratio / (W::ONE + ratio);
        Ok(Self {
            x0,
            y0,
            factor,
            ratio,
        })
    }

    /// Converts projected coordinates `(xc, yc)` from the height compensation
    /// plane to the sea level plane.
    pub fn transform<T: GeoFloat<Work = W>>(&self, xc: T, yc: T) -> (T, T) {
        let xc = xc.to_work();
        let yc = yc.to_work();
        let x = xc - self.factor * (xc - self.x0);
        let y = yc - self.factor * (yc - self.y0);
        (T::from_work(x), T::from_work(y))
    }

    /// Converts projected coordinates `(x, y)` from the sea level plane back
    /// to the height compensation plane.
    pub fn inverse<T: GeoFloat<Work = W>>(&self, x: T, y: T) -> (T, T) {
        let x = x.to_work();
        let y = y.to_work();
        let xc = x + self.ratio * (x - self.x0);
        let yc = y + self.ratio * (y - self.y0);
        (T::from_work(xc), T::from_work(yc))
    }
}

#[cfg(test)]
mod tests {
    use float_cmp::assert_approx_eq;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_validation_errors() {
        assert!(matches!(
            DatumCompensate::new(400.0_f64, 0.0, 0.0, 0.0),
            Err(PyxisError::InvalidDatumCompensate { .. })
        ));
        assert!(matches!(
            DatumCompensate::new(-6_378_137.0_f64, 6_378_137.0, 0.0, 0.0),
            Err(PyxisError::InvalidDatumCompensate { .. })
        ));
        assert!(matches!(
            DatumCompensate::new(f64::NAN, 6_378_137.0, 0.0, 0.0),
            Err(PyxisError::InvalidDatumCompensate { .. })
        ));
    }

    #[test]
    fn test_f32_with_f64_processor() {
        let p = DatumCompensate::new(400.0, 6_378_137.0, 500_000.0, 0.0).unwrap();
        let sea = p.transform(469704.66_f32, 2821940.8_f32);
        let back = p.inverse(sea.0, sea.1);
        assert_approx_eq!(f32, back.0, 469704.66_f32, epsilon = 0.5);
        assert_approx_eq!(f32, back.1, 2821940.8_f32, epsilon = 0.5);
    }

    proptest! {
        #[test]
        fn test_roundtrip(
            xc in 0.0_f64..1_000_000.0,
            yc in 0.0_f64..10_000_000.0,
            hb in -1000.0_f64..5000.0,
        ) {
            let p = DatumCompensate::new(hb, 6_378_137.0, 500_000.0, 0.0).unwrap();
            let sea = p.transform(xc, yc);
            let back = p.inverse(sea.0, sea.1);
            assert_approx_eq!(f64, back.0, xc, epsilon = 1e-8);
            assert_approx_eq!(f64, back.1, yc, epsilon = 1e-8);
        }
    }
}
