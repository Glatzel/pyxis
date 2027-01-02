//! Web Mercator / Pseudo-Mercator projection (`+proj=webmerc`, `EPSG:3857`).

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::{validate_to_meter, wrap_lon_rad};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=webmerc`.
pub const META: OpMeta = OpMeta {
    id: "webmerc",
    aliases: &[],
    name: "Web Mercator / Pseudo Mercator",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Web Mercator projection (`EPSG:3857`, spherical Mercator on semi-major axis
/// `a`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WebMercator {
    a: f64,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
}

impl Default for WebMercator {
    fn default() -> Self {
        Self::wgs84()
    }
}

impl WebMercator {
    /// Creates a WGS84 Web Mercator (`EPSG:3857`).
    #[must_use]
    pub fn wgs84() -> Self {
        Self {
            a: Ellipsoid::<f64>::wgs84().semi_major_axis(),
            lon_0: 0.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        }
    }

    /// Creates a [`WebMercator`] with custom parameters.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if `to_meter` is invalid.
    pub fn new(
        ellipsoid: Ellipsoid<f64>,
        lon_0_deg: f64,
        x_0: f64,
        y_0: f64,
        to_meter: f64,
    ) -> Result<Self, PyxisProjError> {
        let to_meter = validate_to_meter(to_meter)?;
        Ok(Self {
            a: ellipsoid.semi_major_axis(),
            lon_0: lon_0_deg.to_radians(),
            x_0,
            y_0,
            to_meter,
        })
    }
}

impl Operation for WebMercator {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        if c.y.abs() >= FRAC_PI_2 - 1e-10 {
            return Err(PyxisProjError::DomainError {
                op: "webmerc",
                reason: "latitude at pole",
            });
        }
        let dlon = wrap_lon_rad(c.x - self.lon_0);
        let x_m = self.x_0 + self.a * dlon;
        let y_m = self.y_0 + self.a * (FRAC_PI_4 + 0.5 * c.y).tan().ln();
        Ok(Coord4D::xyzt(
            x_m / self.to_meter,
            y_m / self.to_meter,
            c.z,
            c.t,
        ))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let x_m = c.x * self.to_meter - self.x_0;
        let y_m = c.y * self.to_meter - self.y_0;
        let lon = wrap_lon_rad(self.lon_0 + x_m / self.a);
        let lat = FRAC_PI_2 - 2.0 * (-y_m / self.a).exp().atan();
        Ok(Coord4D::xyzt(lon, lat, c.z, c.t))
    }
}
