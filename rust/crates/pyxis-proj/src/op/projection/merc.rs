//! Mercator projection (`+proj=merc`).

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::{msfn, phi2, tsfn, validate_to_meter, wrap_lon_rad};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=merc`.
pub const META: OpMeta = OpMeta {
    id: "merc",
    aliases: &[],
    name: "Mercator",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Mercator projection (`+proj=merc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mercator {
    a: f64,
    e: f64,
    lon_0: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
}

/// Builder for [`Mercator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MercatorBuilder {
    ellipsoid: Ellipsoid<f64>,
    lon_0_deg: f64,
    lat_ts_deg: Option<f64>,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
}

impl MercatorBuilder {
    /// Sets central meridian `lon_0` in degrees.
    #[must_use]
    pub const fn central_meridian_deg(mut self, lon_0_deg: f64) -> Self {
        self.lon_0_deg = lon_0_deg;
        self
    }

    /// Sets latitude of true scale `lat_ts` in degrees (overrides `k_0`).
    #[must_use]
    pub const fn latitude_of_true_scale_deg(mut self, lat_ts_deg: f64) -> Self {
        self.lat_ts_deg = Some(lat_ts_deg);
        self
    }

    /// Sets scale factor `k_0` (default `1.0`).
    #[must_use]
    pub const fn scale_factor(mut self, k_0: f64) -> Self {
        self.k_0 = k_0;
        self
    }

    /// Sets false easting `x_0` in meters.
    #[must_use]
    pub const fn false_easting(mut self, x_0: f64) -> Self {
        self.x_0 = x_0;
        self
    }

    /// Sets false northing `y_0` in meters.
    #[must_use]
    pub const fn false_northing(mut self, y_0: f64) -> Self {
        self.y_0 = y_0;
        self
    }

    /// Sets output linear unit factor to meters.
    #[must_use]
    pub const fn to_meter(mut self, to_meter: f64) -> Self {
        self.to_meter = to_meter;
        self
    }

    /// Builds [`Mercator`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if `lat_ts` or `to_meter`
    /// is invalid.
    pub fn build(self) -> Result<Mercator, PyxisProjError> {
        let to_meter = validate_to_meter(self.to_meter)?;
        let e = self.ellipsoid.eccentricity();
        let e2 = self.ellipsoid.eccentricity2();
        let k_0 = if let Some(lat_ts_deg) = self.lat_ts_deg {
            let lat_ts = lat_ts_deg.to_radians();
            if lat_ts.abs() >= FRAC_PI_2 - 1e-10 {
                return Err(PyxisProjError::InvalidParameter {
                    param: "lat_ts",
                    reason: "latitude of true scale must be strictly between -90 and 90 deg".into(),
                });
            }
            let (s, c) = lat_ts.sin_cos();
            if e == 0.0 { c } else { msfn(s, c, e2) }
        } else {
            self.k_0
        };
        Ok(Mercator {
            a: self.ellipsoid.semi_major_axis(),
            e,
            lon_0: self.lon_0_deg.to_radians(),
            k_0,
            x_0: self.x_0,
            y_0: self.y_0,
            to_meter,
        })
    }
}

impl Mercator {
    /// Starts building a [`Mercator`] projection.
    #[must_use]
    pub const fn builder(ellipsoid: Ellipsoid<f64>) -> MercatorBuilder {
        MercatorBuilder {
            ellipsoid,
            lon_0_deg: 0.0,
            lat_ts_deg: None,
            k_0: 1.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        }
    }
}

impl Operation for Mercator {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        if c.y.abs() >= FRAC_PI_2 - 1e-10 {
            return Err(PyxisProjError::DomainError {
                op: "merc",
                reason: "latitude at pole",
            });
        }
        let dlon = wrap_lon_rad(c.x - self.lon_0);
        let ak0 = self.a * self.k_0;
        let x_m = self.x_0 + ak0 * dlon;
        let y_m = self.y_0
            + if self.e == 0.0 {
                ak0 * (FRAC_PI_4 + 0.5 * c.y).tan().ln()
            } else {
                -ak0 * tsfn(c.y, c.y.sin(), self.e).ln()
            };
        Ok(Coord4D::xyzt(
            x_m / self.to_meter,
            y_m / self.to_meter,
            c.z,
            c.t,
        ))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let ak0 = self.a * self.k_0;
        let x_m = c.x * self.to_meter - self.x_0;
        let y_m = c.y * self.to_meter - self.y_0;
        let lon = wrap_lon_rad(self.lon_0 + x_m / ak0);
        let lat = if self.e == 0.0 {
            FRAC_PI_2 - 2.0 * (-y_m / ak0).exp().atan()
        } else {
            phi2((-y_m / ak0).exp(), self.e, "merc")?
        };
        Ok(Coord4D::xyzt(lon, lat, c.z, c.t))
    }
}
