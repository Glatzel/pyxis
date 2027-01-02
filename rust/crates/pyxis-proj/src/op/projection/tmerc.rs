//! Transverse Mercator / Gauss-Krüger projection (`+proj=tmerc`,
//! `+proj=etmerc`), backed by [`pyxis::GaussKruger`].

use pyxis::{Ellipsoid, GaussKruger};

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::validate_to_meter;
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=tmerc`.
pub const META: OpMeta = OpMeta {
    id: "tmerc",
    aliases: &["etmerc"],
    name: "Transverse Mercator",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::FACTORS)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Transverse Mercator projection (`+proj=tmerc` / `+proj=etmerc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseMercator {
    gk: GaussKruger<f64>,
    to_meter: f64,
}

/// Builder for [`TransverseMercator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransverseMercatorBuilder {
    ellipsoid: Ellipsoid<f64>,
    lon_0_deg: f64,
    lat_0_deg: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
}

impl TransverseMercatorBuilder {
    /// Sets central meridian `lon_0` in degrees (default `0.0`).
    #[must_use]
    pub const fn central_meridian_deg(mut self, lon_0_deg: f64) -> Self {
        self.lon_0_deg = lon_0_deg;
        self
    }

    /// Sets latitude of origin `lat_0` in degrees (default `0.0`).
    #[must_use]
    pub const fn latitude_of_origin_deg(mut self, lat_0_deg: f64) -> Self {
        self.lat_0_deg = lat_0_deg;
        self
    }

    /// Sets central meridian scale factor `k_0` (default `1.0`).
    #[must_use]
    pub const fn scale_factor(mut self, k_0: f64) -> Self {
        self.k_0 = k_0;
        self
    }

    /// Sets false easting `x_0` in meters (default `0.0`).
    #[must_use]
    pub const fn false_easting(mut self, x_0: f64) -> Self {
        self.x_0 = x_0;
        self
    }

    /// Sets false northing `y_0` in meters (default `0.0`).
    #[must_use]
    pub const fn false_northing(mut self, y_0: f64) -> Self {
        self.y_0 = y_0;
        self
    }

    /// Sets linear output unit factor to meters (default `1.0`).
    #[must_use]
    pub const fn to_meter(mut self, to_meter: f64) -> Self {
        self.to_meter = to_meter;
        self
    }

    /// Builds the [`TransverseMercator`] operation.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if any parameter is invalid.
    pub fn build(self) -> Result<TransverseMercator, PyxisProjError> {
        let to_meter = validate_to_meter(self.to_meter)?;
        let y_0_adjusted = if self.lat_0_deg == 0.0 {
            self.y_0
        } else {
            let raw = GaussKruger::with_scale(
                self.ellipsoid,
                self.lon_0_deg,
                0.0,
                0.0,
                self.k_0,
            )?;
            let (_, m0) = raw.forward(self.lon_0_deg, self.lat_0_deg);
            self.y_0 - m0
        };
        let gk = GaussKruger::with_scale(
            self.ellipsoid,
            self.lon_0_deg,
            self.x_0,
            y_0_adjusted,
            self.k_0,
        )?;
        Ok(TransverseMercator { gk, to_meter })
    }
}

impl TransverseMercator {
    /// Starts building a [`TransverseMercator`] on `ellipsoid`.
    #[must_use]
    pub const fn builder(ellipsoid: Ellipsoid<f64>) -> TransverseMercatorBuilder {
        TransverseMercatorBuilder {
            ellipsoid,
            lon_0_deg: 0.0,
            lat_0_deg: 0.0,
            k_0: 1.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        }
    }

    /// Returns the underlying [`GaussKruger`] kernel.
    #[must_use]
    pub const fn gauss_kruger(&self) -> &GaussKruger<f64> { &self.gk }
}

impl Operation for TransverseMercator {
    fn meta(&self) -> &'static OpMeta { &META }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let (x, y) = self.gk.forward(c.x.to_degrees(), c.y.to_degrees());
        Ok(Coord4D::xyzt(
            x / self.to_meter,
            y / self.to_meter,
            c.z,
            c.t,
        ))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let (lon_deg, lat_deg) = self.gk.inverse(c.x * self.to_meter, c.y * self.to_meter);
        Ok(Coord4D::xyzt(
            lon_deg.to_radians(),
            lat_deg.to_radians(),
            c.z,
            c.t,
        ))
    }
}
