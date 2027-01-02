//! Lambert Conformal Conic projection (1SP and 2SP, `+proj=lcc`).

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::{msfn, phi2, tsfn, validate_to_meter, wrap_lon_rad};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=lcc`.
pub const META: OpMeta = OpMeta {
    id: "lcc",
    aliases: &[],
    name: "Lambert Conformal Conic",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Lambert Conformal Conic projection (supports 1SP and 2SP).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertConformalConic {
    a: f64,
    e: f64,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
    n: f64,
    c: f64,
    rho0: f64,
    k_0: f64,
}

/// Builder for [`LambertConformalConic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LccBuilder {
    ellipsoid: Ellipsoid<f64>,
    lon_0_deg: f64,
    lat_0_deg: f64,
    lat_1_deg: f64,
    lat_2_deg: Option<f64>,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
}

impl LccBuilder {
    /// Sets central meridian `lon_0` in degrees.
    #[must_use]
    pub const fn central_meridian_deg(mut self, lon_0_deg: f64) -> Self {
        self.lon_0_deg = lon_0_deg;
        self
    }

    /// Sets latitude of origin `lat_0` in degrees.
    #[must_use]
    pub const fn latitude_of_origin_deg(mut self, lat_0_deg: f64) -> Self {
        self.lat_0_deg = lat_0_deg;
        self
    }

    /// Sets first standard parallel `lat_1` in degrees.
    #[must_use]
    pub const fn standard_parallel_1_deg(mut self, lat_1_deg: f64) -> Self {
        self.lat_1_deg = lat_1_deg;
        self
    }

    /// Sets second standard parallel `lat_2` in degrees (omit for 1SP).
    #[must_use]
    pub const fn standard_parallel_2_deg(mut self, lat_2_deg: f64) -> Self {
        self.lat_2_deg = Some(lat_2_deg);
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

    /// Builds [`LambertConformalConic`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if parallels or scale
    /// parameters are invalid.
    pub fn build(self) -> Result<LambertConformalConic, PyxisProjError> {
        let to_meter = validate_to_meter(self.to_meter)?;
        let phi1 = self.lat_1_deg.to_radians();
        let phi2_rad = self.lat_2_deg.unwrap_or(self.lat_1_deg).to_radians();
        let phi0 = self.lat_0_deg.to_radians();

        if (phi1 + phi2_rad).abs() < 1e-10 {
            return Err(PyxisProjError::InvalidParameter {
                param: "lat_1/lat_2",
                reason: "standard parallels cannot be symmetric about the equator".into(),
            });
        }
        if phi1.abs() >= FRAC_PI_2 - 1e-10 && (phi1 - phi2_rad).abs() > 1e-10 {
            return Err(PyxisProjError::InvalidParameter {
                param: "lat_1",
                reason: "standard parallel cannot be at the pole".into(),
            });
        }

        let a = self.ellipsoid.semi_major_axis();
        let e = self.ellipsoid.eccentricity();
        let e2 = self.ellipsoid.eccentricity2();

        let (sin1, cos1) = phi1.sin_cos();
        let secant = (phi1 - phi2_rad).abs() >= 1e-10;

        let (n, c) = if e == 0.0 {
            let n = if secant {
                (cos1 / phi2_rad.cos()).ln()
                    / ((FRAC_PI_4 + 0.5 * phi2_rad).tan() / (FRAC_PI_4 + 0.5 * phi1).tan()).ln()
            } else {
                sin1
            };
            let c = cos1 * (FRAC_PI_4 + 0.5 * phi1).tan().powf(n) / n;
            (n, c)
        } else {
            let m1 = msfn(sin1, cos1, e2);
            let ml1 = tsfn(phi1, sin1, e);
            let n = if secant {
                let (sin2, cos2) = phi2_rad.sin_cos();
                let m2 = msfn(sin2, cos2, e2);
                let ml2 = tsfn(phi2_rad, sin2, e);
                (m1 / m2).ln() / (ml1 / ml2).ln()
            } else {
                sin1
            };
            let c = m1 * ml1.powf(-n) / n;
            (n, c)
        };

        if n.abs() < 1e-10 || !n.is_finite() {
            return Err(PyxisProjError::InvalidParameter {
                param: "lat_1",
                reason: "cone constant n cannot be zero (use Mercator instead)".into(),
            });
        }

        let rho0 = if (phi0.abs() - FRAC_PI_2).abs() < 1e-10 {
            0.0
        } else if e == 0.0 {
            a * self.k_0 * c * (FRAC_PI_4 + 0.5 * phi0).tan().powf(-n)
        } else {
            a * self.k_0 * c * tsfn(phi0, phi0.sin(), e).powf(n)
        };

        Ok(LambertConformalConic {
            a,
            e,
            lon_0: self.lon_0_deg.to_radians(),
            x_0: self.x_0,
            y_0: self.y_0,
            to_meter,
            n,
            c,
            rho0,
            k_0: self.k_0,
        })
    }
}

impl LambertConformalConic {
    /// Starts building a [`LambertConformalConic`] projection.
    #[must_use]
    pub const fn builder(ellipsoid: Ellipsoid<f64>) -> LccBuilder {
        LccBuilder {
            ellipsoid,
            lon_0_deg: 0.0,
            lat_0_deg: 0.0,
            lat_1_deg: 0.0,
            lat_2_deg: None,
            k_0: 1.0,
            x_0: 0.0,
            y_0: 0.0,
            to_meter: 1.0,
        }
    }
}

impl Operation for LambertConformalConic {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let dlon = wrap_lon_rad(c.x - self.lon_0);
        let rho = if (c.y.abs() - FRAC_PI_2).abs() < 1e-10 {
            if (c.y * self.n) <= 0.0 {
                return Err(PyxisProjError::DomainError {
                    op: "lcc",
                    reason: "latitude at opposite pole",
                });
            }
            0.0
        } else if self.e == 0.0 {
            self.a * self.k_0 * self.c * (FRAC_PI_4 + 0.5 * c.y).tan().powf(-self.n)
        } else {
            self.a * self.k_0 * self.c * tsfn(c.y, c.y.sin(), self.e).powf(self.n)
        };
        let theta = dlon * self.n;
        let (sin_t, cos_t) = theta.sin_cos();
        let x_m = self.x_0 + rho * sin_t;
        let y_m = self.y_0 + self.rho0 - rho * cos_t;
        Ok(Coord4D::xyzt(
            x_m / self.to_meter,
            y_m / self.to_meter,
            c.z,
            c.t,
        ))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let mut dx = c.x * self.to_meter - self.x_0;
        let mut dy = self.rho0 - (c.y * self.to_meter - self.y_0);
        let mut rho = dx.hypot(dy);
        let (lon, lat) = if rho != 0.0 {
            if self.n < 0.0 {
                rho = -rho;
                dx = -dx;
                dy = -dy;
            }
            let lat = if self.e == 0.0 {
                2.0 * (self.a * self.k_0 * self.c / rho).powf(1.0 / self.n).atan() - FRAC_PI_2
            } else {
                let t = (rho / (self.a * self.k_0 * self.c)).powf(1.0 / self.n);
                phi2(t, self.e, "lcc")?
            };
            let lon = wrap_lon_rad(self.lon_0 + dx.atan2(dy) / self.n);
            (lon, lat)
        } else {
            let lat = if self.n > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };
            (self.lon_0, lat)
        };
        Ok(Coord4D::xyzt(lon, lat, c.z, c.t))
    }
}
