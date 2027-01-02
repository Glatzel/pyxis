//! Stereographic projection (`+proj=stere`).

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::{msfn, phi2, tsfn, validate_to_meter, wrap_lon_rad};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=stere`.
pub const META: OpMeta = OpMeta {
    id: "stere",
    aliases: &[],
    name: "Stereographic",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StereMode {
    NorthPolar,
    SouthPolar,
    Equatorial,
    Oblique,
}

/// Stereographic projection (`+proj=stere`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stereographic {
    a: f64,
    e: f64,
    lon_0: f64,
    lat_0: f64,
    k_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
    mode: StereMode,
    akm1: f64,
    sin_x1: f64,
    cos_x1: f64,
}

impl Stereographic {
    /// Creates a [`Stereographic`] projection.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if `to_meter` is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ellipsoid: Ellipsoid<f64>,
        lon_0_deg: f64,
        lat_0_deg: f64,
        lat_ts_deg: Option<f64>,
        k_0: f64,
        x_0: f64,
        y_0: f64,
        to_meter: f64,
    ) -> Result<Self, PyxisProjError> {
        let to_meter = validate_to_meter(to_meter)?;
        let a = ellipsoid.semi_major_axis();
        let e = ellipsoid.eccentricity();
        let e2 = ellipsoid.eccentricity2();
        let lat_0 = lat_0_deg.to_radians();
        let lon_0 = lon_0_deg.to_radians();

        let mode = if (lat_0 - FRAC_PI_2).abs() < 1e-10 {
            StereMode::NorthPolar
        } else if (lat_0 + FRAC_PI_2).abs() < 1e-10 {
            StereMode::SouthPolar
        } else if lat_0.abs() < 1e-10 {
            StereMode::Equatorial
        } else {
            StereMode::Oblique
        };

        let (sin_x1, cos_x1, akm1) = match mode {
            StereMode::NorthPolar | StereMode::SouthPolar => {
                let akm1 = if let Some(lat_ts_deg) = lat_ts_deg {
                    let lat_ts = lat_ts_deg.to_radians().abs();
                    if e == 0.0 {
                        a * 2.0 * (FRAC_PI_4 + 0.5 * lat_ts).tan() / (FRAC_PI_2 + lat_ts).sin()
                    } else {
                        let (s, c) = lat_ts.sin_cos();
                        a * msfn(s, c, e2) / tsfn(lat_ts, s, e)
                    }
                } else if e == 0.0 {
                    2.0 * a * k_0
                } else {
                    2.0 * a * k_0 / ((1.0 + e).powf(1.0 + e) * (1.0 - e).powf(1.0 - e)).sqrt()
                };
                (0.0, 0.0, akm1)
            }
            StereMode::Equatorial => {
                let akm1 = 2.0 * a * k_0;
                (0.0, 1.0, akm1)
            }
            StereMode::Oblique => {
                let (sin_phi0, cos_phi0) = lat_0.sin_cos();
                if e == 0.0 {
                    (sin_phi0, cos_phi0, 2.0 * a * k_0)
                } else {
                    let x1 = 2.0 * tsfn(lat_0, sin_phi0, e).atan();
                    let x1 = FRAC_PI_2 - x1;
                    let (sin_x1, cos_x1) = x1.sin_cos();
                    let m1 = msfn(sin_phi0, cos_phi0, e2);
                    let akm1 = 2.0 * a * k_0 * m1 / cos_x1;
                    (sin_x1, cos_x1, akm1)
                }
            }
        };

        Ok(Self {
            a,
            e,
            lon_0,
            lat_0,
            k_0,
            x_0,
            y_0,
            to_meter,
            mode,
            akm1,
            sin_x1,
            cos_x1,
        })
    }
}

impl Operation for Stereographic {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let dlon = wrap_lon_rad(c.x - self.lon_0);
        let (sin_lam, cos_lam) = dlon.sin_cos();
        let (sin_phi, cos_phi) = c.y.sin_cos();

        let (x_m, y_m) = match self.mode {
            StereMode::NorthPolar => {
                let rho = if self.e == 0.0 {
                    self.akm1 * (FRAC_PI_4 - 0.5 * c.y).tan()
                } else {
                    self.akm1 * tsfn(c.y, sin_phi, self.e)
                };
                (rho * sin_lam, -rho * cos_lam)
            }
            StereMode::SouthPolar => {
                let rho = if self.e == 0.0 {
                    self.akm1 * (FRAC_PI_4 + 0.5 * c.y).tan()
                } else {
                    self.akm1 * tsfn(-c.y, -sin_phi, self.e)
                };
                (rho * sin_lam, rho * cos_lam)
            }
            StereMode::Equatorial | StereMode::Oblique => {
                let (sin_x, cos_x) = if self.e == 0.0 {
                    (sin_phi, cos_phi)
                } else {
                    let x = FRAC_PI_2 - 2.0 * tsfn(c.y, sin_phi, self.e).atan();
                    x.sin_cos()
                };
                let denom = 1.0 + self.sin_x1 * sin_x + self.cos_x1 * cos_x * cos_lam;
                if denom.abs() < 1e-12 {
                    return Err(PyxisProjError::DomainError {
                        op: "stere",
                        reason: "antipodal point",
                    });
                }
                let scale = self.akm1 / denom;
                (
                    scale * cos_x * sin_lam,
                    scale * (self.cos_x1 * sin_x - self.sin_x1 * cos_x * cos_lam),
                )
            }
        };

        Ok(Coord4D::xyzt(
            (self.x_0 + x_m) / self.to_meter,
            (self.y_0 + y_m) / self.to_meter,
            c.z,
            c.t,
        ))
    }

    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let x = c.x * self.to_meter - self.x_0;
        let y = c.y * self.to_meter - self.y_0;
        let rho = x.hypot(y);

        if rho < 1e-12 {
            return Ok(Coord4D::xyzt(self.lon_0, self.lat_0, c.z, c.t));
        }

        let (lon, lat) = match self.mode {
            StereMode::NorthPolar => {
                let lat = if self.e == 0.0 {
                    FRAC_PI_2 - 2.0 * (rho / self.akm1).atan()
                } else {
                    phi2(rho / self.akm1, self.e, "stere")?
                };
                (wrap_lon_rad(self.lon_0 + x.atan2(-y)), lat)
            }
            StereMode::SouthPolar => {
                let lat = if self.e == 0.0 {
                    2.0 * (rho / self.akm1).atan() - FRAC_PI_2
                } else {
                    -phi2(rho / self.akm1, self.e, "stere")?
                };
                (wrap_lon_rad(self.lon_0 + x.atan2(y)), lat)
            }
            StereMode::Equatorial | StereMode::Oblique => {
                let ce = 2.0 * (rho / self.akm1).atan();
                let (sin_ce, cos_ce) = ce.sin_cos();
                let sin_x =
                    (cos_ce * self.sin_x1 + y * sin_ce * self.cos_x1 / rho).clamp(-1.0, 1.0);
                let x_lat = sin_x.asin();
                let lon = wrap_lon_rad(
                    self.lon_0
                        + (x * sin_ce).atan2(rho * self.cos_x1 * cos_ce - y * self.sin_x1 * sin_ce),
                );
                let lat = if self.e == 0.0 {
                    x_lat
                } else {
                    let t = (0.5 * (FRAC_PI_2 - x_lat)).tan();
                    phi2(t, self.e, "stere")?
                };
                (lon, lat)
            }
        };

        Ok(Coord4D::xyzt(lon, lat, c.z, c.t))
    }
}
