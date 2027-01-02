//! Lambert Azimuthal Equal Area projection (`+proj=laea`).

use core::f64::consts::FRAC_PI_2;

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::{qsfn, validate_to_meter, wrap_lon_rad};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=laea`.
pub const META: OpMeta = OpMeta {
    id: "laea",
    aliases: &[],
    name: "Lambert Azimuthal Equal Area",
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
enum LaeaMode {
    NorthPolar,
    SouthPolar,
    Equatorial,
    Oblique,
}

/// Lambert Azimuthal Equal Area projection (`+proj=laea`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertAzimuthalEqualArea {
    a: f64,
    e: f64,
    e2: f64,
    one_minus_e2: f64,
    lon_0: f64,
    lat_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
    mode: LaeaMode,
    qp: f64,
    rq: f64,
    sin_b1: f64,
    cos_b1: f64,
    dd: f64,
    xmf: f64,
    ymf: f64,
    apa: [f64; 3],
    sin_phi0: f64,
    cos_phi0: f64,
}

impl LambertAzimuthalEqualArea {
    /// Creates a [`LambertAzimuthalEqualArea`] projection.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if `to_meter` is invalid.
    pub fn new(
        ellipsoid: Ellipsoid<f64>,
        lon_0_deg: f64,
        lat_0_deg: f64,
        x_0: f64,
        y_0: f64,
        to_meter: f64,
    ) -> Result<Self, PyxisProjError> {
        let to_meter = validate_to_meter(to_meter)?;
        let a = ellipsoid.semi_major_axis();
        let e = ellipsoid.eccentricity();
        let e2 = ellipsoid.eccentricity2();
        let one_minus_e2 = 1.0 - e2;
        let lat_0 = lat_0_deg.to_radians();
        let lon_0 = lon_0_deg.to_radians();

        let mode = if (lat_0 - FRAC_PI_2).abs() < 1e-10 {
            LaeaMode::NorthPolar
        } else if (lat_0 + FRAC_PI_2).abs() < 1e-10 {
            LaeaMode::SouthPolar
        } else if lat_0.abs() < 1e-10 {
            LaeaMode::Equatorial
        } else {
            LaeaMode::Oblique
        };

        let qp = qsfn(1.0, e, one_minus_e2);
        let rq = a * (0.5 * qp).sqrt();

        // Snyder auth_set coefficients (matching PROJ auth.cpp)
        let e4 = e2 * e2;
        let e6 = e4 * e2;
        let apa = [
            e2 / 3.0 + 31.0 * e4 / 180.0 + 517.0 * e6 / 5040.0,
            23.0 * e4 / 360.0 + 251.0 * e6 / 3780.0,
            761.0 * e6 / 45360.0,
        ];

        let (sin_phi0, cos_phi0) = lat_0.sin_cos();
        let (sin_b1, cos_b1, dd, xmf, ymf) = if e == 0.0 {
            (sin_phi0, cos_phi0, 1.0, a, a)
        } else {
            let sin_b1 = qsfn(sin_phi0, e, one_minus_e2) / qp;
            let cos_b1 = (1.0 - sin_b1 * sin_b1).max(0.0).sqrt();
            let (dd, xmf, ymf) = match mode {
                LaeaMode::Oblique => {
                    let dd = cos_phi0 / ((1.0 - e2 * sin_phi0 * sin_phi0).sqrt() * rq * cos_b1) * a;
                    let xmf = rq * dd;
                    let ymf = rq / dd;
                    (dd, xmf, ymf)
                }
                LaeaMode::Equatorial => (a / rq, a, a * 0.5 * qp),
                LaeaMode::NorthPolar | LaeaMode::SouthPolar => (1.0, a, a),
            };
            (sin_b1, cos_b1, dd, xmf, ymf)
        };

        Ok(Self {
            a,
            e,
            e2,
            one_minus_e2,
            lon_0,
            lat_0,
            x_0,
            y_0,
            to_meter,
            mode,
            qp,
            rq,
            sin_b1,
            cos_b1,
            dd,
            xmf,
            ymf,
            apa,
            sin_phi0,
            cos_phi0,
        })
    }

    #[inline]
    fn auth_lat(&self, beta: f64) -> f64 {
        let t = 2.0 * beta;
        beta + self.apa[0] * t.sin() + self.apa[1] * (2.0 * t).sin() + self.apa[2] * (3.0 * t).sin()
    }
}

impl Operation for LambertAzimuthalEqualArea {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let dlon = wrap_lon_rad(c.x - self.lon_0);
        let (sin_lam, cos_lam) = dlon.sin_cos();
        let (sin_phi, cos_phi) = c.y.sin_cos();

        let (x_m, y_m) = if self.e == 0.0 {
            match self.mode {
                LaeaMode::NorthPolar => {
                    let cos_term = FRAC_PI_2 - c.y;
                    let rho = 2.0 * self.a * (0.5 * cos_term).sin();
                    (rho * sin_lam, -rho * cos_lam)
                }
                LaeaMode::SouthPolar => {
                    let cos_term = FRAC_PI_2 + c.y;
                    let rho = 2.0 * self.a * (0.5 * cos_term).sin();
                    (rho * sin_lam, rho * cos_lam)
                }
                LaeaMode::Equatorial | LaeaMode::Oblique => {
                    let denom = 1.0 + self.sin_phi0 * sin_phi + self.cos_phi0 * cos_phi * cos_lam;
                    if denom <= 1e-10 {
                        return Err(PyxisProjError::DomainError {
                            op: "laea",
                            reason: "antipodal point",
                        });
                    }
                    let kp = (2.0 / denom).sqrt();
                    (
                        self.a * kp * cos_phi * sin_lam,
                        self.a * kp * (self.cos_phi0 * sin_phi - self.sin_phi0 * cos_phi * cos_lam),
                    )
                }
            }
        } else {
            let q = qsfn(sin_phi, self.e, self.one_minus_e2);
            match self.mode {
                LaeaMode::NorthPolar => {
                    let diff = (self.qp - q).max(0.0);
                    let rho = self.a * diff.sqrt();
                    (rho * sin_lam, -rho * cos_lam)
                }
                LaeaMode::SouthPolar => {
                    let sum = (self.qp + q).max(0.0);
                    let rho = self.a * sum.sqrt();
                    (rho * sin_lam, rho * cos_lam)
                }
                LaeaMode::Equatorial | LaeaMode::Oblique => {
                    let sin_b = (q / self.qp).clamp(-1.0, 1.0);
                    let cos_b = (1.0 - sin_b * sin_b).max(0.0).sqrt();
                    let b = match self.mode {
                        LaeaMode::Oblique => {
                            1.0 + self.sin_b1 * sin_b + self.cos_b1 * cos_b * cos_lam
                        }
                        LaeaMode::Equatorial => 1.0 + cos_b * cos_lam,
                        _ => unreachable!(),
                    };
                    if b <= 1e-10 {
                        return Err(PyxisProjError::DomainError {
                            op: "laea",
                            reason: "antipodal point",
                        });
                    }
                    let b = (2.0 / b).sqrt();
                    let x = self.xmf * b * cos_b * sin_lam;
                    let y = match self.mode {
                        LaeaMode::Oblique => {
                            self.ymf * b * (self.cos_b1 * sin_b - self.sin_b1 * cos_b * cos_lam)
                        }
                        LaeaMode::Equatorial => self.ymf * b * sin_b,
                        _ => unreachable!(),
                    };
                    (x, y)
                }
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

        let (lon, lat) = if self.e == 0.0 {
            let rh = x.hypot(y);
            if rh < 1e-12 {
                return Ok(Coord4D::xyzt(self.lon_0, self.lat_0, c.z, c.t));
            }
            let mut sin_z = 0.5 * rh / self.a;
            if sin_z > 1.0 {
                if sin_z - 1.0 > 1e-10 {
                    return Err(PyxisProjError::DomainError {
                        op: "laea",
                        reason: "coordinate outside projection disk",
                    });
                }
                sin_z = 1.0;
            }
            let z = 2.0 * sin_z.asin();
            let (sin_z, cos_z) = z.sin_cos();
            let lat = (cos_z * self.sin_phi0 + y * sin_z * self.cos_phi0 / rh)
                .clamp(-1.0, 1.0)
                .asin();
            let lon = match self.mode {
                LaeaMode::NorthPolar => x.atan2(-y),
                LaeaMode::SouthPolar => x.atan2(y),
                LaeaMode::Equatorial | LaeaMode::Oblique => {
                    (x * sin_z).atan2(rh * self.cos_phi0 * cos_z - y * self.sin_phi0 * sin_z)
                }
            };
            (wrap_lon_rad(self.lon_0 + lon), lat)
        } else {
            match self.mode {
                LaeaMode::Equatorial | LaeaMode::Oblique => {
                    let x_scaled = x / self.dd;
                    let y_scaled = y * self.dd;
                    let rho = x_scaled.hypot(y_scaled);
                    if rho < 1e-12 {
                        return Ok(Coord4D::xyzt(self.lon_0, self.lat_0, c.z, c.t));
                    }
                    let s_ce = 0.5 * rho / self.rq;
                    if s_ce > 1.0 {
                        return Err(PyxisProjError::DomainError {
                            op: "laea",
                            reason: "coordinate outside projection disk",
                        });
                    }
                    let ce = 2.0 * s_ce.asin();
                    let (sin_ce, cos_ce) = ce.sin_cos();
                    let (ab, num, den) = match self.mode {
                        LaeaMode::Oblique => {
                            let ab = cos_ce * self.sin_b1 + y_scaled * sin_ce * self.cos_b1 / rho;
                            let num = x_scaled * sin_ce;
                            let den = rho * self.cos_b1 * cos_ce - y_scaled * self.sin_b1 * sin_ce;
                            (ab, num, den)
                        }
                        LaeaMode::Equatorial => {
                            let ab = y_scaled * sin_ce / rho;
                            let num = x_scaled * sin_ce;
                            let den = rho * cos_ce;
                            (ab, num, den)
                        }
                        _ => unreachable!(),
                    };
                    let lon = wrap_lon_rad(self.lon_0 + num.atan2(den));
                    let lat = self.auth_lat(ab.clamp(-1.0, 1.0).asin());
                    return Ok(Coord4D::xyzt(lon, lat, c.z, c.t));
                }
                LaeaMode::NorthPolar | LaeaMode::SouthPolar => {
                    let rho = x.hypot(y);
                    if rho < 1e-12 {
                        return Ok(Coord4D::xyzt(self.lon_0, self.lat_0, c.z, c.t));
                    }
                    let q = self.qp - (rho * rho) / (self.a * self.a);
                    let ab = (q / self.qp).clamp(-1.0, 1.0);
                    let ab = if matches!(self.mode, LaeaMode::SouthPolar) {
                        -ab
                    } else {
                        ab
                    };
                    let lon = match self.mode {
                        LaeaMode::NorthPolar => x.atan2(-y),
                        LaeaMode::SouthPolar => x.atan2(y),
                        _ => unreachable!(),
                    };
                    return Ok(Coord4D::xyzt(
                        wrap_lon_rad(self.lon_0 + lon),
                        self.auth_lat(ab.asin()),
                        c.z,
                        c.t,
                    ));
                }
            }
        };

        Ok(Coord4D::xyzt(lon, lat, c.z, c.t))
    }
}
