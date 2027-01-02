//! Albers Equal Area projection (`+proj=aea`).

use core::f64::consts::FRAC_PI_2;

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::projection::{msfn, qsfn, validate_to_meter, wrap_lon_rad};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=aea`.
pub const META: OpMeta = OpMeta {
    id: "aea",
    aliases: &[],
    name: "Albers Equal Area",
    category: OpCategory::Projection,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Albers Equal Area conic projection (`+proj=aea`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbersEqualArea {
    a: f64,
    e: f64,
    e2: f64,
    one_minus_e2: f64,
    lon_0: f64,
    x_0: f64,
    y_0: f64,
    to_meter: f64,
    n: f64,
    c: f64,
    rho0: f64,
    dd: f64,
}

impl AlbersEqualArea {
    /// Creates an [`AlbersEqualArea`] projection.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if parallels or `to_meter`
    /// are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ellipsoid: Ellipsoid<f64>,
        lon_0_deg: f64,
        lat_0_deg: f64,
        lat_1_deg: f64,
        lat_2_deg: f64,
        x_0: f64,
        y_0: f64,
        to_meter: f64,
    ) -> Result<Self, PyxisProjError> {
        let to_meter = validate_to_meter(to_meter)?;
        let phi1 = lat_1_deg.to_radians();
        let phi2 = lat_2_deg.to_radians();
        let phi0 = lat_0_deg.to_radians();
        if (phi1 + phi2).abs() < 1e-10 {
            return Err(PyxisProjError::InvalidParameter {
                param: "lat_1/lat_2",
                reason: "standard parallels cannot be symmetric about the equator".into(),
            });
        }

        let a = ellipsoid.semi_major_axis();
        let e = ellipsoid.eccentricity();
        let e2 = ellipsoid.eccentricity2();
        let one_minus_e2 = 1.0 - e2;

        let (sin1, cos1) = phi1.sin_cos();
        let (sin2, cos2) = phi2.sin_cos();
        let secant = (phi1 - phi2).abs() >= 1e-10;

        let (n, c, dd, rho0) = if e == 0.0 {
            let n = if secant { 0.5 * (sin1 + sin2) } else { sin1 };
            let c = cos1 * cos1 + 2.0 * n * sin1;
            let dd = 1.0 / n;
            let rho0 = a * (c - 2.0 * n * phi0.sin()).max(0.0).sqrt() * dd;
            (n, c, dd, rho0)
        } else {
            let m1 = msfn(sin1, cos1, e2);
            let q1 = qsfn(sin1, e, one_minus_e2);
            let n = if secant {
                let m2 = msfn(sin2, cos2, e2);
                let q2 = qsfn(sin2, e, one_minus_e2);
                (m1 * m1 - m2 * m2) / (q2 - q1)
            } else {
                sin1
            };
            let c = m1 * m1 + n * q1;
            let dd = 1.0 / n;
            let q0 = qsfn(phi0.sin(), e, one_minus_e2);
            let rho0 = a * (c - n * q0).max(0.0).sqrt() * dd;
            (n, c, dd, rho0)
        };

        Ok(Self {
            a,
            e,
            e2,
            one_minus_e2,
            lon_0: lon_0_deg.to_radians(),
            x_0,
            y_0,
            to_meter,
            n,
            c,
            rho0,
            dd,
        })
    }

    #[inline]
    fn phi1_from_q(&self, q: f64) -> f64 {
        let mut phi = (0.5 * q).clamp(-1.0, 1.0).asin();
        if self.e < 1e-7 {
            return phi;
        }
        for _ in 0..15 {
            let (s, c) = phi.sin_cos();
            let con = self.e * s;
            let omc2 = 1.0 - con * con;
            let dphi = 0.5
                * (omc2 * omc2)
                / c
                * (q / self.one_minus_e2 - s / omc2 + (0.5 / self.e) * ((1.0 - con) / (1.0 + con)).ln());
            phi += dphi;
            if dphi.abs() <= 1e-13 {
                break;
            }
        }
        phi.clamp(-FRAC_PI_2, FRAC_PI_2)
    }
}

impl Operation for AlbersEqualArea {
    fn meta(&self) -> &'static OpMeta { &META }

    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let dlon = wrap_lon_rad(c.x - self.lon_0);
        let sin_phi = c.y.sin();
        let rho_sq = if self.e == 0.0 {
            self.c - 2.0 * self.n * sin_phi
        } else {
            self.c - self.n * qsfn(sin_phi, self.e, self.one_minus_e2)
        };
        if rho_sq < -1e-12 {
            return Err(PyxisProjError::DomainError {
                op: "aea",
                reason: "coordinate outside domain",
            });
        }
        let rho = self.a * rho_sq.max(0.0).sqrt() * self.dd;
        let (sin_t, cos_t) = (self.n * dlon).sin_cos();
        let x_m = self.x_0 + rho * sin_t;
        let y_m = self.y_0 + self.rho0 - rho * cos_t;
        Ok(Coord4D::xyzt(
            x_m / self.to_meter,
            y_m / self.to_meter,
            c.z,
            c.t,
        ))
    }

    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let mut dx = c.x * self.to_meter - self.x_0;
        let mut dy = self.rho0 - (c.y * self.to_meter - self.y_0);
        let rho = dx.hypot(dy);
        if rho < 1e-12 {
            let q = self.c * self.dd;
            let lat = if self.e == 0.0 {
                (0.5 * q).clamp(-1.0, 1.0).asin()
            } else {
                self.phi1_from_q(q)
            };
            return Ok(Coord4D::xyzt(self.lon_0, lat, c.z, c.t));
        }
        if self.n < 0.0 {
            dx = -dx;
            dy = -dy;
        }
        let rho_n = rho / self.a;
        let q = (self.c - rho_n * rho_n * self.n * self.n) * self.dd;
        let lat = if self.e == 0.0 {
            (0.5 * q).clamp(-1.0, 1.0).asin()
        } else {
            self.phi1_from_q(q)
        };
        let lon = wrap_lon_rad(self.lon_0 + dx.atan2(dy) / self.n);
        Ok(Coord4D::xyzt(lon, lat, c.z, c.t))
    }
}
