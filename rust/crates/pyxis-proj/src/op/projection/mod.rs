//! Map projections (`tmerc`, `utm`, `lcc`, `merc`, `webmerc`, `laea`, `stere`,
//! `aea`) and shared Snyder/PROJ mathematical helpers.

pub mod aea;
pub mod laea;
pub mod lcc;
pub mod merc;
pub mod stere;
pub mod tmerc;
pub mod utm;
pub mod webmerc;

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

#[allow(unused_imports)]
use num_traits::Float as _;

use crate::PyxisProjError;

pub use aea::AlbersEqualArea;
pub use laea::LambertAzimuthalEqualArea;
pub use lcc::LambertConformalConic;
pub use merc::Mercator;
pub use stere::Stereographic;
pub use tmerc::TransverseMercator;
pub use utm::Utm;
pub use webmerc::WebMercator;

/// Wraps an angle in radians to `(-PI, PI]`.
#[inline]
pub(crate) fn wrap_lon_rad(lon: f64) -> f64 {
    let mut x = (lon + PI) % (2.0 * PI);
    if x < 0.0 {
        x += 2.0 * PI;
    }
    let out = x - PI;
    if out <= -PI { out + 2.0 * PI } else { out }
}

/// Snyder `m = cos(phi) / sqrt(1 - e^2 sin^2(phi))`.
#[inline]
pub(crate) fn msfn(sin_phi: f64, cos_phi: f64, e2: f64) -> f64 {
    cos_phi / (1.0 - e2 * sin_phi * sin_phi).sqrt()
}

/// Snyder `t = tan(pi/4 - phi/2) / ((1 - e sin(phi)) / (1 + e sin(phi)))^(e/2)`.
#[inline]
pub(crate) fn tsfn(phi: f64, sin_phi: f64, e: f64) -> f64 {
    let es = e * sin_phi;
    let factor = if e == 0.0 {
        1.0
    } else {
        ((1.0 - es) / (1.0 + es)).powf(0.5 * e)
    };
    (0.5 * (FRAC_PI_2 - phi)).tan() / factor
}

/// Iterative inverse of [`tsfn`] (PROJ `pj_phi2`).
pub(crate) fn phi2(ts: f64, e: f64, op: &'static str) -> Result<f64, PyxisProjError> {
    let half_e = 0.5 * e;
    let mut phi = FRAC_PI_2 - 2.0 * ts.atan();
    if e == 0.0 {
        return Ok(phi);
    }
    for _ in 0..15 {
        let con = e * phi.sin();
        let dphi =
            FRAC_PI_2 - 2.0 * (ts * ((1.0 - con) / (1.0 + con)).powf(half_e)).atan() - phi;
        phi += dphi;
        if dphi.abs() <= 1e-13 {
            return Ok(phi);
        }
    }
    Err(PyxisProjError::DomainError {
        op,
        reason: "phi2 iteration failed to converge",
    })
}

/// Snyder authalic latitude helper `q(sin_phi, e)`.
#[inline]
pub(crate) fn qsfn(sin_phi: f64, e: f64, one_minus_e2: f64) -> f64 {
    if e < 1e-7 {
        2.0 * sin_phi
    } else {
        let con = e * sin_phi;
        one_minus_e2
            * (sin_phi / (1.0 - con * con) - (0.5 / e) * ((1.0 - con) / (1.0 + con)).ln())
    }
}

/// Validates and returns `to_meter` (finite and positive).
pub(crate) fn validate_to_meter(to_meter: f64) -> Result<f64, PyxisProjError> {
    if !to_meter.is_finite() || to_meter <= 0.0 {
        return Err(PyxisProjError::InvalidParameter {
            param: "to_meter",
            reason: "scale factor must be finite and positive".into(),
        });
    }
    Ok(to_meter)
}

#[allow(dead_code)]
const _CHECK_FRAC_PI_4: f64 = FRAC_PI_4;
