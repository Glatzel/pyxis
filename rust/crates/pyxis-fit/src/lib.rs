//! Nonlinear least-squares fitting routines for geodetic coordinate
//! transformations, backed by `faer`.
//!
//! Currently supports 3-, 6-, and 7-parameter 3D Helmert fitting with optional
//! exact `SO(3)` rotation, EPSG 9606/9607 conventions, analytical Jacobians, and
//! centroid conditioning for ECEF coordinates.

#![no_std]

extern crate alloc;

pub mod error;
pub mod helmert;
mod lm;

pub use error::FitError;
pub use helmert::{
    FitReport, Helmert3Params, Helmert6Params, Helmert7Params, HelmertConvention, HelmertOptions,
    fit_helmert3, fit_helmert6, fit_helmert7,
};
