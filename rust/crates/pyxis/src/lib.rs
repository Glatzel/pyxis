//! Pure-Rust, `no_std`-compatible coordinate conversion and geodetic utilities.
//!
//! Includes:
//! - Chinese coordinate obfuscation conversions ([`crypto`]: `WGS84`, `GCJ02`, `BD09`)
//! - Height compensation plane transformations ([`DatumCompensate`])
//! - Reference ellipsoid geometry and standard presets ([`Ellipsoid`])
//! - Gauss-Krüger / Transverse Mercator projection ([`GaussKruger`])
//! - Geodetic `(lon, lat, height)` <-> ECEF `(x, y, z)` conversions ([`geodetic`])
//! - 2D rotation and frame migration ([`linear`], [`migrate`])
//! - 2D/3D Cartesian, polar, cylindrical, and spherical conversions ([`space`])

#![no_std]

extern crate alloc;

pub mod crypto;
pub mod datum_compensate;
pub mod ellipsoid;
pub mod error;
pub mod gauss_kruger;
pub mod geodetic;
pub mod linear;
pub mod migrate;
pub mod primitive;
pub mod space;

pub use datum_compensate::*;
pub use ellipsoid::*;
pub use error::PyxisError;
pub use gauss_kruger::{GaussKruger, ProjectionResult, zone_from_lon_3deg, zone_from_lon_6deg};
pub use geodetic::*;
pub use linear::*;
pub use primitive::{GeoFloat, GeoWorkFloat};
pub use space::*;
