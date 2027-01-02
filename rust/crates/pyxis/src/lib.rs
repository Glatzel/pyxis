//! Provides pure-Rust, `no_std`-compatible coordinate conversion and geodetic
//! utilities.
//!
//! Core capabilities include:
//! - Decimal degrees <-> DMS angle conversions ([`angle`])
//! - Chinese coordinate obfuscation conversions ([`crypto`]: `WGS84`, `GCJ02`,
//!   `BD09`)
//! - Height compensation plane transformations ([`DatumCompensate`])
//! - Reference ellipsoid geometry and standard presets ([`Ellipsoid`])
//! - Gauss-Krüger / Transverse Mercator projection ([`GaussKruger`],
//!   [`ProjectionResult`])
//! - Geodetic `(lon, lat, height)` <-> `ECEF` `(x, y, z)` conversions
//!   ([`geodetic`])
//! - 2D rotation and frame migration ([`linear`], [`migrate`])
//! - 2D/3D Cartesian, polar, cylindrical, and spherical conversions ([`space`])
//!
//! # Notes
//!
//! * Feature flags: `std` (enabled by default), `libm` (for `no_std` math), and
//!   `serde`.
//! * Precision-critical modules promote `f32` (and future `f16`) inputs to
//!   [`GeoWorkFloat`] (`f64`, and future `f128`) internally while keeping
//!   public APIs generic over [`GeoFloat`].
//!
//! # Examples
//!
//! ```
//! use pyxis::{Ellipsoid, GaussKruger};
//!
//! let gk = GaussKruger::new(Ellipsoid::wgs84(), 120.0_f64, 500_000.0, 0.0)?;
//! let (e, n) = gk.forward(120.0_f64, 30.0);
//! assert!((e - 500_000.0).abs() < 1e-9);
//! assert!(n > 3_300_000.0);
//! # Ok::<(), pyxis::PyxisError>(())
//! ```

#![no_std]

extern crate alloc;

pub mod angle;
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

pub use angle::*;
pub use datum_compensate::*;
pub use ellipsoid::*;
pub use error::PyxisError;
pub use gauss_kruger::{GaussKruger, ProjectionResult, zone_from_lon_3deg, zone_from_lon_6deg};
pub use geodetic::*;
pub use linear::*;
pub use primitive::{GeoFloat, GeoWorkFloat};
pub use space::*;
