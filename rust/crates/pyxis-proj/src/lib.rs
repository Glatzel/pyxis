//! Pure-Rust, `#![no_std]` PROJ-compatible coordinate transformation engine.
//!
//! # Examples
//!
//! ```
//! use pyxis_proj::Transformer;
//!
//! let t = Transformer::from_crs("EPSG:4326", "EPSG:3857")?.always_xy(true)?;
//! let (x, y) = t.transform((120.0_f64, 30.0))?;
//! assert!((x - 13_358_338.895_192_828).abs() < 1e-6);
//! assert!((y - 3_503_549.843_504_374).abs() < 1e-6);
//! # Ok::<(), pyxis_proj::PyxisProjError>(())
//! ```

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod catalog;
pub mod coord;
pub mod crs;
pub mod error;
pub mod op;
pub mod parse;
pub mod pipeline;
pub mod registry;
pub mod transformer;

#[cfg(feature = "proj-db")]
pub use catalog::ProjDbCatalog;
pub use catalog::{BuiltinCatalog, Catalog, DatumTransform};
pub use coord::{
    CHUNK_LEN, Coord, Coord2D, Coord3D, Coord4D, CoordBatchMut, CoordBufferMut, CoordChunk,
    Direction,
};
pub use crs::{Area, AuthorityCode, AxisOrder, Crs, CrsKind, ProjectionSpec};
pub use error::PyxisProjError;
pub use op::{OpCapabilities, OpCategory, OpMeta, Operation, OperationExt};
pub use pipeline::{Pipeline, PipelineStep, StackMask};
pub use transformer::{RankedTransform, Transformer};
