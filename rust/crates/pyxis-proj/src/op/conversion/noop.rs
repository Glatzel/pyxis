//! Identity no-op transformation (`+proj=noop`).

use crate::PyxisProjError;
use crate::coord::{Coord4D, CoordBatchMut};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=noop`.
pub const META: OpMeta = OpMeta {
    id: "noop",
    aliases: &[],
    name: "No operation",
    category: OpCategory::PipelineControl,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Identity operation returning coordinates unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Noop;

impl Operation for Noop {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        Ok(c)
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        Ok(c)
    }

    #[inline]
    fn forward_batch(&self, _batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        Ok(())
    }

    #[inline]
    fn inverse_batch(&self, _batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        Ok(())
    }
}
