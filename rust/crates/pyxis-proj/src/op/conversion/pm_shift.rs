//! Internal prime meridian longitude shift conversion.

use crate::PyxisProjError;
use crate::coord::{Coord4D, CoordBatchMut};
use crate::op::conversion::longlat;
use crate::op::{OpMeta, Operation};

/// Internal operation shifting longitude (`x`, in radians) by `offset_rad`.
///
/// Used by [`crate::Transformer`] to convert between a CRS's prime meridian
/// and Greenwich.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PrimeMeridianShift {
    offset_rad: f64,
}

impl PrimeMeridianShift {
    #[must_use]
    pub(crate) const fn new(offset_rad: f64) -> Self {
        Self { offset_rad }
    }
}

impl Operation for PrimeMeridianShift {
    fn meta(&self) -> &'static OpMeta {
        &longlat::META
    }

    #[inline]
    fn forward_one(&self, mut c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        c.x += self.offset_rad;
        Ok(c)
    }

    #[inline]
    fn inverse_one(&self, mut c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        c.x -= self.offset_rad;
        Ok(c)
    }

    fn forward_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        if self.offset_rad != 0.0 {
            let (xs, _, _, _) = batch.axes_mut();
            for x in xs.iter_mut() {
                *x += self.offset_rad;
            }
        }
        Ok(())
    }

    fn inverse_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        if self.offset_rad != 0.0 {
            let (xs, _, _, _) = batch.axes_mut();
            for x in xs.iter_mut() {
                *x -= self.offset_rad;
            }
        }
        Ok(())
    }
}
