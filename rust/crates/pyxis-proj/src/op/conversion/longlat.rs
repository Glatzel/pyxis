//! Geographic (`longlat` / `latlong`) pass-through conversion.

use crate::PyxisProjError;
use crate::coord::{Coord4D, CoordBatchMut};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=longlat`.
pub const META: OpMeta = OpMeta {
    id: "longlat",
    aliases: &["latlong", "lonlat", "latlon"],
    name: "Geographic Coordinates (Long/Lat)",
    category: OpCategory::Conversion,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Geographic `(lon_rad, lat_rad, h, t)` pass-through with optional angular
/// scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongLat {
    /// Angular scale factor from radians (e.g. `1.0` for radians, `180/PI` for
    /// degrees).
    scale: f64,
}

impl Default for LongLat {
    fn default() -> Self {
        Self::radians()
    }
}

impl LongLat {
    /// Creates a standard PROJ pipeline `longlat` (radians).
    #[must_use]
    pub const fn radians() -> Self {
        Self { scale: 1.0 }
    }

    /// Creates a `longlat` with custom angular scale from radians.
    #[must_use]
    pub const fn with_scale(scale: f64) -> Self {
        Self { scale }
    }
}

impl Operation for LongLat {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, mut c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        c.x *= self.scale;
        c.y *= self.scale;
        Ok(c)
    }

    #[inline]
    fn inverse_one(&self, mut c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        c.x /= self.scale;
        c.y /= self.scale;
        Ok(c)
    }

    fn forward_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        if (self.scale - 1.0).abs() > 0.0 {
            let (xs, ys, _, _) = batch.axes_mut();
            for x in xs.iter_mut() {
                *x *= self.scale;
            }
            for y in ys.iter_mut() {
                *y *= self.scale;
            }
        }
        Ok(())
    }

    fn inverse_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        if (self.scale - 1.0).abs() > 0.0 {
            let (xs, ys, _, _) = batch.axes_mut();
            for x in xs.iter_mut() {
                *x /= self.scale;
            }
            for y in ys.iter_mut() {
                *y /= self.scale;
            }
        }
        Ok(())
    }
}
