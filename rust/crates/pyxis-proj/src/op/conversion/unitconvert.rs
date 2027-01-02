//! Linear and angular unit conversion (`+proj=unitconvert`).

use crate::PyxisProjError;
use crate::coord::{Coord4D, CoordBatchMut};
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=unitconvert`.
pub const META: OpMeta = OpMeta {
    id: "unitconvert",
    aliases: &[],
    name: "Unit conversion",
    category: OpCategory::Conversion,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Converts horizontal (`x, y`), vertical (`z`), and temporal (`t`) units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitConvert {
    xy_factor: f64,
    z_factor: f64,
    t_factor: f64,
}

impl Default for UnitConvert {
    fn default() -> Self {
        Self {
            xy_factor: 1.0,
            z_factor: 1.0,
            t_factor: 1.0,
        }
    }
}

impl UnitConvert {
    /// Creates a horizontal-only [`UnitConvert`] where `in_to_base` and
    /// `out_to_base` convert input/output units to a common base unit.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if either factor is not
    /// finite and positive.
    pub fn horizontal(in_to_base: f64, out_to_base: f64) -> Result<Self, PyxisProjError> {
        Self::new(in_to_base, out_to_base, 1.0, 1.0, 1.0, 1.0)
    }

    /// Creates a full 4D [`UnitConvert`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if any factor is not
    /// finite and positive.
    pub fn new(
        xy_in: f64,
        xy_out: f64,
        z_in: f64,
        z_out: f64,
        t_in: f64,
        t_out: f64,
    ) -> Result<Self, PyxisProjError> {
        for (name, val) in [
            ("xy_in", xy_in),
            ("xy_out", xy_out),
            ("z_in", z_in),
            ("z_out", z_out),
            ("t_in", t_in),
            ("t_out", t_out),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(PyxisProjError::InvalidParameter {
                    param: name,
                    reason: "unit conversion factor must be finite and positive".into(),
                });
            }
        }
        Ok(Self {
            xy_factor: xy_in / xy_out,
            z_factor: z_in / z_out,
            t_factor: t_in / t_out,
        })
    }
}

impl Operation for UnitConvert {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let t = if c.t.is_finite() && self.t_factor != 1.0 {
            c.t * self.t_factor
        } else {
            c.t
        };
        Ok(Coord4D::xyzt(
            c.x * self.xy_factor,
            c.y * self.xy_factor,
            c.z * self.z_factor,
            t,
        ))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let t = if c.t.is_finite() && self.t_factor != 1.0 {
            c.t / self.t_factor
        } else {
            c.t
        };
        Ok(Coord4D::xyzt(
            c.x / self.xy_factor,
            c.y / self.xy_factor,
            c.z / self.z_factor,
            t,
        ))
    }

    fn forward_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        let (xs, ys, zs, ts) = batch.axes_mut();
        if self.xy_factor != 1.0 {
            for x in xs.iter_mut() {
                *x *= self.xy_factor;
            }
            for y in ys.iter_mut() {
                *y *= self.xy_factor;
            }
        }
        if self.z_factor != 1.0
            && let Some(zs) = zs
        {
            for z in zs.iter_mut() {
                *z *= self.z_factor;
            }
        }
        if self.t_factor != 1.0
            && let Some(ts) = ts
        {
            for t in ts.iter_mut() {
                if t.is_finite() {
                    *t *= self.t_factor;
                }
            }
        }
        Ok(())
    }

    fn inverse_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        let (xs, ys, zs, ts) = batch.axes_mut();
        if self.xy_factor != 1.0 {
            for x in xs.iter_mut() {
                *x /= self.xy_factor;
            }
            for y in ys.iter_mut() {
                *y /= self.xy_factor;
            }
        }
        if self.z_factor != 1.0
            && let Some(zs) = zs
        {
            for z in zs.iter_mut() {
                *z /= self.z_factor;
            }
        }
        if self.t_factor != 1.0
            && let Some(ts) = ts
        {
            for t in ts.iter_mut() {
                if t.is_finite() {
                    *t /= self.t_factor;
                }
            }
        }
        Ok(())
    }
}
