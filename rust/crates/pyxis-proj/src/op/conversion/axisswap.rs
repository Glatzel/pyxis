//! Axis permutation and sign inversion (`+proj=axisswap`).

use alloc::format;

use crate::PyxisProjError;
use crate::coord::Coord4D;
use crate::op::{OpCapabilities, OpCategory, OpMeta, Operation};

/// Metadata for `+proj=axisswap`.
pub const META: OpMeta = OpMeta {
    id: "axisswap",
    aliases: &[],
    name: "Axis order permutation",
    category: OpCategory::Conversion,
    capabilities: OpCapabilities::FORWARD
        .union(OpCapabilities::INVERSE)
        .union(OpCapabilities::ELLIPSOIDAL)
        .union(OpCapabilities::SPHERICAL)
        .union(OpCapabilities::D3)
        .union(OpCapabilities::D4)
        .union(OpCapabilities::NO_STD),
};

/// Permutes and/or negates coordinate axes according to PROJ's `+order`
/// specification (e.g. `[2, 1, 3, 4]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisSwap {
    order: [i8; 4],
}

impl AxisSwap {
    /// Creates an [`AxisSwap`] that swaps `x` and `y` (`[2, 1, 3, 4]`).
    #[must_use]
    pub const fn swap_xy() -> Self {
        Self {
            order: [2, 1, 3, 4],
        }
    }

    /// Creates an [`AxisSwap`] from a 1-based axis order slice (2, 3, or 4
    /// elements, e.g. `&[2, 1]` or `&[-2, 1, 3, 4]`).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if `order` does not form a
    /// valid permutation of `1..=4`.
    pub fn new(order: &[i8]) -> Result<Self, PyxisProjError> {
        if !(2..=4).contains(&order.len()) {
            return Err(PyxisProjError::InvalidParameter {
                param: "order",
                reason: format!("expected 2..=4 axes, got {}", order.len()),
            });
        }
        let mut full = [1_i8, 2, 3, 4];
        for (i, &val) in order.iter().enumerate() {
            full[i] = val;
        }
        let mut seen = [false; 4];
        for &val in &full {
            let abs = val.unsigned_abs();
            if !(1..=4).contains(&abs) {
                return Err(PyxisProjError::InvalidParameter {
                    param: "order",
                    reason: format!("axis index out of range 1..=4: {val}"),
                });
            }
            let idx = usize::from(abs - 1);
            if seen[idx] {
                return Err(PyxisProjError::InvalidParameter {
                    param: "order",
                    reason: format!("duplicate axis index: {abs}"),
                });
            }
            seen[idx] = true;
        }
        Ok(Self { order: full })
    }
}

impl Operation for AxisSwap {
    fn meta(&self) -> &'static OpMeta {
        &META
    }

    #[inline]
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let src = [c.x, c.y, c.z, c.t];
        let mut out = [0.0; 4];
        for (dst_idx, &spec) in self.order.iter().enumerate() {
            let src_idx = usize::from(spec.unsigned_abs() - 1);
            let v = src[src_idx];
            out[dst_idx] = if spec < 0 { -v } else { v };
        }
        Ok(Coord4D::xyzt(out[0], out[1], out[2], out[3]))
    }

    #[inline]
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError> {
        let src = [c.x, c.y, c.z, c.t];
        let mut out = [0.0; 4];
        for (dst_idx, &spec) in self.order.iter().enumerate() {
            let orig_idx = usize::from(spec.unsigned_abs() - 1);
            let v = src[dst_idx];
            out[orig_idx] = if spec < 0 { -v } else { v };
        }
        Ok(Coord4D::xyzt(out[0], out[1], out[2], out[3]))
    }
}
