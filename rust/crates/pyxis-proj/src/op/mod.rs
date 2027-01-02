//! PROJ operation traits, capability metadata, and categorized
//! implementations.

pub mod conversion;
pub mod datum;
pub mod projection;

use core::fmt::Debug;

use crate::PyxisProjError;
use crate::coord::{Coord, Coord4D, CoordBatchMut, CoordBufferMut, CoordChunk};

/// High-level PROJ operation category.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpCategory {
    /// Map projection (e.g., `tmerc`, `lcc`, `merc`).
    Projection,
    /// Coordinate conversion (e.g., `cart`, `unitconvert`, `axisswap`).
    Conversion,
    /// Datum / frame transformation (e.g., `helmert`, `molodensky`).
    Datum,
    /// Pipeline control (`push`, `pop`, `noop`).
    PipelineControl,
}

/// Bitflag capabilities reported by an [`Operation`] for coverage tracking.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct OpCapabilities(u32);

impl OpCapabilities {
    /// Supports forward transformation.
    pub const FORWARD: Self = Self(1 << 0);
    /// Supports inverse transformation.
    pub const INVERSE: Self = Self(1 << 1);
    /// Supports local distortion/scale factors (future).
    pub const FACTORS: Self = Self(1 << 2);
    /// Supports ellipsoidal earth models.
    pub const ELLIPSOIDAL: Self = Self(1 << 3);
    /// Supports spherical earth models.
    pub const SPHERICAL: Self = Self(1 << 4);
    /// Propagates or transforms 3D (`z`) coordinates.
    pub const D3: Self = Self(1 << 5);
    /// Propagates or transforms 4D (`t`) coordinates.
    pub const D4: Self = Self(1 << 6);
    /// Works in `#![no_std]` environments.
    pub const NO_STD: Self = Self(1 << 7);

    /// Combines two capability sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all bits in `other` are present in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Static metadata describing a PROJ operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpMeta {
    /// Canonical PROJ `+proj=<id>` identifier.
    pub id: &'static str,
    /// Alternative PROJ identifiers (e.g., `etmerc`, `latlong`).
    pub aliases: &'static [&'static str],
    /// Human-readable operation name.
    pub name: &'static str,
    /// Operation category.
    pub category: OpCategory,
    /// Supported capabilities.
    pub capabilities: OpCapabilities,
}

/// Core trait implemented by all PROJ operations.
///
/// Batch methods operate directly on zero-copy columnar [`CoordBatchMut`]
/// views, allowing future SIMD implementations without breaking public APIs.
pub trait Operation: Send + Sync + Debug {
    /// Returns static metadata for this operation.
    fn meta(&self) -> &'static OpMeta;

    /// Transforms a single coordinate in the forward direction.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if the input is outside the operation domain
    /// or forward direction is unsupported.
    fn forward_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError>;

    /// Transforms a single coordinate in the inverse direction.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if the input is outside the operation domain
    /// or inverse direction is unsupported.
    fn inverse_one(&self, c: Coord4D) -> Result<Coord4D, PyxisProjError>;

    /// Transforms a zero-copy columnar batch in the forward direction.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::forward_one`].
    fn forward_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        for i in 0..batch.len() {
            let out = self.forward_one(batch.get(i))?;
            batch.set(i, out);
        }
        Ok(())
    }

    /// Transforms a zero-copy columnar batch in the inverse direction.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::inverse_one`].
    fn inverse_batch(&self, batch: &mut CoordBatchMut<'_>) -> Result<(), PyxisProjError> {
        for i in 0..batch.len() {
            let out = self.inverse_one(batch.get(i))?;
            batch.set(i, out);
        }
        Ok(())
    }
}

/// Ergonomic scalar and mutable-buffer methods for any [`Operation`].
pub trait OperationExt: Operation {
    /// Transforms a single coordinate in the forward direction.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Operation::forward_one`].
    #[inline]
    fn forward<C: Coord>(&self, coord: C) -> Result<C, PyxisProjError> {
        Ok(C::from_coord4d(self.forward_one(coord.to_coord4d())?))
    }

    /// Transforms a mutable coordinate buffer in-place in the forward
    /// direction.
    ///
    /// # Errors
    ///
    /// Propagates buffer length and operation errors.
    fn forward_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
    ) -> Result<(), PyxisProjError> {
        let len = coords.coord_len()?;
        if len == 0 {
            return Ok(());
        }
        if let Some(mut batch) = coords.as_batch_mut() {
            return self.forward_batch(&mut batch);
        }
        let mut chunk = CoordChunk::new();
        let mut offset = 0;
        while offset < len {
            let n = coords.load_chunk(offset, &mut chunk);
            self.forward_batch(&mut chunk.as_batch_mut(n))?;
            coords.store_chunk(offset, &chunk, n);
            offset += n;
        }
        Ok(())
    }

    /// Transforms a single coordinate in the inverse direction.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Operation::inverse_one`].
    #[inline]
    fn inverse<C: Coord>(&self, coord: C) -> Result<C, PyxisProjError> {
        Ok(C::from_coord4d(self.inverse_one(coord.to_coord4d())?))
    }

    /// Transforms a mutable coordinate buffer in-place in the inverse
    /// direction.
    ///
    /// # Errors
    ///
    /// Propagates buffer length and operation errors.
    fn inverse_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
    ) -> Result<(), PyxisProjError> {
        let len = coords.coord_len()?;
        if len == 0 {
            return Ok(());
        }
        if let Some(mut batch) = coords.as_batch_mut() {
            return self.inverse_batch(&mut batch);
        }
        let mut chunk = CoordChunk::new();
        let mut offset = 0;
        while offset < len {
            let n = coords.load_chunk(offset, &mut chunk);
            self.inverse_batch(&mut chunk.as_batch_mut(n))?;
            coords.store_chunk(offset, &chunk, n);
            offset += n;
        }
        Ok(())
    }
}

impl<T: Operation + ?Sized> OperationExt for T {}
