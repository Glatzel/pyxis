//! Coordinate types and zero-copy columnar / chunked buffer abstractions.

use alloc::vec::Vec;
use core::fmt;

use crate::PyxisProjError;

/// Stack chunk size for AoS and `f32` batch processing (~1 KB for 2D `f64`).
pub const CHUNK_LEN: usize = 64;

/// Transformation direction.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Direction {
    /// Forward transformation (e.g., geodetic -> projected, or source ->
    /// target).
    #[default]
    Forward,
    /// Inverse transformation (e.g., projected -> geodetic, or target ->
    /// source).
    Inverse,
}

impl Direction {
    /// Returns the opposite transformation direction.
    #[must_use]
    pub const fn inverted(self) -> Self {
        match self {
            Self::Forward => Self::Inverse,
            Self::Inverse => Self::Forward,
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward => f.write_str("forward"),
            Self::Inverse => f.write_str("inverse"),
        }
    }
}

/// 2D coordinate `(x, y)` in `f64`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Coord2D {
    /// First axis (`x` / longitude / easting).
    pub x: f64,
    /// Second axis (`y` / latitude / northing).
    pub y: f64,
}

impl Coord2D {
    /// Creates a new 2D coordinate.
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// 3D coordinate `(x, y, z)` in `f64`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Coord3D {
    /// First axis (`x` / longitude / easting).
    pub x: f64,
    /// Second axis (`y` / latitude / northing).
    pub y: f64,
    /// Third axis (`z` / ellipsoidal height / orthometric height).
    pub z: f64,
}

impl Coord3D {
    /// Creates a new 3D coordinate.
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
}

/// Canonical 4D working coordinate `(x, y, z, t)` used internally by
/// operations and pipelines.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coord4D {
    /// First axis (`x` / longitude / easting).
    pub x: f64,
    /// Second axis (`y` / latitude / northing).
    pub y: f64,
    /// Third axis (`z` / height), `0.0` when omitted.
    pub z: f64,
    /// Fourth axis (`t` / epoch), `f64::INFINITY` when omitted.
    pub t: f64,
}

impl Default for Coord4D {
    fn default() -> Self {
        Self::xy(0.0, 0.0)
    }
}

impl Coord4D {
    /// Creates a 2D [`Coord4D`] with `z = 0.0` and `t = f64::INFINITY`.
    #[must_use]
    pub const fn xy(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            z: 0.0,
            t: f64::INFINITY,
        }
    }

    /// Creates a 3D [`Coord4D`] with `t = f64::INFINITY`.
    #[must_use]
    pub const fn xyz(x: f64, y: f64, z: f64) -> Self {
        Self {
            x,
            y,
            z,
            t: f64::INFINITY,
        }
    }

    /// Creates a 4D [`Coord4D`].
    #[must_use]
    pub const fn xyzt(x: f64, y: f64, z: f64, t: f64) -> Self {
        Self { x, y, z, t }
    }
}

/// Trait for scalar coordinate types accepted by `transform` / `forward` /
/// `inverse`.
///
/// Implement this trait on custom coordinate structs to use them directly with
/// `pyxis-proj` without any `unsafe` pointers.
///
/// # Examples
///
/// ```
/// use pyxis_proj::{Coord, Coord4D};
///
/// #[derive(Debug, Clone, Copy, PartialEq)]
/// struct Pt {
///     lon: f64,
///     lat: f64,
/// }
///
/// impl Coord for Pt {
///     fn to_coord4d(&self) -> Coord4D { Coord4D::xy(self.lon, self.lat) }
///     fn from_coord4d(c: Coord4D) -> Self { Self { lon: c.x, lat: c.y } }
/// }
/// ```
pub trait Coord: Sized {
    /// Whether this coordinate carries a `z` component.
    const HAS_Z: bool = false;
    /// Whether this coordinate carries a `t` component.
    const HAS_T: bool = false;

    /// Converts this coordinate into a canonical [`Coord4D`].
    fn to_coord4d(&self) -> Coord4D;

    /// Constructs `Self` from a transformed [`Coord4D`].
    fn from_coord4d(c: Coord4D) -> Self;
}

impl Coord for Coord2D {
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xy(self.x, self.y)
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        Self::new(c.x, c.y)
    }
}

impl Coord for Coord3D {
    const HAS_Z: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(self.x, self.y, self.z)
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        Self::new(c.x, c.y, c.z)
    }
}

impl Coord for Coord4D {
    const HAS_Z: bool = true;
    const HAS_T: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        *self
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        c
    }
}

impl Coord for (f64, f64) {
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xy(self.0, self.1)
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        (c.x, c.y)
    }
}

impl Coord for [f64; 2] {
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xy(self[0], self[1])
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        [c.x, c.y]
    }
}

impl Coord for (f64, f64, f64) {
    const HAS_Z: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(self.0, self.1, self.2)
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        (c.x, c.y, c.z)
    }
}

impl Coord for [f64; 3] {
    const HAS_Z: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(self[0], self[1], self[2])
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        [c.x, c.y, c.z]
    }
}

impl Coord for (f64, f64, f64, f64) {
    const HAS_Z: bool = true;
    const HAS_T: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyzt(self.0, self.1, self.2, self.3)
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        (c.x, c.y, c.z, c.t)
    }
}

impl Coord for [f64; 4] {
    const HAS_Z: bool = true;
    const HAS_T: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyzt(self[0], self[1], self[2], self[3])
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        [c.x, c.y, c.z, c.t]
    }
}

impl Coord for (f32, f32) {
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xy(f64::from(self.0), f64::from(self.1))
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        (c.x as f32, c.y as f32)
    }
}

impl Coord for [f32; 2] {
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xy(f64::from(self[0]), f64::from(self[1]))
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        [c.x as f32, c.y as f32]
    }
}

impl Coord for (f32, f32, f32) {
    const HAS_Z: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(f64::from(self.0), f64::from(self.1), f64::from(self.2))
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        (c.x as f32, c.y as f32, c.z as f32)
    }
}

impl Coord for [f32; 3] {
    const HAS_Z: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyz(f64::from(self[0]), f64::from(self[1]), f64::from(self[2]))
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        [c.x as f32, c.y as f32, c.z as f32]
    }
}

impl Coord for (f32, f32, f32, f32) {
    const HAS_Z: bool = true;
    const HAS_T: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyzt(
            f64::from(self.0),
            f64::from(self.1),
            f64::from(self.2),
            f64::from(self.3),
        )
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        (c.x as f32, c.y as f32, c.z as f32, c.t as f32)
    }
}

impl Coord for [f32; 4] {
    const HAS_Z: bool = true;
    const HAS_T: bool = true;
    #[inline]
    fn to_coord4d(&self) -> Coord4D {
        Coord4D::xyzt(
            f64::from(self[0]),
            f64::from(self[1]),
            f64::from(self[2]),
            f64::from(self[3]),
        )
    }
    #[inline]
    fn from_coord4d(c: Coord4D) -> Self {
        [c.x as f32, c.y as f32, c.z as f32, c.t as f32]
    }
}

/// Mutable tuple of axis slices returned by [`CoordBatchMut::axes_mut`].
pub type AxesMut<'a> = (
    &'a mut [f64],
    &'a mut [f64],
    Option<&'a mut [f64]>,
    Option<&'a mut [f64]>,
);

/// Validated zero-copy borrowed columnar batch view passed to
/// [`crate::op::Operation`] batch kernels.
#[derive(Debug)]
pub struct CoordBatchMut<'a> {
    x: &'a mut [f64],
    y: &'a mut [f64],
    z: Option<&'a mut [f64]>,
    t: Option<&'a mut [f64]>,
}

impl<'a> CoordBatchMut<'a> {
    /// Creates a 2D zero-copy columnar coordinate batch.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::MismatchedBufferLengths`] if `x.len() !=
    /// y.len()`.
    pub fn new_2d(x: &'a mut [f64], y: &'a mut [f64]) -> Result<Self, PyxisProjError> {
        if x.len() != y.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: x.len(),
                actual: y.len(),
                axis: "y",
            });
        }
        Ok(Self {
            x,
            y,
            z: None,
            t: None,
        })
    }

    /// Creates a 3D zero-copy columnar coordinate batch.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::MismatchedBufferLengths`] if slice lengths
    /// differ.
    pub fn new_3d(
        x: &'a mut [f64],
        y: &'a mut [f64],
        z: &'a mut [f64],
    ) -> Result<Self, PyxisProjError> {
        if x.len() != y.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: x.len(),
                actual: y.len(),
                axis: "y",
            });
        }
        if x.len() != z.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: x.len(),
                actual: z.len(),
                axis: "z",
            });
        }
        Ok(Self {
            x,
            y,
            z: Some(z),
            t: None,
        })
    }

    /// Creates a 4D zero-copy columnar coordinate batch.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::MismatchedBufferLengths`] if slice lengths
    /// differ.
    pub fn new_4d(
        x: &'a mut [f64],
        y: &'a mut [f64],
        z: &'a mut [f64],
        t: &'a mut [f64],
    ) -> Result<Self, PyxisProjError> {
        let mut batch = Self::new_3d(x, y, z)?;
        if batch.x.len() != t.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: batch.x.len(),
                actual: t.len(),
                axis: "t",
            });
        }
        batch.t = Some(t);
        Ok(batch)
    }

    /// Returns the `x` slice.
    #[must_use]
    #[inline]
    pub const fn x(&self) -> &[f64] {
        self.x
    }

    /// Returns the `y` slice.
    #[must_use]
    #[inline]
    pub const fn y(&self) -> &[f64] {
        self.y
    }

    /// Returns the optional `z` slice.
    #[must_use]
    #[inline]
    pub fn z(&self) -> Option<&[f64]> {
        self.z.as_deref()
    }

    /// Returns the optional `t` slice.
    #[must_use]
    #[inline]
    pub fn t(&self) -> Option<&[f64]> {
        self.t.as_deref()
    }

    /// Returns a mutable `x` slice.
    #[inline]
    pub const fn x_mut(&mut self) -> &mut [f64] {
        self.x
    }

    /// Returns a mutable `y` slice.
    #[inline]
    pub const fn y_mut(&mut self) -> &mut [f64] {
        self.y
    }

    /// Returns an optional mutable `z` slice.
    #[inline]
    pub fn z_mut(&mut self) -> Option<&mut [f64]> {
        self.z.as_deref_mut()
    }

    /// Returns an optional mutable `t` slice.
    #[inline]
    pub fn t_mut(&mut self) -> Option<&mut [f64]> {
        self.t.as_deref_mut()
    }

    /// Borrows all mutable axis slices simultaneously.
    #[inline]
    pub fn axes_mut(&mut self) -> AxesMut<'_> {
        (self.x, self.y, self.z.as_deref_mut(), self.t.as_deref_mut())
    }

    /// Returns the number of coordinates in the batch.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.x.len()
    }

    /// Returns `true` if the batch contains no coordinates.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Reads coordinate `i` as a [`Coord4D`].
    #[must_use]
    #[inline]
    pub fn get(&self, i: usize) -> Coord4D {
        Coord4D {
            x: self.x[i],
            y: self.y[i],
            z: self.z.as_ref().map_or(0.0, |z| z[i]),
            t: self.t.as_ref().map_or(f64::INFINITY, |t| t[i]),
        }
    }

    /// Writes `c` back into coordinate `i`.
    #[inline]
    pub fn set(&mut self, i: usize, c: Coord4D) {
        self.x[i] = c.x;
        self.y[i] = c.y;
        if let Some(z) = self.z.as_deref_mut() {
            z[i] = c.z;
        }
        if let Some(t) = self.t.as_deref_mut() {
            t[i] = c.t;
        }
    }

    /// Borrows a sub-range `start..end` of this batch as a smaller
    /// [`CoordBatchMut`].
    #[inline]
    pub fn slice_mut(&mut self, start: usize, end: usize) -> CoordBatchMut<'_> {
        CoordBatchMut {
            x: &mut self.x[start..end],
            y: &mut self.y[start..end],
            z: self.z.as_deref_mut().map(|z| &mut z[start..end]),
            t: self.t.as_deref_mut().map(|t| &mut t[start..end]),
        }
    }
}

/// Stack-allocated columnar micro-chunk used for AoS and `f32` coordinate
/// buffers.
#[derive(Debug, Clone)]
pub struct CoordChunk {
    /// X values.
    pub x: [f64; CHUNK_LEN],
    /// Y values.
    pub y: [f64; CHUNK_LEN],
    /// Z values.
    pub z: [f64; CHUNK_LEN],
    /// T values.
    pub t: [f64; CHUNK_LEN],
    /// Whether `z` values are populated.
    pub has_z: bool,
    /// Whether `t` values are populated.
    pub has_t: bool,
}

impl Default for CoordChunk {
    fn default() -> Self {
        Self::new()
    }
}

impl CoordChunk {
    /// Creates an empty stack-allocated [`CoordChunk`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            x: [0.0; CHUNK_LEN],
            y: [0.0; CHUNK_LEN],
            z: [0.0; CHUNK_LEN],
            t: [f64::INFINITY; CHUNK_LEN],
            has_z: false,
            has_t: false,
        }
    }

    /// Borrows the active prefix `0..len` as a [`CoordBatchMut`].
    #[inline]
    pub fn as_batch_mut(&mut self, len: usize) -> CoordBatchMut<'_> {
        CoordBatchMut {
            x: &mut self.x[..len],
            y: &mut self.y[..len],
            z: self.has_z.then(|| &mut self.z[..len]),
            t: self.has_t.then(|| &mut self.t[..len]),
        }
    }
}

/// Mutable buffer of coordinates supporting both zero-copy columnar batches and
/// L1-chunked AoS inputs.
pub trait CoordBufferMut {
    /// Returns the number of coordinates or an error if column lengths
    /// disagree.
    fn coord_len(&self) -> Result<usize, PyxisProjError>;

    /// Fast path: returns a zero-copy borrowed [`CoordBatchMut`] for
    /// contiguous `f64` columnar buffers.
    fn as_batch_mut(&mut self) -> Option<CoordBatchMut<'_>> {
        None
    }

    /// Fallback path: loads up to [`CHUNK_LEN`] elements starting at `offset`
    /// into `dst` and returns the number of loaded elements.
    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize;

    /// Fallback path: writes `len` transformed elements from `src` back
    /// starting at `offset`.
    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize);
}

impl CoordBufferMut for CoordBatchMut<'_> {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        Ok(self.x.len())
    }

    #[inline]
    fn as_batch_mut(&mut self) -> Option<CoordBatchMut<'_>> {
        Some(CoordBatchMut {
            x: self.x,
            y: self.y,
            z: self.z.as_deref_mut(),
            t: self.t.as_deref_mut(),
        })
    }

    fn load_chunk(&self, _offset: usize, _dst: &mut CoordChunk) -> usize {
        0
    }
    fn store_chunk(&mut self, _offset: usize, _src: &CoordChunk, _len: usize) {}
}

impl CoordBufferMut for (&mut [f64], &mut [f64]) {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        if self.0.len() != self.1.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.1.len(),
                axis: "y",
            });
        }
        Ok(self.0.len())
    }

    #[inline]
    fn as_batch_mut(&mut self) -> Option<CoordBatchMut<'_>> {
        CoordBatchMut::new_2d(self.0, self.1).ok()
    }

    fn load_chunk(&self, _offset: usize, _dst: &mut CoordChunk) -> usize {
        0
    }
    fn store_chunk(&mut self, _offset: usize, _src: &CoordChunk, _len: usize) {}
}

impl CoordBufferMut for (&mut [f64], &mut [f64], &mut [f64]) {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        if self.0.len() != self.1.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.1.len(),
                axis: "y",
            });
        }
        if self.0.len() != self.2.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.2.len(),
                axis: "z",
            });
        }
        Ok(self.0.len())
    }

    #[inline]
    fn as_batch_mut(&mut self) -> Option<CoordBatchMut<'_>> {
        CoordBatchMut::new_3d(self.0, self.1, self.2).ok()
    }

    fn load_chunk(&self, _offset: usize, _dst: &mut CoordChunk) -> usize {
        0
    }
    fn store_chunk(&mut self, _offset: usize, _src: &CoordChunk, _len: usize) {}
}

impl CoordBufferMut for (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        if self.0.len() != self.1.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.1.len(),
                axis: "y",
            });
        }
        if self.0.len() != self.2.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.2.len(),
                axis: "z",
            });
        }
        if self.0.len() != self.3.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.3.len(),
                axis: "t",
            });
        }
        Ok(self.0.len())
    }

    #[inline]
    fn as_batch_mut(&mut self) -> Option<CoordBatchMut<'_>> {
        CoordBatchMut::new_4d(self.0, self.1, self.2, self.3).ok()
    }

    fn load_chunk(&self, _offset: usize, _dst: &mut CoordChunk) -> usize {
        0
    }
    fn store_chunk(&mut self, _offset: usize, _src: &CoordChunk, _len: usize) {}
}

impl CoordBufferMut for (&mut [f32], &mut [f32]) {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        if self.0.len() != self.1.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.1.len(),
                axis: "y",
            });
        }
        Ok(self.0.len())
    }

    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize {
        let n = (self.0.len() - offset).min(CHUNK_LEN);
        dst.has_z = false;
        dst.has_t = false;
        for i in 0..n {
            dst.x[i] = f64::from(self.0[offset + i]);
            dst.y[i] = f64::from(self.1[offset + i]);
        }
        n
    }

    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize) {
        for i in 0..len {
            self.0[offset + i] = src.x[i] as f32;
            self.1[offset + i] = src.y[i] as f32;
        }
    }
}

impl CoordBufferMut for (&mut [f32], &mut [f32], &mut [f32]) {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        if self.0.len() != self.1.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.1.len(),
                axis: "y",
            });
        }
        if self.0.len() != self.2.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.2.len(),
                axis: "z",
            });
        }
        Ok(self.0.len())
    }

    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize {
        let n = (self.0.len() - offset).min(CHUNK_LEN);
        dst.has_z = true;
        dst.has_t = false;
        for i in 0..n {
            dst.x[i] = f64::from(self.0[offset + i]);
            dst.y[i] = f64::from(self.1[offset + i]);
            dst.z[i] = f64::from(self.2[offset + i]);
        }
        n
    }

    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize) {
        for i in 0..len {
            self.0[offset + i] = src.x[i] as f32;
            self.1[offset + i] = src.y[i] as f32;
            self.2[offset + i] = src.z[i] as f32;
        }
    }
}

impl CoordBufferMut for (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        if self.0.len() != self.1.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.1.len(),
                axis: "y",
            });
        }
        if self.0.len() != self.2.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.2.len(),
                axis: "z",
            });
        }
        if self.0.len() != self.3.len() {
            return Err(PyxisProjError::MismatchedBufferLengths {
                expected: self.0.len(),
                actual: self.3.len(),
                axis: "t",
            });
        }
        Ok(self.0.len())
    }

    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize {
        let n = (self.0.len() - offset).min(CHUNK_LEN);
        dst.has_z = true;
        dst.has_t = true;
        for i in 0..n {
            dst.x[i] = f64::from(self.0[offset + i]);
            dst.y[i] = f64::from(self.1[offset + i]);
            dst.z[i] = f64::from(self.2[offset + i]);
            dst.t[i] = f64::from(self.3[offset + i]);
        }
        n
    }

    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize) {
        for i in 0..len {
            self.0[offset + i] = src.x[i] as f32;
            self.1[offset + i] = src.y[i] as f32;
            self.2[offset + i] = src.z[i] as f32;
            self.3[offset + i] = src.t[i] as f32;
        }
    }
}

impl<T: Coord> CoordBufferMut for [T] {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        Ok(self.len())
    }

    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize {
        let n = (self.len() - offset).min(CHUNK_LEN);
        dst.has_z = T::HAS_Z;
        dst.has_t = T::HAS_T;
        for (i, item) in self[offset..offset + n].iter().enumerate() {
            let c = item.to_coord4d();
            dst.x[i] = c.x;
            dst.y[i] = c.y;
            if T::HAS_Z {
                dst.z[i] = c.z;
            }
            if T::HAS_T {
                dst.t[i] = c.t;
            }
        }
        n
    }

    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize) {
        for (i, item) in self[offset..offset + len].iter_mut().enumerate() {
            *item = T::from_coord4d(Coord4D {
                x: src.x[i],
                y: src.y[i],
                z: if T::HAS_Z { src.z[i] } else { 0.0 },
                t: if T::HAS_T { src.t[i] } else { f64::INFINITY },
            });
        }
    }
}

impl<T: Coord> CoordBufferMut for Vec<T> {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        Ok(self.len())
    }
    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize {
        self.as_slice().load_chunk(offset, dst)
    }
    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize) {
        self.as_mut_slice().store_chunk(offset, src, len);
    }
}

impl<T: Coord, const N: usize> CoordBufferMut for [T; N] {
    fn coord_len(&self) -> Result<usize, PyxisProjError> {
        Ok(N)
    }
    fn load_chunk(&self, offset: usize, dst: &mut CoordChunk) -> usize {
        self.as_slice().load_chunk(offset, dst)
    }
    fn store_chunk(&mut self, offset: usize, src: &CoordChunk, len: usize) {
        self.as_mut_slice().store_chunk(offset, src, len);
    }
}
