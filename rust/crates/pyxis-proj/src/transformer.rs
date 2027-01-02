//! High-level CRS-to-CRS [`Transformer`] planner and executor.

use alloc::string::{String, ToString};
use alloc::sync::Arc;
use core::f64::consts::PI;
use core::hash::{Hash, Hasher};

use crate::PyxisProjError;
use crate::catalog::{BuiltinCatalog, Catalog};
use crate::coord::{Coord, CoordBufferMut, Direction};
use crate::crs::{Crs, CrsKind};
use crate::op::conversion::{AxisSwap, Cartesian, UnitConvert};
use crate::op::datum::Helmert;
use crate::pipeline::Pipeline;

/// High-level CRS-to-CRS coordinate transformer (analogous to
/// `proj_create_crs_to_crs`).
#[derive(Debug, Clone)]
pub struct Transformer {
    from_spec: String,
    to_spec: String,
    from_crs: Crs,
    to_crs: Crs,
    always_xy: bool,
    pipeline: Arc<Pipeline>,
}

impl PartialEq for Transformer {
    fn eq(&self, other: &Self) -> bool {
        self.from_spec == other.from_spec
            && self.to_spec == other.to_spec
            && self.always_xy == other.always_xy
    }
}

impl Eq for Transformer {}

impl Hash for Transformer {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.from_spec.hash(state);
        self.to_spec.hash(state);
        self.always_xy.hash(state);
    }
}

impl Transformer {
    /// Creates a [`Transformer`] between two CRS specifications (e.g.,
    /// `"EPSG:4326"`, `"EPSG:26946"`, or `"+proj=tmerc ... +type=crs"`) using
    /// [`BuiltinCatalog`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if either CRS cannot be resolved or no
    /// transformation pipeline can be constructed.
    pub fn from_crs(from: &str, to: &str) -> Result<Self, PyxisProjError> {
        Self::with_catalog(from, to, &BuiltinCatalog)
    }

    /// Creates a [`Transformer`] using a custom [`Catalog`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if either CRS cannot be resolved or no
    /// transformation pipeline can be constructed.
    pub fn with_catalog(
        from: &str,
        to: &str,
        catalog: &dyn Catalog,
    ) -> Result<Self, PyxisProjError> {
        let from_crs = Crs::parse_with_catalog(from, catalog)?;
        let to_crs = Crs::parse_with_catalog(to, catalog)?;
        let pipeline = build_crs_pipeline(&from_crs, &to_crs, false)?;
        Ok(Self {
            from_spec: from.to_string(),
            to_spec: to.to_string(),
            from_crs,
            to_crs,
            always_xy: false,
            pipeline: Arc::new(pipeline),
        })
    }

    /// Normalizes axis order for visualization (`(lon, lat)` /
    /// `(easting, northing)`), matching `proj_normalize_for_visualization`.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if rebuilding the pipeline fails.
    pub fn always_xy(mut self, enabled: bool) -> Result<Self, PyxisProjError> {
        if self.always_xy != enabled {
            self.always_xy = enabled;
            self.pipeline = Arc::new(build_crs_pipeline(&self.from_crs, &self.to_crs, enabled)?);
        }
        Ok(self)
    }

    /// Returns the underlying compiled [`Pipeline`].
    #[must_use]
    pub fn pipeline(&self) -> &Pipeline { &self.pipeline }

    /// Transforms a single coordinate from source CRS to target CRS.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Pipeline::transform`].
    #[inline]
    pub fn transform<C: Coord>(&self, coord: C) -> Result<C, PyxisProjError> {
        self.pipeline.transform(coord)
    }

    /// Transforms a mutable coordinate buffer in-place from source CRS to
    /// target CRS.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Pipeline::transform_mut`].
    #[inline]
    pub fn transform_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
    ) -> Result<(), PyxisProjError> {
        self.pipeline.transform_mut(coords)
    }

    /// Returns a lazy iterator transforming coordinates from source CRS to
    /// target CRS.
    pub fn transform_iter<'a, I, C>(
        &'a self,
        iter: I,
    ) -> impl Iterator<Item = Result<C, PyxisProjError>> + 'a
    where
        I: IntoIterator<Item = C>,
        I::IntoIter: 'a,
        C: Coord,
    {
        self.pipeline.transform_iter(iter)
    }

    /// Transforms a single coordinate from target CRS back to source CRS.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Pipeline::inverse`].
    #[inline]
    pub fn inverse<C: Coord>(&self, coord: C) -> Result<C, PyxisProjError> {
        self.pipeline.inverse(coord)
    }

    /// Transforms a mutable coordinate buffer in-place from target CRS back to
    /// source CRS.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Pipeline::inverse_mut`].
    #[inline]
    pub fn inverse_mut<B: CoordBufferMut + ?Sized>(
        &self,
        coords: &mut B,
    ) -> Result<(), PyxisProjError> {
        self.pipeline.inverse_mut(coords)
    }

    /// Returns a lazy iterator transforming coordinates from target CRS back to
    /// source CRS.
    pub fn inverse_iter<'a, I, C>(
        &'a self,
        iter: I,
    ) -> impl Iterator<Item = Result<C, PyxisProjError>> + 'a
    where
        I: IntoIterator<Item = C>,
        I::IntoIter: 'a,
        C: Coord,
    {
        self.pipeline.inverse_iter(iter)
    }
}

fn build_crs_pipeline(
    from: &Crs,
    to: &Crs,
    always_xy: bool,
) -> Result<Pipeline, PyxisProjError> {
    let mut p = Pipeline::new();
    let deg_to_rad = PI / 180.0;

    // 1. Source axis normalization
    if !always_xy && from.axis_order().is_swapped() {
        p.push_op(Arc::new(AxisSwap::swap_xy()), Direction::Forward);
    }

    // 2. Source -> geographic radians (or directly geocentric if both are
    //    geocentric on same datum)
    match &from.kind {
        CrsKind::Geographic { .. } => {
            p.push_op(
                Arc::new(UnitConvert::horizontal(deg_to_rad, 1.0)?),
                Direction::Forward,
            );
        }
        CrsKind::Projected { projection, .. } => {
            p.push_op(Arc::clone(projection), Direction::Inverse);
        }
        CrsKind::Geocentric { ellipsoid, .. } => {
            p.push_op(Arc::new(Cartesian::new(*ellipsoid)), Direction::Inverse);
        }
    }

    // 3. Datum shift (if towgs84 differs and is non-zero)
    let from_ellps = from.ellipsoid();
    let to_ellps = to.ellipsoid();
    let from_wgs = from.towgs84().unwrap_or([0.0; 7]);
    let to_wgs = to.towgs84().unwrap_or([0.0; 7]);

    let need_datum_shift = from_wgs != to_wgs
        && (from_wgs.iter().any(|v| *v != 0.0) || to_wgs.iter().any(|v| *v != 0.0));

    if need_datum_shift {
        p.push_op(Arc::new(Cartesian::new(from_ellps)), Direction::Forward);
        if from_wgs.iter().any(|v| *v != 0.0) {
            p.push_op(
                Arc::new(Helmert::from_towgs84(from_wgs)),
                Direction::Forward,
            );
        }
        if to_wgs.iter().any(|v| *v != 0.0) {
            p.push_op(Arc::new(Helmert::from_towgs84(to_wgs)), Direction::Inverse);
        }
        p.push_op(Arc::new(Cartesian::new(to_ellps)), Direction::Inverse);
    }

    // 4. Geographic radians -> target
    match &to.kind {
        CrsKind::Geographic { .. } => {
            p.push_op(
                Arc::new(UnitConvert::horizontal(1.0, deg_to_rad)?),
                Direction::Forward,
            );
        }
        CrsKind::Projected { projection, .. } => {
            p.push_op(Arc::clone(projection), Direction::Forward);
        }
        CrsKind::Geocentric { ellipsoid, .. } => {
            p.push_op(Arc::new(Cartesian::new(*ellipsoid)), Direction::Forward);
        }
    }

    // 5. Target axis normalization
    if !always_xy && to.axis_order().is_swapped() {
        p.push_op(Arc::new(AxisSwap::swap_xy()), Direction::Forward);
    }

    Ok(p)
}
