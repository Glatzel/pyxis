//! High-level CRS-to-CRS [`Transformer`] planner and executor.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};

#[allow(unused_imports)]
use num_traits::Float as _;

use crate::PyxisProjError;
use crate::catalog::{BuiltinCatalog, Catalog, DatumTransform};
use crate::coord::{Coord, CoordBufferMut, Direction};
use crate::crs::{Area, Crs, CrsKind};
use crate::op::conversion::{AxisSwap, Cartesian, PrimeMeridianShift, UnitConvert};
use crate::op::datum::Helmert;
use crate::pipeline::Pipeline;

/// A ranked candidate datum-transformation chain produced by [`Transformer`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankedTransform {
    /// Ordered Helmert datum-transformation step(s) (1 for direct, 2 for
    /// hub-via-WGS84).
    pub transforms: Vec<DatumTransform>,
    /// Combined area of use (intersection across steps).
    pub area_of_use: Area,
    /// Combined estimated 3D accuracy in meters, if known.
    pub accuracy_m: Option<f64>,
}

#[derive(Debug, Clone)]
struct DatumCandidate {
    steps: Vec<(DatumTransform, Direction)>,
    area: Area,
    accuracy_m: Option<f64>,
}

/// High-level CRS-to-CRS coordinate transformer (analogous to
/// `proj_create_crs_to_crs`).
#[derive(Debug, Clone)]
pub struct Transformer {
    from_spec: String,
    to_spec: String,
    from_crs: Crs,
    to_crs: Crs,
    always_xy: bool,
    area_of_interest: Option<Area>,
    candidates: Vec<DatumCandidate>,
    selected_transforms: Vec<DatumTransform>,
    pipeline: Arc<Pipeline>,
}

impl PartialEq for Transformer {
    fn eq(&self, other: &Self) -> bool {
        self.from_spec == other.from_spec
            && self.to_spec == other.to_spec
            && self.always_xy == other.always_xy
            && self.area_of_interest == other.area_of_interest
    }
}

impl Eq for Transformer {}

impl Hash for Transformer {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.from_spec.hash(state);
        self.to_spec.hash(state);
        self.always_xy.hash(state);
        if let Some(a) = self.area_of_interest {
            1u8.hash(state);
            a.west_lon_deg.to_bits().hash(state);
            a.south_lat_deg.to_bits().hash(state);
            a.east_lon_deg.to_bits().hash(state);
            a.north_lat_deg.to_bits().hash(state);
        } else {
            0u8.hash(state);
        }
    }
}

impl Transformer {
    /// Creates a [`Transformer`] between two CRS specifications (e.g.,
    /// `"EPSG:4326"`, `"EPSG:26946"`, WKT1/WKT2, PROJJSON, or
    /// `"+proj=tmerc ... +type=crs"`) using [`BuiltinCatalog`].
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
        let candidates = collect_datum_candidates(&from_crs, &to_crs, catalog);
        let selected = select_best_candidate(&from_crs, &to_crs, None, &candidates);
        let pipeline = build_crs_pipeline(&from_crs, &to_crs, false, &selected)?;
        let selected_transforms = selected.into_iter().map(|(t, _)| t).collect();
        Ok(Self {
            from_spec: from.to_string(),
            to_spec: to.to_string(),
            from_crs,
            to_crs,
            always_xy: false,
            area_of_interest: None,
            candidates,
            selected_transforms,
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
            let selected = select_best_candidate(
                &self.from_crs,
                &self.to_crs,
                self.area_of_interest,
                &self.candidates,
            );
            self.pipeline = Arc::new(build_crs_pipeline(
                &self.from_crs,
                &self.to_crs,
                enabled,
                &selected,
            )?);
            self.selected_transforms = selected.into_iter().map(|(t, _)| t).collect();
        }
        Ok(self)
    }

    /// Constrains operation selection to a geographic area of interest,
    /// re-ranking candidate datum transformations by overlap and accuracy.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if rebuilding the pipeline fails.
    pub fn area_of_interest(mut self, area: Area) -> Result<Self, PyxisProjError> {
        self.area_of_interest = Some(area);
        let selected =
            select_best_candidate(&self.from_crs, &self.to_crs, Some(area), &self.candidates);
        self.pipeline = Arc::new(build_crs_pipeline(
            &self.from_crs,
            &self.to_crs,
            self.always_xy,
            &selected,
        )?);
        self.selected_transforms = selected.into_iter().map(|(t, _)| t).collect();
        Ok(self)
    }

    /// Returns the resolved source [`Crs`].
    #[must_use]
    pub const fn source_crs(&self) -> &Crs {
        &self.from_crs
    }

    /// Returns the resolved target [`Crs`].
    #[must_use]
    pub const fn target_crs(&self) -> &Crs {
        &self.to_crs
    }

    /// Returns the configured area of interest, or the intersection of source
    /// and target CRS areas of use if no explicit AOI was set.
    #[must_use]
    pub fn area_of_use(&self) -> Option<Area> {
        self.area_of_interest
            .or_else(|| effective_crs_aoi(&self.from_crs, &self.to_crs))
    }

    /// Returns the datum transformations selected by the planner.
    #[must_use]
    pub fn selected_datum_transforms(&self) -> &[DatumTransform] {
        &self.selected_transforms
    }

    /// Returns all candidate datum-transformation chains ranked in planner
    /// preference order for the active area of interest.
    #[must_use]
    pub fn candidate_transforms(&self) -> Vec<RankedTransform> {
        let aoi = self.area_of_use().unwrap_or_else(Area::world);
        let mut ranked: Vec<&DatumCandidate> = self.candidates.iter().collect();
        ranked.sort_by(|a, b| compare_candidates(a, b, &aoi));
        ranked
            .into_iter()
            .map(|c| RankedTransform {
                transforms: c.steps.iter().map(|(t, _)| t.clone()).collect(),
                area_of_use: c.area,
                accuracy_m: c.accuracy_m,
            })
            .collect()
    }

    /// Returns the underlying compiled [`Pipeline`].
    #[must_use]
    pub fn pipeline(&self) -> &Pipeline {
        &self.pipeline
    }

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

fn base_geog_key(crs: &Crs) -> Option<(&str, u32)> {
    let code_ref = crs.base_crs_code.as_ref().or(crs.code.as_ref())?;
    let num = code_ref.code_u32()?;
    Some((code_ref.authority.as_str(), num))
}

fn collect_datum_candidates(from: &Crs, to: &Crs, catalog: &dyn Catalog) -> Vec<DatumCandidate> {
    let (Some((sa, sc)), Some((ta, tc))) = (base_geog_key(from), base_geog_key(to)) else {
        return Vec::new();
    };
    if sa.eq_ignore_ascii_case(ta) && sc == tc {
        return Vec::new();
    }

    let mut from_keys: Vec<(String, u32)> = vec![(sa.to_string(), sc)];
    for (fa, fc) in catalog.lookup_datum_siblings(sa, sc) {
        if !from_keys
            .iter()
            .any(|(ea, ec)| ea.eq_ignore_ascii_case(&fa) && *ec == fc)
        {
            from_keys.push((fa, fc));
        }
    }
    let mut to_keys: Vec<(String, u32)> = vec![(ta.to_string(), tc)];
    for (da, dc) in catalog.lookup_datum_siblings(ta, tc) {
        if !to_keys
            .iter()
            .any(|(ea, ec)| ea.eq_ignore_ascii_case(&da) && *ec == dc)
        {
            to_keys.push((da, dc));
        }
    }

    // If source and target share a datum sibling / PM rotation link (e.g.
    // EPSG:4807 NTF Paris <-> EPSG:4275 NTF Greenwich), no Helmert is needed.
    if from_keys.iter().any(|(fa, fc)| {
        to_keys
            .iter()
            .any(|(da, dc)| fa.eq_ignore_ascii_case(da) && fc == dc)
    }) {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    let mut seen_single: Vec<(Option<String>, Option<String>)> = Vec::new();
    for (fa, fc) in &from_keys {
        for (da, dc) in &to_keys {
            for (tr, dir) in catalog.lookup_datum_transforms((fa, *fc), (da, *dc)) {
                let key = (
                    tr.code
                        .as_ref()
                        .map(|c| format!("{}:{}", c.authority, c.code)),
                    Some(tr.name.clone()),
                );
                if seen_single.contains(&key) {
                    continue;
                }
                seen_single.push(key);
                candidates.push(DatumCandidate {
                    area: tr.area_of_use,
                    accuracy_m: tr.accuracy_m,
                    steps: vec![(tr, dir)],
                });
            }
        }
    }

    let has_from_wgs84 = from_keys
        .iter()
        .any(|(a, c)| a.eq_ignore_ascii_case("EPSG") && *c == 4326);
    let has_to_wgs84 = to_keys
        .iter()
        .any(|(a, c)| a.eq_ignore_ascii_case("EPSG") && *c == 4326);
    if !has_from_wgs84 && !has_to_wgs84 {
        let mut to_wgs = Vec::new();
        for (fa, fc) in &from_keys {
            to_wgs.extend(catalog.lookup_datum_transforms((fa, *fc), ("EPSG", 4326)));
        }
        let mut from_wgs = Vec::new();
        for (da, dc) in &to_keys {
            from_wgs.extend(catalog.lookup_datum_transforms(("EPSG", 4326), (da, *dc)));
        }
        for (t1, d1) in &to_wgs {
            for (t2, d2) in &from_wgs {
                if let Some(area) = t1.area_of_use.intersection(&t2.area_of_use) {
                    let accuracy_m = match (t1.accuracy_m, t2.accuracy_m) {
                        (Some(a), Some(b)) => Some(a + b),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                    candidates.push(DatumCandidate {
                        steps: vec![(t1.clone(), *d1), (t2.clone(), *d2)],
                        area,
                        accuracy_m,
                    });
                }
            }
        }
    }

    candidates
}

fn effective_crs_aoi(from: &Crs, to: &Crs) -> Option<Area> {
    match (from.area_of_use, to.area_of_use) {
        (Some(a), Some(b)) => a.intersection(&b).or(Some(a)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn select_best_candidate(
    from: &Crs,
    to: &Crs,
    explicit_aoi: Option<Area>,
    candidates: &[DatumCandidate],
) -> Vec<(DatumTransform, Direction)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let aoi = explicit_aoi
        .or_else(|| effective_crs_aoi(from, to))
        .unwrap_or_else(Area::world);

    let any_intersects = candidates.iter().any(|c| c.area.intersects(&aoi));
    let best = candidates
        .iter()
        .filter(|c| !any_intersects || c.area.intersects(&aoi))
        .min_by(|a, b| compare_candidates(a, b, &aoi));

    best.map_or_else(Vec::new, |c| c.steps.clone())
}

fn compare_candidates(a: &DatumCandidate, b: &DatumCandidate, aoi: &Area) -> Ordering {
    let frac_a = (a.area.overlap_fraction(aoi) * 100.0).round() as i64;
    let frac_b = (b.area.overlap_fraction(aoi) * 100.0).round() as i64;
    // Higher overlap fraction wins
    frac_b
        .cmp(&frac_a)
        .then_with(|| match (a.accuracy_m, b.accuracy_m) {
            (Some(acc_a), Some(acc_b)) => acc_a.total_cmp(&acc_b),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => Ordering::Equal,
        })
        .then_with(|| a.steps.len().cmp(&b.steps.len()))
        .then_with(|| a.area.area_deg2().total_cmp(&b.area.area_deg2()))
        .then_with(|| {
            let ca = a
                .steps
                .first()
                .and_then(|s| s.0.code.as_ref())
                .map(|c| c.code.as_str());
            let cb = b
                .steps
                .first()
                .and_then(|s| s.0.code.as_ref())
                .map(|c| c.code.as_str());
            ca.cmp(&cb)
        })
}

fn is_zero_helmert(h: &Helmert) -> bool {
    h.translation.iter().all(|v| *v == 0.0)
        && h.rotation_arcsec.iter().all(|v| *v == 0.0)
        && h.scale_ppm == 0.0
        && h.translation_rate.iter().all(|v| *v == 0.0)
        && h.rotation_rate_arcsec.iter().all(|v| *v == 0.0)
        && h.scale_rate_ppm == 0.0
}

fn build_crs_pipeline(
    from: &Crs,
    to: &Crs,
    always_xy: bool,
    selected_transforms: &[(DatumTransform, Direction)],
) -> Result<Pipeline, PyxisProjError> {
    let mut p = Pipeline::new();
    let from_unit_rad = from.angular_unit_to_rad();
    let to_unit_rad = to.angular_unit_to_rad();

    // 1. Source axis normalization
    if !always_xy && from.axis_order().is_swapped() {
        p.push_op(Arc::new(AxisSwap::swap_xy()), Direction::Forward);
    }

    // 2. Source -> geographic radians
    match &from.kind {
        CrsKind::Geographic { .. } => {
            p.push_op(
                Arc::new(UnitConvert::horizontal(from_unit_rad, 1.0)?),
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

    if from.pm_deg() != 0.0 {
        p.push_op(
            Arc::new(PrimeMeridianShift::new(from.pm_deg().to_radians())),
            Direction::Forward,
        );
    }

    // 3. Datum shift (catalog Helmert transforms, explicit towgs84 fallback, or
    //    pure ellipsoid difference)
    let from_ellps = from.ellipsoid();
    let to_ellps = to.ellipsoid();
    let from_wgs = from.towgs84().unwrap_or([0.0; 7]);
    let to_wgs = to.towgs84().unwrap_or([0.0; 7]);

    let ellps_close = (from_ellps.semi_major_axis() - to_ellps.semi_major_axis()).abs() <= 1e-3
        && (from_ellps.flattening() - to_ellps.flattening()).abs() <= 1e-9;

    if !selected_transforms.is_empty() {
        let all_zero = selected_transforms
            .iter()
            .all(|(tr, _)| is_zero_helmert(&tr.helmert));
        if !(all_zero && ellps_close) {
            p.push_op(Arc::new(Cartesian::new(from_ellps)), Direction::Forward);
            for (tr, dir) in selected_transforms {
                p.push_op(Arc::new(tr.helmert), *dir);
            }
            p.push_op(Arc::new(Cartesian::new(to_ellps)), Direction::Inverse);
        }
    } else if from_wgs != to_wgs
        && (from_wgs.iter().any(|v| *v != 0.0) || to_wgs.iter().any(|v| *v != 0.0))
    {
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
    } else if !ellps_close {
        p.push_op(Arc::new(Cartesian::new(from_ellps)), Direction::Forward);
        p.push_op(Arc::new(Cartesian::new(to_ellps)), Direction::Inverse);
    }

    if to.pm_deg() != 0.0 {
        p.push_op(
            Arc::new(PrimeMeridianShift::new(to.pm_deg().to_radians())),
            Direction::Inverse,
        );
    }

    // 4. Geographic radians -> target
    match &to.kind {
        CrsKind::Geographic { .. } => {
            p.push_op(
                Arc::new(UnitConvert::horizontal(1.0, to_unit_rad)?),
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
