//! ISO-19111-inspired Coordinate Reference System (CRS) data model.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use core::f64::consts::PI;

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::catalog::{BuiltinCatalog, Catalog};
use crate::op::Operation;
use crate::op::projection::{
    AlbersEqualArea, LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Stereographic,
    TransverseMercator, Utm, WebMercator,
};
use crate::parse::proj_str;

/// Degrees-to-radians conversion factor (`PI / 180.0`).
pub(crate) const DEG_TO_RAD: f64 = PI / 180.0;

/// Authority code identifying a CRS or transformation (e.g. `EPSG:4326`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AuthorityCode {
    /// Authority name (e.g. `"EPSG"`, `"ESRI"`, `"OGC"`).
    pub authority: String,
    /// Authority-specific code string (e.g. `"4326"`).
    pub code: String,
}

impl AuthorityCode {
    /// Creates a new [`AuthorityCode`].
    #[must_use]
    pub fn new(authority: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            authority: authority.into(),
            code: code.into(),
        }
    }

    /// Creates an `EPSG:<code>` [`AuthorityCode`].
    #[must_use]
    pub fn epsg(code: u32) -> Self {
        Self {
            authority: "EPSG".to_string(),
            code: format!("{code}"),
        }
    }

    /// Creates an `ESRI:<code>` [`AuthorityCode`].
    #[must_use]
    pub fn esri(code: u32) -> Self {
        Self {
            authority: "ESRI".to_string(),
            code: format!("{code}"),
        }
    }

    /// Parses `code` as a `u32` if numeric.
    #[must_use]
    pub fn code_u32(&self) -> Option<u32> {
        self.code.trim().parse().ok()
    }
}

/// Geographic bounding box (area of use) in decimal degrees.
///
/// Supports antimeridian-crossing extents where `west_lon_deg > east_lon_deg`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Area {
    /// Westernmost longitude in degrees (`[-180, 180]`).
    pub west_lon_deg: f64,
    /// Southernmost latitude in degrees (`[-90, 90]`).
    pub south_lat_deg: f64,
    /// Easternmost longitude in degrees (`[-180, 180]`).
    pub east_lon_deg: f64,
    /// Northernmost latitude in degrees (`[-90, 90]`).
    pub north_lat_deg: f64,
}

impl Area {
    /// Creates a validated [`Area`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidArea`] if coordinates are non-finite or
    /// outside valid geographic bounds (`lon` in `[-180, 180]`, `lat` in
    /// `[-90, 90]` with `south <= north`).
    pub fn new(
        west_lon_deg: f64,
        south_lat_deg: f64,
        east_lon_deg: f64,
        north_lat_deg: f64,
    ) -> Result<Self, PyxisProjError> {
        if !west_lon_deg.is_finite()
            || !south_lat_deg.is_finite()
            || !east_lon_deg.is_finite()
            || !north_lat_deg.is_finite()
        {
            return Err(PyxisProjError::InvalidArea {
                reason: "bounding box coordinates must be finite".into(),
            });
        }
        if !(-180.0..=180.0).contains(&west_lon_deg) || !(-180.0..=180.0).contains(&east_lon_deg) {
            return Err(PyxisProjError::InvalidArea {
                reason: "longitude bounds must be within [-180, 180]".into(),
            });
        }
        if !(-90.0..=90.0).contains(&south_lat_deg)
            || !(-90.0..=90.0).contains(&north_lat_deg)
            || south_lat_deg > north_lat_deg
        {
            return Err(PyxisProjError::InvalidArea {
                reason: "latitude bounds must satisfy -90 <= south <= north <= 90".into(),
            });
        }
        Ok(Self {
            west_lon_deg,
            south_lat_deg,
            east_lon_deg,
            north_lat_deg,
        })
    }

    /// Returns the global bounding box `[-180, -90, 180, 90]`.
    #[must_use]
    pub const fn world() -> Self {
        Self {
            west_lon_deg: -180.0,
            south_lat_deg: -90.0,
            east_lon_deg: 180.0,
            north_lat_deg: 90.0,
        }
    }

    #[inline]
    fn lon_spans(self) -> ([(f64, f64); 2], usize) {
        if self.west_lon_deg <= self.east_lon_deg {
            ([(self.west_lon_deg, self.east_lon_deg), (0.0, 0.0)], 1)
        } else {
            ([(self.west_lon_deg, 180.0), (-180.0, self.east_lon_deg)], 2)
        }
    }

    /// Returns `true` if `(lon_deg, lat_deg)` falls inside this area.
    #[must_use]
    pub fn contains_point(&self, lon_deg: f64, lat_deg: f64) -> bool {
        if lat_deg < self.south_lat_deg || lat_deg > self.north_lat_deg {
            return false;
        }
        if self.west_lon_deg <= self.east_lon_deg {
            lon_deg >= self.west_lon_deg && lon_deg <= self.east_lon_deg
        } else {
            lon_deg >= self.west_lon_deg || lon_deg <= self.east_lon_deg
        }
    }

    /// Returns `true` if `self` and `other` have non-empty intersection.
    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        if self.south_lat_deg > other.north_lat_deg || other.south_lat_deg > self.north_lat_deg {
            return false;
        }
        let (s1, n1) = self.lon_spans();
        let (s2, n2) = other.lon_spans();
        for &(w1, e1) in &s1[..n1] {
            for &(w2, e2) in &s2[..n2] {
                if w1 <= e2 && w2 <= e1 {
                    return true;
                }
            }
        }
        false
    }

    /// Returns the surface area in square degrees (`(north - south) * lon_span`).
    #[must_use]
    pub fn area_deg2(&self) -> f64 {
        let lat_span = (self.north_lat_deg - self.south_lat_deg).max(0.0);
        let lon_span = if self.west_lon_deg <= self.east_lon_deg {
            self.east_lon_deg - self.west_lon_deg
        } else {
            (180.0 - self.west_lon_deg) + (self.east_lon_deg + 180.0)
        };
        lat_span * lon_span.max(0.0)
    }

    /// Returns the area of intersection between `self` and `other` in square
    /// degrees.
    #[must_use]
    pub fn intersection_area_deg2(&self, other: &Self) -> f64 {
        let south = self.south_lat_deg.max(other.south_lat_deg);
        let north = self.north_lat_deg.min(other.north_lat_deg);
        if south > north {
            return 0.0;
        }
        let (s1, n1) = self.lon_spans();
        let (s2, n2) = other.lon_spans();
        let mut lon_overlap = 0.0;
        for &(w1, e1) in &s1[..n1] {
            for &(w2, e2) in &s2[..n2] {
                let w = w1.max(w2);
                let e = e1.min(e2);
                if e > w {
                    lon_overlap += e - w;
                }
            }
        }
        (north - south) * lon_overlap
    }

    /// Returns the fraction of `aoi` covered by `self` in `[0.0, 1.0]`.
    #[must_use]
    pub fn overlap_fraction(&self, aoi: &Self) -> f64 {
        let denom = aoi.area_deg2();
        if denom <= 0.0 {
            if self.intersects(aoi) { 1.0 } else { 0.0 }
        } else {
            (self.intersection_area_deg2(aoi) / denom).clamp(0.0, 1.0)
        }
    }

    /// Returns the bounding intersection of `self` and `other`, or `None` if
    /// disjoint.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let south = self.south_lat_deg.max(other.south_lat_deg);
        let north = self.north_lat_deg.min(other.north_lat_deg);
        if south > north {
            return None;
        }
        let (s1, n1) = self.lon_spans();
        let (s2, n2) = other.lon_spans();
        let mut spans = [(0.0, 0.0); 4];
        let mut count = 0usize;
        for &(w1, e1) in &s1[..n1] {
            for &(w2, e2) in &s2[..n2] {
                let w = w1.max(w2);
                let e = e1.min(e2);
                if w <= e {
                    spans[count] = (w, e);
                    count += 1;
                }
            }
        }
        match count {
            0 => None,
            1 => Some(Self {
                west_lon_deg: spans[0].0,
                south_lat_deg: south,
                east_lon_deg: spans[0].1,
                north_lat_deg: north,
            }),
            _ => {
                // Check if two spans wrap across the antimeridian (e.g., [w_a, 180] and [-180, e_b]).
                let mut east_side = None;
                let mut west_side = None;
                for &(w, e) in &spans[..count] {
                    if (e - 180.0).abs() < 1e-12 {
                        east_side = Some(w);
                    }
                    if (w + 180.0).abs() < 1e-12 {
                        west_side = Some(e);
                    }
                }
                if let (Some(w), Some(e)) = (east_side, west_side) {
                    Some(Self {
                        west_lon_deg: w,
                        south_lat_deg: south,
                        east_lon_deg: e,
                        north_lat_deg: north,
                    })
                } else {
                    let best = spans[..count]
                        .iter()
                        .copied()
                        .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))?;
                    Some(Self {
                        west_lon_deg: best.0,
                        south_lat_deg: south,
                        east_lon_deg: best.1,
                        north_lat_deg: north,
                    })
                }
            }
        }
    }
}

/// Structured map projection parameters (angles in degrees, false
/// easting/northing in meters, `to_meter` scale factor).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectionSpec {
    /// Transverse Mercator (EPSG method 9807).
    TransverseMercator {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of origin `lat_0` in degrees.
        lat_0_deg: f64,
        /// Scale factor at central meridian `k_0`.
        k_0: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Universal Transverse Mercator (UTM).
    Utm {
        /// UTM zone `1..=60`.
        zone: u8,
        /// `true` for southern hemisphere.
        south: bool,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Lambert Conformal Conic (1SP, EPSG method 9801).
    LambertConformalConic1Sp {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of natural origin `lat_0` in degrees.
        lat_0_deg: f64,
        /// Scale factor at natural origin `k_0`.
        k_0: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Lambert Conformal Conic (2SP, EPSG method 9802).
    LambertConformalConic2Sp {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of false origin `lat_0` in degrees.
        lat_0_deg: f64,
        /// First standard parallel `lat_1` in degrees.
        lat_1_deg: f64,
        /// Second standard parallel `lat_2` in degrees.
        lat_2_deg: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Mercator (variant A / 1SP, EPSG method 9804).
    Mercator1Sp {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Scale factor at natural origin `k_0`.
        k_0: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Mercator (variant B / 2SP, EPSG method 9805).
    Mercator2Sp {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of true scale `lat_ts` in degrees.
        lat_ts_deg: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Popular Visualisation Pseudo Mercator (EPSG method 1024).
    WebMercator {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Lambert Azimuthal Equal Area (EPSG method 9820).
    LambertAzimuthalEqualArea {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of natural origin `lat_0` in degrees.
        lat_0_deg: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Stereographic / Polar Stereographic (EPSG methods 9810, 9829).
    Stereographic {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of origin `lat_0` in degrees.
        lat_0_deg: f64,
        /// Optional latitude of standard parallel `lat_ts` in degrees.
        lat_ts_deg: Option<f64>,
        /// Scale factor `k_0`.
        k_0: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
    /// Albers Equal Area (EPSG method 9822).
    AlbersEqualArea {
        /// Central meridian `lon_0` in degrees.
        lon_0_deg: f64,
        /// Latitude of false origin `lat_0` in degrees.
        lat_0_deg: f64,
        /// First standard parallel `lat_1` in degrees.
        lat_1_deg: f64,
        /// Second standard parallel `lat_2` in degrees.
        lat_2_deg: f64,
        /// False easting `x_0` in meters.
        x_0: f64,
        /// False northing `y_0` in meters.
        y_0: f64,
        /// Linear unit factor to meters.
        to_meter: f64,
    },
}

impl ProjectionSpec {
    /// Builds the concrete [`Operation`] for this projection specification on
    /// `ellipsoid`.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if any projection parameter is invalid.
    pub fn build_operation(
        &self,
        ellipsoid: Ellipsoid<f64>,
    ) -> Result<Arc<dyn Operation>, PyxisProjError> {
        let op: Arc<dyn Operation> = match *self {
            Self::TransverseMercator {
                lon_0_deg,
                lat_0_deg,
                k_0,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(
                TransverseMercator::builder(ellipsoid)
                    .central_meridian_deg(lon_0_deg)
                    .latitude_of_origin_deg(lat_0_deg)
                    .scale_factor(k_0)
                    .false_easting(x_0)
                    .false_northing(y_0)
                    .to_meter(to_meter)
                    .build()?,
            ),
            Self::Utm {
                zone,
                south,
                to_meter,
            } => Arc::new(Utm::new(ellipsoid, zone, south, to_meter)?),
            Self::LambertConformalConic1Sp {
                lon_0_deg,
                lat_0_deg,
                k_0,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(
                LambertConformalConic::builder(ellipsoid)
                    .central_meridian_deg(lon_0_deg)
                    .latitude_of_origin_deg(lat_0_deg)
                    .standard_parallel_1_deg(lat_0_deg)
                    .scale_factor(k_0)
                    .false_easting(x_0)
                    .false_northing(y_0)
                    .to_meter(to_meter)
                    .build()?,
            ),
            Self::LambertConformalConic2Sp {
                lon_0_deg,
                lat_0_deg,
                lat_1_deg,
                lat_2_deg,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(
                LambertConformalConic::builder(ellipsoid)
                    .central_meridian_deg(lon_0_deg)
                    .latitude_of_origin_deg(lat_0_deg)
                    .standard_parallel_1_deg(lat_1_deg)
                    .standard_parallel_2_deg(lat_2_deg)
                    .false_easting(x_0)
                    .false_northing(y_0)
                    .to_meter(to_meter)
                    .build()?,
            ),
            Self::Mercator1Sp {
                lon_0_deg,
                k_0,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(
                Mercator::builder(ellipsoid)
                    .central_meridian_deg(lon_0_deg)
                    .scale_factor(k_0)
                    .false_easting(x_0)
                    .false_northing(y_0)
                    .to_meter(to_meter)
                    .build()?,
            ),
            Self::Mercator2Sp {
                lon_0_deg,
                lat_ts_deg,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(
                Mercator::builder(ellipsoid)
                    .central_meridian_deg(lon_0_deg)
                    .latitude_of_true_scale_deg(lat_ts_deg)
                    .false_easting(x_0)
                    .false_northing(y_0)
                    .to_meter(to_meter)
                    .build()?,
            ),
            Self::WebMercator {
                lon_0_deg,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(WebMercator::new(ellipsoid, lon_0_deg, x_0, y_0, to_meter)?),
            Self::LambertAzimuthalEqualArea {
                lon_0_deg,
                lat_0_deg,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(LambertAzimuthalEqualArea::new(
                ellipsoid, lon_0_deg, lat_0_deg, x_0, y_0, to_meter,
            )?),
            Self::Stereographic {
                lon_0_deg,
                lat_0_deg,
                lat_ts_deg,
                k_0,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(Stereographic::new(
                ellipsoid, lon_0_deg, lat_0_deg, lat_ts_deg, k_0, x_0, y_0, to_meter,
            )?),
            Self::AlbersEqualArea {
                lon_0_deg,
                lat_0_deg,
                lat_1_deg,
                lat_2_deg,
                x_0,
                y_0,
                to_meter,
            } => Arc::new(AlbersEqualArea::new(
                ellipsoid, lon_0_deg, lat_0_deg, lat_1_deg, lat_2_deg, x_0, y_0, to_meter,
            )?),
        };
        Ok(op)
    }

    /// Returns the linear unit scale factor to meters.
    #[must_use]
    pub const fn to_meter(&self) -> f64 {
        match *self {
            Self::TransverseMercator { to_meter, .. }
            | Self::Utm { to_meter, .. }
            | Self::LambertConformalConic1Sp { to_meter, .. }
            | Self::LambertConformalConic2Sp { to_meter, .. }
            | Self::Mercator1Sp { to_meter, .. }
            | Self::Mercator2Sp { to_meter, .. }
            | Self::WebMercator { to_meter, .. }
            | Self::LambertAzimuthalEqualArea { to_meter, .. }
            | Self::Stereographic { to_meter, .. }
            | Self::AlbersEqualArea { to_meter, .. } => to_meter,
        }
    }
}

/// Axis orientation of a CRS.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AxisOrder {
    /// Geographic `(lon, lat)` — visualization / GIS order.
    LonLat,
    /// Geographic `(lat, lon)` — EPSG default for geographic CRSs.
    LatLon,
    /// Projected `(easting, northing)` — visualization / GIS order.
    EastingNorthing,
    /// Projected `(northing, easting)` — e.g., EPSG CGCS2000 Gauss-Krüger.
    NorthingEasting,
    /// Geocentric `(X, Y, Z)`.
    GeocentricXyz,
}

impl AxisOrder {
    /// Returns `true` if the first two axes are swapped relative to `(x, y)` /
    /// `(lon, lat)`.
    #[must_use]
    pub const fn is_swapped(self) -> bool {
        matches!(self, Self::LatLon | Self::NorthingEasting)
    }
}

/// Classification and parameters of a Coordinate Reference System.
#[derive(Debug, Clone)]
pub enum CrsKind {
    /// Geographic CRS `(lon, lat)` or `(lat, lon)` in angular units
    /// (`unit_to_rad` per unit, defaulting to `PI / 180.0` for degrees).
    Geographic {
        /// Reference ellipsoid.
        ellipsoid: Ellipsoid<f64>,
        /// Prime meridian offset east of Greenwich in degrees.
        pm_deg: f64,
        /// Angular unit factor to radians (default `PI / 180.0`).
        unit_to_rad: f64,
        /// Optional 7-parameter `+towgs84` transform to WGS84.
        towgs84: Option<[f64; 7]>,
        /// Axis order.
        axis_order: AxisOrder,
    },
    /// Geocentric ECEF CRS `(X, Y, Z)` in meters.
    Geocentric {
        /// Reference ellipsoid.
        ellipsoid: Ellipsoid<f64>,
        /// Optional 7-parameter `+towgs84` transform to WGS84.
        towgs84: Option<[f64; 7]>,
    },
    /// Projected 2D/3D CRS.
    Projected {
        /// Base ellipsoid.
        ellipsoid: Ellipsoid<f64>,
        /// Prime meridian offset east of Greenwich in degrees.
        pm_deg: f64,
        /// Optional 7-parameter `+towgs84` transform to WGS84.
        towgs84: Option<[f64; 7]>,
        /// Map projection operation (radians -> projected units).
        projection: Arc<dyn Operation>,
        /// Structured projection parameters for WKT/PROJJSON serialization.
        spec: Option<ProjectionSpec>,
        /// Axis order.
        axis_order: AxisOrder,
    },
}

/// Parsed Coordinate Reference System.
#[derive(Debug, Clone)]
pub struct Crs {
    /// Optional authority code (e.g., `EPSG:4326`).
    pub code: Option<AuthorityCode>,
    /// Optional human-readable CRS name.
    pub name: Option<String>,
    /// Optional datum name.
    pub datum_name: Option<String>,
    /// Optional ellipsoid name.
    pub ellipsoid_name: Option<String>,
    /// Optional prime meridian name.
    pub pm_name: Option<String>,
    /// Optional base geographic CRS authority code (for projected CRSs).
    pub base_crs_code: Option<AuthorityCode>,
    /// Optional geographic area of use.
    pub area_of_use: Option<Area>,
    /// CRS kind and parameters.
    pub kind: CrsKind,
}

impl Crs {
    /// Parses a CRS specification (`EPSG:<code>`, `ESRI:<code>`, PROJ string,
    /// WKT1/WKT2, or PROJJSON) using [`BuiltinCatalog`].
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if the specification cannot be resolved.
    pub fn parse(spec: &str) -> Result<Self, PyxisProjError> {
        Self::parse_with_catalog(spec, &BuiltinCatalog)
    }

    /// Parses a CRS specification (`EPSG:<code>`, `ESRI:<code>`, PROJ string,
    /// WKT1/WKT2, or PROJJSON) using `catalog`.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if the specification cannot be resolved.
    pub fn parse_with_catalog(spec: &str, catalog: &dyn Catalog) -> Result<Self, PyxisProjError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(PyxisProjError::UnknownCrs {
                spec: spec.to_string(),
            });
        }

        if trimmed.starts_with('{') {
            #[cfg(feature = "serde")]
            {
                return crate::parse::projjson::parse_projjson(trimmed);
            }
            #[cfg(not(feature = "serde"))]
            {
                return Err(PyxisProjError::ParseProjJson {
                    message: "PROJJSON parsing requires the 'serde' feature".into(),
                });
            }
        }

        if trimmed.starts_with('+') {
            let params = proj_str::parse_params(trimmed)?;
            let proj_id = params
                .get("proj")
                .ok_or_else(|| PyxisProjError::InvalidParameter {
                    param: "proj",
                    reason: "CRS PROJ string requires '+proj=<id>'".into(),
                })?;
            let ellipsoid = params.resolve_ellipsoid()?;
            let ellipsoid_name = params
                .get("ellps")
                .and_then(crate::registry::lookup_ellipsoid)
                .map(|e| e.name.to_string());
            let pm_deg = params.resolve_pm_deg()?;
            let pm_name = params.get("pm").map(ToString::to_string);
            let towgs84 = params.resolve_towgs84()?;

            let kind = match proj_id {
                "longlat" | "latlong" | "lonlat" | "latlon" => CrsKind::Geographic {
                    ellipsoid,
                    pm_deg,
                    unit_to_rad: DEG_TO_RAD,
                    towgs84,
                    axis_order: AxisOrder::LonLat,
                },
                "geocent" | "cart" => CrsKind::Geocentric { ellipsoid, towgs84 },
                _ => {
                    let projection = proj_str::build_operation(proj_id, &params)?;
                    let spec = proj_str::extract_projection_spec(proj_id, &params)?;
                    CrsKind::Projected {
                        ellipsoid,
                        pm_deg,
                        towgs84,
                        projection,
                        spec,
                        axis_order: AxisOrder::EastingNorthing,
                    }
                }
            };
            return Ok(Self {
                code: None,
                name: None,
                datum_name: None,
                ellipsoid_name,
                pm_name,
                base_crs_code: None,
                area_of_use: None,
                kind,
            });
        }

        if looks_like_wkt(trimmed) {
            return crate::parse::wkt::parse_wkt(trimmed);
        }

        if trimmed.eq_ignore_ascii_case("OGC:CRS84") || trimmed.eq_ignore_ascii_case("CRS:84") {
            return Ok(Self {
                code: Some(AuthorityCode::new("OGC", "CRS84")),
                name: Some("WGS 84 (CRS84)".into()),
                datum_name: Some("World Geodetic System 1984".into()),
                ellipsoid_name: Some("WGS 84".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: None,
                area_of_use: Some(Area::world()),
                kind: CrsKind::Geographic {
                    ellipsoid: Ellipsoid::wgs84(),
                    pm_deg: 0.0,
                    unit_to_rad: DEG_TO_RAD,
                    towgs84: Some([0.0; 7]),
                    axis_order: AxisOrder::LonLat,
                },
            });
        }

        if let Some((auth, code_str)) = trimmed.split_once(':') {
            let auth_trim = auth.trim();
            if let Ok(code) = code_str.trim().parse::<u32>() {
                return catalog.lookup_crs(auth_trim, code).ok_or_else(|| {
                    PyxisProjError::UnknownCrs {
                        spec: spec.to_string(),
                    }
                });
            }
        }

        Err(PyxisProjError::UnknownCrs {
            spec: spec.to_string(),
        })
    }

    /// Parses a WKT1 or WKT2 CRS definition.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::ParseWkt`] or parameter errors if invalid.
    pub fn from_wkt(wkt: &str) -> Result<Self, PyxisProjError> {
        crate::parse::wkt::parse_wkt(wkt)
    }

    /// Serializes this CRS to OGC WKT1.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::SerializationError`] if the CRS cannot be
    /// represented in WKT1 (for instance, a projected CRS without
    /// [`ProjectionSpec`]).
    pub fn to_wkt1(&self) -> Result<String, PyxisProjError> {
        crate::parse::wkt::to_wkt1(self)
    }

    /// Serializes this CRS to ISO-19162:2019 WKT2.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::SerializationError`] if the CRS cannot be
    /// represented in WKT2.
    pub fn to_wkt2(&self) -> Result<String, PyxisProjError> {
        crate::parse::wkt::to_wkt2(self)
    }

    /// Parses a PROJJSON CRS definition.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::ParseProjJson`] or parameter errors if invalid.
    #[cfg(feature = "serde")]
    pub fn from_projjson(json: &str) -> Result<Self, PyxisProjError> {
        crate::parse::projjson::parse_projjson(json)
    }

    /// Serializes this CRS to compact PROJJSON.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::SerializationError`] if serialization fails.
    #[cfg(feature = "serde")]
    pub fn to_projjson(&self) -> Result<String, PyxisProjError> {
        crate::parse::projjson::to_projjson(self)
    }

    /// Serializes this CRS to pretty-printed PROJJSON.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::SerializationError`] if serialization fails.
    #[cfg(feature = "serde")]
    pub fn to_projjson_pretty(&self) -> Result<String, PyxisProjError> {
        crate::parse::projjson::to_projjson_pretty(self)
    }

    /// Returns the authority code of this CRS, if known.
    #[must_use]
    pub const fn code(&self) -> Option<&AuthorityCode> {
        self.code.as_ref()
    }

    /// Returns the human-readable name of this CRS, if known.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns the datum name of this CRS, if known.
    #[must_use]
    pub fn datum_name(&self) -> Option<&str> {
        self.datum_name.as_deref()
    }

    /// Returns the ellipsoid name of this CRS, if known.
    #[must_use]
    pub fn ellipsoid_name(&self) -> Option<&str> {
        self.ellipsoid_name.as_deref()
    }

    /// Returns the prime meridian name of this CRS, if known.
    #[must_use]
    pub fn pm_name(&self) -> Option<&str> {
        self.pm_name.as_deref()
    }

    /// Returns the base geographic CRS authority code, if known.
    #[must_use]
    pub const fn base_crs_code(&self) -> Option<&AuthorityCode> {
        self.base_crs_code.as_ref()
    }

    /// Returns the area of use of this CRS, if known.
    #[must_use]
    pub const fn area_of_use(&self) -> Option<Area> {
        self.area_of_use
    }

    /// Returns the structured [`ProjectionSpec`] if this is a projected CRS
    /// with retained parameters.
    #[must_use]
    pub const fn projection_spec(&self) -> Option<&ProjectionSpec> {
        match &self.kind {
            CrsKind::Projected { spec, .. } => spec.as_ref(),
            _ => None,
        }
    }

    /// Returns the base [`Ellipsoid`] of this CRS.
    #[must_use]
    pub const fn ellipsoid(&self) -> Ellipsoid<f64> {
        match &self.kind {
            CrsKind::Geographic { ellipsoid, .. }
            | CrsKind::Geocentric { ellipsoid, .. }
            | CrsKind::Projected { ellipsoid, .. } => *ellipsoid,
        }
    }

    /// Returns the optional `+towgs84` parameters of this CRS.
    #[must_use]
    pub const fn towgs84(&self) -> Option<[f64; 7]> {
        match &self.kind {
            CrsKind::Geographic { towgs84, .. }
            | CrsKind::Geocentric { towgs84, .. }
            | CrsKind::Projected { towgs84, .. } => *towgs84,
        }
    }

    /// Returns the prime meridian offset in degrees.
    #[must_use]
    pub const fn pm_deg(&self) -> f64 {
        match &self.kind {
            CrsKind::Geographic { pm_deg, .. } | CrsKind::Projected { pm_deg, .. } => *pm_deg,
            CrsKind::Geocentric { .. } => 0.0,
        }
    }

    /// Returns the angular unit factor to radians for geographic CRSs
    /// (defaults to `PI / 180.0`).
    #[must_use]
    pub const fn angular_unit_to_rad(&self) -> f64 {
        match &self.kind {
            CrsKind::Geographic { unit_to_rad, .. } => *unit_to_rad,
            _ => DEG_TO_RAD,
        }
    }

    /// Returns the axis order of this CRS.
    #[must_use]
    pub const fn axis_order(&self) -> AxisOrder {
        match &self.kind {
            CrsKind::Geographic { axis_order, .. } | CrsKind::Projected { axis_order, .. } => {
                *axis_order
            }
            CrsKind::Geocentric { .. } => AxisOrder::GeocentricXyz,
        }
    }
}

fn looks_like_wkt(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphabetic() || bytes[i].is_ascii_digit() || bytes[i] == b'_')
    {
        i += 1;
    }
    if i == 0 {
        return false;
    }
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i < bytes.len() && matches!(bytes[i], b'[' | b'(')
}
