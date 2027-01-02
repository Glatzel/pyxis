//! ISO-19111-inspired Coordinate Reference System (CRS) data model.

use alloc::string::{String, ToString};
use alloc::sync::Arc;

use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::catalog::Catalog;
use crate::op::Operation;
use crate::parse::proj_str;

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
    pub const fn is_swapped(self) -> bool { matches!(self, Self::LatLon | Self::NorthingEasting) }
}

/// Classification and parameters of a Coordinate Reference System.
#[derive(Debug, Clone)]
pub enum CrsKind {
    /// Geographic CRS `(lon, lat)` or `(lat, lon)` in degrees.
    Geographic {
        /// Reference ellipsoid.
        ellipsoid: Ellipsoid<f64>,
        /// Prime meridian offset east of Greenwich in degrees.
        pm_deg: f64,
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
        /// Axis order.
        axis_order: AxisOrder,
    },
}

/// Parsed Coordinate Reference System.
#[derive(Debug, Clone)]
pub struct Crs {
    /// Optional human-readable CRS name.
    pub name: Option<String>,
    /// CRS kind and parameters.
    pub kind: CrsKind,
}

impl Crs {
    /// Parses a CRS specification (`EPSG:<code>` or `+proj=...`) using
    /// `catalog`.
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

        if let Some((auth, code_str)) = trimmed.split_once(':')
            && auth.eq_ignore_ascii_case("EPSG")
        {
            let code: u32 = code_str
                .trim()
                .parse()
                .map_err(|_| PyxisProjError::UnknownCrs {
                    spec: spec.to_string(),
                })?;
            return catalog
                .lookup_crs("EPSG", code)
                .ok_or_else(|| PyxisProjError::UnknownCrs {
                    spec: spec.to_string(),
                });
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
            let pm_deg = params.resolve_pm_deg()?;
            let towgs84 = params.resolve_towgs84()?;

            let kind = match proj_id {
                "longlat" | "latlong" | "lonlat" | "latlon" => CrsKind::Geographic {
                    ellipsoid,
                    pm_deg,
                    towgs84,
                    axis_order: AxisOrder::LonLat,
                },
                "geocent" | "cart" => CrsKind::Geocentric { ellipsoid, towgs84 },
                _ => {
                    let projection = proj_str::build_operation(proj_id, &params)?;
                    CrsKind::Projected {
                        ellipsoid,
                        pm_deg,
                        towgs84,
                        projection,
                        axis_order: AxisOrder::EastingNorthing,
                    }
                }
            };
            return Ok(Self { name: None, kind });
        }

        Err(PyxisProjError::UnknownCrs {
            spec: spec.to_string(),
        })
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
