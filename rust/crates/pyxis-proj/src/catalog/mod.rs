//! Authority CRS catalog trait, datum transformation records, and built-in
//! pure-Rust catalog.

#[cfg(feature = "full-catalog")]
mod generated;
#[cfg(feature = "proj-db")]
mod proj_db;

#[cfg(feature = "proj-db")]
pub use proj_db::ProjDbCatalog;

use alloc::format;
use alloc::string::String;
#[cfg(not(feature = "full-catalog"))]
use alloc::sync::Arc;
use alloc::vec::Vec;

#[cfg(not(feature = "full-catalog"))]
use pyxis::Ellipsoid;

use crate::coord::Direction;
#[cfg(not(feature = "full-catalog"))]
use crate::crs::DEG_TO_RAD;
use crate::crs::{Area, AuthorityCode, AxisOrder, Crs, CrsKind, ProjectionSpec};
use crate::op::datum::Helmert;
#[cfg(feature = "full-catalog")]
use crate::op::datum::HelmertConvention;
#[cfg(not(feature = "full-catalog"))]
use crate::op::projection::{LambertConformalConic, TransverseMercator, Utm, WebMercator};

/// Metadata and 3D/4D Helmert parameters for a cataloged datum transformation.
#[derive(Debug, Clone, PartialEq)]
pub struct DatumTransform {
    /// Authority code of the transformation (e.g., `EPSG:1314`).
    pub code: Option<AuthorityCode>,
    /// Human-readable transformation name.
    pub name: String,
    /// Source geographic CRS authority code.
    pub source_crs: AuthorityCode,
    /// Target geographic CRS authority code.
    pub target_crs: AuthorityCode,
    /// Underlying Helmert transformation parameters.
    pub helmert: Helmert,
    /// Geographic area of use for this transformation.
    pub area_of_use: Area,
    /// Reported 3D accuracy in meters, if known.
    pub accuracy_m: Option<f64>,
}

/// Trait for resolving authority CRS codes (e.g., `EPSG:4326`) and datum
/// transformations.
pub trait Catalog: Send + Sync {
    /// Looks up a CRS by authority name (e.g. `"EPSG"`, `"ESRI"`) and numeric
    /// `code`.
    fn lookup_crs(&self, authority: &str, code: u32) -> Option<Crs>;

    /// Looks up candidate datum transformations between `source_geog` and
    /// `target_geog`, returning `(transform, Direction::Forward)` for direct
    /// matches and `(transform, Direction::Inverse)` for reverse matches.
    fn lookup_datum_transforms(
        &self,
        _source_geog: (&str, u32),
        _target_geog: (&str, u32),
    ) -> Vec<(DatumTransform, Direction)> {
        Vec::new()
    }

    /// Looks up sibling geodetic CRS codes sharing the same datum (e.g.,
    /// geog2D/geog3D/geocentric) or linked by prime-meridian longitude
    /// rotation (`EPSG:9601`, e.g., `EPSG:4807 <-> EPSG:4275`).
    fn lookup_datum_siblings(&self, _authority: &str, _code: u32) -> Vec<(String, u32)> {
        Vec::new()
    }
}

/// Built-in pure-Rust, `#![no_std]` catalog.
///
/// With the `full-catalog` feature enabled (default), resolves the full
/// EPSG + ESRI geodetic/projected CRS and Helmert transformation tables
/// generated from PROJ's `proj.db`. Without `full-catalog`, provides a compact
/// Phase 1 EPSG subset.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinCatalog;

impl BuiltinCatalog {
    /// Returns the number of CRSs available in this [`BuiltinCatalog`] build.
    #[must_use]
    pub const fn crs_count() -> usize {
        #[cfg(feature = "full-catalog")]
        {
            generated::GEODETIC_CRS.len() + generated::PROJECTED_CRS.len()
        }
        #[cfg(not(feature = "full-catalog"))]
        {
            210
        }
    }

    /// Returns the number of Helmert datum transformations available in this
    /// [`BuiltinCatalog`] build.
    #[must_use]
    pub const fn datum_transform_count() -> usize {
        #[cfg(feature = "full-catalog")]
        {
            generated::HELMERT_TRANSFORMS.len()
        }
        #[cfg(not(feature = "full-catalog"))]
        {
            0
        }
    }
}

impl Catalog for BuiltinCatalog {
    fn lookup_crs(&self, authority: &str, code: u32) -> Option<Crs> {
        #[cfg(feature = "full-catalog")]
        {
            let auth_id = parse_auth_id(authority)?;
            lookup_full_crs(auth_id, code)
        }
        #[cfg(not(feature = "full-catalog"))]
        {
            if !authority.eq_ignore_ascii_case("EPSG") {
                return None;
            }
            lookup_epsg_compact(code)
        }
    }

    fn lookup_datum_transforms(
        &self,
        source_geog: (&str, u32),
        target_geog: (&str, u32),
    ) -> Vec<(DatumTransform, Direction)> {
        #[cfg(feature = "full-catalog")]
        {
            let (Some(sa), Some(ta)) = (parse_auth_id(source_geog.0), parse_auth_id(target_geog.0))
            else {
                return Vec::new();
            };
            lookup_full_helmert(sa, source_geog.1, ta, target_geog.1)
        }
        #[cfg(not(feature = "full-catalog"))]
        {
            let _ = (source_geog, target_geog);
            Vec::new()
        }
    }

    fn lookup_datum_siblings(&self, authority: &str, code: u32) -> Vec<(String, u32)> {
        #[cfg(feature = "full-catalog")]
        {
            let Some(auth_id) = parse_auth_id(authority) else {
                return Vec::new();
            };
            lookup_full_siblings(auth_id, code)
        }
        #[cfg(not(feature = "full-catalog"))]
        {
            let _ = (authority, code);
            Vec::new()
        }
    }
}

#[cfg(feature = "full-catalog")]
fn parse_auth_id(authority: &str) -> Option<u8> {
    if authority.eq_ignore_ascii_case("EPSG") {
        Some(0)
    } else if authority.eq_ignore_ascii_case("ESRI") {
        Some(1)
    } else {
        None
    }
}

#[cfg(feature = "full-catalog")]
const fn auth_name(auth: u8) -> &'static str {
    match auth {
        0 => "EPSG",
        _ => "ESRI",
    }
}

#[cfg(feature = "full-catalog")]
fn make_ellipsoid(idx: u16) -> Option<pyxis::Ellipsoid<f64>> {
    let (_, a, inv_f) = generated::ELLIPSOIDS.get(usize::from(idx))?;
    if *inv_f == 0.0 || !inv_f.is_finite() {
        pyxis::Ellipsoid::sphere(*a).ok()
    } else {
        pyxis::Ellipsoid::from_semi_major_and_invf(*a, *inv_f).ok()
    }
}

#[cfg(feature = "full-catalog")]
fn make_area(idx: u16) -> Option<Area> {
    if idx == u16::MAX {
        return None;
    }
    let &(w, s, e, n) = generated::AREAS.get(usize::from(idx))?;
    Area::new(w, s, e, n).ok()
}

#[cfg(feature = "full-catalog")]
fn lookup_geodetic_entry(auth: u8, code: u32) -> Option<&'static generated::GeodeticEntry> {
    let idx = generated::GEODETIC_CRS
        .binary_search_by_key(&(auth, code), |e| (e.auth, e.code))
        .ok()?;
    generated::GEODETIC_CRS.get(idx)
}

#[cfg(feature = "full-catalog")]
fn lookup_full_crs(auth: u8, code: u32) -> Option<Crs> {
    if let Some(g) = lookup_geodetic_entry(auth, code) {
        let &(datum_name, ellps_idx, pm_idx) = generated::DATUMS.get(usize::from(g.datum_idx))?;
        let &(ellps_name, _, _) = generated::ELLIPSOIDS.get(usize::from(ellps_idx))?;
        let ellipsoid = make_ellipsoid(ellps_idx)?;
        let &(pm_name, pm_deg) = generated::PRIME_MERIDIANS.get(usize::from(pm_idx))?;
        let area_of_use = make_area(g.area_idx);
        let kind = if g.kind == 1 {
            CrsKind::Geocentric {
                ellipsoid,
                towgs84: None,
            }
        } else {
            let axis_order = if g.axis_order == 1 {
                AxisOrder::LatLon
            } else {
                AxisOrder::LonLat
            };
            CrsKind::Geographic {
                ellipsoid,
                pm_deg,
                unit_to_rad: g.unit_to_rad,
                towgs84: None,
                axis_order,
            }
        };
        return Some(Crs {
            code: Some(AuthorityCode::new(auth_name(auth), format!("{code}"))),
            name: Some(String::from(g.name)),
            datum_name: Some(String::from(datum_name)),
            ellipsoid_name: Some(String::from(ellps_name)),
            pm_name: Some(String::from(pm_name)),
            base_crs_code: None,
            area_of_use,
            kind,
        });
    }

    let p_idx = generated::PROJECTED_CRS
        .binary_search_by_key(&(auth, code), |e| (e.auth, e.code))
        .ok()?;
    let p = generated::PROJECTED_CRS.get(p_idx)?;
    let base_g = lookup_geodetic_entry(p.base_auth, p.base_code)?;
    let &(datum_name, ellps_idx, pm_idx) = generated::DATUMS.get(usize::from(base_g.datum_idx))?;
    let &(ellps_name, _, _) = generated::ELLIPSOIDS.get(usize::from(ellps_idx))?;
    let ellipsoid = make_ellipsoid(ellps_idx)?;
    let &(pm_name, pm_deg) = generated::PRIME_MERIDIANS.get(usize::from(pm_idx))?;
    let area_of_use = make_area(p.area_idx);

    let spec = match p.params {
        generated::RawProjParams::Tm {
            lon0,
            lat0,
            k0,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::TransverseMercator {
            lon_0_deg: lon0,
            lat_0_deg: lat0,
            k_0: k0,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Utm { zone, south, to_m } => ProjectionSpec::Utm {
            zone,
            south,
            to_meter: to_m,
        },
        generated::RawProjParams::Lcc1Sp {
            lon0,
            lat0,
            k0,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::LambertConformalConic1Sp {
            lon_0_deg: lon0,
            lat_0_deg: lat0,
            k_0: k0,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Lcc2Sp {
            lon0,
            lat0,
            lat1,
            lat2,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::LambertConformalConic2Sp {
            lon_0_deg: lon0,
            lat_0_deg: lat0,
            lat_1_deg: lat1,
            lat_2_deg: lat2,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Merc1Sp {
            lon0,
            k0,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::Mercator1Sp {
            lon_0_deg: lon0,
            k_0: k0,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Merc2Sp {
            lon0,
            lat_ts,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::Mercator2Sp {
            lon_0_deg: lon0,
            lat_ts_deg: lat_ts,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::WebMerc { lon0, x0, y0, to_m } => ProjectionSpec::WebMercator {
            lon_0_deg: lon0,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Laea {
            lon0,
            lat0,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::LambertAzimuthalEqualArea {
            lon_0_deg: lon0,
            lat_0_deg: lat0,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Stere {
            lon0,
            lat0,
            lat_ts,
            k0,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::Stereographic {
            lon_0_deg: lon0,
            lat_0_deg: lat0,
            lat_ts_deg: lat_ts,
            k_0: k0,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
        generated::RawProjParams::Aea {
            lon0,
            lat0,
            lat1,
            lat2,
            x0,
            y0,
            to_m,
        } => ProjectionSpec::AlbersEqualArea {
            lon_0_deg: lon0,
            lat_0_deg: lat0,
            lat_1_deg: lat1,
            lat_2_deg: lat2,
            x_0: x0,
            y_0: y0,
            to_meter: to_m,
        },
    };
    let projection = spec.build_operation(ellipsoid).ok()?;
    let axis_order = if p.axis_order == 1 {
        AxisOrder::NorthingEasting
    } else {
        AxisOrder::EastingNorthing
    };

    Some(Crs {
        code: Some(AuthorityCode::new(auth_name(auth), format!("{code}"))),
        name: Some(String::from(p.name)),
        datum_name: Some(String::from(datum_name)),
        ellipsoid_name: Some(String::from(ellps_name)),
        pm_name: Some(String::from(pm_name)),
        base_crs_code: Some(AuthorityCode::new(
            auth_name(p.base_auth),
            format!("{}", p.base_code),
        )),
        area_of_use,
        kind: CrsKind::Projected {
            ellipsoid,
            pm_deg,
            towgs84: None,
            projection,
            spec: Some(spec),
            axis_order,
        },
    })
}

#[cfg(feature = "full-catalog")]
fn to_datum_transform(h: &generated::HelmertEntry) -> DatumTransform {
    let conv = if h.coord_frame {
        HelmertConvention::CoordinateFrame
    } else {
        HelmertConvention::PositionVector
    };
    let helmert = Helmert::new(
        [h.tx, h.ty, h.tz],
        [h.rx, h.ry, h.rz],
        h.ds,
        [h.dx, h.dy, h.dz],
        [h.drx, h.dry, h.drz],
        h.d_ds,
        h.t_epoch,
        conv,
        false,
    );
    DatumTransform {
        code: Some(AuthorityCode::new(auth_name(h.auth), format!("{}", h.code))),
        name: String::from(h.name),
        source_crs: AuthorityCode::new(auth_name(h.src_auth), format!("{}", h.src_code)),
        target_crs: AuthorityCode::new(auth_name(h.dst_auth), format!("{}", h.dst_code)),
        helmert,
        area_of_use: make_area(h.area_idx).unwrap_or_else(Area::world),
        accuracy_m: h.accuracy_m,
    }
}

#[cfg(feature = "full-catalog")]
fn lookup_full_helmert(
    src_auth: u8,
    src_code: u32,
    dst_auth: u8,
    dst_code: u32,
) -> Vec<(DatumTransform, Direction)> {
    let mut out = Vec::new();
    let table = generated::HELMERT_TRANSFORMS;

    // Forward matches: (src_auth, src_code, dst_auth, dst_code)
    let start = table.partition_point(|h| {
        (h.src_auth, h.src_code, h.dst_auth, h.dst_code) < (src_auth, src_code, dst_auth, dst_code)
    });
    for h in &table[start..] {
        if (h.src_auth, h.src_code, h.dst_auth, h.dst_code)
            != (src_auth, src_code, dst_auth, dst_code)
        {
            break;
        }
        out.push((to_datum_transform(h), Direction::Forward));
    }

    // Reverse matches: entries where (h.dst == source, h.src == target)
    let by_dst = generated::HELMERT_BY_DST;
    let rev_start = by_dst.partition_point(|&idx| {
        let h = &table[usize::from(idx)];
        (h.dst_auth, h.dst_code, h.src_auth, h.src_code) < (src_auth, src_code, dst_auth, dst_code)
    });
    for &idx in &by_dst[rev_start..] {
        let h = &table[usize::from(idx)];
        if (h.dst_auth, h.dst_code, h.src_auth, h.src_code)
            != (src_auth, src_code, dst_auth, dst_code)
        {
            break;
        }
        out.push((to_datum_transform(h), Direction::Inverse));
    }

    out
}

#[cfg(feature = "full-catalog")]
fn lookup_full_siblings(auth: u8, code: u32) -> Vec<(String, u32)> {
    let mut out: Vec<(String, u32)> = Vec::new();
    let mut push_unique = |a: u8, c: u32| {
        if a == auth && c == code {
            return;
        }
        let name = auth_name(a);
        if !out
            .iter()
            .any(|(ea, ec)| ea.eq_ignore_ascii_case(name) && *ec == c)
        {
            out.push((String::from(name), c));
        }
    };

    if let Some(g) = lookup_geodetic_entry(auth, code) {
        let target_datum = g.datum_idx;
        for entry in generated::GEODETIC_CRS {
            if entry.datum_idx == target_datum {
                push_unique(entry.auth, entry.code);
            }
        }
    }

    for &(sa, sc, ta, tc) in generated::LON_ROTATIONS {
        if sa == auth && sc == code {
            push_unique(ta, tc);
        } else if ta == auth && tc == code {
            push_unique(sa, sc);
        }
    }

    out
}

#[cfg(not(feature = "full-catalog"))]
fn lookup_epsg_compact(code: u32) -> Option<Crs> {
    let epsg = AuthorityCode::epsg(code);
    match code {
        4326 => Some(Crs {
            code: Some(epsg),
            name: Some("WGS 84".into()),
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
                axis_order: AxisOrder::LatLon,
            },
        }),
        4979 => Some(Crs {
            code: Some(epsg),
            name: Some("WGS 84 (3D)".into()),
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
                axis_order: AxisOrder::LatLon,
            },
        }),
        4978 => Some(Crs {
            code: Some(epsg),
            name: Some("WGS 84 (geocentric)".into()),
            datum_name: Some("World Geodetic System 1984".into()),
            ellipsoid_name: Some("WGS 84".into()),
            pm_name: Some("Greenwich".into()),
            base_crs_code: None,
            area_of_use: Some(Area::world()),
            kind: CrsKind::Geocentric {
                ellipsoid: Ellipsoid::wgs84(),
                towgs84: Some([0.0; 7]),
            },
        }),
        4269 => Some(Crs {
            code: Some(epsg),
            name: Some("NAD83".into()),
            datum_name: Some("North American Datum 1983".into()),
            ellipsoid_name: Some("GRS 1980".into()),
            pm_name: Some("Greenwich".into()),
            base_crs_code: None,
            area_of_use: None,
            kind: CrsKind::Geographic {
                ellipsoid: Ellipsoid::grs80(),
                pm_deg: 0.0,
                unit_to_rad: DEG_TO_RAD,
                towgs84: Some([0.0; 7]),
                axis_order: AxisOrder::LatLon,
            },
        }),
        4490 => Some(Crs {
            code: Some(epsg),
            name: Some("China Geodetic Coordinate System 2000".into()),
            datum_name: Some("China 2000".into()),
            ellipsoid_name: Some("CGCS2000".into()),
            pm_name: Some("Greenwich".into()),
            base_crs_code: None,
            area_of_use: None,
            kind: CrsKind::Geographic {
                ellipsoid: Ellipsoid::cgcs2000(),
                pm_deg: 0.0,
                unit_to_rad: DEG_TO_RAD,
                towgs84: Some([0.0; 7]),
                axis_order: AxisOrder::LatLon,
            },
        }),
        3857 => Some(Crs {
            code: Some(epsg),
            name: Some("WGS 84 / Pseudo-Mercator".into()),
            datum_name: Some("World Geodetic System 1984".into()),
            ellipsoid_name: Some("WGS 84".into()),
            pm_name: Some("Greenwich".into()),
            base_crs_code: Some(AuthorityCode::epsg(4326)),
            area_of_use: None,
            kind: CrsKind::Projected {
                ellipsoid: Ellipsoid::wgs84(),
                pm_deg: 0.0,
                towgs84: Some([0.0; 7]),
                projection: Arc::new(WebMercator::wgs84()),
                spec: Some(ProjectionSpec::WebMercator {
                    lon_0_deg: 0.0,
                    x_0: 0.0,
                    y_0: 0.0,
                    to_meter: 1.0,
                }),
                axis_order: AxisOrder::EastingNorthing,
            },
        }),
        2230 => {
            let us_ft = 1200.0 / 3937.0;
            let spec = ProjectionSpec::LambertConformalConic2Sp {
                lon_0_deg: -(116.0 + 15.0 / 60.0),
                lat_0_deg: 32.0 + 10.0 / 60.0,
                lat_1_deg: 33.0 + 53.0 / 60.0,
                lat_2_deg: 32.0 + 47.0 / 60.0,
                x_0: 2_000_000.000_101_6,
                y_0: 500_000.000_101_6,
                to_meter: us_ft,
            };
            let lcc = LambertConformalConic::builder(Ellipsoid::grs80())
                .central_meridian_deg(-(116.0 + 15.0 / 60.0))
                .latitude_of_origin_deg(32.0 + 10.0 / 60.0)
                .standard_parallel_1_deg(33.0 + 53.0 / 60.0)
                .standard_parallel_2_deg(32.0 + 47.0 / 60.0)
                .false_easting(2_000_000.000_101_6)
                .false_northing(500_000.000_101_6)
                .to_meter(us_ft)
                .build()
                .ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some("NAD83 / California zone 6 (ftUS)".into()),
                datum_name: Some("North American Datum 1983".into()),
                ellipsoid_name: Some("GRS 1980".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4269)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::grs80(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(lcc),
                    spec: Some(spec),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        26946 => {
            let spec = ProjectionSpec::LambertConformalConic2Sp {
                lon_0_deg: -(116.0 + 15.0 / 60.0),
                lat_0_deg: 32.0 + 10.0 / 60.0,
                lat_1_deg: 33.0 + 53.0 / 60.0,
                lat_2_deg: 32.0 + 47.0 / 60.0,
                x_0: 2_000_000.0,
                y_0: 500_000.0,
                to_meter: 1.0,
            };
            let lcc = LambertConformalConic::builder(Ellipsoid::grs80())
                .central_meridian_deg(-(116.0 + 15.0 / 60.0))
                .latitude_of_origin_deg(32.0 + 10.0 / 60.0)
                .standard_parallel_1_deg(33.0 + 53.0 / 60.0)
                .standard_parallel_2_deg(32.0 + 47.0 / 60.0)
                .false_easting(2_000_000.0)
                .false_northing(500_000.0)
                .build()
                .ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some("NAD83 / California zone 6".into()),
                datum_name: Some("North American Datum 1983".into()),
                ellipsoid_name: Some("GRS 1980".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4269)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::grs80(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(lcc),
                    spec: Some(spec),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        32601..=32660 => {
            let zone = (code - 32600) as u8;
            let utm = Utm::new(Ellipsoid::wgs84(), zone, false, 1.0).ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some(format!("WGS 84 / UTM zone {zone}N")),
                datum_name: Some("World Geodetic System 1984".into()),
                ellipsoid_name: Some("WGS 84".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4326)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::wgs84(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(utm),
                    spec: Some(ProjectionSpec::Utm {
                        zone,
                        south: false,
                        to_meter: 1.0,
                    }),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        32701..=32760 => {
            let zone = (code - 32700) as u8;
            let utm = Utm::new(Ellipsoid::wgs84(), zone, true, 1.0).ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some(format!("WGS 84 / UTM zone {zone}S")),
                datum_name: Some("World Geodetic System 1984".into()),
                ellipsoid_name: Some("WGS 84".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4326)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::wgs84(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(utm),
                    spec: Some(ProjectionSpec::Utm {
                        zone,
                        south: true,
                        to_meter: 1.0,
                    }),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        4491..=4501 => {
            let zone = code - 4491 + 13;
            let lon_0 = f64::from(zone) * 6.0 - 3.0;
            let x_0 = f64::from(zone) * 1_000_000.0 + 500_000.0;
            let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
                .central_meridian_deg(lon_0)
                .false_easting(x_0)
                .build()
                .ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some(format!("CGCS2000 / Gauss-Kruger zone {zone}")),
                datum_name: Some("China 2000".into()),
                ellipsoid_name: Some("CGCS2000".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4490)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    spec: Some(ProjectionSpec::TransverseMercator {
                        lon_0_deg: lon_0,
                        lat_0_deg: 0.0,
                        k_0: 1.0,
                        x_0,
                        y_0: 0.0,
                        to_meter: 1.0,
                    }),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        4502..=4512 => {
            let lon_0 = f64::from(code - 4502) * 6.0 + 75.0;
            let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
                .central_meridian_deg(lon_0)
                .false_easting(500_000.0)
                .build()
                .ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some(format!("CGCS2000 / Gauss-Kruger CM {lon_0}E")),
                datum_name: Some("China 2000".into()),
                ellipsoid_name: Some("CGCS2000".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4490)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    spec: Some(ProjectionSpec::TransverseMercator {
                        lon_0_deg: lon_0,
                        lat_0_deg: 0.0,
                        k_0: 1.0,
                        x_0: 500_000.0,
                        y_0: 0.0,
                        to_meter: 1.0,
                    }),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        4513..=4533 => {
            let zone = code - 4513 + 25;
            let lon_0 = f64::from(zone) * 3.0;
            let x_0 = f64::from(zone) * 1_000_000.0 + 500_000.0;
            let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
                .central_meridian_deg(lon_0)
                .false_easting(x_0)
                .build()
                .ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some(format!("CGCS2000 / 3-degree Gauss-Kruger zone {zone}")),
                datum_name: Some("China 2000".into()),
                ellipsoid_name: Some("CGCS2000".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4490)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    spec: Some(ProjectionSpec::TransverseMercator {
                        lon_0_deg: lon_0,
                        lat_0_deg: 0.0,
                        k_0: 1.0,
                        x_0,
                        y_0: 0.0,
                        to_meter: 1.0,
                    }),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        4534..=4554 => {
            let lon_0 = f64::from(code - 4534) * 3.0 + 75.0;
            let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
                .central_meridian_deg(lon_0)
                .false_easting(500_000.0)
                .build()
                .ok()?;
            Some(Crs {
                code: Some(epsg),
                name: Some(format!("CGCS2000 / 3-degree Gauss-Kruger CM {lon_0}E")),
                datum_name: Some("China 2000".into()),
                ellipsoid_name: Some("CGCS2000".into()),
                pm_name: Some("Greenwich".into()),
                base_crs_code: Some(AuthorityCode::epsg(4490)),
                area_of_use: None,
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    spec: Some(ProjectionSpec::TransverseMercator {
                        lon_0_deg: lon_0,
                        lat_0_deg: 0.0,
                        k_0: 1.0,
                        x_0: 500_000.0,
                        y_0: 0.0,
                        to_meter: 1.0,
                    }),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        _ => None,
    }
}
