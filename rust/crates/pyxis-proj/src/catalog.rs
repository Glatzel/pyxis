//! Authority CRS catalog trait and pure-Rust built-in EPSG catalog.

use alloc::format;
use alloc::sync::Arc;

use pyxis::Ellipsoid;

use crate::crs::{AxisOrder, Crs, CrsKind};
use crate::op::projection::{LambertConformalConic, TransverseMercator, Utm, WebMercator};

/// Trait for resolving authority CRS codes (e.g., `EPSG:4326`).
pub trait Catalog: Send + Sync {
    /// Looks up a CRS by authority name (e.g. `"EPSG"`) and numeric `code`.
    fn lookup_crs(&self, authority: &str, code: u32) -> Option<Crs>;
}

/// Built-in pure-Rust, `#![no_std]` catalog covering common global, UTM,
/// CGCS2000 Gauss-Krüger, and NAD83 California State Plane CRSs.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinCatalog;

impl Catalog for BuiltinCatalog {
    fn lookup_crs(&self, authority: &str, code: u32) -> Option<Crs> {
        if !authority.eq_ignore_ascii_case("EPSG") {
            return None;
        }
        lookup_epsg(code)
    }
}

fn lookup_epsg(code: u32) -> Option<Crs> {
    match code {
        4326 => Some(Crs {
            name: Some("WGS 84".into()),
            kind: CrsKind::Geographic {
                ellipsoid: Ellipsoid::wgs84(),
                pm_deg: 0.0,
                towgs84: Some([0.0; 7]),
                axis_order: AxisOrder::LatLon,
            },
        }),
        4979 => Some(Crs {
            name: Some("WGS 84 (3D)".into()),
            kind: CrsKind::Geographic {
                ellipsoid: Ellipsoid::wgs84(),
                pm_deg: 0.0,
                towgs84: Some([0.0; 7]),
                axis_order: AxisOrder::LatLon,
            },
        }),
        4978 => Some(Crs {
            name: Some("WGS 84 (geocentric)".into()),
            kind: CrsKind::Geocentric {
                ellipsoid: Ellipsoid::wgs84(),
                towgs84: Some([0.0; 7]),
            },
        }),
        4269 => Some(Crs {
            name: Some("NAD83".into()),
            kind: CrsKind::Geographic {
                ellipsoid: Ellipsoid::grs80(),
                pm_deg: 0.0,
                towgs84: Some([0.0; 7]),
                axis_order: AxisOrder::LatLon,
            },
        }),
        4490 => Some(Crs {
            name: Some("China Geodetic Coordinate System 2000".into()),
            kind: CrsKind::Geographic {
                ellipsoid: Ellipsoid::cgcs2000(),
                pm_deg: 0.0,
                towgs84: Some([0.0; 7]),
                axis_order: AxisOrder::LatLon,
            },
        }),
        3857 => Some(Crs {
            name: Some("WGS 84 / Pseudo-Mercator".into()),
            kind: CrsKind::Projected {
                ellipsoid: Ellipsoid::wgs84(),
                pm_deg: 0.0,
                towgs84: Some([0.0; 7]),
                projection: Arc::new(WebMercator::wgs84()),
                axis_order: AxisOrder::EastingNorthing,
            },
        }),
        // NAD83 / California zone 6 (ftUS)
        2230 => {
            let us_ft = 1200.0 / 3937.0;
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
                name: Some("NAD83 / California zone 6 (ftUS)".into()),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::grs80(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(lcc),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        // NAD83 / California zone 6 (m)
        26946 => {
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
                name: Some("NAD83 / California zone 6".into()),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::grs80(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(lcc),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        // WGS 84 / UTM zone 1N..=60N
        32601..=32660 => {
            let zone = (code - 32600) as u8;
            let utm = Utm::new(Ellipsoid::wgs84(), zone, false, 1.0).ok()?;
            Some(Crs {
                name: Some(format!("WGS 84 / UTM zone {zone}N")),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::wgs84(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(utm),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        // WGS 84 / UTM zone 1S..=60S
        32701..=32760 => {
            let zone = (code - 32700) as u8;
            let utm = Utm::new(Ellipsoid::wgs84(), zone, true, 1.0).ok()?;
            Some(Crs {
                name: Some(format!("WGS 84 / UTM zone {zone}S")),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::wgs84(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(utm),
                    axis_order: AxisOrder::EastingNorthing,
                },
            })
        }
        // CGCS2000 / Gauss-Kruger zone 13..=23 (6-deg, with zone prefix)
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
                name: Some(format!("CGCS2000 / Gauss-Kruger zone {zone}")),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        // CGCS2000 / Gauss-Kruger CM 75E..=135E (6-deg, no zone prefix)
        4502..=4512 => {
            let lon_0 = f64::from(code - 4502) * 6.0 + 75.0;
            let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
                .central_meridian_deg(lon_0)
                .false_easting(500_000.0)
                .build()
                .ok()?;
            Some(Crs {
                name: Some(format!("CGCS2000 / Gauss-Kruger CM {lon_0}E")),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        // CGCS2000 / 3-degree Gauss-Kruger zone 25..=45 (with zone prefix)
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
                name: Some(format!("CGCS2000 / 3-degree Gauss-Kruger zone {zone}")),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        // CGCS2000 / 3-degree Gauss-Kruger CM 75E..=135E (no zone prefix)
        4534..=4554 => {
            let lon_0 = f64::from(code - 4534) * 3.0 + 75.0;
            let tm = TransverseMercator::builder(Ellipsoid::cgcs2000())
                .central_meridian_deg(lon_0)
                .false_easting(500_000.0)
                .build()
                .ok()?;
            Some(Crs {
                name: Some(format!("CGCS2000 / 3-degree Gauss-Kruger CM {lon_0}E")),
                kind: CrsKind::Projected {
                    ellipsoid: Ellipsoid::cgcs2000(),
                    pm_deg: 0.0,
                    towgs84: Some([0.0; 7]),
                    projection: Arc::new(tm),
                    axis_order: AxisOrder::NorthingEasting,
                },
            })
        }
        _ => None,
    }
}
