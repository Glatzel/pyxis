//! Runtime `proj.db` SQLite catalog backed by `rusqlite`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::PI;
use std::path::Path;
use std::sync::Mutex;

use pyxis::Ellipsoid;
use rusqlite::{Connection, OpenFlags, params};

use crate::PyxisProjError;
use crate::catalog::{Catalog, DatumTransform};
use crate::coord::Direction;
use crate::crs::{Area, AuthorityCode, AxisOrder, Crs, CrsKind, DEG_TO_RAD, ProjectionSpec};
use crate::op::datum::{Helmert, HelmertConvention};

const ARCSEC_TO_RAD: f64 = PI / (180.0 * 3600.0);

/// Runtime read-only [`Catalog`] backed by a PROJ `proj.db` SQLite database.
///
/// Requires the `proj-db` feature (enabled by default).
pub struct ProjDbCatalog {
    conn: Mutex<Connection>,
}

impl core::fmt::Debug for ProjDbCatalog {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ProjDbCatalog")
            .field("proj_version", &self.proj_version())
            .finish()
    }
}

impl ProjDbCatalog {
    /// Opens a `proj.db` SQLite file in read-only mode.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::ProjDb`] if the database cannot be opened or
    /// lacks the expected `metadata` table.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PyxisProjError> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path.as_ref(), flags).map_err(|e| {
            PyxisProjError::ProjDb {
                message: format!("failed to open {}: {e}", path.as_ref().display()),
            }
        })?;
        // Sanity check that this is a PROJ database.
        conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'metadata'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .ok()
        .filter(|&c| c > 0)
        .ok_or_else(|| PyxisProjError::ProjDb {
            message: "database is missing PROJ 'metadata' table".into(),
        })?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Returns the `PROJ.VERSION` metadata value from `proj.db`, if present.
    #[must_use]
    pub fn proj_version(&self) -> Option<String> {
        let conn = self.conn.lock().ok()?;
        conn.query_row(
            "SELECT value FROM metadata WHERE key = 'PROJ.VERSION'",
            [],
            |row| row.get::<_, String>(0),
        )
        .ok()
    }
}

fn dms_9110_to_deg(val: f64) -> f64 {
    let sign = if val < 0.0 { -1.0 } else { 1.0 };
    let v = val.abs();
    let d = (v + 1e-12).floor();
    let rem = (v - d) * 100.0;
    let m = (rem + 1e-10).floor();
    let s = (rem - m) * 100.0;
    sign * (d + m / 60.0 + s / 3600.0)
}

fn query_uom(conn: &Connection, auth: &str, code: &str) -> Option<(String, f64)> {
    conn.query_row(
        "SELECT type, conv_factor FROM unit_of_measure WHERE auth_name = ?1 AND CAST(code AS TEXT) = ?2 AND conv_factor IS NOT NULL",
        params![auth, code],
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)),
    )
    .ok()
}

fn query_area(conn: &Connection, table: &str, auth: &str, code: &str) -> Option<Area> {
    let (w, s, e, n): (f64, f64, f64, f64) = conn
        .query_row(
            "SELECT e.west_lon, e.south_lat, e.east_lon, e.north_lat
             FROM usage u
             JOIN extent e ON u.extent_auth_name = e.auth_name AND u.extent_code = e.code
             WHERE u.object_table_name = ?1
               AND u.object_auth_name = ?2
               AND CAST(u.object_code AS TEXT) = ?3
               AND e.deprecated = 0
               AND e.west_lon IS NOT NULL AND e.south_lat IS NOT NULL
               AND e.east_lon IS NOT NULL AND e.north_lat IS NOT NULL
             ORDER BY u.rowid
             LIMIT 1",
            params![table, auth, code],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .ok()?;
    Area::new(w, s, e, n).ok()
}

fn query_axes(
    conn: &Connection,
    cs_auth: &str,
    cs_code: &str,
) -> Vec<(String, String, String, String)> {
    let Ok(mut stmt) = conn.prepare(
        "SELECT orientation, COALESCE(abbrev, ''), uom_auth_name, CAST(uom_code AS TEXT)
         FROM axis
         WHERE coordinate_system_auth_name = ?1 AND CAST(coordinate_system_code AS TEXT) = ?2
         ORDER BY coordinate_system_order",
    ) else {
        return Vec::new();
    };
    let rows = stmt
        .query_map(params![cs_auth, cs_code], |row| {
            Ok((
                row.get::<_, String>(0)?.to_ascii_lowercase(),
                row.get::<_, String>(1)?.to_ascii_lowercase(),
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
            ))
        })
        .ok();
    match rows {
        Some(iter) => iter.filter_map(Result::ok).collect(),
        None => Vec::new(),
    }
}

struct DatumInfo {
    name: String,
    ellipsoid: Ellipsoid<f64>,
    ellipsoid_name: String,
    pm_name: String,
    pm_deg: f64,
}

fn query_datum(conn: &Connection, d_auth: &str, d_code: &str) -> Option<DatumInfo> {
    let (d_name, e_auth, e_code, pm_auth, pm_code): (String, String, String, String, String) = conn
        .query_row(
            "SELECT name, ellipsoid_auth_name, CAST(ellipsoid_code AS TEXT),
                    prime_meridian_auth_name, CAST(prime_meridian_code AS TEXT)
             FROM geodetic_datum
             WHERE auth_name = ?1 AND CAST(code AS TEXT) = ?2",
            params![d_auth, d_code],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .ok()?;

    let (e_name, a_raw, u_auth, u_code, inv_f, b_raw): (
        String,
        f64,
        String,
        String,
        Option<f64>,
        Option<f64>,
    ) = conn
        .query_row(
            "SELECT name, semi_major_axis, uom_auth_name, CAST(uom_code AS TEXT),
                    inv_flattening, semi_minor_axis
             FROM ellipsoid
             WHERE auth_name = ?1 AND CAST(code AS TEXT) = ?2",
            params![e_auth, e_code],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )
        .ok()?;
    let (_, e_conv) = query_uom(conn, &u_auth, &u_code)?;
    let a_m = a_raw * e_conv;
    let ellipsoid = if let Some(rf) = inv_f.filter(|v| *v != 0.0 && v.is_finite()) {
        Ellipsoid::from_semi_major_and_invf(a_m, rf).ok()?
    } else if let Some(b_raw) = b_raw {
        let b_m = b_raw * e_conv;
        if (a_m - b_m).abs() < 1e-12 {
            Ellipsoid::sphere(a_m).ok()?
        } else {
            Ellipsoid::from_semi_axis(a_m, b_m).ok()?
        }
    } else {
        Ellipsoid::sphere(a_m).ok()?
    };

    let (pm_name, pm_raw, pm_u_auth, pm_u_code): (String, f64, String, String) = conn
        .query_row(
            "SELECT name, longitude, uom_auth_name, CAST(uom_code AS TEXT)
             FROM prime_meridian
             WHERE auth_name = ?1 AND CAST(code AS TEXT) = ?2",
            params![pm_auth, pm_code],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .ok()?;
    let pm_deg = if pm_u_auth == "EPSG" && pm_u_code == "9110" {
        dms_9110_to_deg(pm_raw)
    } else {
        let (_, pm_conv) = query_uom(conn, &pm_u_auth, &pm_u_code)?;
        pm_raw * pm_conv / DEG_TO_RAD
    };

    Some(DatumInfo {
        name: d_name,
        ellipsoid,
        ellipsoid_name: e_name,
        pm_name,
        pm_deg,
    })
}

fn query_geodetic_crs(conn: &Connection, auth: &str, code: &str) -> Option<Crs> {
    let (name, ctype, cs_auth, cs_code, d_auth, d_code): (
        String,
        String,
        String,
        String,
        String,
        String,
    ) = conn
        .query_row(
            "SELECT name, type, coordinate_system_auth_name, CAST(coordinate_system_code AS TEXT),
                    datum_auth_name, CAST(datum_code AS TEXT)
             FROM geodetic_crs
             WHERE auth_name = ?1 AND CAST(code AS TEXT) = ?2 AND deprecated = 0",
            params![auth, code],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )
        .ok()?;

    let datum = query_datum(conn, &d_auth, &d_code)?;
    let area_of_use = query_area(conn, "geodetic_crs", auth, code);
    let kind = if ctype == "geocentric" {
        CrsKind::Geocentric {
            ellipsoid: datum.ellipsoid,
            towgs84: None,
        }
    } else if ctype == "geographic 2D" || ctype == "geographic 3D" {
        let axes = query_axes(conn, &cs_auth, &cs_code);
        let first = axes.first()?;
        let axis_order = match first.0.as_str() {
            "north" | "south" => AxisOrder::LatLon,
            "east" | "west" => AxisOrder::LonLat,
            _ => return None,
        };
        let (_, unit_to_rad) = query_uom(conn, &first.2, &first.3)?;
        CrsKind::Geographic {
            ellipsoid: datum.ellipsoid,
            pm_deg: datum.pm_deg,
            unit_to_rad,
            towgs84: None,
            axis_order,
        }
    } else {
        return None;
    };

    Some(Crs {
        code: Some(AuthorityCode::new(auth, code)),
        name: Some(name),
        datum_name: Some(datum.name),
        ellipsoid_name: Some(datum.ellipsoid_name),
        pm_name: Some(datum.pm_name),
        base_crs_code: None,
        area_of_use,
        kind,
    })
}

fn query_projected_crs(conn: &Connection, auth: &str, code: u32) -> Option<Crs> {
    let code_s = format!("{code}");
    let (
        name,
        cs_auth,
        cs_code,
        base_auth,
        base_code,
        method_code,
        raw_params,
    ) = conn
        .query_row(
            "SELECT p.name, p.coordinate_system_auth_name, CAST(p.coordinate_system_code AS TEXT),
                    p.geodetic_crs_auth_name, CAST(p.geodetic_crs_code AS TEXT),
                    CAST(c.method_code AS INTEGER),
                    c.param1_code, c.param1_value, c.param1_uom_auth_name, CAST(c.param1_uom_code AS TEXT),
                    c.param2_code, c.param2_value, c.param2_uom_auth_name, CAST(c.param2_uom_code AS TEXT),
                    c.param3_code, c.param3_value, c.param3_uom_auth_name, CAST(c.param3_uom_code AS TEXT),
                    c.param4_code, c.param4_value, c.param4_uom_auth_name, CAST(c.param4_uom_code AS TEXT),
                    c.param5_code, c.param5_value, c.param5_uom_auth_name, CAST(c.param5_uom_code AS TEXT),
                    c.param6_code, c.param6_value, c.param6_uom_auth_name, CAST(c.param6_uom_code AS TEXT),
                    c.param7_code, c.param7_value, c.param7_uom_auth_name, CAST(c.param7_uom_code AS TEXT)
             FROM projected_crs p
             JOIN conversion c ON p.conversion_auth_name = c.auth_name AND p.conversion_code = c.code
             WHERE p.auth_name = ?1 AND CAST(p.code AS TEXT) = ?2 AND p.deprecated = 0",
            params![auth, code_s],
            |row| {
                type RawParamRow = (Option<i64>, Option<f64>, Option<String>, Option<String>);
                let mut plist: Vec<RawParamRow> = Vec::with_capacity(7);
                for i in 0..7 {
                    let b = 6 + i * 4;
                    plist.push((row.get(b)?, row.get(b + 1)?, row.get(b + 2)?, row.get(b + 3)?));
                }
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, i64>(5)?,
                    plist,
                ))
            },
        )
        .ok()?;

    let base_crs = query_geodetic_crs(conn, &base_auth, &base_code)?;
    let axes = query_axes(conn, &cs_auth, &cs_code);
    if axes.len() < 2 {
        return None;
    }
    let axis_order = match (axes[0].0.as_str(), axes[1].0.as_str()) {
        ("east", "north") => AxisOrder::EastingNorthing,
        ("north", "east") => AxisOrder::NorthingEasting,
        _ => match (axes[0].1.as_str(), axes[1].1.as_str()) {
            ("x" | "e", "y" | "n") => AxisOrder::EastingNorthing,
            ("y" | "n", "x" | "e") => AxisOrder::NorthingEasting,
            _ => return None,
        },
    };
    let (_, to_meter) = query_uom(conn, &axes[0].2, &axes[0].3)?;

    let mut pmap: Vec<(i64, f64)> = Vec::new();
    for (p_code, p_val, u_auth, u_code) in raw_params {
        let (Some(pc), Some(mut pv)) = (p_code, p_val) else {
            continue;
        };
        if let (Some(ua), Some(uc)) = (u_auth, u_code) {
            if ua == "EPSG" && uc == "9110" {
                pv = dms_9110_to_deg(pv);
            } else if let Some((ut, conv)) = query_uom(conn, &ua, &uc) {
                match ut.as_str() {
                    "angle" => pv = pv * conv / DEG_TO_RAD,
                    "length" | "scale" => pv *= conv,
                    _ => {}
                }
            }
        }
        pmap.push((pc, pv));
    }
    let get = |id: i64| -> Option<f64> { pmap.iter().find(|(k, _)| *k == id).map(|(_, v)| *v) };

    let spec = if auth.eq_ignore_ascii_case("EPSG") && (32601..=32660).contains(&code) {
        ProjectionSpec::Utm {
            zone: (code - 32600) as u8,
            south: false,
            to_meter,
        }
    } else if auth.eq_ignore_ascii_case("EPSG") && (32701..=32760).contains(&code) {
        ProjectionSpec::Utm {
            zone: (code - 32700) as u8,
            south: true,
            to_meter,
        }
    } else {
        match method_code {
            9807 => ProjectionSpec::TransverseMercator {
                lon_0_deg: get(8802).unwrap_or(0.0),
                lat_0_deg: get(8801).unwrap_or(0.0),
                k_0: get(8805).unwrap_or(1.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            9801 => ProjectionSpec::LambertConformalConic1Sp {
                lon_0_deg: get(8802).unwrap_or(0.0),
                lat_0_deg: get(8801).unwrap_or(0.0),
                k_0: get(8805).unwrap_or(1.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            9802 => {
                let lat_0_deg = get(8821).unwrap_or(0.0);
                let lat_1_deg = get(8823).unwrap_or(lat_0_deg);
                ProjectionSpec::LambertConformalConic2Sp {
                    lon_0_deg: get(8822).unwrap_or(0.0),
                    lat_0_deg,
                    lat_1_deg,
                    lat_2_deg: get(8824).unwrap_or(lat_1_deg),
                    x_0: get(8826).unwrap_or(0.0),
                    y_0: get(8827).unwrap_or(0.0),
                    to_meter,
                }
            }
            9804 => ProjectionSpec::Mercator1Sp {
                lon_0_deg: get(8802).unwrap_or(0.0),
                k_0: get(8805).unwrap_or(1.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            9805 => ProjectionSpec::Mercator2Sp {
                lon_0_deg: get(8802).unwrap_or(0.0),
                lat_ts_deg: get(8823).unwrap_or(0.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            1024 => ProjectionSpec::WebMercator {
                lon_0_deg: get(8802).unwrap_or(0.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            9820 => ProjectionSpec::LambertAzimuthalEqualArea {
                lon_0_deg: get(8802).unwrap_or(0.0),
                lat_0_deg: get(8801).unwrap_or(0.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            9810 => ProjectionSpec::Stereographic {
                lon_0_deg: get(8802).unwrap_or(0.0),
                lat_0_deg: get(8801).unwrap_or(0.0),
                lat_ts_deg: None,
                k_0: get(8805).unwrap_or(1.0),
                x_0: get(8806).unwrap_or(0.0),
                y_0: get(8807).unwrap_or(0.0),
                to_meter,
            },
            9829 => {
                let lat_ts = get(8832).unwrap_or(90.0);
                ProjectionSpec::Stereographic {
                    lon_0_deg: get(8833).unwrap_or(0.0),
                    lat_0_deg: if lat_ts >= 0.0 { 90.0 } else { -90.0 },
                    lat_ts_deg: Some(lat_ts),
                    k_0: 1.0,
                    x_0: get(8806).unwrap_or(0.0),
                    y_0: get(8807).unwrap_or(0.0),
                    to_meter,
                }
            }
            9822 => {
                let lat_1_deg = get(8823).unwrap_or(0.0);
                ProjectionSpec::AlbersEqualArea {
                    lon_0_deg: get(8822).unwrap_or(0.0),
                    lat_0_deg: get(8821).unwrap_or(0.0),
                    lat_1_deg,
                    lat_2_deg: get(8824).unwrap_or(lat_1_deg),
                    x_0: get(8826).unwrap_or(0.0),
                    y_0: get(8827).unwrap_or(0.0),
                    to_meter,
                }
            }
            _ => return None,
        }
    };

    let ellipsoid = base_crs.ellipsoid();
    let pm_deg = base_crs.pm_deg();
    let projection = spec.build_operation(ellipsoid).ok()?;
    let area_of_use = query_area(conn, "projected_crs", auth, &code_s);

    Some(Crs {
        code: Some(AuthorityCode::new(auth, code_s)),
        name: Some(name),
        datum_name: base_crs.datum_name,
        ellipsoid_name: base_crs.ellipsoid_name,
        pm_name: base_crs.pm_name,
        base_crs_code: base_crs.code,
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

fn query_helmert_dir(
    conn: &Connection,
    src_auth: &str,
    src_code: &str,
    dst_auth: &str,
    dst_code: &str,
    dir: Direction,
) -> Vec<(DatumTransform, Direction)> {
    let Ok(mut stmt) = conn.prepare(
        "SELECT auth_name, CAST(code AS TEXT), name, CAST(method_code AS INTEGER),
                source_crs_auth_name, CAST(source_crs_code AS TEXT),
                target_crs_auth_name, CAST(target_crs_code AS TEXT),
                accuracy,
                tx, ty, tz, translation_uom_auth_name, CAST(translation_uom_code AS TEXT),
                rx, ry, rz, rotation_uom_auth_name, CAST(rotation_uom_code AS TEXT),
                scale_difference, scale_difference_uom_auth_name, CAST(scale_difference_uom_code AS TEXT),
                rate_tx, rate_ty, rate_tz, CAST(rate_translation_uom_code AS INTEGER),
                rate_rx, rate_ry, rate_rz, CAST(rate_rotation_uom_code AS INTEGER),
                rate_scale_difference, CAST(rate_scale_difference_uom_code AS INTEGER),
                epoch
         FROM helmert_transformation_table
         WHERE deprecated = 0
           AND source_crs_auth_name = ?1 AND CAST(source_crs_code AS TEXT) = ?2
           AND target_crs_auth_name = ?3 AND CAST(target_crs_code AS TEXT) = ?4
           AND CAST(method_code AS INTEGER) IN (9603, 1031, 1035, 9606, 1033, 1037, 9607, 1032, 1038, 1053, 1056, 1054, 1057)",
    ) else {
        return Vec::new();
    };

    let Ok(rows) = stmt.query_map(params![src_auth, src_code, dst_auth, dst_code], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, i64>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
            row.get::<_, String>(6)?,
            row.get::<_, String>(7)?,
            row.get::<_, Option<f64>>(8)?,
            [
                row.get::<_, Option<f64>>(9)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(10)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(11)?.unwrap_or(0.0),
            ],
            (
                row.get::<_, Option<String>>(12)?,
                row.get::<_, Option<String>>(13)?,
            ),
            [
                row.get::<_, Option<f64>>(14)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(15)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(16)?.unwrap_or(0.0),
            ],
            (
                row.get::<_, Option<String>>(17)?,
                row.get::<_, Option<String>>(18)?,
            ),
            row.get::<_, Option<f64>>(19)?.unwrap_or(0.0),
            (
                row.get::<_, Option<String>>(20)?,
                row.get::<_, Option<String>>(21)?,
            ),
            [
                row.get::<_, Option<f64>>(22)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(23)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(24)?.unwrap_or(0.0),
            ],
            row.get::<_, Option<i64>>(25)?,
            [
                row.get::<_, Option<f64>>(26)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(27)?.unwrap_or(0.0),
                row.get::<_, Option<f64>>(28)?.unwrap_or(0.0),
            ],
            row.get::<_, Option<i64>>(29)?,
            row.get::<_, Option<f64>>(30)?.unwrap_or(0.0),
            row.get::<_, Option<i64>>(31)?,
            row.get::<_, Option<f64>>(32)?.unwrap_or(0.0),
        ))
    }) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for item in rows.flatten() {
        let (
            auth,
            code,
            name,
            m_code,
            s_auth,
            s_code,
            t_auth,
            t_code,
            accuracy_m,
            tr_raw,
            (tu_a, tu_c),
            rot_raw,
            (ru_a, ru_c),
            ds_raw,
            (su_a, su_c),
            rtr_raw,
            rtu_c,
            rrot_raw,
            rru_c,
            rds_raw,
            rsu_c,
            t_epoch,
        ) = item;

        let t_conv = match (tu_a, tu_c) {
            (Some(a), Some(c)) => query_uom(conn, &a, &c).map_or(1.0, |(_, f)| f),
            _ => 1.0,
        };
        let r_conv = match (ru_a, ru_c) {
            (Some(a), Some(c)) => query_uom(conn, &a, &c).map_or(1.0, |(_, f)| f / ARCSEC_TO_RAD),
            _ => 1.0,
        };
        let s_conv = match (su_a, su_c) {
            (Some(a), Some(c)) => query_uom(conn, &a, &c).map_or(1.0, |(_, f)| f / 1e-6),
            _ => 1.0,
        };
        let rt_factor = match rtu_c {
            Some(1027) => 0.001,
            Some(1034) => 0.01,
            _ => 1.0,
        };
        let rr_factor = match rru_c {
            Some(1032) => 0.001,
            _ => 1.0,
        };
        let rs_factor = match rsu_c {
            Some(1030) => 0.001,
            _ => 1.0,
        };
        let conv = if matches!(m_code, 9607 | 1032 | 1038 | 1054 | 1057) {
            HelmertConvention::CoordinateFrame
        } else {
            HelmertConvention::PositionVector
        };
        let helmert = Helmert::new(
            [tr_raw[0] * t_conv, tr_raw[1] * t_conv, tr_raw[2] * t_conv],
            [
                rot_raw[0] * r_conv,
                rot_raw[1] * r_conv,
                rot_raw[2] * r_conv,
            ],
            ds_raw * s_conv,
            [
                rtr_raw[0] * rt_factor,
                rtr_raw[1] * rt_factor,
                rtr_raw[2] * rt_factor,
            ],
            [
                rrot_raw[0] * rr_factor,
                rrot_raw[1] * rr_factor,
                rrot_raw[2] * rr_factor,
            ],
            rds_raw * rs_factor,
            t_epoch,
            conv,
            false,
        );
        let area_of_use =
            query_area(conn, "helmert_transformation", &auth, &code).unwrap_or_else(Area::world);
        out.push((
            DatumTransform {
                code: Some(AuthorityCode::new(auth, code)),
                name,
                source_crs: AuthorityCode::new(s_auth, s_code),
                target_crs: AuthorityCode::new(t_auth, t_code),
                helmert,
                area_of_use,
                accuracy_m,
            },
            dir,
        ));
    }
    out
}

impl Catalog for ProjDbCatalog {
    fn lookup_crs(&self, authority: &str, code: u32) -> Option<Crs> {
        let conn = self.conn.lock().ok()?;
        let auth = authority.to_ascii_uppercase();
        let code_s = format!("{code}");
        query_geodetic_crs(&conn, &auth, &code_s)
            .or_else(|| query_projected_crs(&conn, &auth, code))
    }

    fn lookup_datum_transforms(
        &self,
        source_geog: (&str, u32),
        target_geog: (&str, u32),
    ) -> Vec<(DatumTransform, Direction)> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let sa = source_geog.0.to_ascii_uppercase();
        let sc = format!("{}", source_geog.1);
        let ta = target_geog.0.to_ascii_uppercase();
        let tc = format!("{}", target_geog.1);
        let mut out = query_helmert_dir(&conn, &sa, &sc, &ta, &tc, Direction::Forward);
        out.extend(query_helmert_dir(
            &conn,
            &ta,
            &tc,
            &sa,
            &sc,
            Direction::Inverse,
        ));
        out
    }

    fn lookup_datum_siblings(&self, authority: &str, code: u32) -> Vec<(String, u32)> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let auth = authority.to_ascii_uppercase();
        let code_s = format!("{code}");
        let mut out = Vec::new();

        // 1. Same-datum geodetic siblings (geog2D / geog3D / geocentric).
        if let Ok((d_auth, d_code)) = conn.query_row(
            "SELECT datum_auth_name, CAST(datum_code AS TEXT)
             FROM geodetic_crs
             WHERE auth_name = ?1 AND CAST(code AS TEXT) = ?2",
            params![auth, code_s],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
        ) && let Ok(mut stmt) = conn.prepare(
            "SELECT auth_name, CAST(code AS TEXT)
             FROM geodetic_crs
             WHERE deprecated = 0 AND datum_auth_name = ?1 AND CAST(datum_code AS TEXT) = ?2",
        ) && let Ok(rows) = stmt.query_map(params![d_auth, d_code], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        }) {
            for (sa, sc_s) in rows.flatten() {
                if let Ok(sc) = sc_s.parse::<u32>()
                    && !(sa.eq_ignore_ascii_case(&auth) && sc == code)
                {
                    out.push((sa, sc));
                }
            }
        }

        // 2. Longitude rotation (EPSG:9601) prime-meridian links.
        if let Ok(mut stmt) = conn.prepare(
            "SELECT DISTINCT target_crs_auth_name, CAST(target_crs_code AS TEXT)
             FROM other_transformation
             WHERE deprecated = 0 AND method_code = 9601
               AND source_crs_auth_name = ?1 AND CAST(source_crs_code AS TEXT) = ?2
             UNION
             SELECT DISTINCT source_crs_auth_name, CAST(source_crs_code AS TEXT)
             FROM other_transformation
             WHERE deprecated = 0 AND method_code = 9601
               AND target_crs_auth_name = ?1 AND CAST(target_crs_code AS TEXT) = ?2",
        ) && let Ok(rows) = stmt.query_map(params![auth, code_s], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        }) {
            for (sa, sc_s) in rows.flatten() {
                if let Ok(sc) = sc_s.parse::<u32>()
                    && !(sa.eq_ignore_ascii_case(&auth) && sc == code)
                    && !out
                        .iter()
                        .any(|(ea, ec)| ea.eq_ignore_ascii_case(&sa) && *ec == sc)
                {
                    out.push((sa, sc));
                }
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Transformer;

    #[test]
    fn proj_db_sqlite_fixture_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("pyxis_proj_fixture_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "
                CREATE TABLE metadata (key TEXT, value TEXT);
                INSERT INTO metadata VALUES ('PROJ.VERSION', '9.9.1');
                CREATE TABLE unit_of_measure (auth_name TEXT, code TEXT, type TEXT, conv_factor REAL);
                INSERT INTO unit_of_measure VALUES ('EPSG', '9001', 'length', 1.0);
                INSERT INTO unit_of_measure VALUES ('EPSG', '9102', 'angle', 0.017453292519943295);
                INSERT INTO unit_of_measure VALUES ('EPSG', '9105', 'angle', 0.015707963267948967);
                INSERT INTO unit_of_measure VALUES ('EPSG', '9104', 'angle', 4.84813681109536e-6);
                INSERT INTO unit_of_measure VALUES ('EPSG', '9201', 'scale', 1.0);
                CREATE TABLE ellipsoid (auth_name TEXT, code TEXT, name TEXT, semi_major_axis REAL, uom_auth_name TEXT, uom_code TEXT, inv_flattening REAL, semi_minor_axis REAL);
                INSERT INTO ellipsoid VALUES ('EPSG', '7030', 'WGS 84', 6378137.0, 'EPSG', '9001', 298.257223563, NULL);
                INSERT INTO ellipsoid VALUES ('EPSG', '7011', 'Clarke 1880 (IGN)', 6378249.2, 'EPSG', '9001', 293.4660212936269, NULL);
                CREATE TABLE prime_meridian (auth_name TEXT, code TEXT, name TEXT, longitude REAL, uom_auth_name TEXT, uom_code TEXT);
                INSERT INTO prime_meridian VALUES ('EPSG', '8901', 'Greenwich', 0.0, 'EPSG', '9102');
                INSERT INTO prime_meridian VALUES ('EPSG', '8903', 'Paris', 2.5969213, 'EPSG', '9105');
                CREATE TABLE geodetic_datum (auth_name TEXT, code TEXT, name TEXT, ellipsoid_auth_name TEXT, ellipsoid_code TEXT, prime_meridian_auth_name TEXT, prime_meridian_code TEXT);
                INSERT INTO geodetic_datum VALUES ('EPSG', '6326', 'WGS 84', 'EPSG', '7030', 'EPSG', '8901');
                INSERT INTO geodetic_datum VALUES ('EPSG', '6275', 'NTF', 'EPSG', '7011', 'EPSG', '8901');
                INSERT INTO geodetic_datum VALUES ('EPSG', '6807', 'NTF (Paris)', 'EPSG', '7011', 'EPSG', '8903');
                CREATE TABLE axis (coordinate_system_auth_name TEXT, coordinate_system_code TEXT, coordinate_system_order INTEGER, orientation TEXT, abbrev TEXT, uom_auth_name TEXT, uom_code TEXT);
                INSERT INTO axis VALUES ('EPSG', '6422', 1, 'north', 'Lat', 'EPSG', '9102');
                INSERT INTO axis VALUES ('EPSG', '6422', 2, 'east', 'Lon', 'EPSG', '9102');
                INSERT INTO axis VALUES ('EPSG', '6423', 1, 'north', 'Lat', 'EPSG', '9105');
                INSERT INTO axis VALUES ('EPSG', '6423', 2, 'east', 'Lon', 'EPSG', '9105');
                INSERT INTO axis VALUES ('EPSG', '4400', 1, 'east', 'E', 'EPSG', '9001');
                INSERT INTO axis VALUES ('EPSG', '4400', 2, 'north', 'N', 'EPSG', '9001');
                CREATE TABLE extent (auth_name TEXT, code TEXT, west_lon REAL, south_lat REAL, east_lon REAL, north_lat REAL, deprecated INTEGER);
                INSERT INTO extent VALUES ('EPSG', '1262', -180.0, -90.0, 180.0, 90.0, 0);
                CREATE TABLE usage (object_table_name TEXT, object_auth_name TEXT, object_code TEXT, extent_auth_name TEXT, extent_code TEXT);
                INSERT INTO usage VALUES ('geodetic_crs', 'EPSG', '4326', 'EPSG', '1262');
                INSERT INTO usage VALUES ('helmert_transformation', 'EPSG', '1193', 'EPSG', '1262');
                CREATE TABLE geodetic_crs (auth_name TEXT, code TEXT, name TEXT, type TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, datum_auth_name TEXT, datum_code TEXT, deprecated INTEGER);
                INSERT INTO geodetic_crs VALUES ('EPSG', '4326', 'WGS 84', 'geographic 2D', 'EPSG', '6422', 'EPSG', '6326', 0);
                INSERT INTO geodetic_crs VALUES ('EPSG', '4275', 'NTF', 'geographic 2D', 'EPSG', '6422', 'EPSG', '6275', 0);
                INSERT INTO geodetic_crs VALUES ('EPSG', '4807', 'NTF (Paris)', 'geographic 2D', 'EPSG', '6423', 'EPSG', '6807', 0);
                -- Non-numeric sibling code must not coerce to 0!
                INSERT INTO geodetic_crs VALUES ('IGNF', 'NTFP', 'NTF Paris', 'geographic 2D', 'EPSG', '6423', 'EPSG', '6807', 0);
                INSERT INTO geodetic_crs VALUES ('IGNF', 'WGS84G', 'WGS 84', 'geographic 2D', 'EPSG', '6422', 'EPSG', '6326', 0);
                CREATE TABLE conversion (auth_name TEXT, code TEXT, method_code TEXT,
                    param1_code INTEGER, param1_value REAL, param1_uom_auth_name TEXT, param1_uom_code TEXT,
                    param2_code INTEGER, param2_value REAL, param2_uom_auth_name TEXT, param2_uom_code TEXT,
                    param3_code INTEGER, param3_value REAL, param3_uom_auth_name TEXT, param3_uom_code TEXT,
                    param4_code INTEGER, param4_value REAL, param4_uom_auth_name TEXT, param4_uom_code TEXT,
                    param5_code INTEGER, param5_value REAL, param5_uom_auth_name TEXT, param5_uom_code TEXT,
                    param6_code INTEGER, param6_value REAL, param6_uom_auth_name TEXT, param6_uom_code TEXT,
                    param7_code INTEGER, param7_value REAL, param7_uom_auth_name TEXT, param7_uom_code TEXT);
                INSERT INTO conversion VALUES ('EPSG', '16032', '9807',
                    8801, 0.0, 'EPSG', '9102',
                    8802, 9.0, 'EPSG', '9102',
                    8805, 0.9996, 'EPSG', '9201',
                    8806, 500000.0, 'EPSG', '9001',
                    8807, 0.0, 'EPSG', '9001',
                    NULL, NULL, NULL, NULL,
                    NULL, NULL, NULL, NULL);
                CREATE TABLE projected_crs (auth_name TEXT, code TEXT, name TEXT, coordinate_system_auth_name TEXT, coordinate_system_code TEXT, geodetic_crs_auth_name TEXT, geodetic_crs_code TEXT, conversion_auth_name TEXT, conversion_code TEXT, deprecated INTEGER);
                INSERT INTO projected_crs VALUES ('EPSG', '32632', 'WGS 84 / UTM zone 32N', 'EPSG', '4400', 'EPSG', '4326', 'EPSG', '16032', 0);
                CREATE TABLE other_transformation (auth_name TEXT, code TEXT, method_code INTEGER, source_crs_auth_name TEXT, source_crs_code TEXT, target_crs_auth_name TEXT, target_crs_code TEXT, deprecated INTEGER);
                INSERT INTO other_transformation VALUES ('EPSG', '1467', 9601, 'EPSG', '4807', 'EPSG', '4275', 0);
                CREATE TABLE helmert_transformation_table (
                    auth_name TEXT, code TEXT, name TEXT, method_code INTEGER,
                    source_crs_auth_name TEXT, source_crs_code TEXT,
                    target_crs_auth_name TEXT, target_crs_code TEXT,
                    accuracy REAL,
                    tx REAL, ty REAL, tz REAL, translation_uom_auth_name TEXT, translation_uom_code TEXT,
                    rx REAL, ry REAL, rz REAL, rotation_uom_auth_name TEXT, rotation_uom_code TEXT,
                    scale_difference REAL, scale_difference_uom_auth_name TEXT, scale_difference_uom_code TEXT,
                    rate_tx REAL, rate_ty REAL, rate_tz REAL, rate_translation_uom_code INTEGER,
                    rate_rx REAL, rate_ry REAL, rate_rz REAL, rate_rotation_uom_code INTEGER,
                    rate_scale_difference REAL, rate_scale_difference_uom_code INTEGER,
                    epoch REAL, deprecated INTEGER);
                INSERT INTO helmert_transformation_table VALUES (
                    'EPSG', '1193', 'NTF to WGS 84 (1)', 9603,
                    'EPSG', '4275', 'EPSG', '4326', 2.0,
                    -168.0, -60.0, 320.0, 'EPSG', '9001',
                    NULL, NULL, NULL, NULL, NULL,
                    NULL, NULL, NULL,
                    NULL, NULL, NULL, NULL,
                    NULL, NULL, NULL, NULL,
                    NULL, NULL, NULL, 0);
                ",
            )
            .unwrap();
        }

        let db = ProjDbCatalog::open(&path).unwrap();
        assert_eq!(db.proj_version().as_deref(), Some("9.9.1"));
        assert_eq!(
            db.lookup_crs("EPSG", 4326).unwrap().ellipsoid_name(),
            Some("WGS 84")
        );
        assert!(db.lookup_crs("EPSG", 32632).is_some());
        assert_eq!(
            db.lookup_datum_siblings("EPSG", 4807),
            alloc::vec![(String::from("EPSG"), 4275)]
        );
        assert!(db.lookup_datum_siblings("EPSG", 4326).is_empty());

        let t = Transformer::with_catalog("EPSG:4807", "EPSG:4326", &db)
            .unwrap()
            .always_xy(true)
            .unwrap();
        let (lon, lat) = t.transform((0.0_f64, 54.0)).unwrap();
        assert!((lon - 2.336_509_249).abs() < 1e-6);
        assert!((lat - 48.599_932_239).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }
}
