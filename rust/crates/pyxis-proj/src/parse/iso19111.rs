//! Shared ISO-19111 projection method and parameter mapping helpers for
//! WKT1, WKT2, and PROJJSON.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::PyxisProjError;
use crate::crs::ProjectionSpec;

/// Normalized ISO-19111 operation parameter (values already converted to
/// degrees for angles, meters for lengths, and unitless for scales).
#[derive(Debug, Clone)]
pub(crate) struct IsoParam {
    pub name: String,
    pub epsg_code: Option<u32>,
    pub value: f64,
}

/// Normalizes an ISO-19111 / WKT method or parameter name to lowercase ASCII
/// alphanumeric characters for resilient matching.
pub(crate) fn normalize_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn find_param(params: &[IsoParam], epsg_codes: &[u32], names: &[&str]) -> Option<f64> {
    for &code in epsg_codes {
        if let Some(p) = params.iter().find(|p| p.epsg_code == Some(code)) {
            return Some(p.value);
        }
    }
    for &name in names {
        let needle = normalize_key(name);
        if let Some(p) = params.iter().find(|p| normalize_key(&p.name) == needle) {
            return Some(p.value);
        }
    }
    None
}

/// Builds a [`ProjectionSpec`] from a WKT/PROJJSON conversion method and
/// normalized parameter list.
pub(crate) fn build_projection_spec(
    method_name: &str,
    method_epsg: Option<u32>,
    params: &[IsoParam],
    to_meter: f64,
) -> Result<ProjectionSpec, PyxisProjError> {
    let norm = normalize_key(method_name);

    let lon_0 = || {
        find_param(
            params,
            &[8802, 8822, 8833],
            &[
                "central_meridian",
                "longitude_of_natural_origin",
                "longitude_of_false_origin",
                "longitude_of_origin",
                "longitude_of_center",
            ],
        )
        .unwrap_or(0.0)
    };
    let lat_0 = || {
        find_param(
            params,
            &[8801, 8821],
            &[
                "latitude_of_origin",
                "latitude_of_natural_origin",
                "latitude_of_false_origin",
                "latitude_of_center",
            ],
        )
        .unwrap_or(0.0)
    };
    let k_0 = || {
        find_param(
            params,
            &[8805],
            &["scale_factor", "scale_factor_at_natural_origin"],
        )
        .unwrap_or(1.0)
    };
    let x_0 = || {
        find_param(
            params,
            &[8806, 8826],
            &["false_easting", "easting_at_false_origin"],
        )
        .unwrap_or(0.0)
    };
    let y_0 = || {
        find_param(
            params,
            &[8807, 8827],
            &["false_northing", "northing_at_false_origin"],
        )
        .unwrap_or(0.0)
    };
    let lat_1 = || {
        find_param(
            params,
            &[8823],
            &["standard_parallel_1", "latitude_of_1st_standard_parallel"],
        )
    };
    let lat_2 = || {
        find_param(
            params,
            &[8824],
            &["standard_parallel_2", "latitude_of_2nd_standard_parallel"],
        )
    };

    if method_epsg == Some(9807) || norm == "transversemercator" {
        return Ok(ProjectionSpec::TransverseMercator {
            lon_0_deg: lon_0(),
            lat_0_deg: lat_0(),
            k_0: k_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9801)
        || norm == "lambertconformalconic1sp"
        || norm == "lambertconicconformal1sp"
    {
        return Ok(ProjectionSpec::LambertConformalConic1Sp {
            lon_0_deg: lon_0(),
            lat_0_deg: lat_0(),
            k_0: k_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9802)
        || norm == "lambertconformalconic2sp"
        || norm == "lambertconicconformal2sp"
        || norm == "lambertconformalconic"
    {
        let l1 = lat_1().unwrap_or_else(lat_0);
        let l2 = lat_2().unwrap_or(l1);
        return Ok(ProjectionSpec::LambertConformalConic2Sp {
            lon_0_deg: lon_0(),
            lat_0_deg: lat_0(),
            lat_1_deg: l1,
            lat_2_deg: l2,
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9804) || norm == "mercator1sp" || norm == "mercatorvarianta" {
        return Ok(ProjectionSpec::Mercator1Sp {
            lon_0_deg: lon_0(),
            k_0: k_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9805) || norm == "mercator2sp" || norm == "mercatorvariantb" {
        let lat_ts_deg = lat_1().unwrap_or(0.0);
        return Ok(ProjectionSpec::Mercator2Sp {
            lon_0_deg: lon_0(),
            lat_ts_deg,
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(1024)
        || norm == "mercatorauxiliarysphere"
        || norm == "popularvisualisationpseudomercator"
        || norm == "pseudomercator"
    {
        return Ok(ProjectionSpec::WebMercator {
            lon_0_deg: lon_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9820) || norm == "lambertazimuthalequalarea" {
        return Ok(ProjectionSpec::LambertAzimuthalEqualArea {
            lon_0_deg: lon_0(),
            lat_0_deg: lat_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9829) || norm == "polarstereographicvariantb" {
        let lat_ts = find_param(
            params,
            &[8832],
            &["standard_parallel_1", "latitude_of_standard_parallel"],
        )
        .unwrap_or(90.0);
        let lat_0_deg = if lat_ts >= 0.0 { 90.0 } else { -90.0 };
        return Ok(ProjectionSpec::Stereographic {
            lon_0_deg: lon_0(),
            lat_0_deg,
            lat_ts_deg: Some(lat_ts),
            k_0: 1.0,
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9810)
        || norm == "polarstereographic"
        || norm == "polarstereographicvarianta"
    {
        let has_scale = find_param(
            params,
            &[8805],
            &["scale_factor", "scale_factor_at_natural_origin"],
        )
        .is_some();
        let l0 = lat_0();
        if method_epsg.is_none() && !has_scale && lat_1().is_none() && l0.abs() < 89.999 {
            return Ok(ProjectionSpec::Stereographic {
                lon_0_deg: lon_0(),
                lat_0_deg: if l0 >= 0.0 { 90.0 } else { -90.0 },
                lat_ts_deg: Some(l0),
                k_0: 1.0,
                x_0: x_0(),
                y_0: y_0(),
                to_meter,
            });
        }
        return Ok(ProjectionSpec::Stereographic {
            lon_0_deg: lon_0(),
            lat_0_deg: l0,
            lat_ts_deg: lat_1(),
            k_0: k_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if norm == "stereographic" {
        return Ok(ProjectionSpec::Stereographic {
            lon_0_deg: lon_0(),
            lat_0_deg: lat_0(),
            lat_ts_deg: lat_1(),
            k_0: k_0(),
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }
    if method_epsg == Some(9822) || norm == "albersconicequalarea" || norm == "albersequalarea" {
        let l1 = lat_1().unwrap_or(0.0);
        let l2 = lat_2().unwrap_or(l1);
        return Ok(ProjectionSpec::AlbersEqualArea {
            lon_0_deg: lon_0(),
            lat_0_deg: lat_0(),
            lat_1_deg: l1,
            lat_2_deg: l2,
            x_0: x_0(),
            y_0: y_0(),
            to_meter,
        });
    }

    Err(PyxisProjError::UnknownOperation {
        id: if let Some(code) = method_epsg {
            format!("{method_name} (EPSG:{code})")
        } else {
            method_name.to_string()
        },
    })
}

/// Parameter unit kind for ISO-19111 serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamKind {
    AngleDeg,
    LengthMeter,
    Scale,
}

/// Serialized ISO-19111 projection metadata (WKT1 name, WKT2/PROJJSON method name,
/// optional EPSG method code, and parameter list).
pub(crate) struct SerializedMethod {
    pub wkt1_name: &'static str,
    pub iso_name: &'static str,
    pub epsg_code: Option<u32>,
    pub params: Vec<(&'static str, &'static str, Option<u32>, f64, ParamKind)>,
}

/// Extracts WKT1, WKT2, and PROJJSON method + parameter descriptors from
/// [`ProjectionSpec`].
pub(crate) fn serialize_projection_spec(spec: &ProjectionSpec) -> SerializedMethod {
    match *spec {
        ProjectionSpec::TransverseMercator {
            lon_0_deg,
            lat_0_deg,
            k_0,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Transverse_Mercator",
            iso_name: "Transverse Mercator",
            epsg_code: Some(9807),
            params: vec![
                (
                    "latitude_of_origin",
                    "Latitude of natural origin",
                    Some(8801),
                    lat_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "central_meridian",
                    "Longitude of natural origin",
                    Some(8802),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "scale_factor",
                    "Scale factor at natural origin",
                    Some(8805),
                    k_0,
                    ParamKind::Scale,
                ),
                (
                    "false_easting",
                    "False easting",
                    Some(8806),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "False northing",
                    Some(8807),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::Utm { zone, south, .. } => {
            let lon_0_deg = f64::from(zone) * 6.0 - 183.0;
            let y_0 = if south { 10_000_000.0 } else { 0.0 };
            SerializedMethod {
                wkt1_name: "Transverse_Mercator",
                iso_name: "Transverse Mercator",
                epsg_code: Some(9807),
                params: vec![
                    (
                        "latitude_of_origin",
                        "Latitude of natural origin",
                        Some(8801),
                        0.0,
                        ParamKind::AngleDeg,
                    ),
                    (
                        "central_meridian",
                        "Longitude of natural origin",
                        Some(8802),
                        lon_0_deg,
                        ParamKind::AngleDeg,
                    ),
                    (
                        "scale_factor",
                        "Scale factor at natural origin",
                        Some(8805),
                        0.9996,
                        ParamKind::Scale,
                    ),
                    (
                        "false_easting",
                        "False easting",
                        Some(8806),
                        500_000.0,
                        ParamKind::LengthMeter,
                    ),
                    (
                        "false_northing",
                        "False northing",
                        Some(8807),
                        y_0,
                        ParamKind::LengthMeter,
                    ),
                ],
            }
        }
        ProjectionSpec::LambertConformalConic1Sp {
            lon_0_deg,
            lat_0_deg,
            k_0,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Lambert_Conformal_Conic_1SP",
            iso_name: "Lambert Conic Conformal (1SP)",
            epsg_code: Some(9801),
            params: vec![
                (
                    "latitude_of_origin",
                    "Latitude of natural origin",
                    Some(8801),
                    lat_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "central_meridian",
                    "Longitude of natural origin",
                    Some(8802),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "scale_factor",
                    "Scale factor at natural origin",
                    Some(8805),
                    k_0,
                    ParamKind::Scale,
                ),
                (
                    "false_easting",
                    "False easting",
                    Some(8806),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "False northing",
                    Some(8807),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::LambertConformalConic2Sp {
            lon_0_deg,
            lat_0_deg,
            lat_1_deg,
            lat_2_deg,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Lambert_Conformal_Conic_2SP",
            iso_name: "Lambert Conic Conformal (2SP)",
            epsg_code: Some(9802),
            params: vec![
                (
                    "latitude_of_origin",
                    "Latitude of false origin",
                    Some(8821),
                    lat_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "central_meridian",
                    "Longitude of false origin",
                    Some(8822),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "standard_parallel_1",
                    "Latitude of 1st standard parallel",
                    Some(8823),
                    lat_1_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "standard_parallel_2",
                    "Latitude of 2nd standard parallel",
                    Some(8824),
                    lat_2_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "false_easting",
                    "Easting at false origin",
                    Some(8826),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "Northing at false origin",
                    Some(8827),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::Mercator1Sp {
            lon_0_deg,
            k_0,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Mercator_1SP",
            iso_name: "Mercator (variant A)",
            epsg_code: Some(9804),
            params: vec![
                (
                    "latitude_of_origin",
                    "Latitude of natural origin",
                    Some(8801),
                    0.0,
                    ParamKind::AngleDeg,
                ),
                (
                    "central_meridian",
                    "Longitude of natural origin",
                    Some(8802),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "scale_factor",
                    "Scale factor at natural origin",
                    Some(8805),
                    k_0,
                    ParamKind::Scale,
                ),
                (
                    "false_easting",
                    "False easting",
                    Some(8806),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "False northing",
                    Some(8807),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::Mercator2Sp {
            lon_0_deg,
            lat_ts_deg,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Mercator_2SP",
            iso_name: "Mercator (variant B)",
            epsg_code: Some(9805),
            params: vec![
                (
                    "standard_parallel_1",
                    "Latitude of 1st standard parallel",
                    Some(8823),
                    lat_ts_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "central_meridian",
                    "Longitude of natural origin",
                    Some(8802),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "false_easting",
                    "False easting",
                    Some(8806),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "False northing",
                    Some(8807),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::WebMercator {
            lon_0_deg,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Mercator_Auxiliary_Sphere",
            iso_name: "Popular Visualisation Pseudo Mercator",
            epsg_code: Some(1024),
            params: vec![
                (
                    "latitude_of_origin",
                    "Latitude of natural origin",
                    Some(8801),
                    0.0,
                    ParamKind::AngleDeg,
                ),
                (
                    "central_meridian",
                    "Longitude of natural origin",
                    Some(8802),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "false_easting",
                    "False easting",
                    Some(8806),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "False northing",
                    Some(8807),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::LambertAzimuthalEqualArea {
            lon_0_deg,
            lat_0_deg,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Lambert_Azimuthal_Equal_Area",
            iso_name: "Lambert Azimuthal Equal Area",
            epsg_code: Some(9820),
            params: vec![
                (
                    "latitude_of_center",
                    "Latitude of natural origin",
                    Some(8801),
                    lat_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "longitude_of_center",
                    "Longitude of natural origin",
                    Some(8802),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "false_easting",
                    "False easting",
                    Some(8806),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "False northing",
                    Some(8807),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
        ProjectionSpec::Stereographic {
            lon_0_deg,
            lat_0_deg,
            lat_ts_deg,
            k_0,
            x_0,
            y_0,
            ..
        } => {
            if let Some(ts) = lat_ts_deg {
                SerializedMethod {
                    wkt1_name: "Polar_Stereographic",
                    iso_name: "Polar Stereographic (variant B)",
                    epsg_code: Some(9829),
                    params: vec![
                        (
                            "standard_parallel_1",
                            "Latitude of standard parallel",
                            Some(8832),
                            ts,
                            ParamKind::AngleDeg,
                        ),
                        (
                            "central_meridian",
                            "Longitude of origin",
                            Some(8833),
                            lon_0_deg,
                            ParamKind::AngleDeg,
                        ),
                        (
                            "false_easting",
                            "False easting",
                            Some(8806),
                            x_0,
                            ParamKind::LengthMeter,
                        ),
                        (
                            "false_northing",
                            "False northing",
                            Some(8807),
                            y_0,
                            ParamKind::LengthMeter,
                        ),
                    ],
                }
            } else {
                SerializedMethod {
                    wkt1_name: "Polar_Stereographic",
                    iso_name: "Polar Stereographic (variant A)",
                    epsg_code: Some(9810),
                    params: vec![
                        (
                            "latitude_of_origin",
                            "Latitude of natural origin",
                            Some(8801),
                            lat_0_deg,
                            ParamKind::AngleDeg,
                        ),
                        (
                            "central_meridian",
                            "Longitude of natural origin",
                            Some(8802),
                            lon_0_deg,
                            ParamKind::AngleDeg,
                        ),
                        (
                            "scale_factor",
                            "Scale factor at natural origin",
                            Some(8805),
                            k_0,
                            ParamKind::Scale,
                        ),
                        (
                            "false_easting",
                            "False easting",
                            Some(8806),
                            x_0,
                            ParamKind::LengthMeter,
                        ),
                        (
                            "false_northing",
                            "False northing",
                            Some(8807),
                            y_0,
                            ParamKind::LengthMeter,
                        ),
                    ],
                }
            }
        }
        ProjectionSpec::AlbersEqualArea {
            lon_0_deg,
            lat_0_deg,
            lat_1_deg,
            lat_2_deg,
            x_0,
            y_0,
            ..
        } => SerializedMethod {
            wkt1_name: "Albers_Conic_Equal_Area",
            iso_name: "Albers Equal Area",
            epsg_code: Some(9822),
            params: vec![
                (
                    "latitude_of_center",
                    "Latitude of false origin",
                    Some(8821),
                    lat_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "longitude_of_center",
                    "Longitude of false origin",
                    Some(8822),
                    lon_0_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "standard_parallel_1",
                    "Latitude of 1st standard parallel",
                    Some(8823),
                    lat_1_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "standard_parallel_2",
                    "Latitude of 2nd standard parallel",
                    Some(8824),
                    lat_2_deg,
                    ParamKind::AngleDeg,
                ),
                (
                    "false_easting",
                    "Easting at false origin",
                    Some(8826),
                    x_0,
                    ParamKind::LengthMeter,
                ),
                (
                    "false_northing",
                    "Northing at false origin",
                    Some(8827),
                    y_0,
                    ParamKind::LengthMeter,
                ),
            ],
        },
    }
}
