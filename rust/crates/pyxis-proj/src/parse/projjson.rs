//! `#![no_std]` + `alloc` OGC PROJJSON parser and serializer.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::PyxisProjError;
use crate::crs::{Area, AuthorityCode, AxisOrder, Crs, CrsKind, DEG_TO_RAD};
use crate::parse::iso19111::{
    IsoParam, ParamKind, build_projection_spec, normalize_key, serialize_projection_spec,
};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
enum JsonCode {
    Int(u64),
    Str(String),
}

impl JsonCode {
    fn into_string(self) -> String {
        match self {
            Self::Int(n) => format!("{n}"),
            Self::Str(s) => s,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonId {
    authority: String,
    code: JsonCode,
}

impl From<JsonId> for AuthorityCode {
    fn from(v: JsonId) -> Self {
        Self::new(v.authority, v.code.into_string())
    }
}

impl From<&AuthorityCode> for JsonId {
    fn from(v: &AuthorityCode) -> Self {
        let code = if let Some(n) = v.code_u32() {
            JsonCode::Int(u64::from(n))
        } else {
            JsonCode::Str(v.code.clone())
        };
        Self {
            authority: v.authority.clone(),
            code,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
enum JsonUnit {
    Name(String),
    Obj {
        #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
        unit_type: Option<String>,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        conversion_factor: Option<f64>,
    },
}

impl JsonUnit {
    fn factor(&self) -> f64 {
        match self {
            Self::Name(s) => unit_name_factor(s),
            Self::Obj {
                name,
                conversion_factor,
                ..
            } => conversion_factor.unwrap_or_else(|| unit_name_factor(name)),
        }
    }
}

fn unit_name_factor(name: &str) -> f64 {
    match normalize_key(name).as_str() {
        "degree" | "deg" => DEG_TO_RAD,
        "grad" | "gon" => PI / 200.0,
        "arcsecond" | "arcsec" => PI / (180.0 * 3600.0),
        "radian" | "rad" | "metre" | "meter" | "m" | "unity" => 1.0,
        "ussurveyfoot" => 1200.0 / 3937.0,
        "foot" | "internationalfoot" => 0.3048,
        "kilometre" | "kilometer" | "km" => 1000.0,
        "partpermillion" | "partspermillion" | "ppm" => 1e-6,
        _ => 1.0,
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonEllipsoid {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    semi_major_axis: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    semi_minor_axis: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inverse_flattening: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    radius: Option<f64>,
}

impl JsonEllipsoid {
    fn to_ellipsoid(&self) -> Result<Ellipsoid<f64>, PyxisProjError> {
        if let Some(r) = self.radius {
            return Ok(Ellipsoid::sphere(r)?);
        }
        let a = self
            .semi_major_axis
            .ok_or_else(|| PyxisProjError::ParseProjJson {
                message: "ellipsoid missing semi_major_axis".into(),
            })?;
        if let Some(inv_f) = self.inverse_flattening {
            if inv_f == 0.0 || !inv_f.is_finite() {
                return Ok(Ellipsoid::sphere(a)?);
            }
            return Ok(Ellipsoid::from_semi_major_and_invf(a, inv_f)?);
        }
        if let Some(b) = self.semi_minor_axis {
            return Ok(Ellipsoid::from_semi_axis(a, b)?);
        }
        Ok(Ellipsoid::sphere(a)?)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonPrimeMeridian {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default)]
    longitude: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<JsonUnit>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonDatum {
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    datum_type: Option<String>,
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ellipsoid: Option<JsonEllipsoid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prime_meridian: Option<JsonPrimeMeridian>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonAxis {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    abbreviation: Option<String>,
    direction: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<JsonUnit>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonCoordinateSystem {
    subtype: String,
    axis: Vec<JsonAxis>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonMethod {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<JsonId>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonParameter {
    name: String,
    value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<JsonUnit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<JsonId>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonConversion {
    name: String,
    method: JsonMethod,
    #[serde(default)]
    parameters: Vec<JsonParameter>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonBBox {
    south_latitude: f64,
    west_longitude: f64,
    north_latitude: f64,
    east_longitude: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct JsonUsage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scope: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    area: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bbox: Option<JsonBBox>,
}

fn extract_area(
    bbox: Option<&JsonBBox>,
    usages: &[JsonUsage],
) -> Result<Option<Area>, PyxisProjError> {
    let b = bbox.or_else(|| usages.iter().find_map(|u| u.bbox.as_ref()));
    match b {
        Some(bb) => Ok(Some(Area::new(
            bb.west_longitude,
            bb.south_latitude,
            bb.east_longitude,
            bb.north_latitude,
        )?)),
        None => Ok(None),
    }
}

struct ParsedJsonDatum {
    name: Option<String>,
    ellipsoid: Ellipsoid<f64>,
    ellipsoid_name: Option<String>,
    pm_deg: f64,
    pm_name: Option<String>,
}

fn extract_datum(val: &Value) -> Result<ParsedJsonDatum, PyxisProjError> {
    if let Some(datum_val) = val.get("datum") {
        let d: JsonDatum = serde_json::from_value(datum_val.clone()).map_err(|e| {
            PyxisProjError::ParseProjJson {
                message: format!("invalid datum: {e}"),
            }
        })?;
        let ellps_obj = d
            .ellipsoid
            .as_ref()
            .ok_or_else(|| PyxisProjError::ParseProjJson {
                message: "datum missing ellipsoid".into(),
            })?;
        let ellps = ellps_obj.to_ellipsoid()?;
        let ellipsoid_name = Some(ellps_obj.name.clone());
        let (pm_name, pm_deg) = d.prime_meridian.map_or((None, 0.0), |p| {
            let factor = p.unit.map_or(DEG_TO_RAD, |u| u.factor());
            (p.name, p.longitude * factor / DEG_TO_RAD)
        });
        return Ok(ParsedJsonDatum {
            name: Some(d.name),
            ellipsoid: ellps,
            ellipsoid_name,
            pm_deg,
            pm_name,
        });
    }
    if let Some(ens) = val.get("datum_ensemble") {
        let name = ens
            .get("name")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let ellps_val = ens
            .get("ellipsoid")
            .ok_or_else(|| PyxisProjError::ParseProjJson {
                message: "datum_ensemble missing ellipsoid".into(),
            })?;
        let ellps: JsonEllipsoid = serde_json::from_value(ellps_val.clone()).map_err(|e| {
            PyxisProjError::ParseProjJson {
                message: format!("invalid ensemble ellipsoid: {e}"),
            }
        })?;
        let ellipsoid_name = Some(ellps.name.clone());
        return Ok(ParsedJsonDatum {
            name,
            ellipsoid: ellps.to_ellipsoid()?,
            ellipsoid_name,
            pm_deg: 0.0,
            pm_name: None,
        });
    }
    Err(PyxisProjError::ParseProjJson {
        message: "CRS missing datum or datum_ensemble".into(),
    })
}

fn parse_cs(val: &Value, is_geog: bool) -> Result<(AxisOrder, Option<f64>), PyxisProjError> {
    let Some(cs_val) = val.get("coordinate_system") else {
        return Ok((
            if is_geog {
                AxisOrder::LonLat
            } else {
                AxisOrder::EastingNorthing
            },
            None,
        ));
    };
    let cs: JsonCoordinateSystem =
        serde_json::from_value(cs_val.clone()).map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid coordinate_system: {e}"),
        })?;
    if cs.subtype.eq_ignore_ascii_case("Cartesian") && cs.axis.len() == 3 {
        return Ok((AxisOrder::GeocentricXyz, None));
    }
    let first = cs.axis.first();
    let unit = first.and_then(|a| a.unit.as_ref()).map(JsonUnit::factor);
    let dir = first
        .map(|a| a.direction.to_ascii_lowercase())
        .unwrap_or_default();
    let axis_order = if is_geog {
        if dir == "north" || dir == "south" {
            AxisOrder::LatLon
        } else {
            AxisOrder::LonLat
        }
    } else if dir == "north" || dir == "south" {
        AxisOrder::NorthingEasting
    } else {
        AxisOrder::EastingNorthing
    };
    Ok((axis_order, unit))
}

fn parse_json_value(val: &Value) -> Result<Crs, PyxisProjError> {
    let crs_type =
        val.get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| PyxisProjError::ParseProjJson {
                message: "PROJJSON object missing 'type' field".into(),
            })?;

    match crs_type {
        "GeographicCRS" | "GeodeticCRS" => parse_geog_json(val),
        "ProjectedCRS" => parse_proj_json(val),
        "BoundCRS" => parse_bound_json(val),
        "CompoundCRS" => {
            let horiz = val
                .get("components")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .ok_or_else(|| PyxisProjError::ParseProjJson {
                    message: "CompoundCRS missing components[0]".into(),
                })?;
            parse_json_value(horiz)
        }
        other => Err(PyxisProjError::ParseProjJson {
            message: format!("unsupported PROJJSON CRS type '{other}'"),
        }),
    }
}

fn parse_geog_json(val: &Value) -> Result<Crs, PyxisProjError> {
    let name = val
        .get("name")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let code = val
        .get("id")
        .cloned()
        .map(serde_json::from_value::<JsonId>)
        .transpose()
        .map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid id: {e}"),
        })?
        .map(AuthorityCode::from);
    let bbox = val
        .get("bbox")
        .cloned()
        .map(serde_json::from_value::<JsonBBox>)
        .transpose()
        .map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid bbox: {e}"),
        })?;
    let usages: Vec<JsonUsage> = val
        .get("usages")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid usages: {e}"),
        })?
        .unwrap_or_default();
    let area_of_use = extract_area(bbox.as_ref(), &usages)?;
    let datum = extract_datum(val)?;
    let (axis_order, unit) = parse_cs(val, true)?;

    if axis_order == AxisOrder::GeocentricXyz {
        return Ok(Crs {
            code,
            name,
            datum_name: datum.name,
            ellipsoid_name: datum.ellipsoid_name,
            pm_name: datum.pm_name,
            base_crs_code: None,
            area_of_use,
            kind: CrsKind::Geocentric {
                ellipsoid: datum.ellipsoid,
                towgs84: None,
            },
        });
    }

    Ok(Crs {
        code,
        name,
        datum_name: datum.name,
        ellipsoid_name: datum.ellipsoid_name,
        pm_name: datum.pm_name,
        base_crs_code: None,
        area_of_use,
        kind: CrsKind::Geographic {
            ellipsoid: datum.ellipsoid,
            pm_deg: datum.pm_deg,
            unit_to_rad: unit.unwrap_or(DEG_TO_RAD),
            towgs84: None,
            axis_order,
        },
    })
}

fn parse_proj_json(val: &Value) -> Result<Crs, PyxisProjError> {
    let name = val
        .get("name")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let code = val
        .get("id")
        .cloned()
        .map(serde_json::from_value::<JsonId>)
        .transpose()
        .map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid id: {e}"),
        })?
        .map(AuthorityCode::from);
    let bbox = val
        .get("bbox")
        .cloned()
        .map(serde_json::from_value::<JsonBBox>)
        .transpose()
        .map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid bbox: {e}"),
        })?;
    let usages: Vec<JsonUsage> = val
        .get("usages")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid usages: {e}"),
        })?
        .unwrap_or_default();
    let area_of_use = extract_area(bbox.as_ref(), &usages)?;

    let base_val = val
        .get("base_crs")
        .ok_or_else(|| PyxisProjError::ParseProjJson {
            message: "ProjectedCRS missing base_crs".into(),
        })?;
    let base_crs = parse_geog_json(base_val)?;

    let conv_val = val
        .get("conversion")
        .ok_or_else(|| PyxisProjError::ParseProjJson {
            message: "ProjectedCRS missing conversion".into(),
        })?;
    let conv: JsonConversion =
        serde_json::from_value(conv_val.clone()).map_err(|e| PyxisProjError::ParseProjJson {
            message: format!("invalid conversion: {e}"),
        })?;
    let method_epsg = conv
        .method
        .id
        .as_ref()
        .and_then(|id| AuthorityCode::from(id.clone()).code_u32());

    let (axis_order, cs_unit) = parse_cs(val, false)?;
    let to_meter = cs_unit.unwrap_or(1.0);

    let mut params = Vec::with_capacity(conv.parameters.len());
    for p in conv.parameters {
        let epsg_code =
            p.id.as_ref()
                .and_then(|id| AuthorityCode::from(id.clone()).code_u32());
        let norm = normalize_key(&p.name);
        let value = match p.unit.as_ref() {
            Some(u) => {
                let is_angle = matches!(
                    u,
                    JsonUnit::Obj {
                        unit_type: Some(t),
                        ..
                    } if t.eq_ignore_ascii_case("AngularUnit")
                ) || matches!(
                    u,
                    JsonUnit::Name(n) if matches!(
                        normalize_key(n).as_str(),
                        "degree" | "deg" | "grad" | "gon" | "radian" | "rad"
                    )
                );
                if is_angle {
                    p.value * u.factor() / DEG_TO_RAD
                } else {
                    p.value * u.factor()
                }
            }
            None if norm.contains("lat")
                || norm.contains("lon")
                || norm.contains("parallel")
                || norm.contains("meridian") =>
            {
                p.value
            }
            None => p.value,
        };
        params.push(IsoParam {
            name: p.name,
            epsg_code,
            value,
        });
    }

    let spec = build_projection_spec(&conv.method.name, method_epsg, &params, to_meter)?;
    let ellipsoid = base_crs.ellipsoid();
    let pm_deg = base_crs.pm_deg();
    let towgs84 = base_crs.towgs84();
    let projection = spec.build_operation(ellipsoid)?;

    Ok(Crs {
        code,
        name,
        datum_name: base_crs.datum_name,
        ellipsoid_name: base_crs.ellipsoid_name,
        pm_name: base_crs.pm_name,
        base_crs_code: base_crs.code,
        area_of_use,
        kind: CrsKind::Projected {
            ellipsoid,
            pm_deg,
            towgs84,
            projection,
            spec: Some(spec),
            axis_order,
        },
    })
}

fn parse_bound_json(val: &Value) -> Result<Crs, PyxisProjError> {
    let source = val
        .get("source_crs")
        .ok_or_else(|| PyxisProjError::ParseProjJson {
            message: "BoundCRS missing source_crs".into(),
        })?;
    let mut crs = parse_json_value(source)?;
    if let Some(tr) = val.get("transformation") {
        let method_epsg = tr
            .get("method")
            .and_then(|m| m.get("id"))
            .cloned()
            .and_then(|id| serde_json::from_value::<JsonId>(id).ok())
            .and_then(|id| AuthorityCode::from(id).code_u32());
        if let Some(params_val) = tr.get("parameters").and_then(Value::as_array) {
            let mut towgs = [0.0; 7];
            let mut any = false;
            for pv in params_val {
                if let Ok(p) = serde_json::from_value::<JsonParameter>(pv.clone()) {
                    let p_code =
                        p.id.as_ref()
                            .and_then(|id| AuthorityCode::from(id.clone()).code_u32());
                    let norm = normalize_key(&p.name);
                    let factor = p.unit.as_ref().map(JsonUnit::factor);
                    match (p_code, norm.as_str()) {
                        (Some(8605), _) | (_, "xaxistranslation") => {
                            towgs[0] = p.value * factor.unwrap_or(1.0);
                            any = true;
                        }
                        (Some(8606), _) | (_, "yaxistranslation") => {
                            towgs[1] = p.value * factor.unwrap_or(1.0);
                            any = true;
                        }
                        (Some(8607), _) | (_, "zaxistranslation") => {
                            towgs[2] = p.value * factor.unwrap_or(1.0);
                            any = true;
                        }
                        (Some(8608), _) | (_, "xaxisrotation") => {
                            let arcsec = p.value * factor.unwrap_or(PI / (180.0 * 3600.0))
                                / (PI / (180.0 * 3600.0));
                            towgs[3] = arcsec;
                            any = true;
                        }
                        (Some(8609), _) | (_, "yaxisrotation") => {
                            let arcsec = p.value * factor.unwrap_or(PI / (180.0 * 3600.0))
                                / (PI / (180.0 * 3600.0));
                            towgs[4] = arcsec;
                            any = true;
                        }
                        (Some(8610), _) | (_, "zaxisrotation") => {
                            let arcsec = p.value * factor.unwrap_or(PI / (180.0 * 3600.0))
                                / (PI / (180.0 * 3600.0));
                            towgs[5] = arcsec;
                            any = true;
                        }
                        (Some(8611), _) | (_, "scaledifference") => {
                            towgs[6] = p.value * factor.unwrap_or(1e-6) / 1e-6;
                            any = true;
                        }
                        _ => {}
                    }
                }
            }
            if any {
                if matches!(method_epsg, Some(9607 | 1032 | 1038 | 1054 | 1057)) {
                    towgs[3] = -towgs[3];
                    towgs[4] = -towgs[4];
                    towgs[5] = -towgs[5];
                }
                match &mut crs.kind {
                    CrsKind::Geographic { towgs84, .. }
                    | CrsKind::Geocentric { towgs84, .. }
                    | CrsKind::Projected { towgs84, .. } => *towgs84 = Some(towgs),
                }
            }
        }
    }
    Ok(crs)
}

/// Parses a PROJJSON string into [`Crs`].
///
/// # Errors
///
/// Returns [`PyxisProjError::ParseProjJson`] or parameter validation errors if
/// invalid.
pub fn parse_projjson(input: &str) -> Result<Crs, PyxisProjError> {
    let val: Value = serde_json::from_str(input).map_err(|e| PyxisProjError::ParseProjJson {
        message: format!("{e}"),
    })?;
    parse_json_value(&val)
}

fn build_json_value(crs: &Crs) -> Result<Value, PyxisProjError> {
    let ellps = crs.ellipsoid();
    let datum = JsonDatum {
        datum_type: Some("GeodeticReferenceFrame".into()),
        name: crs.datum_name.clone().unwrap_or_else(|| "unnamed".into()),
        ellipsoid: Some(JsonEllipsoid {
            name: crs
                .ellipsoid_name
                .clone()
                .unwrap_or_else(|| "unnamed".into()),
            semi_major_axis: Some(ellps.semi_major_axis()),
            semi_minor_axis: None,
            inverse_flattening: if ellps.flattening() == 0.0 {
                None
            } else {
                Some(ellps.inverse_flattening())
            },
            radius: if ellps.flattening() == 0.0 {
                Some(ellps.semi_major_axis())
            } else {
                None
            },
        }),
        prime_meridian: if crs.pm_deg() != 0.0 {
            Some(JsonPrimeMeridian {
                name: Some(crs.pm_name.clone().unwrap_or_else(|| "unnamed".into())),
                longitude: crs.pm_deg(),
                unit: Some(JsonUnit::Name("degree".into())),
            })
        } else {
            None
        },
    };

    let bbox = crs.area_of_use.map(|a| JsonBBox {
        south_latitude: a.south_lat_deg,
        west_longitude: a.west_lon_deg,
        north_latitude: a.north_lat_deg,
        east_longitude: a.east_lon_deg,
    });

    let mut obj = serde_json::Map::new();
    match &crs.kind {
        CrsKind::Geographic {
            unit_to_rad,
            axis_order,
            ..
        } => {
            obj.insert("type".into(), Value::String("GeographicCRS".into()));
            obj.insert(
                "name".into(),
                Value::String(crs.name.clone().unwrap_or_else(|| "unnamed".into())),
            );
            obj.insert(
                "datum".into(),
                serde_json::to_value(&datum).map_err(|e| PyxisProjError::SerializationError {
                    format: "PROJJSON",
                    reason: format!("{e}"),
                })?,
            );
            let unit = JsonUnit::Obj {
                unit_type: Some("AngularUnit".into()),
                name: if (*unit_to_rad - DEG_TO_RAD).abs() < 1e-12 {
                    "degree".into()
                } else {
                    "unnamed".into()
                },
                conversion_factor: Some(*unit_to_rad),
            };
            let axes = match axis_order {
                AxisOrder::LatLon => vec![
                    JsonAxis {
                        name: "Geodetic latitude".into(),
                        abbreviation: Some("Lat".into()),
                        direction: "north".into(),
                        unit: Some(unit.clone()),
                    },
                    JsonAxis {
                        name: "Geodetic longitude".into(),
                        abbreviation: Some("Lon".into()),
                        direction: "east".into(),
                        unit: Some(unit),
                    },
                ],
                _ => vec![
                    JsonAxis {
                        name: "Geodetic longitude".into(),
                        abbreviation: Some("Lon".into()),
                        direction: "east".into(),
                        unit: Some(unit.clone()),
                    },
                    JsonAxis {
                        name: "Geodetic latitude".into(),
                        abbreviation: Some("Lat".into()),
                        direction: "north".into(),
                        unit: Some(unit),
                    },
                ],
            };
            let cs = JsonCoordinateSystem {
                subtype: "ellipsoidal".into(),
                axis: axes,
            };
            obj.insert(
                "coordinate_system".into(),
                serde_json::to_value(&cs).unwrap_or(Value::Null),
            );
        }
        CrsKind::Geocentric { .. } => {
            obj.insert("type".into(), Value::String("GeodeticCRS".into()));
            obj.insert(
                "name".into(),
                Value::String(crs.name.clone().unwrap_or_else(|| "unnamed".into())),
            );
            obj.insert(
                "datum".into(),
                serde_json::to_value(&datum).unwrap_or(Value::Null),
            );
            let cs = JsonCoordinateSystem {
                subtype: "Cartesian".into(),
                axis: vec![
                    JsonAxis {
                        name: "Geocentric X".into(),
                        abbreviation: Some("X".into()),
                        direction: "geocentricX".into(),
                        unit: Some(JsonUnit::Name("metre".into())),
                    },
                    JsonAxis {
                        name: "Geocentric Y".into(),
                        abbreviation: Some("Y".into()),
                        direction: "geocentricY".into(),
                        unit: Some(JsonUnit::Name("metre".into())),
                    },
                    JsonAxis {
                        name: "Geocentric Z".into(),
                        abbreviation: Some("Z".into()),
                        direction: "geocentricZ".into(),
                        unit: Some(JsonUnit::Name("metre".into())),
                    },
                ],
            };
            obj.insert(
                "coordinate_system".into(),
                serde_json::to_value(&cs).unwrap_or(Value::Null),
            );
        }
        CrsKind::Projected {
            spec, axis_order, ..
        } => {
            let spec = spec.as_ref().ok_or(PyxisProjError::SerializationError {
                format: "PROJJSON",
                reason: "projected CRS lacks structured ProjectionSpec".into(),
            })?;
            let to_meter = spec.to_meter();
            let serialized = serialize_projection_spec(spec);

            obj.insert("type".into(), Value::String("ProjectedCRS".into()));
            obj.insert(
                "name".into(),
                Value::String(crs.name.clone().unwrap_or_else(|| "unnamed".into())),
            );

            let mut base = serde_json::Map::new();
            base.insert("type".into(), Value::String("GeographicCRS".into()));
            base.insert("name".into(), Value::String("unknown".into()));
            base.insert(
                "datum".into(),
                serde_json::to_value(&datum).unwrap_or(Value::Null),
            );
            if let Some(bc) = &crs.base_crs_code {
                base.insert(
                    "id".into(),
                    serde_json::to_value(JsonId::from(bc)).unwrap_or(Value::Null),
                );
            }
            obj.insert("base_crs".into(), Value::Object(base));

            let params: Vec<JsonParameter> = serialized
                .params
                .into_iter()
                .map(|(_, iso_name, code, value, kind)| JsonParameter {
                    name: iso_name.into(),
                    value,
                    unit: Some(match kind {
                        ParamKind::AngleDeg => JsonUnit::Obj {
                            unit_type: Some("AngularUnit".into()),
                            name: "degree".into(),
                            conversion_factor: Some(DEG_TO_RAD),
                        },
                        ParamKind::LengthMeter => JsonUnit::Name("metre".into()),
                        ParamKind::Scale => JsonUnit::Name("unity".into()),
                    }),
                    id: code.map(|c| JsonId {
                        authority: "EPSG".into(),
                        code: JsonCode::Int(u64::from(c)),
                    }),
                })
                .collect();

            let conv = JsonConversion {
                name: "unknown".into(),
                method: JsonMethod {
                    name: serialized.iso_name.into(),
                    id: serialized.epsg_code.map(|c| JsonId {
                        authority: "EPSG".into(),
                        code: JsonCode::Int(u64::from(c)),
                    }),
                },
                parameters: params,
            };
            obj.insert(
                "conversion".into(),
                serde_json::to_value(&conv).unwrap_or(Value::Null),
            );

            let unit = JsonUnit::Obj {
                unit_type: Some("LinearUnit".into()),
                name: if (to_meter - 1.0).abs() < 1e-12 {
                    "metre".into()
                } else {
                    "unnamed".into()
                },
                conversion_factor: Some(to_meter),
            };
            let axes = match axis_order {
                AxisOrder::NorthingEasting => vec![
                    JsonAxis {
                        name: "Northing".into(),
                        abbreviation: Some("N".into()),
                        direction: "north".into(),
                        unit: Some(unit.clone()),
                    },
                    JsonAxis {
                        name: "Easting".into(),
                        abbreviation: Some("E".into()),
                        direction: "east".into(),
                        unit: Some(unit),
                    },
                ],
                _ => vec![
                    JsonAxis {
                        name: "Easting".into(),
                        abbreviation: Some("E".into()),
                        direction: "east".into(),
                        unit: Some(unit.clone()),
                    },
                    JsonAxis {
                        name: "Northing".into(),
                        abbreviation: Some("N".into()),
                        direction: "north".into(),
                        unit: Some(unit),
                    },
                ],
            };
            let cs = JsonCoordinateSystem {
                subtype: "Cartesian".into(),
                axis: axes,
            };
            obj.insert(
                "coordinate_system".into(),
                serde_json::to_value(&cs).unwrap_or(Value::Null),
            );
        }
    }

    if let Some(bb) = bbox {
        obj.insert(
            "bbox".into(),
            serde_json::to_value(&bb).unwrap_or(Value::Null),
        );
    }
    if let Some(code) = &crs.code {
        obj.insert(
            "id".into(),
            serde_json::to_value(JsonId::from(code)).unwrap_or(Value::Null),
        );
    }

    let source_val = Value::Object(obj);
    if let Some(t) = crs.towgs84()
        && t.iter().any(|v| *v != 0.0)
    {
        let mut bound = serde_json::Map::new();
        bound.insert("type".into(), Value::String("BoundCRS".into()));
        bound.insert("source_crs".into(), source_val);

        let mut target = serde_json::Map::new();
        target.insert("type".into(), Value::String("GeographicCRS".into()));
        target.insert("name".into(), Value::String("WGS 84".into()));
        target.insert(
            "id".into(),
            serde_json::to_value(JsonId {
                authority: "EPSG".into(),
                code: JsonCode::Int(4326),
            })
            .unwrap_or(Value::Null),
        );
        bound.insert("target_crs".into(), Value::Object(target));

        let tr_params = vec![
            JsonParameter {
                name: "X-axis translation".into(),
                value: t[0],
                unit: Some(JsonUnit::Name("metre".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8605),
                }),
            },
            JsonParameter {
                name: "Y-axis translation".into(),
                value: t[1],
                unit: Some(JsonUnit::Name("metre".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8606),
                }),
            },
            JsonParameter {
                name: "Z-axis translation".into(),
                value: t[2],
                unit: Some(JsonUnit::Name("metre".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8607),
                }),
            },
            JsonParameter {
                name: "X-axis rotation".into(),
                value: t[3],
                unit: Some(JsonUnit::Name("arc-second".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8608),
                }),
            },
            JsonParameter {
                name: "Y-axis rotation".into(),
                value: t[4],
                unit: Some(JsonUnit::Name("arc-second".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8609),
                }),
            },
            JsonParameter {
                name: "Z-axis rotation".into(),
                value: t[5],
                unit: Some(JsonUnit::Name("arc-second".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8610),
                }),
            },
            JsonParameter {
                name: "Scale difference".into(),
                value: t[6],
                unit: Some(JsonUnit::Name("parts per million".into())),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(8611),
                }),
            },
        ];
        let tr = JsonConversion {
            name: "Transformation to WGS 84".into(),
            method: JsonMethod {
                name: "Position Vector transformation (geog2D domain)".into(),
                id: Some(JsonId {
                    authority: "EPSG".into(),
                    code: JsonCode::Int(9606),
                }),
            },
            parameters: tr_params,
        };
        bound.insert(
            "transformation".into(),
            serde_json::to_value(&tr).unwrap_or(Value::Null),
        );
        return Ok(Value::Object(bound));
    }

    Ok(source_val)
}

/// Serializes a [`Crs`] to compact PROJJSON.
///
/// # Errors
///
/// Returns [`PyxisProjError::SerializationError`] if serialization fails.
pub fn to_projjson(crs: &Crs) -> Result<String, PyxisProjError> {
    let val = build_json_value(crs)?;
    serde_json::to_string(&val).map_err(|e| PyxisProjError::SerializationError {
        format: "PROJJSON",
        reason: format!("{e}"),
    })
}

/// Serializes a [`Crs`] to pretty-printed PROJJSON.
///
/// # Errors
///
/// Returns [`PyxisProjError::SerializationError`] if serialization fails.
pub fn to_projjson_pretty(crs: &Crs) -> Result<String, PyxisProjError> {
    let val = build_json_value(crs)?;
    serde_json::to_string_pretty(&val).map_err(|e| PyxisProjError::SerializationError {
        format: "PROJJSON",
        reason: format!("{e}"),
    })
}
