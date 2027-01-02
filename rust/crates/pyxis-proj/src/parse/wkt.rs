//! `#![no_std]` OGC WKT1 and ISO-19162 (WKT2) parser and serializer.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::f64::consts::PI;
use core::fmt::Write as _;

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::PyxisProjError;
use crate::crs::{Area, AuthorityCode, AxisOrder, Crs, CrsKind, DEG_TO_RAD};
use crate::parse::iso19111::{
    IsoParam, ParamKind, build_projection_spec, normalize_key, serialize_projection_spec,
};

#[derive(Debug, Clone)]
struct WktNode {
    keyword: String,
    args: Vec<WktArg>,
}

#[derive(Debug, Clone)]
enum WktArg {
    Str(String),
    Num(f64),
    Ident(String),
    Node(WktNode),
}

impl WktNode {
    fn kw_upper(&self) -> String {
        self.keyword.to_ascii_uppercase()
    }

    fn first_str(&self) -> Option<&str> {
        self.args.iter().find_map(|a| match a {
            WktArg::Str(s) => Some(s.as_str()),
            _ => None,
        })
    }

    fn find_node(&self, kw: &str) -> Option<&Self> {
        self.args.iter().find_map(|a| match a {
            WktArg::Node(n) if n.keyword.eq_ignore_ascii_case(kw) => Some(n),
            _ => None,
        })
    }

    fn find_nodes<'a>(&'a self, kw: &'a str) -> impl Iterator<Item = &'a Self> + 'a {
        self.args.iter().filter_map(move |a| match a {
            WktArg::Node(n) if n.keyword.eq_ignore_ascii_case(kw) => Some(n),
            _ => None,
        })
    }

    fn num_at(&self, idx: usize) -> Option<f64> {
        match self.args.get(idx) {
            Some(WktArg::Num(v)) => Some(*v),
            _ => None,
        }
    }
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, message: impl Into<String>) -> PyxisProjError {
        PyxisProjError::ParseWkt {
            message: message.into(),
            position: Some(self.pos),
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_node(&mut self) -> Result<WktNode, PyxisProjError> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err("expected WKT keyword"));
        }
        let keyword = self.src[start..self.pos].to_string();

        let close = match self.peek() {
            Some(b'[') => {
                self.pos += 1;
                b']'
            }
            Some(b'(') => {
                self.pos += 1;
                b')'
            }
            _ => return Err(self.err(format!("expected '[' or '(' after '{keyword}'"))),
        };

        let mut args = Vec::new();
        loop {
            match self.peek() {
                Some(b) if b == close => {
                    self.pos += 1;
                    break;
                }
                None => return Err(self.err(format!("unclosed '{keyword}'"))),
                _ => {}
            }
            args.push(self.parse_arg()?);
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b) if b == close => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(self.err(format!("expected ',' or closing bracket in '{keyword}'")));
                }
            }
        }
        Ok(WktNode { keyword, args })
    }

    fn parse_arg(&mut self) -> Result<WktArg, PyxisProjError> {
        match self.peek() {
            Some(b'"') => self.parse_string().map(WktArg::Str),
            Some(b) if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.') => {
                self.parse_number().map(WktArg::Num)
            }
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = self.src[start..self.pos].to_string();
                if matches!(self.peek(), Some(b'[' | b'(')) {
                    self.pos = start;
                    self.parse_node().map(WktArg::Node)
                } else {
                    Ok(WktArg::Ident(ident))
                }
            }
            _ => Err(self.err("unexpected token in WKT argument")),
        }
    }

    fn parse_string(&mut self) -> Result<String, PyxisProjError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let ch = self.src[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| self.err("invalid UTF-8"))?;
            self.pos += ch.len_utf8();
            if ch == '"' {
                if self.bytes.get(self.pos) == Some(&b'"') {
                    self.pos += 1;
                    out.push('"');
                } else {
                    return Ok(out);
                }
            } else {
                out.push(ch);
            }
        }
        Err(self.err("unterminated WKT string literal"))
    }

    fn parse_number(&mut self) -> Result<f64, PyxisProjError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = &self.src[start..self.pos];
        raw.parse::<f64>().map_err(|_| PyxisProjError::ParseWkt {
            message: format!("invalid numeric literal '{raw}'"),
            position: Some(start),
        })
    }
}

/// Parses a WKT1 or WKT2 CRS definition into [`Crs`].
///
/// # Errors
///
/// Returns [`PyxisProjError::ParseWkt`] or parameter validation errors if the
/// input cannot be parsed.
pub fn parse_wkt(input: &str) -> Result<Crs, PyxisProjError> {
    let mut parser = Parser::new(input);
    let root = parser.parse_node()?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(parser.err("unexpected trailing characters after WKT root node"));
    }
    parse_wkt_node(&root)
}

fn parse_wkt_node(node: &WktNode) -> Result<Crs, PyxisProjError> {
    match node.kw_upper().as_str() {
        "GEOGCS" => parse_wkt1_geogcs(node),
        "GEOCCS" => parse_wkt1_geoccs(node),
        "PROJCS" => parse_wkt1_projcs(node),
        "GEOGCRS" | "GEOGRAPHICCRS" | "GEODCRS" | "GEODETICCRS" => parse_wkt2_geogcrs(node),
        "PROJCRS" | "PROJECTEDCRS" => parse_wkt2_projcrs(node),
        "BOUNDCRS" => parse_wkt2_boundcrs(node),
        "COMPOUNDCRS" | "COMPD_CS" => {
            let horiz = node
                .args
                .iter()
                .find_map(|a| match a {
                    WktArg::Node(n)
                        if matches!(
                            n.kw_upper().as_str(),
                            "GEOGCRS"
                                | "GEOGRAPHICCRS"
                                | "GEODCRS"
                                | "GEODETICCRS"
                                | "PROJCRS"
                                | "PROJECTEDCRS"
                                | "GEOGCS"
                                | "PROJCS"
                                | "BOUNDCRS"
                        ) =>
                    {
                        Some(n)
                    }
                    _ => None,
                })
                .ok_or_else(|| PyxisProjError::ParseWkt {
                    message: "COMPOUNDCRS/COMPD_CS missing horizontal CRS component".into(),
                    position: None,
                })?;
            parse_wkt_node(horiz)
        }
        other => Err(PyxisProjError::ParseWkt {
            message: format!("unsupported WKT root keyword '{other}'"),
            position: None,
        }),
    }
}

fn extract_authority(node: &WktNode) -> Option<AuthorityCode> {
    // Prefer WKT2 ID[auth, code] or WKT1 AUTHORITY[auth, code]
    if let Some(id_node) = node.find_nodes("ID").last() {
        let auth = id_node.args.first().and_then(|a| match a {
            WktArg::Str(s) | WktArg::Ident(s) => Some(s.clone()),
            _ => None,
        })?;
        let code = id_node.args.get(1).and_then(|a| match a {
            WktArg::Str(s) | WktArg::Ident(s) => Some(s.clone()),
            WktArg::Num(n) => Some(format!("{}", *n as i64)),
            WktArg::Node(_) => None,
        })?;
        return Some(AuthorityCode::new(auth, code));
    }
    if let Some(auth_node) = node.find_nodes("AUTHORITY").last() {
        let auth = auth_node.args.first().and_then(|a| match a {
            WktArg::Str(s) | WktArg::Ident(s) => Some(s.clone()),
            _ => None,
        })?;
        let code = auth_node.args.get(1).and_then(|a| match a {
            WktArg::Str(s) | WktArg::Ident(s) => Some(s.clone()),
            WktArg::Num(n) => Some(format!("{}", *n as i64)),
            WktArg::Node(_) => None,
        })?;
        return Some(AuthorityCode::new(auth, code));
    }
    None
}

fn parse_ellipsoid_node(node: &WktNode) -> Result<Ellipsoid<f64>, PyxisProjError> {
    let a = node.num_at(1).ok_or_else(|| PyxisProjError::ParseWkt {
        message: "SPHEROID/ELLIPSOID missing semi-major axis".into(),
        position: None,
    })?;
    let inv_f = node.num_at(2).ok_or_else(|| PyxisProjError::ParseWkt {
        message: "SPHEROID/ELLIPSOID missing inverse flattening".into(),
        position: None,
    })?;
    let unit_to_m = node
        .find_node("LENGTHUNIT")
        .or_else(|| node.find_node("UNIT"))
        .and_then(|u| u.num_at(1))
        .unwrap_or(1.0);
    let a_m = a * unit_to_m;
    if inv_f == 0.0 || !inv_f.is_finite() {
        Ok(Ellipsoid::sphere(a_m)?)
    } else {
        Ok(Ellipsoid::from_semi_major_and_invf(a_m, inv_f)?)
    }
}

fn parse_towgs84_node(node: &WktNode) -> Result<[f64; 7], PyxisProjError> {
    let mut vals = [0.0; 7];
    let mut count = 0usize;
    for arg in &node.args {
        if let WktArg::Num(v) = arg {
            if count < 7 {
                vals[count] = *v;
            }
            count += 1;
        }
    }
    if count != 3 && count != 7 {
        return Err(PyxisProjError::ParseWkt {
            message: format!("TOWGS84 expected 3 or 7 values, got {count}"),
            position: None,
        });
    }
    Ok(vals)
}

fn parse_primem_info(node: &WktNode) -> (Option<String>, f64) {
    let pm_name = node.first_str().map(ToString::to_string);
    let val = node.num_at(1).unwrap_or(0.0);
    let factor_rad = node
        .find_node("ANGLEUNIT")
        .or_else(|| node.find_node("UNIT"))
        .and_then(|u| u.num_at(1));
    let deg = match factor_rad {
        Some(f) => val * f / DEG_TO_RAD,
        None => val,
    };
    (pm_name, deg)
}

struct ParsedDatum {
    name: Option<String>,
    ellipsoid: Ellipsoid<f64>,
    ellipsoid_name: Option<String>,
    pm_deg: f64,
    pm_name: Option<String>,
    towgs84: Option<[f64; 7]>,
}

fn parse_datum_node(node: &WktNode) -> Result<ParsedDatum, PyxisProjError> {
    let datum_name = node.first_str().map(ToString::to_string);
    let sph = node
        .find_node("SPHEROID")
        .or_else(|| node.find_node("ELLIPSOID"))
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "DATUM missing SPHEROID/ELLIPSOID".into(),
            position: None,
        })?;
    let ellipsoid_name = sph.first_str().map(ToString::to_string);
    let ellipsoid = parse_ellipsoid_node(sph)?;
    let towgs84 = node
        .find_node("TOWGS84")
        .map(parse_towgs84_node)
        .transpose()?;
    Ok(ParsedDatum {
        name: datum_name,
        ellipsoid,
        ellipsoid_name,
        pm_deg: 0.0,
        pm_name: None,
        towgs84,
    })
}

fn parse_axis_order_wkt1(node: &WktNode, is_geog: bool) -> AxisOrder {
    let mut first_dir: Option<String> = None;
    for ax in node.find_nodes("AXIS") {
        if let Some(WktArg::Ident(dir) | WktArg::Str(dir)) = ax.args.get(1) {
            first_dir = Some(dir.to_ascii_uppercase());
            break;
        }
    }
    match (is_geog, first_dir.as_deref()) {
        (true, Some("NORTH" | "SOUTH" | "LAT" | "LATITUDE")) => AxisOrder::LatLon,
        (true, _) => AxisOrder::LonLat,
        (false, Some("NORTH" | "SOUTH" | "NORTHING")) => AxisOrder::NorthingEasting,
        (false, _) => AxisOrder::EastingNorthing,
    }
}

fn parse_wkt1_geogcs(node: &WktNode) -> Result<Crs, PyxisProjError> {
    let name = node.first_str().map(ToString::to_string);
    let code = extract_authority(node);
    let datum_node = node
        .find_node("DATUM")
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "GEOGCS missing DATUM".into(),
            position: None,
        })?;
    let datum = parse_datum_node(datum_node)?;
    let (pm_name, pm_deg) = node
        .find_node("PRIMEM")
        .map_or((None, 0.0), parse_primem_info);
    let unit_to_rad = node
        .find_node("UNIT")
        .and_then(|u| u.num_at(1))
        .unwrap_or(DEG_TO_RAD);
    let axis_order = parse_axis_order_wkt1(node, true);

    Ok(Crs {
        code,
        name,
        datum_name: datum.name,
        ellipsoid_name: datum.ellipsoid_name,
        pm_name,
        base_crs_code: None,
        area_of_use: None,
        kind: CrsKind::Geographic {
            ellipsoid: datum.ellipsoid,
            pm_deg,
            unit_to_rad,
            towgs84: datum.towgs84,
            axis_order,
        },
    })
}

fn parse_wkt1_geoccs(node: &WktNode) -> Result<Crs, PyxisProjError> {
    let name = node.first_str().map(ToString::to_string);
    let code = extract_authority(node);
    let datum_node = node
        .find_node("DATUM")
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "GEOCCS missing DATUM".into(),
            position: None,
        })?;
    let datum = parse_datum_node(datum_node)?;
    Ok(Crs {
        code,
        name,
        datum_name: datum.name,
        ellipsoid_name: datum.ellipsoid_name,
        pm_name: None,
        base_crs_code: None,
        area_of_use: None,
        kind: CrsKind::Geocentric {
            ellipsoid: datum.ellipsoid,
            towgs84: datum.towgs84,
        },
    })
}

fn parse_wkt1_projcs(node: &WktNode) -> Result<Crs, PyxisProjError> {
    let name = node.first_str().map(ToString::to_string);
    let code = extract_authority(node);
    let geog_node = node
        .find_node("GEOGCS")
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "PROJCS missing GEOGCS".into(),
            position: None,
        })?;
    let geog = parse_wkt1_geogcs(geog_node)?;
    let to_meter = node
        .find_node("UNIT")
        .and_then(|u| u.num_at(1))
        .unwrap_or(1.0);
    let proj_node = node
        .find_node("PROJECTION")
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "PROJCS missing PROJECTION".into(),
            position: None,
        })?;
    let method_name = proj_node
        .first_str()
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "PROJECTION missing method name".into(),
            position: None,
        })?;
    let method_epsg = extract_authority(proj_node).and_then(|a| a.code_u32());

    let mut params = Vec::new();
    for p in node.find_nodes("PARAMETER") {
        let Some(p_name) = p.first_str() else {
            continue;
        };
        let Some(mut val) = p.num_at(1) else {
            continue;
        };
        let norm = normalize_key(p_name);
        if norm == "falseeasting" || norm == "falsenorthing" {
            val *= to_meter;
        } else if norm != "scalefactor" {
            // Angular parameters in WKT1 PROJCS are in GEOGCS angular units.
            val = val * geog.angular_unit_to_rad() / DEG_TO_RAD;
        }
        params.push(IsoParam {
            name: p_name.to_string(),
            epsg_code: None,
            value: val,
        });
    }

    let spec = build_projection_spec(method_name, method_epsg, &params, to_meter)?;
    let ellipsoid = geog.ellipsoid();
    let pm_deg = geog.pm_deg();
    let towgs84 = geog.towgs84();
    let projection = spec.build_operation(ellipsoid)?;
    let axis_order = parse_axis_order_wkt1(node, false);

    Ok(Crs {
        code,
        name,
        datum_name: geog.datum_name,
        ellipsoid_name: geog.ellipsoid_name,
        pm_name: geog.pm_name,
        base_crs_code: geog.code,
        area_of_use: None,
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

fn extract_wkt2_area(node: &WktNode) -> Result<Option<Area>, PyxisProjError> {
    let bbox = node
        .find_node("USAGE")
        .and_then(|u| u.find_node("BBOX"))
        .or_else(|| node.find_node("BBOX"));
    let Some(b) = bbox else {
        return Ok(None);
    };
    let s = b.num_at(0);
    let w = b.num_at(1);
    let n = b.num_at(2);
    let e = b.num_at(3);
    if let (Some(south), Some(west), Some(north), Some(east)) = (s, w, n, e) {
        Ok(Some(Area::new(west, south, east, north)?))
    } else {
        Ok(None)
    }
}

fn extract_wkt2_datum(node: &WktNode) -> Result<ParsedDatum, PyxisProjError> {
    if let Some(d) = node.find_node("DATUM").or_else(|| node.find_node("TRF")) {
        let mut datum = parse_datum_node(d)?;
        let (pm_name, pm_deg) = node
            .find_node("PRIMEM")
            .map_or((None, 0.0), parse_primem_info);
        datum.pm_name = pm_name;
        datum.pm_deg = pm_deg;
        return Ok(datum);
    }
    if let Some(ens) = node.find_node("ENSEMBLE") {
        let d_name = ens.first_str().map(ToString::to_string);
        let sph = ens
            .find_node("ELLIPSOID")
            .or_else(|| ens.find_node("SPHEROID"))
            .ok_or_else(|| PyxisProjError::ParseWkt {
                message: "ENSEMBLE missing ELLIPSOID".into(),
                position: None,
            })?;
        let ellipsoid_name = sph.first_str().map(ToString::to_string);
        let ellps = parse_ellipsoid_node(sph)?;
        let (pm_name, pm_deg) = node
            .find_node("PRIMEM")
            .map_or((None, 0.0), parse_primem_info);
        return Ok(ParsedDatum {
            name: d_name,
            ellipsoid: ellps,
            ellipsoid_name,
            pm_deg,
            pm_name,
            towgs84: None,
        });
    }
    Err(PyxisProjError::ParseWkt {
        message: "WKT2 CRS missing DATUM or ENSEMBLE".into(),
        position: None,
    })
}

fn extract_wkt2_cs_info(node: &WktNode, is_geog: bool) -> (AxisOrder, Option<f64>) {
    let cs = node.find_node("CS");
    let cs_type = cs.and_then(|c| c.args.first()).and_then(|a| match a {
        WktArg::Ident(s) | WktArg::Str(s) => Some(s.to_ascii_lowercase()),
        _ => None,
    });
    if is_geog && cs_type.as_deref() == Some("cartesian") {
        return (AxisOrder::GeocentricXyz, None);
    }

    let mut axes: Vec<(u32, String, Option<f64>)> = Vec::new();
    for (idx, ax) in node.find_nodes("AXIS").enumerate() {
        let name = ax.first_str().unwrap_or("").to_ascii_lowercase();
        let dir = ax
            .args
            .get(1)
            .and_then(|a| match a {
                WktArg::Ident(s) | WktArg::Str(s) => Some(s.to_ascii_lowercase()),
                _ => None,
            })
            .unwrap_or_default();
        let order = ax
            .find_node("ORDER")
            .and_then(|o| o.num_at(0))
            .map_or(idx as u32 + 1, |v| v as u32);
        let unit = ax
            .find_node("ANGLEUNIT")
            .or_else(|| ax.find_node("LENGTHUNIT"))
            .or_else(|| ax.find_node("UNIT"))
            .and_then(|u| u.num_at(1));
        axes.push((order, format!("{name} {dir}"), unit));
    }
    axes.sort_by_key(|a| a.0);

    let trailing_unit = node
        .find_node("ANGLEUNIT")
        .or_else(|| node.find_node("LENGTHUNIT"))
        .or_else(|| node.find_node("UNIT"))
        .and_then(|u| u.num_at(1));
    let unit = axes.first().and_then(|a| a.2).or(trailing_unit);

    let first_label = axes.first().map(|a| a.1.as_str()).unwrap_or("");
    let axis_order = if is_geog {
        if first_label.contains("lat")
            || first_label.contains("north")
            || first_label.contains("south")
        {
            AxisOrder::LatLon
        } else {
            AxisOrder::LonLat
        }
    } else if first_label.contains("easting") {
        AxisOrder::EastingNorthing
    } else if first_label.contains("northing")
        || first_label.contains("north")
        || first_label.contains("south")
    {
        AxisOrder::NorthingEasting
    } else {
        AxisOrder::EastingNorthing
    };

    (axis_order, unit)
}

fn parse_wkt2_geogcrs(node: &WktNode) -> Result<Crs, PyxisProjError> {
    let name = node.first_str().map(ToString::to_string);
    let code = extract_authority(node);
    let datum = extract_wkt2_datum(node)?;
    let (axis_order, unit) = extract_wkt2_cs_info(node, true);
    let area_of_use = extract_wkt2_area(node)?;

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
                towgs84: datum.towgs84,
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
            towgs84: datum.towgs84,
            axis_order,
        },
    })
}

fn parse_wkt2_projcrs(node: &WktNode) -> Result<Crs, PyxisProjError> {
    let name = node.first_str().map(ToString::to_string);
    let code = extract_authority(node);
    let base_node = node
        .find_node("BASEGEOGCRS")
        .or_else(|| node.find_node("BASEGEODCRS"))
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "PROJCRS missing BASEGEOGCRS/BASEGEODCRS".into(),
            position: None,
        })?;
    let base_crs = parse_wkt2_geogcrs(base_node)?;

    let conv = node
        .find_node("CONVERSION")
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "PROJCRS missing CONVERSION".into(),
            position: None,
        })?;
    let method_node = conv
        .find_node("METHOD")
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "CONVERSION missing METHOD".into(),
            position: None,
        })?;
    let method_name = method_node
        .first_str()
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "METHOD missing name".into(),
            position: None,
        })?;
    let method_epsg = extract_authority(method_node).and_then(|a| a.code_u32());

    let (axis_order, cs_unit) = extract_wkt2_cs_info(node, false);
    let to_meter = cs_unit.unwrap_or(1.0);

    let mut params = Vec::new();
    for p in conv.find_nodes("PARAMETER") {
        let Some(p_name) = p.first_str() else {
            continue;
        };
        let Some(mut val) = p.num_at(1) else {
            continue;
        };
        let epsg_code = extract_authority(p).and_then(|a| a.code_u32());
        if let Some(u) = p.find_node("ANGLEUNIT") {
            let f = u.num_at(1).unwrap_or(DEG_TO_RAD);
            val = val * f / DEG_TO_RAD;
        } else if let Some(u) = p.find_node("LENGTHUNIT") {
            let f = u.num_at(1).unwrap_or(1.0);
            val *= f;
        } else if let Some(u) = p.find_node("SCALEUNIT") {
            let f = u.num_at(1).unwrap_or(1.0);
            val *= f;
        } else if let Some(u) = p.find_node("UNIT") {
            let f = u.num_at(1).unwrap_or(1.0);
            let norm = normalize_key(p_name);
            if norm.contains("lat")
                || norm.contains("lon")
                || norm.contains("parallel")
                || norm.contains("meridian")
            {
                val = val * f / DEG_TO_RAD;
            } else {
                val *= f;
            }
        }
        params.push(IsoParam {
            name: p_name.to_string(),
            epsg_code,
            value: val,
        });
    }

    let spec = build_projection_spec(method_name, method_epsg, &params, to_meter)?;
    let ellipsoid = base_crs.ellipsoid();
    let pm_deg = base_crs.pm_deg();
    let towgs84 = base_crs.towgs84();
    let projection = spec.build_operation(ellipsoid)?;
    let area_of_use = extract_wkt2_area(node)?;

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

fn parse_wkt2_boundcrs(node: &WktNode) -> Result<Crs, PyxisProjError> {
    let source = node
        .find_node("SOURCECRS")
        .and_then(|s| {
            s.args.iter().find_map(|a| match a {
                WktArg::Node(n) => Some(n),
                _ => None,
            })
        })
        .ok_or_else(|| PyxisProjError::ParseWkt {
            message: "BOUNDCRS missing SOURCECRS".into(),
            position: None,
        })?;
    let mut crs = parse_wkt_node(source)?;

    if let Some(abridged) = node.find_node("ABRIDGEDTRANSFORMATION") {
        let method_epsg = abridged
            .find_node("METHOD")
            .and_then(extract_authority)
            .and_then(|a| a.code_u32());
        let mut towgs = [0.0; 7];
        let mut any = false;
        for p in abridged.find_nodes("PARAMETER") {
            let Some(val) = p.num_at(1) else { continue };
            let p_name = p.first_str().map(normalize_key).unwrap_or_default();
            let p_code = extract_authority(p).and_then(|a| a.code_u32());
            let unit_factor = p
                .find_node("ANGLEUNIT")
                .or_else(|| p.find_node("LENGTHUNIT"))
                .or_else(|| p.find_node("SCALEUNIT"))
                .and_then(|u| u.num_at(1));
            match (p_code, p_name.as_str()) {
                (Some(8605), _) | (_, "xaxistranslation") => {
                    towgs[0] = val * unit_factor.unwrap_or(1.0);
                    any = true;
                }
                (Some(8606), _) | (_, "yaxistranslation") => {
                    towgs[1] = val * unit_factor.unwrap_or(1.0);
                    any = true;
                }
                (Some(8607), _) | (_, "zaxistranslation") => {
                    towgs[2] = val * unit_factor.unwrap_or(1.0);
                    any = true;
                }
                (Some(8608), _) | (_, "xaxisrotation") => {
                    let arcsec = val * unit_factor.unwrap_or(PI / (180.0 * 3600.0))
                        / (PI / (180.0 * 3600.0));
                    towgs[3] = arcsec;
                    any = true;
                }
                (Some(8609), _) | (_, "yaxisrotation") => {
                    let arcsec = val * unit_factor.unwrap_or(PI / (180.0 * 3600.0))
                        / (PI / (180.0 * 3600.0));
                    towgs[4] = arcsec;
                    any = true;
                }
                (Some(8610), _) | (_, "zaxisrotation") => {
                    let arcsec = val * unit_factor.unwrap_or(PI / (180.0 * 3600.0))
                        / (PI / (180.0 * 3600.0));
                    towgs[5] = arcsec;
                    any = true;
                }
                (Some(8611), _) | (_, "scaledifference") => {
                    let ppm = (val * unit_factor.unwrap_or(1e-6)) / 1e-6;
                    towgs[6] = ppm;
                    any = true;
                }
                _ => {}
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
    Ok(crs)
}

fn escape_wkt_str(s: &str) -> String {
    s.replace('"', "\"\"")
}

fn write_authority_wkt1(out: &mut String, code: Option<&AuthorityCode>) {
    if let Some(c) = code {
        let _ = write!(
            out,
            ",AUTHORITY[\"{}\",\"{}\"]",
            escape_wkt_str(&c.authority),
            escape_wkt_str(&c.code)
        );
    }
}

fn write_id_wkt2(out: &mut String, code: Option<&AuthorityCode>) {
    if let Some(c) = code {
        if let Some(num) = c.code_u32() {
            let _ = write!(out, ",ID[\"{}\",{num}]", escape_wkt_str(&c.authority));
        } else {
            let _ = write!(
                out,
                ",ID[\"{}\",\"{}\"]",
                escape_wkt_str(&c.authority),
                escape_wkt_str(&c.code)
            );
        }
    }
}

fn write_wkt1_geogcs(out: &mut String, crs: &Crs, is_inner: bool) {
    let name = crs.name.as_deref().unwrap_or("unnamed");
    let datum_name = crs.datum_name.as_deref().unwrap_or("unnamed");
    let ellps_name = crs.ellipsoid_name.as_deref().unwrap_or("unnamed");
    let pm_name = crs.pm_name.as_deref().unwrap_or("Greenwich");
    let ellps = crs.ellipsoid();
    let inv_f = if ellps.flattening() == 0.0 {
        0.0
    } else {
        ellps.inverse_flattening()
    };
    let _ = write!(
        out,
        "GEOGCS[\"{}\",DATUM[\"{}\",SPHEROID[\"{}\",{},{inv_f}]",
        escape_wkt_str(name),
        escape_wkt_str(datum_name),
        escape_wkt_str(ellps_name),
        ellps.semi_major_axis()
    );
    if let Some(t) = crs.towgs84()
        && t.iter().any(|v| *v != 0.0)
    {
        let _ = write!(
            out,
            ",TOWGS84[{},{},{},{},{},{},{}]",
            t[0], t[1], t[2], t[3], t[4], t[5], t[6]
        );
    }
    let _ = write!(
        out,
        "],PRIMEM[\"{}\",{}],UNIT[\"degree\",{}]",
        escape_wkt_str(pm_name),
        crs.pm_deg(),
        crs.angular_unit_to_rad()
    );
    if !is_inner {
        match crs.axis_order() {
            AxisOrder::LatLon => {
                let _ = write!(out, ",AXIS[\"Latitude\",NORTH],AXIS[\"Longitude\",EAST]");
            }
            AxisOrder::LonLat => {
                let _ = write!(out, ",AXIS[\"Longitude\",EAST],AXIS[\"Latitude\",NORTH]");
            }
            _ => {}
        }
        write_authority_wkt1(out, crs.code.as_ref());
    } else {
        write_authority_wkt1(out, crs.base_crs_code.as_ref());
    }
    out.push(']');
}

/// Serializes a [`Crs`] to OGC WKT1.
///
/// # Errors
///
/// Returns [`PyxisProjError::SerializationError`] if the CRS is a projected CRS
/// without structured [`crate::ProjectionSpec`] parameters.
pub fn to_wkt1(crs: &Crs) -> Result<String, PyxisProjError> {
    let mut out = String::new();
    let name = crs.name.as_deref().unwrap_or("unnamed");
    match &crs.kind {
        CrsKind::Geographic { .. } => {
            write_wkt1_geogcs(&mut out, crs, false);
        }
        CrsKind::Geocentric { ellipsoid, towgs84 } => {
            let inv_f = if ellipsoid.flattening() == 0.0 {
                0.0
            } else {
                ellipsoid.inverse_flattening()
            };
            let _ = write!(
                out,
                "GEOCCS[\"{}\",DATUM[\"{}\",SPHEROID[\"unnamed\",{},{inv_f}]",
                escape_wkt_str(name),
                escape_wkt_str(crs.datum_name.as_deref().unwrap_or("unnamed")),
                ellipsoid.semi_major_axis()
            );
            if let Some(t) = towgs84
                && t.iter().any(|v| *v != 0.0)
            {
                let _ = write!(
                    out,
                    ",TOWGS84[{},{},{},{},{},{},{}]",
                    t[0], t[1], t[2], t[3], t[4], t[5], t[6]
                );
            }
            let _ = write!(out, "],PRIMEM[\"Greenwich\",0],UNIT[\"metre\",1]");
            write_authority_wkt1(&mut out, crs.code.as_ref());
            out.push(']');
        }
        CrsKind::Projected { spec, .. } => {
            let spec = spec.as_ref().ok_or(PyxisProjError::SerializationError {
                format: "WKT1",
                reason: "projected CRS lacks structured ProjectionSpec".into(),
            })?;
            let to_meter = spec.to_meter();
            let serialized = serialize_projection_spec(spec);
            let _ = write!(out, "PROJCS[\"{}\",", escape_wkt_str(name));
            write_wkt1_geogcs(&mut out, crs, true);
            let _ = write!(out, ",PROJECTION[\"{}\"]", serialized.wkt1_name);
            for (wkt1_p, _, _, val, kind) in &serialized.params {
                let out_val = match kind {
                    ParamKind::LengthMeter => *val / to_meter,
                    ParamKind::AngleDeg | ParamKind::Scale => *val,
                };
                let _ = write!(out, ",PARAMETER[\"{wkt1_p}\",{out_val}]");
            }
            let unit_name = if (to_meter - 1.0).abs() < 1e-12 {
                "metre"
            } else if (to_meter - 1200.0 / 3937.0).abs() < 1e-12 {
                "US survey foot"
            } else if (to_meter - 0.3048).abs() < 1e-12 {
                "foot"
            } else {
                "unnamed"
            };
            let _ = write!(out, ",UNIT[\"{unit_name}\",{to_meter}]");
            match crs.axis_order() {
                AxisOrder::NorthingEasting => {
                    let _ = write!(out, ",AXIS[\"Northing\",NORTH],AXIS[\"Easting\",EAST]");
                }
                AxisOrder::EastingNorthing => {
                    let _ = write!(out, ",AXIS[\"Easting\",EAST],AXIS[\"Northing\",NORTH]");
                }
                _ => {}
            }
            write_authority_wkt1(&mut out, crs.code.as_ref());
            out.push(']');
        }
    }
    Ok(out)
}

fn write_wkt2_datum_and_pm(out: &mut String, crs: &Crs) {
    let datum_name = crs.datum_name.as_deref().unwrap_or("unnamed");
    let ellps_name = crs.ellipsoid_name.as_deref().unwrap_or("unnamed");
    let ellps = crs.ellipsoid();
    let inv_f = if ellps.flattening() == 0.0 {
        0.0
    } else {
        ellps.inverse_flattening()
    };
    let _ = write!(
        out,
        "DATUM[\"{}\",ELLIPSOID[\"{}\",{},{inv_f},LENGTHUNIT[\"metre\",1]]]",
        escape_wkt_str(datum_name),
        escape_wkt_str(ellps_name),
        ellps.semi_major_axis()
    );
    if crs.pm_deg() != 0.0 {
        let pm_name = crs.pm_name.as_deref().unwrap_or("unnamed");
        let _ = write!(
            out,
            ",PRIMEM[\"{}\",{},ANGLEUNIT[\"degree\",{}]]",
            escape_wkt_str(pm_name),
            crs.pm_deg(),
            DEG_TO_RAD
        );
    }
}

fn write_wkt2_usage(out: &mut String, area: Option<Area>) {
    if let Some(a) = area {
        let _ = write!(
            out,
            ",USAGE[SCOPE[\"unknown\"],AREA[\"unknown\"],BBOX[{},{},{},{}]]",
            a.south_lat_deg, a.west_lon_deg, a.north_lat_deg, a.east_lon_deg
        );
    }
}

/// Serializes a [`Crs`] to ISO-19162:2019 WKT2.
///
/// # Errors
///
/// Returns [`PyxisProjError::SerializationError`] if the CRS is a projected CRS
/// without structured [`crate::ProjectionSpec`] parameters.
pub fn to_wkt2(crs: &Crs) -> Result<String, PyxisProjError> {
    let mut inner = String::new();
    let name = crs.name.as_deref().unwrap_or("unnamed");
    match &crs.kind {
        CrsKind::Geographic {
            unit_to_rad,
            axis_order,
            ..
        } => {
            let _ = write!(inner, "GEOGCRS[\"{}\",", escape_wkt_str(name));
            write_wkt2_datum_and_pm(&mut inner, crs);
            let _ = write!(inner, ",CS[ellipsoidal,2],");
            let (first, second) = match axis_order {
                AxisOrder::LatLon => (
                    "AXIS[\"geodetic latitude (Lat)\",north,ORDER[1]",
                    "AXIS[\"geodetic longitude (Lon)\",east,ORDER[2]",
                ),
                _ => (
                    "AXIS[\"geodetic longitude (Lon)\",east,ORDER[1]",
                    "AXIS[\"geodetic latitude (Lat)\",north,ORDER[2]",
                ),
            };
            let _ = write!(
                inner,
                "{first},ANGLEUNIT[\"degree\",{unit_to_rad}]],{second},ANGLEUNIT[\"degree\",{unit_to_rad}]]"
            );
            write_wkt2_usage(&mut inner, crs.area_of_use);
            write_id_wkt2(&mut inner, crs.code.as_ref());
            inner.push(']');
        }
        CrsKind::Geocentric { .. } => {
            let _ = write!(inner, "GEODCRS[\"{}\",", escape_wkt_str(name));
            write_wkt2_datum_and_pm(&mut inner, crs);
            let _ = write!(
                inner,
                ",CS[Cartesian,3],AXIS[\"(X)\",geocentricX,ORDER[1],LENGTHUNIT[\"metre\",1]],AXIS[\"(Y)\",geocentricY,ORDER[2],LENGTHUNIT[\"metre\",1]],AXIS[\"(Z)\",geocentricZ,ORDER[3],LENGTHUNIT[\"metre\",1]]"
            );
            write_wkt2_usage(&mut inner, crs.area_of_use);
            write_id_wkt2(&mut inner, crs.code.as_ref());
            inner.push(']');
        }
        CrsKind::Projected {
            spec, axis_order, ..
        } => {
            let spec = spec.as_ref().ok_or(PyxisProjError::SerializationError {
                format: "WKT2",
                reason: "projected CRS lacks structured ProjectionSpec".into(),
            })?;
            let to_meter = spec.to_meter();
            let serialized = serialize_projection_spec(spec);
            let _ = write!(
                inner,
                "PROJCRS[\"{}\",BASEGEOGCRS[\"unknown\",",
                escape_wkt_str(name)
            );
            write_wkt2_datum_and_pm(&mut inner, crs);
            write_id_wkt2(&mut inner, crs.base_crs_code.as_ref());
            let _ = write!(
                inner,
                "],CONVERSION[\"unknown\",METHOD[\"{}\"",
                serialized.iso_name
            );
            if let Some(code) = serialized.epsg_code {
                let _ = write!(inner, ",ID[\"EPSG\",{code}]");
            }
            inner.push(']');
            for (_, iso_p, p_code, val, kind) in &serialized.params {
                let _ = write!(inner, ",PARAMETER[\"{iso_p}\",{val},");
                match kind {
                    ParamKind::AngleDeg => {
                        let _ = write!(inner, "ANGLEUNIT[\"degree\",{DEG_TO_RAD}]");
                    }
                    ParamKind::LengthMeter => {
                        let _ = write!(inner, "LENGTHUNIT[\"metre\",1]");
                    }
                    ParamKind::Scale => {
                        let _ = write!(inner, "SCALEUNIT[\"unity\",1]");
                    }
                }
                if let Some(c) = p_code {
                    let _ = write!(inner, ",ID[\"EPSG\",{c}]");
                }
                inner.push(']');
            }
            inner.push(']');
            let _ = write!(inner, ",CS[Cartesian,2],");
            let (ax1, ax2) = match axis_order {
                AxisOrder::NorthingEasting => (
                    "AXIS[\"northing (N)\",north,ORDER[1]",
                    "AXIS[\"easting (E)\",east,ORDER[2]",
                ),
                _ => (
                    "AXIS[\"easting (E)\",east,ORDER[1]",
                    "AXIS[\"northing (N)\",north,ORDER[2]",
                ),
            };
            let _ = write!(
                inner,
                "{ax1},LENGTHUNIT[\"metre\",{to_meter}]],{ax2},LENGTHUNIT[\"metre\",{to_meter}]]"
            );
            write_wkt2_usage(&mut inner, crs.area_of_use);
            write_id_wkt2(&mut inner, crs.code.as_ref());
            inner.push(']');
        }
    }

    if let Some(t) = crs.towgs84()
        && t.iter().any(|v| *v != 0.0)
    {
        let mut bound = String::new();
        let _ = write!(
            bound,
            "BOUNDCRS[SOURCECRS[{inner}],TARGETCRS[GEOGCRS[\"WGS 84\",DATUM[\"World Geodetic System 1984\",ELLIPSOID[\"WGS 84\",6378137,298.257223563,LENGTHUNIT[\"metre\",1]]],CS[ellipsoidal,2],AXIS[\"geodetic longitude (Lon)\",east,ORDER[1],ANGLEUNIT[\"degree\",{DEG_TO_RAD}]],AXIS[\"geodetic latitude (Lat)\",north,ORDER[2],ANGLEUNIT[\"degree\",{DEG_TO_RAD}]],ID[\"EPSG\",4326]]],ABRIDGEDTRANSFORMATION[\"Transformation to WGS 84\",METHOD[\"Position Vector transformation (geog2D domain)\",ID[\"EPSG\",9606]],PARAMETER[\"X-axis translation\",{},LENGTHUNIT[\"metre\",1],ID[\"EPSG\",8605]],PARAMETER[\"Y-axis translation\",{},LENGTHUNIT[\"metre\",1],ID[\"EPSG\",8606]],PARAMETER[\"Z-axis translation\",{},LENGTHUNIT[\"metre\",1],ID[\"EPSG\",8607]],PARAMETER[\"X-axis rotation\",{},ANGLEUNIT[\"arc-second\",4.84813681109536e-6],ID[\"EPSG\",8608]],PARAMETER[\"Y-axis rotation\",{},ANGLEUNIT[\"arc-second\",4.84813681109536e-6],ID[\"EPSG\",8609]],PARAMETER[\"Z-axis rotation\",{},ANGLEUNIT[\"arc-second\",4.84813681109536e-6],ID[\"EPSG\",8610]],PARAMETER[\"Scale difference\",{},SCALEUNIT[\"parts per million\",1e-6],ID[\"EPSG\",8611]]]]",
            t[0], t[1], t[2], t[3], t[4], t[5], t[6]
        );
        return Ok(bound);
    }

    Ok(inner)
}
