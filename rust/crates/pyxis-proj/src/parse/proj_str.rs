//! `#![no_std]` PROJ-string tokenizer, DMS angle parser, and pipeline builder.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

#[allow(unused_imports)]
use num_traits::Float as _;
use pyxis::Ellipsoid;

use crate::coord::Direction;
use crate::crs::ProjectionSpec;
use crate::op::Operation;
use crate::op::conversion::{AxisSwap, Cartesian, LongLat, Noop, UnitConvert};
use crate::op::datum::{Helmert, HelmertConvention, Molodensky};
use crate::op::projection::{
    AlbersEqualArea, LambertAzimuthalEqualArea, LambertConformalConic, Mercator, Stereographic,
    TransverseMercator, Utm, WebMercator,
};
use crate::pipeline::{Pipeline, StackMask};
use crate::{PyxisProjError, registry};

/// Parsed key-value parameters from a single PROJ step or CRS string.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjParams {
    entries: BTreeMap<String, Option<String>>,
}

impl ProjParams {
    /// Returns `true` if `+key` is present (with or without `=value`).
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns the string value of `+key` if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).and_then(|v| v.as_deref())
    }

    /// Inserts or overwrites a key-value parameter.
    pub fn insert(&mut self, key: impl Into<String>, value: Option<String>) {
        self.entries.insert(key.into(), value);
    }

    /// Parses `+key` as a float if present.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if the value is not a valid
    /// finite `f64`.
    pub fn get_f64(&self, key: &'static str) -> Result<Option<f64>, PyxisProjError> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        let v: f64 = raw.parse().map_err(|_| PyxisProjError::InvalidParameter {
            param: key,
            reason: format!("expected float, got '{raw}'"),
        })?;
        if !v.is_finite() {
            return Err(PyxisProjError::InvalidParameter {
                param: key,
                reason: format!("expected finite float, got '{raw}'"),
            });
        }
        Ok(Some(v))
    }

    /// Parses `+key` as an angle in degrees (decimal or DMS like `33d53'N`).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::InvalidParameter`] if the angle cannot be
    /// parsed.
    pub fn get_angle_deg(&self, key: &'static str) -> Result<Option<f64>, PyxisProjError> {
        let Some(raw) = self.get(key) else {
            return Ok(None);
        };
        parse_angle_deg(raw)
            .map(Some)
            .map_err(|reason| PyxisProjError::InvalidParameter { param: key, reason })
    }

    /// Resolves the [`Ellipsoid`] from `+R`, `+ellps`, `+a`/`+b`/`+rf`/`+f`, or
    /// `+datum` (defaults to `WGS84`).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if an ellipsoid or datum name is unknown or
    /// parameters are invalid.
    pub fn resolve_ellipsoid(&self) -> Result<Ellipsoid<f64>, PyxisProjError> {
        if let Some(r) = self.get_f64("R")? {
            return Ok(Ellipsoid::sphere(r)?);
        }
        if let Some(a) = self.get_f64("a")? {
            if let Some(b) = self.get_f64("b")? {
                return Ok(Ellipsoid::from_semi_axis(a, b)?);
            }
            if let Some(rf) = self.get_f64("rf")? {
                return Ok(Ellipsoid::from_semi_major_and_invf(a, rf)?);
            }
            if let Some(f) = self.get_f64("f")? {
                if f == 0.0 {
                    return Ok(Ellipsoid::sphere(a)?);
                }
                return Ok(Ellipsoid::from_semi_major_and_invf(a, 1.0 / f)?);
            }
            return Ok(Ellipsoid::sphere(a)?);
        }
        if let Some(ellps_id) = self.get("ellps") {
            let entry = registry::lookup_ellipsoid(ellps_id).ok_or_else(|| {
                PyxisProjError::UnknownEllipsoid {
                    id: ellps_id.to_string(),
                }
            })?;
            return Ok(entry.to_ellipsoid());
        }
        if let Some(datum_id) = self.get("datum") {
            let datum =
                registry::lookup_datum(datum_id).ok_or_else(|| PyxisProjError::UnknownDatum {
                    id: datum_id.to_string(),
                })?;
            let entry = registry::lookup_ellipsoid(datum.ellipsoid_id).ok_or_else(|| {
                PyxisProjError::UnknownEllipsoid {
                    id: datum.ellipsoid_id.to_string(),
                }
            })?;
            return Ok(entry.to_ellipsoid());
        }
        Ok(Ellipsoid::wgs84())
    }

    /// Resolves linear `to_meter` from `+to_meter` or `+units` (defaults to
    /// `1.0`).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if `+units` is unknown or `+to_meter` is
    /// invalid.
    pub fn resolve_to_meter(&self) -> Result<f64, PyxisProjError> {
        if let Some(tm) = self.get_f64("to_meter")? {
            return Ok(tm);
        }
        if let Some(unit_id) = self.get("units") {
            let unit = registry::lookup_unit(unit_id)
                .filter(|u| !u.is_angular)
                .ok_or_else(|| PyxisProjError::UnknownUnit {
                    id: unit_id.to_string(),
                })?;
            return Ok(unit.factor);
        }
        Ok(1.0)
    }

    /// Resolves prime meridian offset in degrees from `+pm` (defaults to
    /// `0.0`).
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError::UnknownPrimeMeridian`] if `+pm` is unknown and
    /// not a numeric angle.
    pub fn resolve_pm_deg(&self) -> Result<f64, PyxisProjError> {
        let Some(pm) = self.get("pm") else {
            return Ok(0.0);
        };
        if let Some(entry) = registry::lookup_prime_meridian(pm) {
            return Ok(entry.offset_deg);
        }
        parse_angle_deg(pm).map_err(|_| PyxisProjError::UnknownPrimeMeridian { id: pm.to_string() })
    }

    /// Resolves optional 7-parameter `+towgs84` or built-in `+datum` shift.
    ///
    /// # Errors
    ///
    /// Returns [`PyxisProjError`] if `+towgs84` is malformed or `+datum` is
    /// unknown.
    pub fn resolve_towgs84(&self) -> Result<Option<[f64; 7]>, PyxisProjError> {
        if let Some(raw) = self.get("towgs84") {
            let parts: Vec<f64> = raw
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<f64>()
                        .map_err(|_| PyxisProjError::InvalidParameter {
                            param: "towgs84",
                            reason: format!("invalid float '{p}'"),
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if parts.len() != 3 && parts.len() != 7 {
                return Err(PyxisProjError::InvalidParameter {
                    param: "towgs84",
                    reason: format!("expected 3 or 7 values, got {}", parts.len()),
                });
            }
            let mut out = [0.0; 7];
            for (i, v) in parts.iter().enumerate() {
                out[i] = *v;
            }
            return Ok(Some(out));
        }
        if let Some(datum_id) = self.get("datum") {
            let datum =
                registry::lookup_datum(datum_id).ok_or_else(|| PyxisProjError::UnknownDatum {
                    id: datum_id.to_string(),
                })?;
            return Ok(datum.towgs84);
        }
        Ok(None)
    }
}

/// Parses decimal degrees or PROJ DMS strings (`33d53'12.5"N`, `116d15'W`).
pub fn parse_angle_deg(raw: &str) -> Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty angle".into());
    }
    if let Ok(v) = s.parse::<f64>() {
        return if v.is_finite() {
            Ok(v)
        } else {
            Err(format!("non-finite angle '{raw}'"))
        };
    }

    let mut rest = s;
    let mut sign = 1.0;
    if let Some(last) = rest.chars().last() {
        match last {
            'N' | 'n' | 'E' | 'e' => rest = &rest[..rest.len() - 1],
            'S' | 's' | 'W' | 'w' => {
                sign = -1.0;
                rest = &rest[..rest.len() - 1];
            }
            _ => {}
        }
    }
    if let Some(stripped) = rest.strip_prefix('-') {
        sign = -sign;
        rest = stripped;
    } else if let Some(stripped) = rest.strip_prefix('+') {
        rest = stripped;
    }

    let (deg, after_d) = if let Some(idx) = rest.find(['d', 'D']) {
        let d_str = &rest[..idx];
        let d: f64 = d_str
            .parse()
            .map_err(|_| format!("invalid degrees in '{raw}'"))?;
        (d, &rest[idx + 1..])
    } else {
        return Err(format!("invalid angle '{raw}'"));
    };

    let (min, after_m) = if after_d.is_empty() {
        (0.0, "")
    } else if let Some(idx) = after_d.find('\'') {
        let m_str = &after_d[..idx];
        let m: f64 = if m_str.is_empty() {
            0.0
        } else {
            m_str
                .parse()
                .map_err(|_| format!("invalid minutes in '{raw}'"))?
        };
        (m, &after_d[idx + 1..])
    } else {
        (0.0, after_d)
    };

    let sec = if after_m.is_empty() {
        0.0
    } else {
        let s_str = after_m.trim_end_matches('"');
        if s_str.is_empty() {
            0.0
        } else {
            s_str
                .parse()
                .map_err(|_| format!("invalid seconds in '{raw}'"))?
        }
    };

    Ok(sign * (deg + min / 60.0 + sec / 3600.0))
}

/// Tokenizes a single PROJ string into [`ProjParams`].
///
/// # Errors
///
/// Returns [`PyxisProjError::ParseProjString`] on invalid syntax.
pub fn parse_params(input: &str) -> Result<ProjParams, PyxisProjError> {
    let mut params = ProjParams::default();
    let mut offset = 0usize;
    for token in input.split_whitespace() {
        let pos = input[offset..]
            .find(token)
            .map_or(offset, |rel| offset + rel);
        offset = pos + token.len();

        let Some(body) = token.strip_prefix('+') else {
            return Err(PyxisProjError::ParseProjString {
                message: format!("expected '+' prefix on token '{token}'"),
                position: Some(pos),
            });
        };
        if body.is_empty() {
            return Err(PyxisProjError::ParseProjString {
                message: "empty '+' parameter".into(),
                position: Some(pos),
            });
        }
        if let Some((k, v)) = body.split_once('=') {
            params.insert(k, Some(v.to_string()));
        } else {
            params.insert(body, None);
        }
    }
    Ok(params)
}

/// Parses a PROJ string (single operation or `+proj=pipeline +step ...`) into a
/// [`Pipeline`].
///
/// # Errors
///
/// Returns [`PyxisProjError`] if parsing or operation construction fails.
pub fn parse_pipeline(input: &str) -> Result<Pipeline, PyxisProjError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(PyxisProjError::ParseProjString {
            message: "empty PROJ string".into(),
            position: Some(0),
        });
    }

    let mut global = ProjParams::default();
    let mut steps_raw: Vec<ProjParams> = Vec::new();
    let mut in_pipeline = false;
    let mut current: Option<ProjParams> = None;

    let mut offset = 0usize;
    for token in trimmed.split_whitespace() {
        let pos = trimmed[offset..]
            .find(token)
            .map_or(offset, |rel| offset + rel);
        offset = pos + token.len();

        let Some(body) = token.strip_prefix('+') else {
            return Err(PyxisProjError::ParseProjString {
                message: format!("expected '+' prefix on token '{token}'"),
                position: Some(pos),
            });
        };
        if body.is_empty() {
            return Err(PyxisProjError::ParseProjString {
                message: "empty '+' parameter".into(),
                position: Some(pos),
            });
        }

        if body == "step" {
            in_pipeline = true;
            if let Some(step) = current.take() {
                steps_raw.push(step);
            }
            current = Some(global.clone());
            continue;
        }

        let (k, v) = if let Some((k, v)) = body.split_once('=') {
            (k, Some(v.to_string()))
        } else {
            (body, None)
        };

        if k == "proj" && v.as_deref() == Some("pipeline") {
            in_pipeline = true;
            continue;
        }

        if let Some(step) = current.as_mut() {
            step.insert(k, v);
        } else {
            global.insert(k, v);
        }
    }

    if let Some(step) = current {
        steps_raw.push(step);
    } else if !in_pipeline {
        steps_raw.push(global);
    }

    if steps_raw.is_empty() {
        return Err(PyxisProjError::ParseProjString {
            message: "pipeline contains no steps".into(),
            position: None,
        });
    }

    let mut pipeline = Pipeline::new();
    for step in &steps_raw {
        let proj_id = step
            .get("proj")
            .ok_or_else(|| PyxisProjError::InvalidParameter {
                param: "proj",
                reason: "missing '+proj=<name>'".into(),
            })?;
        match proj_id {
            "push" => pipeline.push_stack(parse_stack_mask(step)),
            "pop" => pipeline.pop_stack(parse_stack_mask(step)),
            _ => {
                let op = build_operation(proj_id, step)?;
                let dir = if step.has("inv") {
                    Direction::Inverse
                } else {
                    Direction::Forward
                };
                pipeline.push_op(op, dir);
            }
        }
    }
    Ok(pipeline)
}

fn parse_stack_mask(params: &ProjParams) -> StackMask {
    StackMask {
        x: params.has("v_1"),
        y: params.has("v_2"),
        z: params.has("v_3"),
        t: params.has("v_4"),
    }
}

/// Builds a concrete [`Operation`] from `+proj=<id>` and parsed [`ProjParams`].
///
/// # Errors
///
/// Returns [`PyxisProjError`] if the operation is unknown or parameters are
/// invalid.
pub fn build_operation(
    proj_id: &str,
    params: &ProjParams,
) -> Result<Arc<dyn Operation>, PyxisProjError> {
    let op: Arc<dyn Operation> = match proj_id {
        "tmerc" | "etmerc" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let mut b = TransverseMercator::builder(ellps).to_meter(to_meter);
            if let Some(v) = params.get_angle_deg("lon_0")? {
                b = b.central_meridian_deg(v);
            }
            if let Some(v) = params.get_angle_deg("lat_0")? {
                b = b.latitude_of_origin_deg(v);
            }
            if let Some(v) = params.get_f64("k_0")?.or(params.get_f64("k")?) {
                b = b.scale_factor(v);
            }
            if let Some(v) = params.get_f64("x_0")? {
                b = b.false_easting(v);
            }
            if let Some(v) = params.get_f64("y_0")? {
                b = b.false_northing(v);
            }
            Arc::new(b.build()?)
        }
        "utm" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let zone_f =
                params
                    .get_f64("zone")?
                    .ok_or_else(|| PyxisProjError::InvalidParameter {
                        param: "zone",
                        reason: "UTM requires '+zone=<1..=60>'".into(),
                    })?;
            let zone = if (1.0..=60.0).contains(&zone_f) && zone_f.fract() == 0.0 {
                zone_f as u8
            } else {
                return Err(PyxisProjError::InvalidParameter {
                    param: "zone",
                    reason: format!("invalid UTM zone {zone_f}"),
                });
            };
            let south = params.has("south");
            Arc::new(Utm::new(ellps, zone, south, to_meter)?)
        }
        "lcc" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let mut b = LambertConformalConic::builder(ellps).to_meter(to_meter);
            if let Some(v) = params.get_angle_deg("lon_0")? {
                b = b.central_meridian_deg(v);
            }
            if let Some(v) = params.get_angle_deg("lat_0")? {
                b = b.latitude_of_origin_deg(v);
            }
            if let Some(v) = params.get_angle_deg("lat_1")? {
                b = b.standard_parallel_1_deg(v);
            } else if let Some(v) = params.get_angle_deg("lat_0")? {
                b = b.standard_parallel_1_deg(v);
            }
            if let Some(v) = params.get_angle_deg("lat_2")? {
                b = b.standard_parallel_2_deg(v);
            }
            if let Some(v) = params.get_f64("k_0")?.or(params.get_f64("k")?) {
                b = b.scale_factor(v);
            }
            if let Some(v) = params.get_f64("x_0")? {
                b = b.false_easting(v);
            }
            if let Some(v) = params.get_f64("y_0")? {
                b = b.false_northing(v);
            }
            Arc::new(b.build()?)
        }
        "merc" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let mut b = Mercator::builder(ellps).to_meter(to_meter);
            if let Some(v) = params.get_angle_deg("lon_0")? {
                b = b.central_meridian_deg(v);
            }
            if let Some(v) = params.get_angle_deg("lat_ts")? {
                b = b.latitude_of_true_scale_deg(v);
            }
            if let Some(v) = params.get_f64("k_0")?.or(params.get_f64("k")?) {
                b = b.scale_factor(v);
            }
            if let Some(v) = params.get_f64("x_0")? {
                b = b.false_easting(v);
            }
            if let Some(v) = params.get_f64("y_0")? {
                b = b.false_northing(v);
            }
            Arc::new(b.build()?)
        }
        "webmerc" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let lon_0 = params.get_angle_deg("lon_0")?.unwrap_or(0.0);
            let x_0 = params.get_f64("x_0")?.unwrap_or(0.0);
            let y_0 = params.get_f64("y_0")?.unwrap_or(0.0);
            Arc::new(WebMercator::new(ellps, lon_0, x_0, y_0, to_meter)?)
        }
        "laea" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let lon_0 = params.get_angle_deg("lon_0")?.unwrap_or(0.0);
            let lat_0 = params.get_angle_deg("lat_0")?.unwrap_or(0.0);
            let x_0 = params.get_f64("x_0")?.unwrap_or(0.0);
            let y_0 = params.get_f64("y_0")?.unwrap_or(0.0);
            Arc::new(LambertAzimuthalEqualArea::new(
                ellps, lon_0, lat_0, x_0, y_0, to_meter,
            )?)
        }
        "stere" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let lon_0 = params.get_angle_deg("lon_0")?.unwrap_or(0.0);
            let lat_0 = params.get_angle_deg("lat_0")?.unwrap_or(0.0);
            let lat_ts = params.get_angle_deg("lat_ts")?;
            let k_0 = params
                .get_f64("k_0")?
                .or(params.get_f64("k")?)
                .unwrap_or(1.0);
            let x_0 = params.get_f64("x_0")?.unwrap_or(0.0);
            let y_0 = params.get_f64("y_0")?.unwrap_or(0.0);
            Arc::new(Stereographic::new(
                ellps, lon_0, lat_0, lat_ts, k_0, x_0, y_0, to_meter,
            )?)
        }
        "aea" => {
            let ellps = params.resolve_ellipsoid()?;
            let to_meter = params.resolve_to_meter()?;
            let lon_0 = params.get_angle_deg("lon_0")?.unwrap_or(0.0);
            let lat_0 = params.get_angle_deg("lat_0")?.unwrap_or(0.0);
            let lat_1 = params.get_angle_deg("lat_1")?.unwrap_or(0.0);
            let lat_2 = params.get_angle_deg("lat_2")?.unwrap_or(lat_1);
            let x_0 = params.get_f64("x_0")?.unwrap_or(0.0);
            let y_0 = params.get_f64("y_0")?.unwrap_or(0.0);
            Arc::new(AlbersEqualArea::new(
                ellps, lon_0, lat_0, lat_1, lat_2, x_0, y_0, to_meter,
            )?)
        }
        "longlat" | "latlong" | "lonlat" | "latlon" => Arc::new(LongLat::radians()),
        "cart" => Arc::new(Cartesian::new(params.resolve_ellipsoid()?)),
        "unitconvert" => {
            let resolve_unit = |key: &'static str| -> Result<f64, PyxisProjError> {
                let Some(id) = params.get(key) else {
                    return Ok(1.0);
                };
                registry::lookup_unit(id)
                    .map(|u| u.factor)
                    .ok_or_else(|| PyxisProjError::UnknownUnit { id: id.to_string() })
            };
            let xy_in = resolve_unit("xy_in")?;
            let xy_out = resolve_unit("xy_out")?;
            let z_in = resolve_unit("z_in")?;
            let z_out = resolve_unit("z_out")?;
            let t_in = params.get_f64("t_in")?.unwrap_or(1.0);
            let t_out = params.get_f64("t_out")?.unwrap_or(1.0);
            Arc::new(UnitConvert::new(xy_in, xy_out, z_in, z_out, t_in, t_out)?)
        }
        "axisswap" => {
            let raw = params
                .get("order")
                .ok_or_else(|| PyxisProjError::InvalidParameter {
                    param: "order",
                    reason: "axisswap requires '+order=...'".into(),
                })?;
            let order: Vec<i8> = raw
                .split(',')
                .map(|p| {
                    p.trim()
                        .parse::<i8>()
                        .map_err(|_| PyxisProjError::InvalidParameter {
                            param: "order",
                            reason: format!("invalid axis index '{p}'"),
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Arc::new(AxisSwap::new(&order)?)
        }
        "noop" => Arc::new(Noop),
        "helmert" => {
            let translation = [
                params.get_f64("x")?.unwrap_or(0.0),
                params.get_f64("y")?.unwrap_or(0.0),
                params.get_f64("z")?.unwrap_or(0.0),
            ];
            let rotation = [
                params.get_f64("rx")?.unwrap_or(0.0),
                params.get_f64("ry")?.unwrap_or(0.0),
                params.get_f64("rz")?.unwrap_or(0.0),
            ];
            let scale = params.get_f64("s")?.unwrap_or(0.0);
            let tr_rate = [
                params.get_f64("dx")?.unwrap_or(0.0),
                params.get_f64("dy")?.unwrap_or(0.0),
                params.get_f64("dz")?.unwrap_or(0.0),
            ];
            let rot_rate = [
                params.get_f64("drx")?.unwrap_or(0.0),
                params.get_f64("dry")?.unwrap_or(0.0),
                params.get_f64("drz")?.unwrap_or(0.0),
            ];
            let s_rate = params.get_f64("ds")?.unwrap_or(0.0);
            let t_epoch = params.get_f64("t_epoch")?.unwrap_or(0.0);
            let convention = match params.get("convention") {
                Some("coordinate_frame") => HelmertConvention::CoordinateFrame,
                _ => HelmertConvention::PositionVector,
            };
            let exact = params.has("exact");
            Arc::new(Helmert::new(
                translation,
                rotation,
                scale,
                tr_rate,
                rot_rate,
                s_rate,
                t_epoch,
                convention,
                exact,
            ))
        }
        "molodensky" => {
            let ellps = params.resolve_ellipsoid()?;
            let da = params.get_f64("da")?.unwrap_or(0.0);
            let df = params.get_f64("df")?.unwrap_or(0.0);
            let dx = params.get_f64("dx")?.unwrap_or(0.0);
            let dy = params.get_f64("dy")?.unwrap_or(0.0);
            let dz = params.get_f64("dz")?.unwrap_or(0.0);
            let abridged = params.has("abridged");
            Arc::new(Molodensky::new(ellps, da, df, dx, dy, dz, abridged))
        }
        other => {
            return Err(PyxisProjError::UnknownOperation {
                id: other.to_string(),
            });
        }
    };
    Ok(op)
}

/// Extracts a structured [`ProjectionSpec`] from a `+proj=<id>` CRS string,
/// returning `Ok(None)` for non-projection operations (e.g. `longlat`, `cart`).
///
/// # Errors
///
/// Returns [`PyxisProjError`] if projection parameters are invalid.
pub fn extract_projection_spec(
    proj_id: &str,
    params: &ProjParams,
) -> Result<Option<ProjectionSpec>, PyxisProjError> {
    let to_meter = params.resolve_to_meter()?;
    let spec = match proj_id {
        "tmerc" | "etmerc" => ProjectionSpec::TransverseMercator {
            lon_0_deg: params.get_angle_deg("lon_0")?.unwrap_or(0.0),
            lat_0_deg: params.get_angle_deg("lat_0")?.unwrap_or(0.0),
            k_0: params
                .get_f64("k_0")?
                .or(params.get_f64("k")?)
                .unwrap_or(1.0),
            x_0: params.get_f64("x_0")?.unwrap_or(0.0),
            y_0: params.get_f64("y_0")?.unwrap_or(0.0),
            to_meter,
        },
        "utm" => {
            let zone_f =
                params
                    .get_f64("zone")?
                    .ok_or_else(|| PyxisProjError::InvalidParameter {
                        param: "zone",
                        reason: "UTM requires '+zone=<1..=60>'".into(),
                    })?;
            let zone = if (1.0..=60.0).contains(&zone_f) && zone_f.fract() == 0.0 {
                zone_f as u8
            } else {
                return Err(PyxisProjError::InvalidParameter {
                    param: "zone",
                    reason: format!("invalid UTM zone {zone_f}"),
                });
            };
            ProjectionSpec::Utm {
                zone,
                south: params.has("south"),
                to_meter,
            }
        }
        "lcc" => {
            let lon_0_deg = params.get_angle_deg("lon_0")?.unwrap_or(0.0);
            let lat_0_deg = params.get_angle_deg("lat_0")?.unwrap_or(0.0);
            let lat_1 = params.get_angle_deg("lat_1")?;
            let lat_2 = params.get_angle_deg("lat_2")?;
            let x_0 = params.get_f64("x_0")?.unwrap_or(0.0);
            let y_0 = params.get_f64("y_0")?.unwrap_or(0.0);
            match (lat_1, lat_2) {
                (Some(l1), Some(l2)) if (l1 - l2).abs() >= 1e-10 => {
                    ProjectionSpec::LambertConformalConic2Sp {
                        lon_0_deg,
                        lat_0_deg,
                        lat_1_deg: l1,
                        lat_2_deg: l2,
                        x_0,
                        y_0,
                        to_meter,
                    }
                }
                (Some(l1), _) => ProjectionSpec::LambertConformalConic1Sp {
                    lon_0_deg,
                    lat_0_deg: l1,
                    k_0: params
                        .get_f64("k_0")?
                        .or(params.get_f64("k")?)
                        .unwrap_or(1.0),
                    x_0,
                    y_0,
                    to_meter,
                },
                (None, _) => ProjectionSpec::LambertConformalConic1Sp {
                    lon_0_deg,
                    lat_0_deg,
                    k_0: params
                        .get_f64("k_0")?
                        .or(params.get_f64("k")?)
                        .unwrap_or(1.0),
                    x_0,
                    y_0,
                    to_meter,
                },
            }
        }
        "merc" => {
            let lon_0_deg = params.get_angle_deg("lon_0")?.unwrap_or(0.0);
            let x_0 = params.get_f64("x_0")?.unwrap_or(0.0);
            let y_0 = params.get_f64("y_0")?.unwrap_or(0.0);
            if let Some(lat_ts_deg) = params.get_angle_deg("lat_ts")? {
                ProjectionSpec::Mercator2Sp {
                    lon_0_deg,
                    lat_ts_deg,
                    x_0,
                    y_0,
                    to_meter,
                }
            } else {
                ProjectionSpec::Mercator1Sp {
                    lon_0_deg,
                    k_0: params
                        .get_f64("k_0")?
                        .or(params.get_f64("k")?)
                        .unwrap_or(1.0),
                    x_0,
                    y_0,
                    to_meter,
                }
            }
        }
        "webmerc" => ProjectionSpec::WebMercator {
            lon_0_deg: params.get_angle_deg("lon_0")?.unwrap_or(0.0),
            x_0: params.get_f64("x_0")?.unwrap_or(0.0),
            y_0: params.get_f64("y_0")?.unwrap_or(0.0),
            to_meter,
        },
        "laea" => ProjectionSpec::LambertAzimuthalEqualArea {
            lon_0_deg: params.get_angle_deg("lon_0")?.unwrap_or(0.0),
            lat_0_deg: params.get_angle_deg("lat_0")?.unwrap_or(0.0),
            x_0: params.get_f64("x_0")?.unwrap_or(0.0),
            y_0: params.get_f64("y_0")?.unwrap_or(0.0),
            to_meter,
        },
        "stere" => ProjectionSpec::Stereographic {
            lon_0_deg: params.get_angle_deg("lon_0")?.unwrap_or(0.0),
            lat_0_deg: params.get_angle_deg("lat_0")?.unwrap_or(0.0),
            lat_ts_deg: params.get_angle_deg("lat_ts")?,
            k_0: params
                .get_f64("k_0")?
                .or(params.get_f64("k")?)
                .unwrap_or(1.0),
            x_0: params.get_f64("x_0")?.unwrap_or(0.0),
            y_0: params.get_f64("y_0")?.unwrap_or(0.0),
            to_meter,
        },
        "aea" => {
            let lat_1_deg = params.get_angle_deg("lat_1")?.unwrap_or(0.0);
            let lat_2_deg = params.get_angle_deg("lat_2")?.unwrap_or(lat_1_deg);
            ProjectionSpec::AlbersEqualArea {
                lon_0_deg: params.get_angle_deg("lon_0")?.unwrap_or(0.0),
                lat_0_deg: params.get_angle_deg("lat_0")?.unwrap_or(0.0),
                lat_1_deg,
                lat_2_deg,
                x_0: params.get_f64("x_0")?.unwrap_or(0.0),
                y_0: params.get_f64("y_0")?.unwrap_or(0.0),
                to_meter,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(spec))
}
