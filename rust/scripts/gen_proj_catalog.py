#!/usr/bin/env python3
"""Offline code generator extracting compact EPSG + ESRI CRS and Helmert
transformation tables from PROJ's `proj.db` into `pyxis-proj`.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

AUTH_MAP = {"EPSG": 0, "ESRI": 1}
ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)
DEG_TO_RAD = math.pi / 180.0

SUPPORTED_METHODS = {
    9807,  # Transverse Mercator
    9801,  # Lambert Conic Conformal (1SP)
    9802,  # Lambert Conic Conformal (2SP)
    9804,  # Mercator (variant A)
    9805,  # Mercator (variant B)
    1024,  # Popular Visualisation Pseudo Mercator
    9820,  # Lambert Azimuthal Equal Area
    9810,  # Polar Stereographic (variant A)
    9829,  # Polar Stereographic (variant B)
    9822,  # Albers Equal Area
}

HELMERT_3_METHODS = {9603, 1031, 1035}
HELMERT_7_PV_METHODS = {9606, 1033, 1037}
HELMERT_7_CF_METHODS = {9607, 1032, 1038}
HELMERT_14_PV_METHODS = {1053, 1056}
HELMERT_14_CF_METHODS = {1054, 1057}
SUPPORTED_HELMERT_METHODS = (
    HELMERT_3_METHODS
    | HELMERT_7_PV_METHODS
    | HELMERT_7_CF_METHODS
    | HELMERT_14_PV_METHODS
    | HELMERT_14_CF_METHODS
)


def rust_str(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def rust_f64(v: float) -> str:
    if v == 0.0:
        return "0.0"
    s = repr(float(v))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def dms_9110_to_deg(val: float) -> float:
    """Converts EPSG:9110 sexagesimal DDD.MMSSsssss to decimal degrees."""
    sign = -1.0 if val < 0 else 1.0
    v = abs(val)
    d = math.floor(v + 1e-12)
    rem = (v - d) * 100.0
    m = math.floor(rem + 1e-10)
    s = (rem - m) * 100.0
    return sign * (d + m / 60.0 + s / 3600.0)


def load_uoms(conn: sqlite3.Connection) -> dict[tuple[str, str], tuple[str, float]]:
    rows = conn.execute(
        "SELECT auth_name, code, type, conv_factor FROM unit_of_measure WHERE conv_factor IS NOT NULL"
    ).fetchall()
    return {(r[0], str(r[1])): (r[2], float(r[3])) for r in rows}


def load_usage_areas(
    conn: sqlite3.Connection,
) -> dict[tuple[str, str, int], tuple[float, float, float, float]]:
    rows = conn.execute(
        """
        SELECT u.object_table_name, u.object_auth_name, CAST(u.object_code AS INTEGER),
               e.west_lon, e.south_lat, e.east_lon, e.north_lat
        FROM usage u
        JOIN extent e ON u.extent_auth_name = e.auth_name AND u.extent_code = e.code
        WHERE u.object_auth_name IN ('EPSG', 'ESRI')
          AND e.deprecated = 0
        ORDER BY u.rowid
        """
    ).fetchall()
    out: dict[tuple[str, str, int], tuple[float, float, float, float]] = {}
    for tbl, auth, code, w, s, e, n in rows:
        key = (tbl, auth, int(code))
        if key not in out and None not in (w, s, e, n):
            out[key] = (float(w), float(s), float(e), float(n))
    return out


def load_cs_axes(
    conn: sqlite3.Connection,
) -> dict[tuple[str, int], list[tuple[str, str, str, str]]]:
    rows = conn.execute(
        """
        SELECT coordinate_system_auth_name, CAST(coordinate_system_code AS INTEGER),
               orientation, abbrev, uom_auth_name, uom_code
        FROM axis
        ORDER BY coordinate_system_auth_name, coordinate_system_code, coordinate_system_order
        """
    ).fetchall()
    out: dict[tuple[str, int], list[tuple[str, str, str, str]]] = {}
    for cs_auth, cs_code, orient, abbrev, u_auth, u_code in rows:
        out.setdefault((cs_auth, int(cs_code)), []).append(
            (orient.lower(), (abbrev or "").lower(), u_auth, str(u_code))
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proj-db", required=True, type=Path, help="Path to proj.db")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("rust/crates/pyxis-proj/src/catalog/generated.rs"),
        help="Output Rust file",
    )
    args = parser.parse_args()

    conn = sqlite3.connect(str(args.proj_db))
    proj_version = dict(
        conn.execute("SELECT key, value FROM metadata").fetchall()
    ).get("PROJ.VERSION", "unknown")

    uoms = load_uoms(conn)
    usage_areas = load_usage_areas(conn)
    cs_axes = load_cs_axes(conn)

    ellipsoids: list[tuple[str, float, float]] = []
    ellps_idx_map: dict[tuple[str, int], int] = {}

    def intern_ellipsoid(auth: str, code: int) -> int:
        key = (auth, code)
        if key in ellps_idx_map:
            return ellps_idx_map[key]
        row = conn.execute(
            """
            SELECT name, semi_major_axis, uom_auth_name, CAST(uom_code AS INTEGER),
                   inv_flattening, semi_minor_axis
            FROM ellipsoid WHERE auth_name = ? AND code = ?
            """,
            (auth, str(code)),
        ).fetchone()
        name, a_raw, u_auth, u_code, inv_f, b_raw = row
        _, conv = uoms[(u_auth, str(u_code))]
        a_m = float(a_raw) * conv
        if inv_f is not None and float(inv_f) != 0.0:
            inv_f_val = float(inv_f)
        elif b_raw is not None:
            b_m = float(b_raw) * conv
            inv_f_val = 0.0 if abs(a_m - b_m) < 1e-12 else a_m / (a_m - b_m)
        else:
            inv_f_val = 0.0
        idx = len(ellipsoids)
        ellipsoids.append((name, a_m, inv_f_val))
        ellps_idx_map[key] = idx
        return idx

    prime_meridians: list[tuple[str, float]] = []
    pm_idx_map: dict[tuple[str, int], int] = {}

    def intern_pm(auth: str, code: int) -> int:
        key = (auth, code)
        if key in pm_idx_map:
            return pm_idx_map[key]
        name, lon_raw, u_auth, u_code = conn.execute(
            """
            SELECT name, longitude, uom_auth_name, CAST(uom_code AS INTEGER)
            FROM prime_meridian WHERE auth_name = ? AND code = ?
            """,
            (auth, str(code)),
        ).fetchone()
        if u_auth == "EPSG" and str(u_code) == "9110":
            lon_deg = dms_9110_to_deg(float(lon_raw))
        else:
            _, conv = uoms[(u_auth, str(u_code))]
            lon_deg = float(lon_raw) * conv / DEG_TO_RAD
        idx = len(prime_meridians)
        prime_meridians.append((name, lon_deg))
        pm_idx_map[key] = idx
        return idx

    datums: list[tuple[str, int, int]] = []
    datum_idx_map: dict[tuple[str, int], int] = {}

    def intern_datum(auth: str, code: int) -> int:
        key = (auth, code)
        if key in datum_idx_map:
            return datum_idx_map[key]
        name, e_auth, e_code, pm_auth, pm_code = conn.execute(
            """
            SELECT name, ellipsoid_auth_name, CAST(ellipsoid_code AS INTEGER),
                   prime_meridian_auth_name, CAST(prime_meridian_code AS INTEGER)
            FROM geodetic_datum WHERE auth_name = ? AND code = ?
            """,
            (auth, str(code)),
        ).fetchone()
        e_idx = intern_ellipsoid(e_auth, int(e_code))
        pm_idx = intern_pm(pm_auth, int(pm_code))
        idx = len(datums)
        datums.append((name, e_idx, pm_idx))
        datum_idx_map[key] = idx
        return idx

    areas: list[tuple[float, float, float, float]] = []
    area_idx_map: dict[tuple[float, float, float, float], int] = {}

    def intern_area(bbox: tuple[float, float, float, float] | None) -> int:
        if bbox is None:
            return 65535
        if bbox in area_idx_map:
            return area_idx_map[bbox]
        idx = len(areas)
        assert idx < 65535
        areas.append(bbox)
        area_idx_map[bbox] = idx
        return idx

    # 1. Geodetic CRSs (geographic 2D/3D and geocentric)
    geodetic_rows = conn.execute(
        """
        SELECT auth_name, CAST(code AS INTEGER) AS c, name, type,
               coordinate_system_auth_name, CAST(coordinate_system_code AS INTEGER),
               datum_auth_name, CAST(datum_code AS INTEGER)
        FROM geodetic_crs
        WHERE deprecated = 0 AND auth_name IN ('EPSG', 'ESRI')
          AND type IN ('geographic 2D', 'geographic 3D', 'geocentric')
        ORDER BY auth_name, c
        """
    ).fetchall()

    geodetic_entries = []
    for auth, code, name, ctype, cs_auth, cs_code, d_auth, d_code in geodetic_rows:
        axes = cs_axes.get((cs_auth, int(cs_code)), [])
        if not axes:
            continue
        d_idx = intern_datum(d_auth, int(d_code))
        area_idx = intern_area(usage_areas.get(("geodetic_crs", auth, int(code))))
        if ctype == "geocentric":
            kind = 1
            axis_order = 2
            unit_to_rad = DEG_TO_RAD
        else:
            kind = 0
            first_orient, _, u_auth, u_code = axes[0]
            if first_orient in ("north", "south"):
                axis_order = 1
            elif first_orient in ("east", "west"):
                axis_order = 0
            else:
                continue
            _, unit_to_rad = uoms[(u_auth, u_code)]
        geodetic_entries.append(
            (AUTH_MAP[auth], int(code), name, kind, d_idx, axis_order, unit_to_rad, area_idx)
        )
    geodetic_entries.sort(key=lambda r: (r[0], r[1]))

    # 2. Projected CRSs
    proj_rows = conn.execute(
        """
        SELECT p.auth_name, CAST(p.code AS INTEGER) AS c, p.name,
               p.coordinate_system_auth_name, CAST(p.coordinate_system_code AS INTEGER),
               p.geodetic_crs_auth_name, CAST(p.geodetic_crs_code AS INTEGER),
               c.method_code,
               c.param1_code, c.param1_value, c.param1_uom_auth_name, c.param1_uom_code,
               c.param2_code, c.param2_value, c.param2_uom_auth_name, c.param2_uom_code,
               c.param3_code, c.param3_value, c.param3_uom_auth_name, c.param3_uom_code,
               c.param4_code, c.param4_value, c.param4_uom_auth_name, c.param4_uom_code,
               c.param5_code, c.param5_value, c.param5_uom_auth_name, c.param5_uom_code,
               c.param6_code, c.param6_value, c.param6_uom_auth_name, c.param6_uom_code,
               c.param7_code, c.param7_value, c.param7_uom_auth_name, c.param7_uom_code
        FROM projected_crs p
        JOIN conversion c ON p.conversion_auth_name = c.auth_name AND p.conversion_code = c.code
        WHERE p.deprecated = 0 AND p.auth_name IN ('EPSG', 'ESRI')
          AND p.geodetic_crs_auth_name IN ('EPSG', 'ESRI')
        ORDER BY p.auth_name, c
        """
    ).fetchall()

    projected_entries = []
    for row in proj_rows:
        auth = row[0]
        code = int(row[1])
        name = row[2]
        cs_auth, cs_code = row[3], int(row[4])
        base_auth, base_code = row[5], int(row[6])
        method_code = int(row[7]) if row[7] is not None else None
        if method_code not in SUPPORTED_METHODS:
            continue
        axes = cs_axes.get((cs_auth, cs_code), [])
        if len(axes) < 2:
            continue
        o0, ab0, u_auth0, u_code0 = axes[0]
        o1, ab1, _, _ = axes[1]
        if o0 == "east" and o1 == "north":
            axis_order = 0
        elif o0 == "north" and o1 == "east":
            axis_order = 1
        elif ab0 in ("x", "e") and ab1 in ("y", "n"):
            axis_order = 0
        elif ab0 in ("y", "n") and ab1 in ("x", "e"):
            axis_order = 1
        else:
            continue
        _, to_meter = uoms[(u_auth0, u_code0)]

        params: dict[int, float] = {}
        for i in range(7):
            base_i = 8 + i * 4
            p_code = row[base_i]
            p_val = row[base_i + 1]
            u_auth = row[base_i + 2]
            u_code = row[base_i + 3]
            if p_code is None or p_val is None:
                continue
            p_code = int(p_code)
            p_val = float(p_val)
            if u_auth is not None and u_code is not None:
                u_code_s = str(u_code)
                if u_auth == "EPSG" and u_code_s == "9110":
                    p_val = dms_9110_to_deg(p_val)
                else:
                    u_type, conv = uoms[(u_auth, u_code_s)]
                    if u_type == "angle":
                        p_val = p_val * conv / DEG_TO_RAD
                    elif u_type in ("length", "scale"):
                        p_val = p_val * conv
            params[p_code] = p_val

        area_idx = intern_area(usage_areas.get(("projected_crs", auth, code)))

        # Map method + params to RawProjParams
        if auth == "EPSG" and 32601 <= code <= 32660:
            raw_spec = ("Utm", (code - 32600, False, to_meter))
        elif auth == "EPSG" and 32701 <= code <= 32760:
            raw_spec = ("Utm", (code - 32700, True, to_meter))
        elif method_code == 9807:
            raw_spec = (
                "Tm",
                (
                    params.get(8802, 0.0),
                    params.get(8801, 0.0),
                    params.get(8805, 1.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9801:
            raw_spec = (
                "Lcc1Sp",
                (
                    params.get(8802, 0.0),
                    params.get(8801, 0.0),
                    params.get(8805, 1.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9802:
            lat1 = params.get(8823, params.get(8821, 0.0))
            lat2 = params.get(8824, lat1)
            raw_spec = (
                "Lcc2Sp",
                (
                    params.get(8822, 0.0),
                    params.get(8821, 0.0),
                    lat1,
                    lat2,
                    params.get(8826, 0.0),
                    params.get(8827, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9804:
            raw_spec = (
                "Merc1Sp",
                (
                    params.get(8802, 0.0),
                    params.get(8805, 1.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9805:
            raw_spec = (
                "Merc2Sp",
                (
                    params.get(8802, 0.0),
                    params.get(8823, 0.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 1024:
            raw_spec = (
                "WebMerc",
                (
                    params.get(8802, 0.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9820:
            raw_spec = (
                "Laea",
                (
                    params.get(8802, 0.0),
                    params.get(8801, 0.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9810:
            raw_spec = (
                "Stere",
                (
                    params.get(8802, 0.0),
                    params.get(8801, 0.0),
                    None,
                    params.get(8805, 1.0),
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9829:
            lat_ts = params.get(8832, 90.0)
            lat_0 = 90.0 if lat_ts >= 0.0 else -90.0
            raw_spec = (
                "Stere",
                (
                    params.get(8833, 0.0),
                    lat_0,
                    lat_ts,
                    1.0,
                    params.get(8806, 0.0),
                    params.get(8807, 0.0),
                    to_meter,
                ),
            )
        elif method_code == 9822:
            lat1 = params.get(8823, 0.0)
            lat2 = params.get(8824, lat1)
            raw_spec = (
                "Aea",
                (
                    params.get(8822, 0.0),
                    params.get(8821, 0.0),
                    lat1,
                    lat2,
                    params.get(8826, 0.0),
                    params.get(8827, 0.0),
                    to_meter,
                ),
            )
        else:
            continue

        projected_entries.append(
            (
                AUTH_MAP[auth],
                code,
                name,
                AUTH_MAP[base_auth],
                base_code,
                axis_order,
                area_idx,
                raw_spec,
            )
        )
    projected_entries.sort(key=lambda r: (r[0], r[1]))

    # 3. Helmert transformations
    helmert_rows = conn.execute(
        """
        SELECT auth_name, CAST(code AS INTEGER) AS c, name, method_code,
               source_crs_auth_name, CAST(source_crs_code AS INTEGER),
               target_crs_auth_name, CAST(target_crs_code AS INTEGER),
               accuracy,
               tx, ty, tz, translation_uom_auth_name, translation_uom_code,
               rx, ry, rz, rotation_uom_auth_name, rotation_uom_code,
               scale_difference, scale_difference_uom_auth_name, scale_difference_uom_code,
               rate_tx, rate_ty, rate_tz, rate_translation_uom_code,
               rate_rx, rate_ry, rate_rz, rate_rotation_uom_code,
               rate_scale_difference, rate_scale_difference_uom_code,
               epoch
        FROM helmert_transformation_table
        WHERE deprecated = 0
          AND auth_name IN ('EPSG', 'ESRI')
          AND source_crs_auth_name IN ('EPSG', 'ESRI')
          AND target_crs_auth_name IN ('EPSG', 'ESRI')
        ORDER BY source_crs_auth_name, CAST(source_crs_code AS INTEGER),
                 target_crs_auth_name, CAST(target_crs_code AS INTEGER), c
        """
    ).fetchall()

    helmert_entries = []
    for row in helmert_rows:
        auth, code, name, m_code = row[0], int(row[1]), row[2], int(row[3])
        if m_code not in SUPPORTED_HELMERT_METHODS:
            continue
        src_auth, src_code = row[4], int(row[5])
        dst_auth, dst_code = row[6], int(row[7])
        accuracy = float(row[8]) if row[8] is not None else None
        area_idx = intern_area(usage_areas.get(("helmert_transformation", auth, code)))

        t_conv = uoms[(row[12], str(row[13]))][1] if row[12] and row[13] else 1.0
        tx = float(row[9] or 0.0) * t_conv
        ty = float(row[10] or 0.0) * t_conv
        tz = float(row[11] or 0.0) * t_conv

        r_conv = (
            uoms[(row[17], str(row[18]))][1] / ARCSEC_TO_RAD
            if row[17] and row[18]
            else 1.0
        )
        rx = float(row[14] or 0.0) * r_conv
        ry = float(row[15] or 0.0) * r_conv
        rz = float(row[16] or 0.0) * r_conv

        s_conv = (
            uoms[(row[20], str(row[21]))][1] / 1e-6 if row[20] and row[21] else 1.0
        )
        ds = float(row[19] or 0.0) * s_conv

        rt_u = int(row[25]) if row[25] is not None else 1042
        rt_factor = {1027: 0.001, 1034: 0.01, 1042: 1.0}.get(rt_u, 1.0)
        dx = float(row[22] or 0.0) * rt_factor
        dy = float(row[23] or 0.0) * rt_factor
        dz = float(row[24] or 0.0) * rt_factor

        rr_u = int(row[29]) if row[29] is not None else 1043
        rr_factor = {1032: 0.001, 1043: 1.0}.get(rr_u, 1.0)
        drx = float(row[26] or 0.0) * rr_factor
        dry = float(row[27] or 0.0) * rr_factor
        drz = float(row[28] or 0.0) * rr_factor

        rs_u = int(row[31]) if row[31] is not None else 1041
        rs_factor = {1030: 0.001, 1041: 1.0}.get(rs_u, 1.0)
        d_ds = float(row[30] or 0.0) * rs_factor

        t_epoch = float(row[32] or 0.0)
        coord_frame = m_code in (HELMERT_7_CF_METHODS | HELMERT_14_CF_METHODS)

        helmert_entries.append(
            {
                "auth": AUTH_MAP[auth],
                "code": code,
                "name": name,
                "src_auth": AUTH_MAP[src_auth],
                "src_code": src_code,
                "dst_auth": AUTH_MAP[dst_auth],
                "dst_code": dst_code,
                "accuracy": accuracy,
                "area_idx": area_idx,
                "coord_frame": coord_frame,
                "tx": tx,
                "ty": ty,
                "tz": tz,
                "rx": rx,
                "ry": ry,
                "rz": rz,
                "ds": ds,
                "dx": dx,
                "dy": dy,
                "dz": dz,
                "drx": drx,
                "dry": dry,
                "drz": drz,
                "d_ds": d_ds,
                "t_epoch": t_epoch,
            }
        )

    helmert_entries.sort(
        key=lambda h: (
            h["src_auth"],
            h["src_code"],
            h["dst_auth"],
            h["dst_code"],
            h["code"],
        )
    )
    helmert_by_dst = sorted(
        range(len(helmert_entries)),
        key=lambda i: (
            helmert_entries[i]["dst_auth"],
            helmert_entries[i]["dst_code"],
            helmert_entries[i]["src_auth"],
            helmert_entries[i]["src_code"],
            helmert_entries[i]["code"],
        ),
    )

    # 4. Longitude rotation links (EPSG:9601) bridging non-Greenwich prime meridians
    lon_rot_rows = conn.execute(
        """
        SELECT DISTINCT source_crs_auth_name, CAST(source_crs_code AS INTEGER),
                        target_crs_auth_name, CAST(target_crs_code AS INTEGER)
        FROM other_transformation
        WHERE deprecated = 0 AND method_code = 9601
          AND source_crs_auth_name IN ('EPSG', 'ESRI')
          AND target_crs_auth_name IN ('EPSG', 'ESRI')
        ORDER BY source_crs_auth_name, CAST(source_crs_code AS INTEGER),
                 target_crs_auth_name, CAST(target_crs_code AS INTEGER)
        """
    ).fetchall()
    lon_rotations = sorted(
        {(AUTH_MAP[sa], int(sc), AUTH_MAP[ta], int(tc)) for sa, sc, ta, tc in lon_rot_rows}
    )

    # Emit Rust file
    lines: list[str] = [
        "// @generated by rust/scripts/gen_proj_catalog.py — DO NOT EDIT.",
        f"// Source: PROJ {proj_version} proj.db",
        f"// Counts: {len(ellipsoids)} ellipsoids, {len(prime_meridians)} prime meridians, "
        f"{len(datums)} datums, {len(areas)} areas, {len(geodetic_entries)} geodetic CRSs, "
        f"{len(projected_entries)} projected CRSs, {len(helmert_entries)} Helmert transforms",
        "",
        "#![allow(clippy::excessive_precision, clippy::unreadable_literal, clippy::approx_constant, dead_code)]",
        "",
        "/// `(name, semi_major_axis_m, inv_flattening_or_0_for_sphere)`",
        "pub(crate) const ELLIPSOIDS: &[(&str, f64, f64)] = &[",
    ]
    for name, a_m, inv_f in ellipsoids:
        lines.append(f"    ({rust_str(name)}, {rust_f64(a_m)}, {rust_f64(inv_f)}),")
    lines.extend(["];", "", "/// `(name, offset_deg)`", "pub(crate) const PRIME_MERIDIANS: &[(&str, f64)] = &["])
    for name, lon_deg in prime_meridians:
        lines.append(f"    ({rust_str(name)}, {rust_f64(lon_deg)}),")
    lines.extend(["];", "", "/// `(name, ellipsoid_idx, pm_idx)`", "pub(crate) const DATUMS: &[(&str, u16, u16)] = &["])
    for name, e_idx, pm_idx in datums:
        lines.append(f"    ({rust_str(name)}, {e_idx}, {pm_idx}),")
    lines.extend(["];", "", "/// `(west, south, east, north)`", "pub(crate) const AREAS: &[(f64, f64, f64, f64)] = &["])
    for w, s, e, n in areas:
        lines.append(f"    ({rust_f64(w)}, {rust_f64(s)}, {rust_f64(e)}, {rust_f64(n)}),")
    lines.extend(
        [
            "];",
            "",
            "#[derive(Debug, Clone, Copy)]",
            "pub(crate) struct GeodeticEntry {",
            "    pub auth: u8,",
            "    pub code: u32,",
            "    pub name: &'static str,",
            "    pub kind: u8,",
            "    pub datum_idx: u16,",
            "    pub axis_order: u8,",
            "    pub unit_to_rad: f64,",
            "    pub area_idx: u16,",
            "}",
            "",
            "pub(crate) const GEODETIC_CRS: &[GeodeticEntry] = &[",
        ]
    )
    for auth, code, name, kind, d_idx, ax, utr, a_idx in geodetic_entries:
        lines.append(
            f"    GeodeticEntry {{ auth: {auth}, code: {code}, name: {rust_str(name)}, "
            f"kind: {kind}, datum_idx: {d_idx}, axis_order: {ax}, "
            f"unit_to_rad: {rust_f64(utr)}, area_idx: {a_idx} }},"
        )
    lines.extend(
        [
            "];",
            "",
            "#[derive(Debug, Clone, Copy)]",
            "pub(crate) enum RawProjParams {",
            "    Tm { lon0: f64, lat0: f64, k0: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Utm { zone: u8, south: bool, to_m: f64 },",
            "    Lcc1Sp { lon0: f64, lat0: f64, k0: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Lcc2Sp { lon0: f64, lat0: f64, lat1: f64, lat2: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Merc1Sp { lon0: f64, k0: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Merc2Sp { lon0: f64, lat_ts: f64, x0: f64, y0: f64, to_m: f64 },",
            "    WebMerc { lon0: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Laea { lon0: f64, lat0: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Stere { lon0: f64, lat0: f64, lat_ts: Option<f64>, k0: f64, x0: f64, y0: f64, to_m: f64 },",
            "    Aea { lon0: f64, lat0: f64, lat1: f64, lat2: f64, x0: f64, y0: f64, to_m: f64 },",
            "}",
            "",
            "#[derive(Debug, Clone, Copy)]",
            "pub(crate) struct ProjectedEntry {",
            "    pub auth: u8,",
            "    pub code: u32,",
            "    pub name: &'static str,",
            "    pub base_auth: u8,",
            "    pub base_code: u32,",
            "    pub axis_order: u8,",
            "    pub area_idx: u16,",
            "    pub params: RawProjParams,",
            "}",
            "",
            "pub(crate) const PROJECTED_CRS: &[ProjectedEntry] = &[",
        ]
    )
    for auth, code, name, b_auth, b_code, ax, a_idx, (variant, vals) in projected_entries:
        if variant == "Utm":
            p_str = f"RawProjParams::Utm {{ zone: {vals[0]}, south: {'true' if vals[1] else 'false'}, to_m: {rust_f64(vals[2])} }}"
        elif variant == "Tm":
            p_str = f"RawProjParams::Tm {{ lon0: {rust_f64(vals[0])}, lat0: {rust_f64(vals[1])}, k0: {rust_f64(vals[2])}, x0: {rust_f64(vals[3])}, y0: {rust_f64(vals[4])}, to_m: {rust_f64(vals[5])} }}"
        elif variant == "Lcc1Sp":
            p_str = f"RawProjParams::Lcc1Sp {{ lon0: {rust_f64(vals[0])}, lat0: {rust_f64(vals[1])}, k0: {rust_f64(vals[2])}, x0: {rust_f64(vals[3])}, y0: {rust_f64(vals[4])}, to_m: {rust_f64(vals[5])} }}"
        elif variant == "Lcc2Sp":
            p_str = f"RawProjParams::Lcc2Sp {{ lon0: {rust_f64(vals[0])}, lat0: {rust_f64(vals[1])}, lat1: {rust_f64(vals[2])}, lat2: {rust_f64(vals[3])}, x0: {rust_f64(vals[4])}, y0: {rust_f64(vals[5])}, to_m: {rust_f64(vals[6])} }}"
        elif variant == "Merc1Sp":
            p_str = f"RawProjParams::Merc1Sp {{ lon0: {rust_f64(vals[0])}, k0: {rust_f64(vals[1])}, x0: {rust_f64(vals[2])}, y0: {rust_f64(vals[3])}, to_m: {rust_f64(vals[4])} }}"
        elif variant == "Merc2Sp":
            p_str = f"RawProjParams::Merc2Sp {{ lon0: {rust_f64(vals[0])}, lat_ts: {rust_f64(vals[1])}, x0: {rust_f64(vals[2])}, y0: {rust_f64(vals[3])}, to_m: {rust_f64(vals[4])} }}"
        elif variant == "WebMerc":
            p_str = f"RawProjParams::WebMerc {{ lon0: {rust_f64(vals[0])}, x0: {rust_f64(vals[1])}, y0: {rust_f64(vals[2])}, to_m: {rust_f64(vals[3])} }}"
        elif variant == "Laea":
            p_str = f"RawProjParams::Laea {{ lon0: {rust_f64(vals[0])}, lat0: {rust_f64(vals[1])}, x0: {rust_f64(vals[2])}, y0: {rust_f64(vals[3])}, to_m: {rust_f64(vals[4])} }}"
        elif variant == "Stere":
            lt = f"Some({rust_f64(vals[2])})" if vals[2] is not None else "None"
            p_str = f"RawProjParams::Stere {{ lon0: {rust_f64(vals[0])}, lat0: {rust_f64(vals[1])}, lat_ts: {lt}, k0: {rust_f64(vals[3])}, x0: {rust_f64(vals[4])}, y0: {rust_f64(vals[5])}, to_m: {rust_f64(vals[6])} }}"
        elif variant == "Aea":
            p_str = f"RawProjParams::Aea {{ lon0: {rust_f64(vals[0])}, lat0: {rust_f64(vals[1])}, lat1: {rust_f64(vals[2])}, lat2: {rust_f64(vals[3])}, x0: {rust_f64(vals[4])}, y0: {rust_f64(vals[5])}, to_m: {rust_f64(vals[6])} }}"
        else:
            raise ValueError(variant)
        lines.append(
            f"    ProjectedEntry {{ auth: {auth}, code: {code}, name: {rust_str(name)}, "
            f"base_auth: {b_auth}, base_code: {b_code}, axis_order: {ax}, "
            f"area_idx: {a_idx}, params: {p_str} }},"
        )

    lines.extend(
        [
            "];",
            "",
            "#[derive(Debug, Clone, Copy)]",
            "pub(crate) struct HelmertEntry {",
            "    pub auth: u8,",
            "    pub code: u32,",
            "    pub name: &'static str,",
            "    pub src_auth: u8,",
            "    pub src_code: u32,",
            "    pub dst_auth: u8,",
            "    pub dst_code: u32,",
            "    pub accuracy_m: Option<f64>,",
            "    pub area_idx: u16,",
            "    pub coord_frame: bool,",
            "    pub tx: f64,",
            "    pub ty: f64,",
            "    pub tz: f64,",
            "    pub rx: f64,",
            "    pub ry: f64,",
            "    pub rz: f64,",
            "    pub ds: f64,",
            "    pub dx: f64,",
            "    pub dy: f64,",
            "    pub dz: f64,",
            "    pub drx: f64,",
            "    pub dry: f64,",
            "    pub drz: f64,",
            "    pub d_ds: f64,",
            "    pub t_epoch: f64,",
            "}",
            "",
            "pub(crate) const HELMERT_TRANSFORMS: &[HelmertEntry] = &[",
        ]
    )
    for h in helmert_entries:
        acc = f"Some({rust_f64(h['accuracy'])})" if h["accuracy"] is not None else "None"
        cf = "true" if h["coord_frame"] else "false"
        lines.append(
            f"    HelmertEntry {{ auth: {h['auth']}, code: {h['code']}, name: {rust_str(h['name'])}, "
            f"src_auth: {h['src_auth']}, src_code: {h['src_code']}, "
            f"dst_auth: {h['dst_auth']}, dst_code: {h['dst_code']}, "
            f"accuracy_m: {acc}, area_idx: {h['area_idx']}, coord_frame: {cf}, "
            f"tx: {rust_f64(h['tx'])}, ty: {rust_f64(h['ty'])}, tz: {rust_f64(h['tz'])}, "
            f"rx: {rust_f64(h['rx'])}, ry: {rust_f64(h['ry'])}, rz: {rust_f64(h['rz'])}, ds: {rust_f64(h['ds'])}, "
            f"dx: {rust_f64(h['dx'])}, dy: {rust_f64(h['dy'])}, dz: {rust_f64(h['dz'])}, "
            f"drx: {rust_f64(h['drx'])}, dry: {rust_f64(h['dry'])}, drz: {rust_f64(h['drz'])}, d_ds: {rust_f64(h['d_ds'])}, "
            f"t_epoch: {rust_f64(h['t_epoch'])} }},"
        )
    lines.extend(["];", "", "pub(crate) const HELMERT_BY_DST: &[u16] = &["])
    for idx in helmert_by_dst:
        lines.append(f"    {idx},")
    lines.extend(
        [
            "];",
            "",
            "/// `(src_auth, src_code, dst_auth, dst_code)` prime-meridian longitude rotation pairs (EPSG:9601).",
            "pub(crate) const LON_ROTATIONS: &[(u8, u32, u8, u32)] = &[",
        ]
    )
    for sa, sc, ta, tc in lon_rotations:
        lines.append(f"    ({sa}, {sc}, {ta}, {tc}),")
    lines.extend(["];", ""])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Generated {args.output}: "
        f"{len(geodetic_entries)} geodetic, {len(projected_entries)} projected, "
        f"{len(helmert_entries)} helmert, {len(lon_rotations)} lon_rotations"
    )


if __name__ == "__main__":
    main()
