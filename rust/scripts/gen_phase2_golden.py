#!/usr/bin/env python3
"""Generates frozen IEEE-754 golden vectors for Phase 2 parity tests using pyproj."""

from __future__ import annotations

import json
import pyproj
from pyproj import Transformer
from pyproj.transformer import AreaOfInterest


def main() -> None:
    print(f"// Frozen from pyproj {pyproj.__version__} / PROJ {pyproj.__proj_version__}\n")

    # 1. Diverse EPSG & ESRI CRS pairs (always_xy=True)
    crs_cases = [
        # (from_crs, to_crs, x, y, label)
        ("EPSG:4326", "EPSG:27700", -1.5, 52.0, "OSGB36 British National Grid (TM)"),
        ("EPSG:4326", "EPSG:2154", 2.35, 48.85, "RGF93 Lambert-93 (LCC 2SP)"),
        ("EPSG:4326", "EPSG:3035", 10.0, 50.0, "ETRS89 LAEA Europe (LAEA)"),
        ("EPSG:4326", "EPSG:3413", -45.0, 70.0, "NSIDC Sea Ice Polar Stereographic North (9829)"),
        ("EPSG:4326", "EPSG:3031", 10.0, -75.0, "Antarctic Polar Stereographic (9829)"),
        ("EPSG:4326", "EPSG:5070", -96.0, 38.0, "NAD83 Conus Albers (AEA)"),
        ("EPSG:4326", "EPSG:3395", 120.0, 30.0, "WGS 84 World Mercator (Merc 1SP)"),
        ("EPSG:4326", "EPSG:25832", 9.0, 50.0, "ETRS89 UTM 32N (TM)"),
        ("EPSG:4326", "EPSG:2229", -118.25, 34.05, "NAD83 California zone 5 ftUS (LCC 2SP)"),
        ("EPSG:4326", "EPSG:4525", 111.0, 30.0, "CGCS2000 3-deg GK zone 37 (TM)"),
        ("ESRI:102003", "EPSG:4326", 0.0, 0.0, "ESRI USA Contiguous Albers Equal Area"),
        ("ESRI:54004", "EPSG:4326", 13_358_338.895, 3_503_549.843, "ESRI World Mercator"),
    ]

    print("// === CRS_CASES ===")
    for src, dst, x, y, label in crs_cases:
        t = Transformer.from_crs(src, dst, always_xy=True)
        ox, oy = t.transform(x, y)
        rx, ry = t.transform(ox, oy, direction="INVERSE")
        print(
            f'    ("{src}", "{dst}", {x!r}, {y!r}, {ox!r}, {oy!r}, {rx!r}, {ry!r}), // {label}'
        )

    # 2. Native axis-order (always_xy=False)
    axis_cases = [
        ("EPSG:4326", "EPSG:2154", 48.85, 2.35, "EPSG:4326 lat/lon -> RGF93 E/N"),
        ("EPSG:4326", "EPSG:4525", 30.0, 111.0, "EPSG:4326 lat/lon -> CGCS2000 N/E"),
    ]
    print("\n// === AXIS_CASES (always_xy=False) ===")
    for src, dst, x, y, label in axis_cases:
        t = Transformer.from_crs(src, dst, always_xy=False)
        ox, oy = t.transform(x, y)
        print(f'    ("{src}", "{dst}", {x!r}, {y!r}, {ox!r}, {oy!r}), // {label}')

    # 3. Prime meridian & grad unit: EPSG:4807 (NTF Paris, grads) -> EPSG:4326
    print("\n// === NTF_PARIS_GRAD ===")
    t_ntf = Transformer.from_crs("EPSG:4807", "EPSG:4326", always_xy=True)
    # 0 grad from Paris (~2.337229 deg E), 54 grad N (48.6 deg N)
    ox, oy = t_ntf.transform(0.0, 54.0)
    print(f'    ("EPSG:4807", "EPSG:4326", 0.0, 54.0, {ox!r}, {oy!r}),')

    # 4. AOI-ranked datum shifts: EPSG:4230 (ED50) -> EPSG:4326
    print("\n// === AOI_CASES (ED50 -> WGS84) ===")
    for label, aoi, lon, lat in [
        ("UK/North Sea", AreaOfInterest(-3.0, 51.0, 3.0, 56.0), 0.0, 53.0),
        ("Spain", AreaOfInterest(-9.0, 36.0, 3.0, 43.0), -3.7, 40.4),
        ("Norway", AreaOfInterest(5.0, 59.0, 12.0, 65.0), 10.7, 59.9),
    ]:
        t = Transformer.from_crs("EPSG:4230", "EPSG:4326", always_xy=True, area_of_interest=aoi)
        ox, oy = t.transform(lon, lat)
        print(f"    // {label}: {t.description!r} -> ({ox!r}, {oy!r})")
        print(
            f'    ({aoi.west_lon_degree!r}, {aoi.south_lat_degree!r}, {aoi.east_lon_degree!r}, {aoi.north_lat_degree!r}, {lon!r}, {lat!r}, {ox!r}, {oy!r}),'
        )

    # 5. Export WKT1, WKT2, PROJJSON for EPSG:2154 and EPSG:3413
    print("\n// === WKT / PROJJSON SAMPLES ===")
    for code in ["EPSG:2154", "EPSG:3413"]:
        c = pyproj.CRS.from_user_input(code)
        print(f"// {code} WKT1:\n{json.dumps(c.to_wkt('WKT1_GDAL'))}")
        print(f"// {code} WKT2:\n{json.dumps(c.to_wkt('WKT2_2019'))}")
        print(f"// {code} PROJJSON:\n{json.dumps(c.to_json())}")


if __name__ == "__main__":
    main()
