# Phase 2: Authority Catalog, WKT2/PROJJSON & Operation Planner

Multi-PR plan to expand `pyxis-proj` from the Phase 1 built-in EPSG subset to full authority catalog and ISO-19111 parser support.

## Goal

Enable `Transformer.from_crs` / `Transformer::from_crs` to resolve full EPSG/ESRI CRSs, WKT1/WKT2, and PROJJSON definitions without `libproj`.

## Checklist

- [x] Code generator in `rust/scripts/gen_proj_catalog.py` extracting compact EPSG/ESRI CRS, ellipsoid, datum, prime meridian, area, Helmert, and prime-meridian longitude-rotation (`EPSG:9601`) tables from PROJ `9.9.1` `proj.db` into `pyxis-proj` (feature-gated `full-catalog`, enabled by default).
- [x] Runtime read-only SQLite `ProjDbCatalog` (`proj-db` feature, enabled by default, backed by `rusqlite` bundled).
- [x] `#![no_std]` WKT1 / WKT2 parser and serializer (`parse::wkt`).
- [x] `serde`-backed `#![no_std]` + `alloc` PROJJSON parser and serializer (`parse::projjson`).
- [x] Area-of-use (`Area`) bounding-box ranking, `RankedTransform` inspection, datum-sibling/PM/WGS84 hub chaining, and zero-Helmert fast-path in `Transformer`.
- [x] Parity tests in `pyxis-proj-parity` across sampled EPSG/ESRI pairs, AOI-ranked datum shifts, NTF Paris grad->WGS84, and WKT1/WKT2/PROJJSON definitions using frozen PROJ `9.9.1` golden fixtures.

## Validation

- `cargo check -p pyxis-proj --no-default-features --features libm`
- `cargo test -p pyxis-proj-parity --all-features`
