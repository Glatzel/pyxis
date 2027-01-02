# Phase 2: Authority Catalog, WKT2/PROJJSON & Operation Planner

Multi-PR plan to expand `pyxis-proj` from the Phase 1 built-in EPSG subset to full authority catalog and ISO-19111 parser support.

## Goal

Enable `Transformer.from_crs` / `Transformer::from_crs` to resolve full EPSG/ESRI CRSs, WKT1/WKT2, and PROJJSON definitions without `libproj`.

## Checklist

- [ ] Code generator in `rust/scripts/` extracting compact CRS/ellipsoid/datum tables from PROJ's `proj.db` into `pyxis-proj` (`BuiltinCatalog` or feature-gated `full-catalog`).
- [ ] `#![no_std]` WKT1 / WKT2 parser and serializer.
- [ ] `serde`-backed PROJJSON parser and serializer.
- [ ] Area-of-use (`Area`) bounding-box ranking in `Transformer`.
- [ ] Parity tests in `pyxis-proj-parity` across sampled EPSG pairs using frozen golden fixtures (generated offline via `pyproj` / `proj` CLI).

## Validation

- `cargo check -p pyxis-proj --no-default-features --features libm`
- `cargo test -p pyxis-proj-parity --all-features`
