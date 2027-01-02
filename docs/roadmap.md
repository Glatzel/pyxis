# Roadmap

Phased roadmap for replacing C++ PROJ with pure-Rust `pyxis-proj` across the Pyxis workspace.

## Phase 1: Pure-Rust Core, Coverage Tracker & Tool Migration (Completed)

- `pyxis-proj` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) with zero-copy columnar (`CoordBatchMut`) and L1-chunked AoS (`CoordChunk`) APIs (`transform` / `transform_mut` / `transform_iter`).
- Core coordinate conversions (`tmerc`/`etmerc`, `utm`, `lcc`, `merc`, `webmerc`, `laea`, `stere`, `aea`, `longlat`, `cart`, `unitconvert`, `axisswap`, `noop`, `helmert`, `molodensky`).
- `#![no_std]` PROJ-string parser (`+proj=pipeline +step`, `push`/`pop`, DMS angles), `BuiltinCatalog`, and `Transformer`.
- Automated differential parity & coverage generator (`pyxis-proj-parity` -> `docs/reference/proj-coverage.{md,json}`).
- Migrated `tools/pyxis-cli` and `tools/pyxis-gnss` from FFI `proj` to `pyxis-proj`.

## Phase 2: Full EPSG Catalog, WKT2/PROJJSON & Planner (Completed)

- Code-generated compact authority catalog (`full-catalog` feature, enabled by default) from PROJ `9.9.1` `proj.db` via `rust/scripts/gen_proj_catalog.py` covering EPSG + ESRI geodetic/projected CRSs, Helmert datum transformations, and prime-meridian longitude rotations (`EPSG:9601`).
- Runtime read-only SQLite `ProjDbCatalog` (`proj-db` feature, enabled by default, backed by `rusqlite` bundled).
- `#![no_std]` WKT1/WKT2 (`parse::wkt`) and `serde`-backed PROJJSON (`parse::projjson`) parsers and serializers (including `BOUNDCRS`, `COMPOUNDCRS`, `DYNAMIC`, and ellipsoid/PM names).
- Area-of-use (`Area`) bounding-box ranking, `RankedTransform` candidate inspection, datum-sibling/prime-meridian/WGS84 hub chaining, and zero-Helmert fast-path in `Transformer`.

## Phase 3: Projection Breadth & `.gie` Conformance

- Expand projection coverage prioritized by [reference/proj-coverage.md](reference/proj-coverage.md).
- Automated `.gie` test runner executing upstream PROJ text conformance vectors in `pyxis-proj-parity` (with offline `pyproj` / `proj` CLI scripts for generating new golden fixtures when needed — zero in-tree C++ FFI).
- Local distortion and scale factor calculation (`HasFactors` / `ProjectionResult`).

## Phase 4: Grids, Geodesics, SIMD & Python

- Pure-Rust grid loaders (NTv2 `.gsb`, GeoTIFF via `fornax`, `.gtx`) for `hgridshift` / `vgridshift`.
- Karney ellipsoidal geodesics (`geod`, `geod_direct`).
- SIMD batch kernels (`f64x4` / `f64x8`) overriding `Operation::forward_batch` / `inverse_batch` with zero public API changes.
- Expose full `pyxis`, `pyxis-fit`, and `pyxis-proj` APIs in `python/` via submodules with zero-copy NumPy columnar buffers.

## Phase 5: Retire `proj` & `proj-sys` (Completed)

- Froze PROJ `9.9.1` reference inventory (`docs/reference/proj-coverage.{md,json}`) and IEEE-754 golden vectors in `pyxis-proj-parity`.
- Removed `rust/crates/proj`, `rust/crates/proj-sys`, `rust/external/ntv2-file-routines`, `.github/workflows/proj-bindgen.yml`, and `proj-dev` from `rust/`, `tools/pyxis-cli/`, and `tools/pyxis-gnss/`.
