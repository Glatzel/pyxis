# TODO

- `pyxis-proj`
  - [PROJ-P2] Code-generated compact EPSG/authority catalog from `proj.db` + area-of-use planner. Plan: `docs/plans/pyxis-proj-phase2-catalog.md`.
  - [PROJ-WKT2] WKT1 / WKT2 and PROJJSON parsers & serializers.
  - [PROJ-GIE] `.gie` conformance test runner in `pyxis-proj-parity` + expand projection catalog.
  - [PROJ-GRIDS] Pure-Rust NTv2 / GeoTIFF / GTX grid shift loaders (`hgridshift`, `vgridshift`).
  - [PROJ-GEOD] Karney ellipsoidal geodesics (`geod`, `geod_direct`).
  - [PROJ-SIMD] `f64x4` / `f64x8` SIMD batch kernels for `Operation::forward_batch` / `inverse_batch`.
  - [PROJ-RETIRE] Retire `rust/crates/proj`, `rust/crates/proj-sys`, and `proj-dev`.
- `python`
  - [PY-PAR] Optional `rayon` parallel chunking inside `pyxis-proj` batch operations for large NumPy arrays.
