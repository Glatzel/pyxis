# pyxis-proj

Pure-Rust, `#![no_std]` (`alloc`) PROJ-compatible coordinate transformation engine built on `pyxis`.

## Features

- **Zero `libproj` & `#![no_std]` Capable**: Zero `libproj` runtime dependencies (`default = ["std", "full-catalog", "proj-db"]`; disable `proj-db` for 100% pure-Rust `#![no_std]` with `libm` and optional `serde`).
- **Idiomatic Rust API**: `transform` / `transform_mut` / `transform_iter` (and `inverse*` equivalents) across scalars, AoS slices, and zero-copy columnar batches (`CoordBatchMut`).
- **Pipelines & CRS Parsers**: `+proj=pipeline +step ...` with `push`/`pop` stack support, `#![no_std]` WKT1/WKT2, and `serde` PROJJSON parsers/serializers.
- **Built-in & Runtime Catalogs + AOI Planner**: Feature-gated `full-catalog` (generated from PROJ `9.9.1` `proj.db`), runtime SQLite `ProjDbCatalog` (`proj-db` feature, backed by `rusqlite`), datum-sibling/prime-meridian/WGS84 hub chaining, and area-of-use (`Area`) ranking (`candidate_transforms()`).

## Examples

Run or test the examples in `examples/`:

- [convert.rs](examples/convert.rs): 2D/3D CRS transformations (`EPSG:4326`, `EPSG:4496`, `EPSG:4978`, `EPSG:2230`, `EPSG:26946`, PROJ strings).
- [custom_coordinate.rs](examples/custom_coordinate.rs): Custom `Coord` structs, AoS slices, streaming iterators, and zero-copy columnar batches.
- [pipeline.rs](examples/pipeline.rs): `+proj=pipeline` with `push`/`pop` and static Rust pipeline composition.
- [typed_operations.rs](examples/typed_operations.rs): Direct zero-parsing builders (`TransverseMercator`, `LambertConformalConic`, `Mercator`, `Cartesian`).

```bash
cargo run -p pyxis-proj --example convert
cargo test -p pyxis-proj --examples
```

See [docs/reference/proj-coverage.md](../../../docs/reference/proj-coverage.md) for the live PROJ feature & operation coverage matrix.
