# pyxis-proj

Pure-Rust, `#![no_std]` (`alloc`) PROJ-compatible coordinate transformation engine built on `pyxis`.

## Features

- **Pure Rust & `#![no_std]`**: Zero C/C++ or `libproj` runtime dependencies (`default = ["std"]`, `libm`, `serde`).
- **Idiomatic Rust API**: `transform` / `transform_mut` / `transform_iter` (and `inverse*` equivalents) across scalars, AoS slices, and zero-copy SoA columns (`CoordBatchMut` / `SoaCoordsMut`).
- **Pipelines & PROJ Strings**: `+proj=pipeline +step ...` with `push`/`pop` stack support.
- **Built-in Catalog**: Common EPSG CRSs (`EPSG:4326`, `EPSG:3857`, `EPSG:4978`, `EPSG:4490..=4554`, `EPSG:32601..=32760`, `EPSG:2230`, `EPSG:26946`).

## Examples

Run or test the examples in `examples/`:

- [convert.rs](examples/convert.rs): 2D/3D CRS transformations (`EPSG:4326`, `EPSG:4496`, `EPSG:4978`, `EPSG:2230`, `EPSG:26946`, PROJ strings).
- [custom_coordinate.rs](examples/custom_coordinate.rs): Custom `Coord` structs, AoS slices, streaming iterators, and zero-copy SoA batches.
- [pipeline.rs](examples/pipeline.rs): `+proj=pipeline` with `push`/`pop` and static Rust pipeline composition.
- [typed_operations.rs](examples/typed_operations.rs): Direct zero-parsing builders (`TransverseMercator`, `LambertConformalConic`, `Mercator`, `Cartesian`).

```bash
cargo run -p pyxis-proj --example convert
cargo test -p pyxis-proj --examples
```

See [docs/reference/proj-coverage.md](../../../docs/reference/proj-coverage.md) for the live PROJ feature & operation coverage matrix.
