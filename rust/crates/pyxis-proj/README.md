# pyxis-proj

Pure-Rust, `#![no_std]` (`alloc`) PROJ-compatible coordinate transformation engine built on `pyxis`.

## Features

- **Pure Rust & `#![no_std]`**: Zero C/C++ or `libproj` runtime dependencies (`default = ["std"]`, `libm`, `serde`).
- **Idiomatic Rust API**: `transform` / `transform_mut` / `transform_iter` (and `inverse*` equivalents) across scalars, AoS slices, and zero-copy SoA columns (`CoordBatchMut` / `SoaCoordsMut`).
- **Pipelines & PROJ Strings**: `+proj=pipeline +step ...` with `push`/`pop` stack support.
- **Built-in Catalog**: Common EPSG CRSs (`EPSG:4326`, `EPSG:3857`, `EPSG:4978`, `EPSG:4490..=4554`, `EPSG:32601..=32760`, `EPSG:2230`, `EPSG:26946`).

See [docs/reference/proj-coverage.md](../../../docs/reference/proj-coverage.md) for the live PROJ feature & operation coverage matrix.
