# `pyxis-proj` Engine Architecture

`pyxis-proj` provides a pure-Rust, `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc` PROJ-compatible transformation engine layered over `pyxis`.

## Coordinate & Buffer Model

- **Canonical working coordinate**: `Coord4D { x, y, z, t }` (`z = 0.0`, `t = f64::INFINITY` when omitted).
- **Scalar trait (`Coord`)**: Implemented for `Coord2D`, `Coord3D`, `Coord4D`, 2D/3D/4D tuples and arrays (`f64` and `f32`), and user structs without raw pointers.
- **Buffer trait (`CoordBufferMut`)**:
  - **Zero-copy columnar (`as_batch_mut()`)**: Contiguous `f64` columns (`(&mut [f64], &mut [f64])`, 3D/4D tuples, `CoordBatchMut`) pass directly into `Operation::forward_batch` / `inverse_batch` as `CoordBatchMut<'_>`.
  - **L1-chunked AoS (`CoordChunk`)**: AoS slices (`&mut [T]`, `Vec<T>`, `[T; N]`) and `f32` columns transpose in 64-element stack chunks (~1 KB for 2D `f64`) with zero heap allocation.

## Operations, Pipelines, and `Transformer`

- `Operation` exposes `forward_one` / `inverse_one` plus default-implemented columnar `forward_batch` / `inverse_batch` hooks so future SIMD kernels (`f64x4` / `f64x8`) drop in with zero public API changes.
- `Pipeline` composes steps statically or from `+proj=pipeline +step ...` strings, including stack-allocated `push` / `pop` support.
- Internal projection and `cart` steps operate in **radians**; `pyxis::GaussKruger` and `pyxis::geodetic` degree-based APIs are converted explicitly at the `pyxis-proj` wrapper boundary.
- `Transformer::from_crs(src, dst)` resolves CRS specs (`EPSG`/`ESRI` codes, PROJ strings, WKT1/WKT2, or PROJJSON) through `Catalog` (`BuiltinCatalog` with `full-catalog` by default, or runtime SQLite `ProjDbCatalog` with `proj-db`), ranks candidate datum transformations by `Area` overlap and accuracy (`RankedTransform` / `candidate_transforms()`), bridges datum siblings and prime-meridian rotations (`EPSG:9601`), and builds a normalized `Pipeline` with optional `.always_xy(true)` and `.area_of_interest(area)`.
