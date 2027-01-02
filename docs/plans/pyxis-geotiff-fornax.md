# GeoTIFF Backend Crate (`pyxis-geotiff` via `Glatzel/fornax`)

Plan to introduce a pure-Rust `pyxis-geotiff` crate backed by `Glatzel/fornax` for GeoTIFF raster and grid I/O across the Pyxis workspace.

## Goal

Provide GeoTIFF grid shift loading for `pyxis-proj` and georeferencing/GCP workflows without C/C++ bindings (`GDAL` / `libtiff`), reusing `Glatzel/fornax` as the underlying TIFF/GeoTIFF backend.

## Prerequisite

- Begin implementation after `Glatzel/fornax` `0.1.0` is released.

## Checklist

- [ ] Add `fornax` (`>= 0.1.0`) dependency to `rust/Cargo.toml` and create `rust/crates/pyxis-geotiff`.
- [ ] Define `pyxis-geotiff` error types using `mischief-api` (`#[derive(IDiagnosis)]`, `#[diagnosis(display, error)]`).
- [ ] Implement GeoTIFF CRS tag, tiepoint/pixel-scale, and geotransform adapters.
- [ ] Integrate GeoTIFF grid shift loaders into `pyxis-proj` (`hgridshift`, `vgridshift`).
- [ ] Integrate GCP fitting workflows with `pyxis-fit` (and `faer` where dense linear solves are needed).
- [ ] Add unit/integration tests and optional Python bindings via submodule wrapper.

## Validation

- `cargo check -p pyxis-geotiff --no-default-features --features libm` (if `fornax` supports `no_std`)
- `cargo clippy -p pyxis-geotiff --all-targets --all-features -- -D warnings`
- `cargo test -p pyxis-geotiff --all-features`
