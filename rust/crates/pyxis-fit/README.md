# pyxis-fit

Pure-Rust, `#![no_std]` (`alloc`) nonlinear least-squares fitting crate for geodetic coordinate transformations, backed by `faer`.

## Features

- **`faer`-backed Levenberg-Marquardt**: Self-contained damped solver using augmented column-pivoted QR steps (avoids forming normal equations).
- **3/6/7-Parameter Helmert Fitting**: `fit_helmert3`, `fit_helmert6`, and `fit_helmert7` with analytical Jacobians, optional exact `SO(3)` rotation, and EPSG 9606 (`PositionVector`) / EPSG 9607 (`CoordinateFrame`) conventions.
- **ECEF Conditioning**: Automatic centroid centering eliminates translation-rotation/scale coupling on large geocentric coordinates.
- **`+towgs84` Helpers**: `rotation_arcsec()`, `scale_ppm()`, and `to_towgs84()` convert fitted parameters directly for `pyxis-proj`.

## Examples

Run or test the example in `examples/`:

- [helmert.rs](examples/helmert.rs): 3/6-parameter linearized fits, 7-parameter exact large-angle fit with `to_towgs84()`, and centroid-conditioned regional ECEF network fit (`CoordinateFrame` convention).

```bash
cargo run -p pyxis-fit --example helmert
cargo test -p pyxis-fit --examples
```
