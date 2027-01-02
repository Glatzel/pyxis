# Architecture Overview

Pyxis is a multi-language coordinate conversion and geodetic processing repository organized around four independent subprojects.

## Subprojects

| Subproject | Role | Notes |
| --- | --- | --- |
| `rust/crates/pyxis` | Pure-Rust, `#![no_std]` math kernel | Ellipsoids, Gauss-Krüger, geodetic/ECEF, datum compensation, China crypto, 2D/3D space |
| `rust/crates/pyxis-fit` | Pure-Rust, `#![no_std]` fitting crate | `faer`-backed Levenberg-Marquardt Helmert (3/6/7-param) transformation fitting |
| `rust/crates/pyxis-proj` | Pure-Rust, `#![no_std]` PROJ engine | `Operation`, `Pipeline`, `Transformer`, PROJ-string parser, `BuiltinCatalog` |
| `rust/crates/pyxis-proj-parity` | Internal differential oracle | Compares `pyxis-proj` vs `crates/proj` (`9.9.1`) and generates `proj-coverage.{md,json}` |
| `rust/crates/proj`, `proj-sys` | Legacy FFI bindings to C++ PROJ | Retained for differential parity until Phase 5 retirement |
| `python/` | Python 3.13+ PyO3 + NumPy package | Exposes `pyxis` and `pyxis-proj` via `pyxis._core` |
| `tools/pyxis-cli/` | CLI coordinate transformation tool | Uses `pyxis` and `pyxis-proj` (zero `libproj` dependency) |
| `tools/gnss-receiver/` | TUI/CLI GNSS receiver tool | Uses `pyxis`, `pyxis-proj`, `rax-nmea`, and `ratatui` |

## Conventions

- **Error handling**: Libraries (`pyxis`, `pyxis-proj`, `proj`) use `mischief-api` (`#[derive(IDiagnosis)]`); CLIs, examples, and tests use `mischief::Result`.
- **`#![no_std]`**: Core libraries compile with `--no-default-features --features libm` and avoid `std`-only dependencies.
- **Snapshots**: Rust tests use `insta`; Python tests use `syrupy`.
