# Architecture Overview

Pyxis is a pure-Rust, multi-language coordinate conversion and geodetic processing repository organized around four independent subprojects.

## Subprojects

| Subproject | Role | Notes |
| --- | --- | --- |
| `rust/crates/pyxis` | Pure-Rust, `#![no_std]` math kernel | Angles, ellipsoids, Gauss-Krüger, geodetic/ECEF, datum compensation, China crypto, 2D/3D space |
| `rust/crates/pyxis-fit` | Pure-Rust, `#![no_std]` fitting crate | `faer`-backed Levenberg-Marquardt Helmert (3/6/7-param) transformation fitting |
| `rust/crates/pyxis-nmea` | Pure-Rust, `#![no_std]` NMEA crate | NMEA 0183 sentence parsers and `rax` rules |
| `rust/crates/pyxis-proj` | Pure-Rust, `#![no_std]` PROJ engine | `Operation`, `Pipeline`, `Transformer`, PROJ-string parser, `BuiltinCatalog` |
| `rust/crates/pyxis-proj-parity` | Internal golden-vector & coverage crate | Verifies `pyxis-proj` against frozen PROJ `9.9.1` vectors and generates `proj-coverage.{md,json}` |
| `python/` | Python 3.13+ PyO3 + NumPy package | Exposes `pyxis`, `pyxis-fit`, and `pyxis-proj` via `pyxis._core` submodules |
| `tools/pyxis-cli/` | CLI coordinate transformation tool | Uses `pyxis` and `pyxis-proj` (zero `libproj` dependency) |
| `tools/pyxis-gnss/` | TUI/CLI GNSS receiver tool | Uses `pyxis`, `pyxis-proj`, `pyxis-nmea`, and `ratatui` |

## Conventions

- **Error handling**: Libraries (`pyxis`, `pyxis-fit`, `pyxis-nmea`, `pyxis-proj`) use `mischief-api` (`#[derive(IDiagnosis)]`); CLIs, examples, and tests use `mischief::Result`.
- **`#![no_std]`**: Core libraries compile with `--no-default-features --features libm` and avoid `std`-only dependencies.
- **Snapshots**: Rust tests use `insta`; Python tests use `syrupy`.
