# AGENTS.md

## Repository Overview

**pyxis** is a multi-language coordinate conversion and geodetic processing repository with four independent subprojects, each with its own `Cargo.lock` and `pixi.toml`:

- `rust/` — Rust workspace (edition 2024, resolver 3):
  - `rust/crates/pyxis` — Pure-Rust, `#![no_std]` (`alloc` + optional `std`/`libm`/`serde`) coordinate & geodetic library (`crypto`, `datum_compensate`, `ellipsoid`, `gauss_kruger`, `geodetic`, `linear`, `migrate`, `space`, `error`).
  - `rust/crates/pyxis-proj` — Pure-Rust, `#![no_std]` (`alloc`) PROJ-compatible coordinate transformation engine built on `pyxis` (coverage tracked in `docs/reference/proj-coverage.md`).
  - `rust/crates/pyxis-proj-parity` — Internal differential test oracle against `proj` and generator for `docs/reference/proj-coverage.{md,json}`.
  - `rust/crates/proj-sys` — Raw FFI bindings to PROJ (`bindgen`).
  - `rust/crates/proj` — Safe Rust wrapper over `proj-sys`.
- `python/` — PyO3 + `numpy` + `rayon` Python extension (`pyxis-py` / `pyxis`) and `pytest` suite.
- `tools/pyxis-cli/` — CLI tool (`pyxis`) built on `pyxis` and `pyxis-proj`.
- `tools/gnss-receiver/` — TUI/CLI GNSS receiver tool built on `pyxis`, `pyxis-proj`, `rax-nmea`, and `ratatui`.

## Environment Setup

- Each subproject manages its native/Python dependencies via `pixi`:
  - `rust/`, `tools/pyxis-cli/`, and `tools/gnss-receiver/` provide `proj-dev == 9.9.1`.
  - When building or testing crates that link `proj-sys` inside `pixi run`, ensure `PROJ_ROOT=$CONDA_PREFIX` and `LD_LIBRARY_PATH=$CONDA_PREFIX/lib` are exported so `proj-sys/build.rs` and the dynamic linker find `libproj`.
  - `proj` grid tests (`functions::info::test::test_grid_info`) require the `rust/external/ntv2-file-routines` git submodule (`git submodule update --init`).
  - `tools/gnss-receiver` requires `libudev` + `pkg-config` on Linux.
- In `python/`, `maturin develop` needs `rustc`/`cargo` on `PATH` (with `RUSTUP_TOOLCHAIN` set if using `rustup`).

## Build, Lint, Doc, and Test Commands

### Rust Workspace (`rust/`)

```bash
cd rust
# no_std check for pyxis
cargo check -p pyxis --no-default-features --features libm
# pyxis unit, doctest, and property tests
cargo test -p pyxis --all-features
# Full workspace (requires PROJ_ROOT and LD_LIBRARY_PATH)
pixi run bash -c 'export PROJ_ROOT=$CONDA_PREFIX LD_LIBRARY_PATH=$CONDA_PREFIX/lib; cargo clippy --workspace --all-targets --all-features && cargo doc --workspace --no-deps --all-features && cargo test --workspace --all-features'
```

### Python Package (`python/`)

```bash
cd python
pixi run cargo clippy --all-targets
pixi run maturin develop
pixi run pytest tests
```

### CLI Tools (`tools/pyxis-cli/`, `tools/gnss-receiver/`)

```bash
cd tools/pyxis-cli
pixi run bash -c 'export PROJ_ROOT=$CONDA_PREFIX LD_LIBRARY_PATH=$CONDA_PREFIX/lib; cargo clippy --all-targets && cargo test'

cd tools/gnss-receiver
pixi run bash -c 'export PROJ_ROOT=$CONDA_PREFIX LD_LIBRARY_PATH=$CONDA_PREFIX/lib; cargo clippy --all-targets'
```

## Error Handling Conventions

- **Libraries (`proj`, `pyxis`)**: Use `mischief-api` with `#[derive(IDiagnosis)]` and `#[diagnosis(display, error)]` on public error enums (`ProjError`, `PyxisError`). Never depend on `thiserror` or internal `mischief-core`/`mischief-macros`/`mischief-render` crates.
- **CLIs, examples, and tests**: Use `mischief::Result<T>` (`mischief::Report`).
- Only attach `#[diagnosis(code)]` when wrapping a real external/FFI/system error code (such as `ProjErrorCode`); do not invent synthetic error codes for internal Rust variants.

## Snapshot Testing & Commit Conventions

- **Snapshots**: Rust tests use `insta` (`tools/pyxis-cli/tests/snapshots/`, `rust/crates/pyxis/src/snapshots/`); Python tests use `syrupy` (`python/tests/__snapshots__/`). Review snapshot diffs carefully before committing.
- **Commit & PR titles**: Follow Conventional Commits as enforced by `.github/semantic.yml` (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).

## Documentation & Agent Workflow

- Entry point: `docs/README.md` (architecture, roadmap, plans, references).
- Agent workflow & validation: `docs/agent-workflow.md` and `docs/CONVENTIONS.md`.
- Check all doc and path links after doc edits: `python3 scripts/check-doc-links.py`.
