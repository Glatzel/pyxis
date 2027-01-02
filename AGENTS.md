# AGENTS.md

## Repository Overview

**pyxis** is a pure-Rust, multi-language coordinate conversion and geodetic processing repository with four independent subprojects, each with its own `Cargo.lock`:

- `rust/` — Pure-Rust workspace (edition 2024, resolver 3):
  - `rust/crates/pyxis` — Pure-Rust, `#![no_std]` (`alloc` + optional `std`/`libm`/`serde`) coordinate & geodetic library (`angle`, `crypto`, `datum_compensate`, `ellipsoid`, `gauss_kruger`, `geodetic`, `linear`, `migrate`, `space`, `error`).
  - `rust/crates/pyxis-fit` — Pure-Rust, `#![no_std]` (`alloc`) `faer`-backed nonlinear least-squares fitting library (3/6/7-parameter Helmert transforms).
  - `rust/crates/pyxis-nmea` — Pure-Rust, `#![no_std]` (`alloc`) NMEA 0183 sentence parser built on `rax`.
  - `rust/crates/pyxis-proj` — Pure-Rust, `#![no_std]` (`alloc`) PROJ-compatible coordinate transformation engine built on `pyxis` (coverage tracked in `docs/reference/proj-coverage.md`).
  - `rust/crates/pyxis-proj-parity` — Internal golden-vector test suite (frozen from PROJ `9.9.1`) and generator for `docs/reference/proj-coverage.{md,json}`.
- `python/` — PyO3 + `numpy` + `rayon` Python extension (`pyxis-py` / `pyxis`) and `pytest` suite (managed with `pixi`).
- `tools/pyxis-cli/` — CLI tool (`pyxis`) built on `pyxis` and `pyxis-proj`.
- `tools/pyxis-gnss/` — TUI/CLI GNSS receiver tool built on `pyxis`, `pyxis-proj`, `pyxis-nmea`, and `ratatui`.

## Environment Setup

- `rust/`, `tools/pyxis-cli/`, and `tools/pyxis-gnss/` are pure Rust and require no `libproj`, `pixi`, `PROJ_ROOT`, or `LD_LIBRARY_PATH`.
- `tools/pyxis-gnss` requires `libudev` + `pkg-config` on Linux.
- `python/` manages Python/maturin dependencies via `pixi`; `maturin develop` needs `rustc`/`cargo` on `PATH` (with `RUSTUP_TOOLCHAIN` set if using `rustup`).

## Build, Lint, Doc, and Test Commands

### Rust Workspace (`rust/`)

```bash
cd rust
# no_std checks
cargo check -p pyxis --no-default-features --features libm
cargo check -p pyxis-fit --no-default-features --features libm
cargo check -p pyxis-nmea --no-default-features
cargo check -p pyxis-proj --no-default-features --features libm
# Full workspace
cargo clippy --workspace --all-targets --all-features
cargo doc --workspace --no-deps --all-features
cargo test --workspace --all-features
cargo run -p pyxis-proj-parity -- --check
```

### Python Package (`python/`)

```bash
cd python
pixi run cargo clippy --all-targets
pixi run maturin develop
pixi run pytest tests
```

### CLI Tools (`tools/pyxis-cli/`, `tools/pyxis-gnss/`)

```bash
cd tools/pyxis-cli
cargo clippy --all-targets && cargo test

cd tools/pyxis-gnss
cargo clippy --all-targets
```

## Error Handling Conventions

- **Libraries (`pyxis`, `pyxis-fit`, `pyxis-nmea`, `pyxis-proj`)**: Use `mischief-api` with `#[derive(IDiagnosis)]` and `#[diagnosis(display, error)]` on public error enums (`PyxisError`, `FitError`, `PyxisNmeaError`, `PyxisProjError`). Never depend on `thiserror` or internal `mischief-core`/`mischief-macros`/`mischief-render` crates.
- **CLIs, examples, and tests**: Use `mischief::Result<T>` (`mischief::Report`).
- Only attach `#[diagnosis(code)]` when wrapping a real external/FFI/system error code; do not invent synthetic error codes for internal Rust variants.

## Snapshot Testing & Commit Conventions

- **Snapshots**: Rust tests use `insta` (`tools/pyxis-cli/tests/snapshots/`, `rust/crates/pyxis/src/snapshots/`); Python tests use `syrupy` (`python/tests/__snapshots__/`). Review snapshot diffs carefully before committing.
- **Commit & PR titles**: Follow Conventional Commits as enforced by `.github/semantic.yml` (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).

## Documentation & Agent Workflow

- **Git Worktree Policy**: All future PRs and agent sessions MUST create and work inside a git worktree under `.worktree/<name>` (e.g., `git worktree add -b "<branch>" ".worktree/<name>" origin/main`) instead of switching or creating branches in the main checkout.
- Entry point: `docs/README.md` (architecture, roadmap, plans, references).
- Agent workflow & validation: `docs/agent-workflow.md` and `docs/CONVENTIONS.md`.
- Check all doc and path links after doc edits: `python3 scripts/check-doc-links.py`.
