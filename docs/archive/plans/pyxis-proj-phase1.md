# Phase 1: `pyxis-proj` Core, Coverage Tracker & Tool Migration

Completed in PR #1093 (`feat: add pure-Rust pyxis-proj crate, coverage tracker, and migrate tools`).

## Summary

- Added `rust/crates/pyxis-proj` (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) with zero-copy SoA (`CoordBatchMut`) and L1-tiled AoS (`SoaTile<64>`) coordinate conversion APIs (`transform` / `transform_mut` / `transform_iter`).
- Implemented 22/192 PROJ operations (including aliases), `#![no_std]` PROJ-string parser (`+proj=pipeline +step`, `push`/`pop`, DMS angles), `BuiltinCatalog`, and `Transformer`.
- Added `rust/crates/pyxis-proj-parity` differential test oracle against PROJ `9.9.1` and automated coverage report generation.
- Replaced `proj` with `pyxis-proj` in `tools/pyxis-cli` and `tools/gnss-receiver`.
