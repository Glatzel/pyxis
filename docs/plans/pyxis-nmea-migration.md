# Migrate `rax-nmea` to `pyxis-nmea`

Plan to migrate `rax-nmea` from `Glatzel/toolbox` into the Pyxis workspace as `rust/crates/pyxis-nmea`.

## Goal

Consolidate GNSS/NMEA parsing inside Pyxis so `pyxis-nmea` evolves alongside `pyxis`, `pyxis-proj`, and `tools/gnss-receiver` without cross-repo coupling.

## Checklist

- [ ] Create `rust/crates/pyxis-nmea` as a workspace member (`#![no_std]` where applicable, `mischief-api` error types).
- [ ] Port `rax-nmea` sentence parsers, types, fixtures, and unit/snapshot tests from `Glatzel/toolbox`.
- [ ] Update `tools/gnss-receiver` to depend on `pyxis-nmea` instead of `rax-nmea`.
- [ ] Verify workspace clippy, rustdoc, and test suites across `rust/` and `tools/gnss-receiver/`.
- [ ] Deprecate or remove upstream `rax-nmea` in `Glatzel/toolbox`.

## Validation

- `cargo check -p pyxis-nmea --no-default-features --features libm` (if `no_std` is retained)
- `cargo clippy -p pyxis-nmea --all-targets --all-features -- -D warnings`
- `cargo test -p pyxis-nmea --all-features`
- `cd tools/gnss-receiver && cargo clippy --all-targets`
