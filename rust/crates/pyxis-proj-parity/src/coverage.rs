//! Generates and verifies `docs/reference/proj-coverage.md` and
//! `docs/reference/proj-coverage.json` by comparing `pyxis_proj::registry`
//! against live `proj` (C++ PROJ).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use proj::functions::{
    info as proj_info, list_ellps, list_operations, list_prime_meridians, list_units,
};
use pyxis_proj::{OpCapabilities, registry};
use serde::{Deserialize, Serialize};

/// Subsystem-level PROJ feature coverage status.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubsystemStatus {
    pub name: String,
    pub status: String,
    pub phase: String,
    pub notes: String,
}

/// Coverage status of a single PROJ operation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OperationCoverage {
    pub id: String,
    pub proj_description: String,
    pub implemented: bool,
    pub forward: bool,
    pub inverse: bool,
    pub ellipsoidal: bool,
    pub spherical: bool,
    pub d3: bool,
    pub d4: bool,
    pub no_std: bool,
}

/// Summary counters for an inventory category.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CategorySummary {
    pub implemented: usize,
    pub proj_total: usize,
}

/// Reference PROJ inventory snapshot (preserved so coverage tracking remains
/// functional after `proj` / `proj-sys` are removed).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProjReferenceInventory {
    pub proj_version: String,
    pub ellipsoids: Vec<String>,
    pub units: Vec<String>,
    pub prime_meridians: Vec<String>,
}

/// Complete machine-readable PROJ coverage report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CoverageReport {
    pub proj_version: String,
    pub operations_summary: CategorySummary,
    pub ellipsoids_summary: CategorySummary,
    pub units_summary: CategorySummary,
    pub prime_meridians_summary: CategorySummary,
    pub subsystems: Vec<SubsystemStatus>,
    pub operations: Vec<OperationCoverage>,
    pub reference: ProjReferenceInventory,
}

/// Generates a [`CoverageReport`] from live `proj` and `pyxis_proj::registry`.
///
/// # Errors
///
/// Returns an error if querying `proj` fails.
pub fn generate_report() -> mischief::Result<CoverageReport> {
    let p_info = proj_info()?;
    let proj_ops = list_operations()?;
    let proj_ellps = list_ellps()?;
    let proj_units = list_units()?;
    let proj_pms = list_prime_meridians()?;

    let mut impl_ops_map: BTreeMap<&'static str, &pyxis_proj::OpMeta> = BTreeMap::new();
    for meta in registry::operations() {
        impl_ops_map.insert(meta.id, *meta);
        for &alias in meta.aliases {
            impl_ops_map.insert(alias, *meta);
        }
    }

    let mut operations = Vec::with_capacity(proj_ops.len());
    let mut ops_implemented = 0usize;
    for op in &proj_ops {
        let id = op.id().clone();
        let meta = impl_ops_map.get(id.as_str()).copied();
        if meta.is_some() {
            ops_implemented += 1;
        }
        let caps = meta.map_or(OpCapabilities::default(), |m| m.capabilities);
        operations.push(OperationCoverage {
            id,
            proj_description: op.descr().lines().next().unwrap_or("").trim().to_string(),
            implemented: meta.is_some(),
            forward: caps.contains(OpCapabilities::FORWARD),
            inverse: caps.contains(OpCapabilities::INVERSE),
            ellipsoidal: caps.contains(OpCapabilities::ELLIPSOIDAL),
            spherical: caps.contains(OpCapabilities::SPHERICAL),
            d3: caps.contains(OpCapabilities::D3),
            d4: caps.contains(OpCapabilities::D4),
            no_std: caps.contains(OpCapabilities::NO_STD),
        });
    }

    let ellps_implemented = proj_ellps
        .iter()
        .filter(|e| registry::lookup_ellipsoid(e.id()).is_some())
        .count();
    let units_implemented = proj_units
        .iter()
        .filter(|u| registry::lookup_unit(u.id()).is_some())
        .count();
    let pms_implemented = proj_pms
        .iter()
        .filter(|pm| registry::lookup_prime_meridian(pm.id()).is_some())
        .count();

    let subsystems = vec![
        SubsystemStatus {
            name: "Core Coordinate & Zero-Copy Batch/Chunk API".into(),
            status: "Implemented".into(),
            phase: "Phase 1".into(),
            notes: "Coord, CoordBufferMut, CoordBatchMut, CoordChunk".into(),
        },
        SubsystemStatus {
            name: "Pipelines (+proj=pipeline +step, push/pop)".into(),
            status: "Implemented".into(),
            phase: "Phase 1".into(),
            notes: "Static & dynamic pipelines, stack-allocated push/pop".into(),
        },
        SubsystemStatus {
            name: "PROJ-String Parser (+key=value, DMS)".into(),
            status: "Implemented".into(),
            phase: "Phase 1".into(),
            notes: "#![no_std] parser with byte-offset diagnostics".into(),
        },
        SubsystemStatus {
            name: "Built-in EPSG Catalog & Transformer".into(),
            status: "Partial".into(),
            phase: "Phase 1".into(),
            notes: "WGS84, NAD83, CGCS2000 GK, UTM, WebMercator, EPSG:2230/26946".into(),
        },
        SubsystemStatus {
            name: "Full EPSG/proj.db Catalog & Operation Planner".into(),
            status: "Planned".into(),
            phase: "Phase 2".into(),
            notes: "Generated compact catalog + optional runtime proj.db".into(),
        },
        SubsystemStatus {
            name: "WKT1 / WKT2 / PROJJSON Parsers".into(),
            status: "Planned".into(),
            phase: "Phase 2".into(),
            notes: "ISO-19111 serialization and parsing".into(),
        },
        SubsystemStatus {
            name: "Upstream .gie Conformance Suite".into(),
            status: "Planned".into(),
            phase: "Phase 3".into(),
            notes: "Automated execution of PROJ .gie test vectors".into(),
        },
        SubsystemStatus {
            name: "Grid Shifts (NTv2 / GeoTIFF / GTX)".into(),
            status: "Planned".into(),
            phase: "Phase 4".into(),
            notes: "hgridshift, vgridshift, deformation".into(),
        },
        SubsystemStatus {
            name: "Ellipsoidal Geodesics (Karney)".into(),
            status: "Planned".into(),
            phase: "Phase 4".into(),
            notes: "geod, geod_direct".into(),
        },
        SubsystemStatus {
            name: "SIMD Batch Kernels (f64x4 / f64x8)".into(),
            status: "Planned".into(),
            phase: "Future".into(),
            notes: "Overrides Operation::forward_batch / inverse_batch".into(),
        },
    ];

    Ok(CoverageReport {
        proj_version: p_info.version().clone(),
        operations_summary: CategorySummary {
            implemented: ops_implemented,
            proj_total: proj_ops.len(),
        },
        ellipsoids_summary: CategorySummary {
            implemented: ellps_implemented,
            proj_total: proj_ellps.len(),
        },
        units_summary: CategorySummary {
            implemented: units_implemented,
            proj_total: proj_units.len(),
        },
        prime_meridians_summary: CategorySummary {
            implemented: pms_implemented,
            proj_total: proj_pms.len(),
        },
        subsystems,
        operations,
        reference: ProjReferenceInventory {
            proj_version: p_info.version().clone(),
            ellipsoids: proj_ellps.iter().map(|e| e.id().clone()).collect(),
            units: proj_units.iter().map(|u| u.id().clone()).collect(),
            prime_meridians: proj_pms.iter().map(|p| p.id().clone()).collect(),
        },
    })
}

/// Renders a [`CoverageReport`] as Markdown
/// (`docs/reference/proj-coverage.md`).
#[must_use]
pub fn render_markdown(report: &CoverageReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# `pyxis-proj` PROJ Coverage Report\n");
    let _ = writeln!(
        out,
        "> Auto-generated by `cargo run -p pyxis-proj-parity -- --write` against PROJ `{}`.\n",
        report.proj_version
    );

    let _ = writeln!(out, "## Inventory Summary\n");
    let _ = writeln!(out, "| Category | Implemented | PROJ Total | Coverage |");
    let _ = writeln!(out, "| :--- | ---: | ---: | ---: |");
    for (label, s) in [
        ("Operations (`+proj=`)", &report.operations_summary),
        ("Ellipsoids (`+ellps=`)", &report.ellipsoids_summary),
        ("Linear Units (`+units=`)", &report.units_summary),
        ("Prime Meridians (`+pm=`)", &report.prime_meridians_summary),
    ] {
        let pct = if s.proj_total == 0 {
            0.0
        } else {
            (s.implemented as f64) * 100.0 / (s.proj_total as f64)
        };
        let _ = writeln!(
            out,
            "| {label} | {} | {} | {pct:.1}% |",
            s.implemented, s.proj_total
        );
    }

    let _ = writeln!(out, "\n## Subsystem Matrix\n");
    let _ = writeln!(out, "| Subsystem | Status | Target | Notes |");
    let _ = writeln!(out, "| :--- | :--- | :--- | :--- |");
    for sub in &report.subsystems {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            sub.name, sub.status, sub.phase, sub.notes
        );
    }

    let _ = writeln!(out, "\n## Implemented Operations\n");
    let _ = writeln!(
        out,
        "| Operation | Fwd | Inv | Ellps | Sphere | 3D | 4D | `no_std` | PROJ Description |"
    );
    let _ = writeln!(
        out,
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
    );
    let mark = |b: bool| if b { "x" } else { "-" };
    for op in report.operations.iter().filter(|o| o.implemented) {
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |",
            op.id,
            mark(op.forward),
            mark(op.inverse),
            mark(op.ellipsoidal),
            mark(op.spherical),
            mark(op.d3),
            mark(op.d4),
            mark(op.no_std),
            op.proj_description.replace('|', "\\|")
        );
    }

    let _ = writeln!(out, "\n## Pending PROJ Operations\n");
    let pending: Vec<&str> = report
        .operations
        .iter()
        .filter(|o| !o.implemented)
        .map(|o| o.id.as_str())
        .collect();
    let _ = writeln!(out, "{} operations remaining:\n", pending.len());
    let _ = writeln!(out, "`{}`", pending.join("`, `"));
    out
}

/// Returns the repository root directory from `CARGO_MANIFEST_DIR`.
#[must_use]
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("pyxis-proj-parity must live under rust/crates/")
        .to_path_buf()
}
