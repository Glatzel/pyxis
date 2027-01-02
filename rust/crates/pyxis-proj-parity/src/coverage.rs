//! Generates and verifies `docs/reference/proj-coverage.md` and
//! `docs/reference/proj-coverage.json` by comparing `pyxis_proj::registry`
//! against the frozen PROJ `9.9.1` reference snapshot in
//! `docs/reference/proj-coverage.json`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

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

/// Frozen reference PROJ inventory snapshot.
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

/// Generates a [`CoverageReport`] by combining the frozen PROJ reference
/// inventory in `docs/reference/proj-coverage.json` with live metadata from
/// `pyxis_proj::registry`.
///
/// # Errors
///
/// Returns an error if the reference snapshot cannot be read or parsed.
pub fn generate_report() -> mischief::Result<CoverageReport> {
    let snapshot_path = repo_root()
        .join("docs")
        .join("reference")
        .join("proj-coverage.json");
    let raw = fs::read_to_string(&snapshot_path)?.replace("\r\n", "\n");
    let snapshot: CoverageReport = serde_json::from_str(&raw)?;

    let mut impl_ops_map: BTreeMap<&'static str, &pyxis_proj::OpMeta> = BTreeMap::new();
    for meta in registry::operations() {
        impl_ops_map.insert(meta.id, *meta);
        for &alias in meta.aliases {
            impl_ops_map.insert(alias, *meta);
        }
    }

    let mut operations = Vec::with_capacity(snapshot.operations.len());
    let mut ops_implemented = 0usize;
    for op in &snapshot.operations {
        let meta = impl_ops_map.get(op.id.as_str()).copied();
        if meta.is_some() {
            ops_implemented += 1;
        }
        let caps = meta.map_or(OpCapabilities::default(), |m| m.capabilities);
        operations.push(OperationCoverage {
            id: op.id.clone(),
            proj_description: op.proj_description.clone(),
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

    let ellps_implemented = snapshot
        .reference
        .ellipsoids
        .iter()
        .filter(|id| registry::lookup_ellipsoid(id.as_str()).is_some())
        .count();
    let units_implemented = snapshot
        .reference
        .units
        .iter()
        .filter(|id| registry::lookup_unit(id.as_str()).is_some())
        .count();
    let pms_implemented = snapshot
        .reference
        .prime_meridians
        .iter()
        .filter(|id| registry::lookup_prime_meridian(id.as_str()).is_some())
        .count();

    Ok(CoverageReport {
        proj_version: snapshot.proj_version,
        operations_summary: CategorySummary {
            implemented: ops_implemented,
            proj_total: operations.len(),
        },
        ellipsoids_summary: CategorySummary {
            implemented: ellps_implemented,
            proj_total: snapshot.reference.ellipsoids.len(),
        },
        units_summary: CategorySummary {
            implemented: units_implemented,
            proj_total: snapshot.reference.units.len(),
        },
        prime_meridians_summary: CategorySummary {
            implemented: pms_implemented,
            proj_total: snapshot.reference.prime_meridians.len(),
        },
        subsystems: snapshot.subsystems,
        operations,
        reference: snapshot.reference,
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
