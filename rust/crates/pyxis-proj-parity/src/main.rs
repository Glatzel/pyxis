use std::fs;

use pyxis_proj_parity::coverage::{generate_report, render_markdown, repo_root};

fn main() -> mischief::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check_only = args.iter().any(|a| a == "--check");
    let write = args.iter().any(|a| a == "--write");

    let report = generate_report()?;
    let md = render_markdown(&report);
    let json = format!("{}\n", serde_json::to_string_pretty(&report)?);

    let root = repo_root();
    let docs_dir = root.join("docs").join("reference");
    let md_path = docs_dir.join("proj-coverage.md");
    let json_path = docs_dir.join("proj-coverage.json");

    if check_only {
        let existing_md = fs::read_to_string(&md_path)
            .unwrap_or_default()
            .replace("\r\n", "\n");
        let existing_json = fs::read_to_string(&json_path)
            .unwrap_or_default()
            .replace("\r\n", "\n");
        if existing_md != md || existing_json != json {
            mischief::bail!(
                "PROJ coverage docs are out of date; run `cargo run -p pyxis-proj-parity -- --write`"
            );
        }
        println!("PROJ coverage docs are up to date.");
        return Ok(());
    }

    if write || args.is_empty() {
        fs::create_dir_all(&docs_dir)?;
        fs::write(&md_path, md)?;
        fs::write(&json_path, json)?;
        println!(
            "Wrote {} and {} ({}/{} operations implemented)",
            md_path.display(),
            json_path.display(),
            report.operations_summary.implemented,
            report.operations_summary.proj_total
        );
    }

    Ok(())
}
