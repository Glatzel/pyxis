# Agent workflow

Read this when starting a branch, changing validation, or preparing a PR. Root
[AGENTS.md](../AGENTS.md) remains authoritative.

## Choosing work

All future PRs and agent sessions **MUST** use a git worktree under `.worktree/<name>` rather than switching or creating branches in the main checkout.

| Request | Branch | Worktree | Pull request |
| --- | --- | --- | --- |
| GitHub issue number | `fix/<number>-<slug>` | `.worktree/fix-<number>-<slug>` | Read that issue via `gh issue view <number>`; include `Fixes #<number>`. |
| General feature or chore | `feat/<slug>` or `chore/<slug>` | `.worktree/<slug>` | Summarize scope, validation, and links in the PR body. |

```bash
git fetch origin
git worktree add -b "<branch>" ".worktree/<worktree>" origin/main
```

## Plans and archive

- Keep single-PR plans in the session and PR description. Create
  `docs/plans/<slug>.md` (Goal, Scope, Checklist, Files, Validation, Decisions)
  only for multi-PR initiatives, and `git mv` it to `docs/archive/plans/` when
  done.
- `docs/archive/` is cold storage: `.rgignore` excludes it from agent search,
  `scripts/check-doc-links.py` skips checking it, and active files must never
  link into it.

## Validation

Run checks scoped to the subprojects you touched:

```bash
# Documentation links
python3 scripts/check-doc-links.py

# Rust workspace (pure-Rust no_std + frozen PROJ golden-vector parity)
cd rust
cargo check -p pyxis --no-default-features --features libm
cargo check -p pyxis-fit --no-default-features --features libm
cargo check -p pyxis-nmea --no-default-features
cargo check -p pyxis-proj --no-default-features --features libm
cargo run -p pyxis-proj-parity -- --check && cargo test --workspace --all-features

# Python package
cd python
pixi run cargo clippy --all-targets -- -D warnings
pixi run maturin develop
pixi run pytest tests

# CLI tools
cd tools/pyxis-cli && cargo clippy --all-targets && cargo test
```

## Pull request handoff

```bash
git add <paths>
git commit -m "<type>: <summary>"
git push -u origin HEAD
gh pr create --base main --title "<type>: <summary>" --body "<body>"
```

Commit and PR titles must match `.github/semantic.yml` (`feat`, `fix`, `docs`,
`style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`).

## Where to look

- Workspace overview: [architecture/overview.md](architecture/overview.md)
- `pyxis-proj` engine: [architecture/pyxis-proj.md](architecture/pyxis-proj.md)
- Python bindings: [architecture/python-bindings.md](architecture/python-bindings.md)
- Roadmap: [roadmap.md](roadmap.md)
- Active plans: [plans/README.md](plans/README.md)
- PROJ coverage tracker: [reference/proj-coverage.md](reference/proj-coverage.md)
