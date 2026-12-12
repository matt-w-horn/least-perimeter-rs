# Contributing to `least-perimeter`

Thank you for your interest in contributing to `least-perimeter`!

## Design Principles

1. **Zero external dependencies**: This crate intentionally depends only on the Rust standard
   library (`std`). Please keep `Cargo.toml` free of external crates.
2. **No `unsafe` code**: `#![forbid(unsafe_code)]` is enforced crate-wide via `Cargo.toml`.
3. **Deterministic execution**: Fixed seeds must produce bit-identical plans across runs. Avoid
   iterating over `HashMap` or `HashSet` in order-sensitive code paths; prefer `BTreeMap`,
   `BTreeSet`, or sorting keys before iteration.
4. **No panics in library code**: Return typed `SolverError` values instead of calling
   `.unwrap()`, `.expect()`, or `panic!()`.

## Development Workflow

Before opening a pull request, run the full local check suite:

```bash
# Formatting check
cargo fmt --all -- --check

# Strict Clippy lints (all + pedantic + nursery + panic/unwrap guards)
cargo clippy --all-targets --all-features -- -D warnings

# Unit, integration, and documentation tests
cargo test --all-targets --all-features
cargo test --doc

# Documentation build with zero warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features

# Release build & bundled Rhode Island example
cargo run --release --example solve_ri
```

## Pull Request Checklist

- [ ] Code compiles cleanly on Rust 1.87+ (MSRV).
- [ ] All public items have Rustdoc comments (`missing_docs = "warn"`).
- [ ] New solver behavior or bug fixes include deterministic unit or integration tests.
- [ ] `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test`, and `cargo doc` all pass.
- [ ] Commit messages follow concise imperative style (e.g., `Fix Dinic self-loop edge handling`).

## Licensing

By contributing, you agree that your contributions will be dual-licensed under the MIT License
and Apache License, Version 2.0, as specified in `LICENSE-MIT` and `LICENSE-APACHE`.
