# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-12

### Added
- Standalone zero-dependency Rust library (`least_perimeter`) and CLI (`least-perimeter`).
- Typed `SolverError` error handling and `SolveConfig::builder()` ergonomic configuration API.
- `Solver` facade supporting full 5-rule optimization, exact 0-split branch-and-bound optimality
  certification (`Prover`), multi-level Rule 3 whole-county containment (`Rule3Threshold`),
  dual-graph shortest-path / A* boundary cuts, and multi-threaded `std::thread::scope` search.
- Exact live DRA CSV writer (`GEOID20,District` header, Unix LF) and dual-format GEOID loader
  (plain text `.txt` and `metadata.json`).
- Bundled 423-VTD Rhode Island example (`examples/solve_ri.rs`) and end-to-end integration tests
  verifying optimality, 1-split perimeter reduction, deterministic reproducibility, and CSV output.
- Strict lint configuration (`clippy::{all, pedantic, nursery}`, `forbid(unsafe_code)`,
  `missing_docs`, `unwrap_used`, `expect_used`, `panic`), `rustfmt.toml`, `deny.toml`, and GitHub
  Actions CI workflow.

### Fixed
- Guarded `Dinic::max_flow(s, s)` against infinite loops and `add_undirected_edge(u, u, cap)`
  against self-corrupting residual twin indices; switched flow accumulation to `saturating_add`.
- Replaced non-deterministic `HashMap` iteration in macro adjacency construction, Rule 5 sub-unit
  grouping, and `DistrictPool` JSONL export with deterministic `BTreeMap` / sorted ordering.
- Replaced non-canonical `PartialOrd`/`Ord` heap wrappers in dual-graph search with reusable
  `MinHeapEntry` backed by `f64::total_cmp`.
- Replaced unchecked `(lo + hi) / 2` midpoint arithmetic with overflow-safe `i64::midpoint`.
- Fixed duplicate `if`/`else if` depth heuristic branch and unchecked district bounds indexing in
  `rule3.rs`, plus safe recovery from poisoned `Mutex` guards.
- Corrected DRA CSV export header from `GEOID,DISTRICT` to live DRA's `GEOID20,District`.
