# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-15

### Added
- **Graph-Geodesic Power Diagrams (`src/power_diagram.rs`):** Multi-source Dijkstra additively
  weighted Voronoi partitioning coupled with damped Kantorovich dual ascent, Lloyd centroid
  recentering, `want_pop` population fine-tuning, anti-oscillation cooldown, and municipal-unit
  preservation for high-seat (`K >= 4`) seeding and Rule 3 core decomposition.
- **Warm-Start & Multi-Trajectory Iterated Local Search (`--init-csv`, `--polish-only`, `--ultra`,
  `--trials`, `--lns-seconds`):** Up to 16 parallel ILS trajectories with basin-escaping
  `lns_kick_plan`, 3-opt ReCom moves, and FNV-1a district pool harvesting for external exact
  set-partitioning.
- **Exact `--locked` CI Enforcement:** Updated `.github/workflows/ci.yml` to run Clippy, tests,
  release builds, and rustdoc with `--locked`.

### Fixed
- **Rule 3 Mega-County Decomposition (`src/rule3.rs`, `src/graph.rs`):** Preserved real
  `promoted_contig` and `promoted_indiv` flags across L2-promoted subgraphs, scaled Kantorovich
  dual steps by `diam / sqrt(k)` with clamped relative error, kept small contiguous municipalities
  (`<= lo_pop / 3`) intact in power-diagram seeding, and added a `k <= 6` geodesic power-diagram
  fallback in `recurse_bisect_once` (resolving California's Rule 3 feasibility collapse and
  cutting CA perimeter by nearly 4,000 miles).
- **Debug-Mode Seed Mixing Overflow:** Switched 64-bit seed multipliers in `lib.rs`,
  `macro_solver.rs`, and `rule3.rs` to `wrapping_mul`.
- **Dual-Cut, Prover & LNS Hardening:** Tightened bounds, deterministic tie-breaking, and
  error-propagation paths across `dual_cut.rs`, `macro_solver.rs`, `micro_solver.rs`, `io.rs`,
  and `prover.rs`.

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
