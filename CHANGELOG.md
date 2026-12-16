# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-16

### Breaking Changes
- **Single-Metric `graph.txt` v3 Format:** Hardcoded DRA 2020 VTD WGS84 ellipsoidal geodesic perimeter (`dra_geod`), removing `Metric`, `Rule3Threshold`, `TigerGeod`, `DraHav`, duplicate TIGER planar dual edges, `sole_link_waiver`, and `l2_is_contig`. Replaced `WAIVERS` trailers with `POP_EXEMPT` (for Cobb County, GA).
- **Removed Obsolete CLI & Library API:** Removed `--metric`, `--rule3-threshold`, `--pure-perimeter`, `--also-1split`, `--relaxed-rule5`, `SolveOutcome::one_split_comparison`, and the obsolete 0-split `K >= 3` solver/prover subsystem (~2,450 lines removed). Added `--lock-whole-l1` (`SolveConfig::lock_whole_l1`).

### Added
- **Exact $O(V)$ Per-Block Forest Acyclicity (`src/graph.rs`):** Enforces Wasserman's Dec 15 FAQ Rule 4 (`splits_b <= k_b - 1` per whole-county block $\iff$ acyclic county–district bipartite forest) and Rule 5 (per-block MCD forest acyclicity across the 11 fully subdivided MCD states) across all LNS, Pass H, Rule 3, MBO, and validation paths.
- **Complete Donut-Hole Planar Dual-A* (`src/dual_cut.rs`) & Two-Level Exact Prover (`src/prover.rs`):** Evaluates 1-edge self-loops, 2-edge parallel digons, and $\ge 3$-edge interior/boundary-tangent cycles with 100% sound simple-path Pareto-subset dominance (`ExactSimpleDomTable`), primal-barrier trapped-population pruning, forced-edge reduction, and macro-first decomposition (proving Rhode Island globally optimal in `0.01s`, Maine in `0.00s`, New Hampshire in `0.01s`, Montana in `0.28s`, and West Virginia in `0.91s`).
- **Native `POP_EXEMPT` Decomposition (`src/lib.rs`, `src/rule3.rs`):** Locks exempt whole-county districts (Cobb County, GA per FAQ 7) with full `DistrictPool::merge_remapped` forwarding so set-partitioning receives all remainder basins.
- **Consolidated 10-Script Python Pipeline (`pipeline/`):** End-to-end DRA/TIGER ingest (including DRA default prison-adjusted `T_20_CENS_ADJ_Total` in `CA, MD, NJ, NV, PA, VA, WA`, VA enclaved independent city contraction, COUSUB congruence auditing in the 11 MCD states, and FAQ 4 non-contiguous land + seam water-block Dinic splitting), independent raw-data verification (`verify.py`), minimal-cycle set-partitioning (`set_partition_ultra.py`), unified seam/chain/water MIP polish (`polish_mip.py`), and exact HiGHS 2-seat & Benders certifiers (`exclude = ["pipeline/"]` keeps the Rust crate 0-dependency).

### Fixed
- **Rule 3 Exact Integer Arithmetic (`src/graph.rs`):** Replaced floating-point quota division with exact `i128` `(pop * seats) / total_pop` (FAQ 9: Cook County, IL `7 -> 6`, DeKalb County, GA `1 -> 0`).
- **Prover Bugs (`src/prover.rs`, `src/dual_cut.rs`):** Fixed inverted `strict_rule5` condition that previously skipped legal 1-MCD-split groupings in 2-seat counties (cutting New Hampshire by 13.48 mi to `800.48 mi`), stopped silently swallowing unproven dual subproblems via typed `DualAstarOutcome`, and made warm-start validation reject any non-compliant CSV.
- **Multi-Block Rule 3 & Forest-Safe LNS (`src/rule3.rs`, `src/micro_solver.rs`, `src/mbo_anneal.rs`):** Allowed balanced multi-component remainders after mega-county core carving, made Pass H strictly block-bridging (`block_id[d1] != block_id[d2]`), and routed G1/G2, water-unit polish, kicks, and MBO through centralized `StateGraph::is_feasible_plan`.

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
