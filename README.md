# `least-perimeter`

**Zero-dependency Rust solver and exact optimality certifier for least-perimeter U.S. Congressional redistricting (v2.0.0 — Dec 15, 2026 Competition FAQ).**

[![CI](https://github.com/matt-w-horn/least-perimeter-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/matt-w-horn/least-perimeter-rs/actions/workflows/ci.yml)
[![Rust 1.87+](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](https://www.rust-lang.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20external%20crates-brightgreen.svg)](#architecture--design-patterns)
[![Unsafe Code Forbidden](https://img.shields.io/badge/unsafe__code-forbid-blue.svg)](Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Citation: CFF 1.2.0](https://img.shields.io/badge/citation-CITATION.cff-informational.svg)](CITATION.cff)

`least-perimeter` computes minimum-perimeter single-member congressional district plans on 2020 U.S. Census Voting Tabulation Districts (VTDs) using Dave's Redistricting App (DRA 2020) geometries and WGS84 ellipsoidal geodesic boundary lengths. It enforces contiguity (including donut-hole districts), strict `±0.10%` population equality on each state's DRA default dataset, exact whole-county seats, per-block acyclic county-split forests, and per-block municipal-split forests in fully subdivided counties — and mathematically certifies exact global optimality for 2-seat states via planar dual-graph A* with sound simple-path Pareto dominance.

![Least-Perimeter U.S. Congressional Redistricting — All 44 Contested States](docs/images/us_44_states_atlas.png)

---

## Highlights

- **Pure Standard-Library Rust (`0` external crates):** Compiles offline in seconds with `#![forbid(unsafe_code)]`, panic-free error propagation (`SolverError`), and zero C/FFI toolchain requirements.
- **Exact Dec 15 FAQ Semantics:** Enforces $O(V)$ Union-Find per-block bipartite forest acyclicity for both Rule 4 (`<= k_b - 1` county splits per whole-county block) and Rule 5 (municipal sub-units in the 11 fully subdivided MCD states), exact `i128` Rule 3 quotas (`pop >= m * target_pop`), native `POP_EXEMPT` whole-county locking (Cobb County, GA), and interior donut-hole cuts.
- **Sub-Second Exact 2-Seat Certification (`src/prover.rs`, `src/dual_cut.rs`):** Two-level macro-first decomposition + forced-edge reduction + primal-barrier trapped-population pruning + sound simple-path Pareto-subset dominance (`ExactSimpleDomTable`) over outer-to-outer paths and 1/2/3+-edge interior/tangent donut cycles — certifying Maine in `0.00 s`, Rhode Island and New Hampshire in `0.01 s`, Montana in `0.28 s`, and West Virginia in `0.91 s`.
- **Deterministic Parallel Multi-Trajectory Search:** Combines graph-geodesic Kantorovich power diagrams (`src/power_diagram.rs`), zero-allocation county-tree SA with $O(K)$ leaf-peeling, Rule 3 multi-block core decomposition (`src/rule3.rs`), MBO annealing (`src/mbo_anneal.rs`), block-bridging Pass H and 2-opt/3-opt `ReCom` ILS (`src/micro_solver.rs`), exact Dinic `s`-`t` min-cut zero-population polishing (`src/maxflow.rs`), and `DistrictPool` JSONL export for downstream exact set-partitioning.
- **Companion 10-Script Python Pipeline (`pipeline/`):** Excluded from the zero-dependency Rust crate (`Cargo.toml`), providing DRA v07/v08 + TIGER COUSUB/TABBLOCK20 ingestion, independent raw-data verification (`verify.py`), minimal-cycle set-partitioning (`set_partition_ultra.py`), unified seam/chain/water-block Dinic MIP polishing (`polish_mip.py`), and HiGHS exact 2-seat & Benders certifiers.

---

## Competition Rules & National Results

Built for the **Least-Perimeter Redistricting Competition** (David Wasserman, 2026–2027, including the **December 15, 2026 Official FAQ**):

| Rule | Requirement (Dec 15, 2026 FAQ) | Enforcement in `least-perimeter` v2.0.0 |
| :--- | :--- | :--- |
| **Rule 1 — Contiguity & Units** | Single rook-contiguous components (donut-hole districts allowed; non-contiguous precincts & water precincts splittable into components/blocks). | Full VTD BFS (`StateGraph::all_districts_contiguous`), donut-aware `solve_dual_astar`, optional non-contig ingest splitting, and post-solve Dinic water-block min-cut (`pipeline/polish_mip.py`). |
| **Rule 2 — Population Balance** | Every district within `±0.10%` of ideal quota on DRA's default Congressional dataset (`T_20_CENS_ADJ_Total` in `CA, MD, NJ, NV, PA, VA, WA`; `T_20_CENS_Total` in the other 37 states). Cobb County, GA carries an explicit `0.1%` exception to remain whole. | Hard bounds `[lo_pop, hi_pop]` plus native `POP_EXEMPT` whole-county decomposition (`StateGraph::pop_exempt_whole_l1`, `--lock-whole-l1`). |
| **Rule 3 — Whole-County Seats** | A county/L1 unit with `pop >= m * target_pop` must contain at least `m` districts wholly inside it (Cook IL = 6, DeKalb GA = 0). | Exact integer `i128` `(pop * seats) / total_pop` in `StateGraph::compute_req_whole_seats` and multi-block Rule 3 core decomposition (`src/rule3.rs`). |
| **Rule 4 — Minimal County Splits** | No extra credit for fewer splits; each whole-county block of `k` districts may have at most `k - 1` county splits (equivalently, the county–district bipartite graph is an acyclic forest). Towns/cities are L1 in `CT, MA, RI`; VA enclaved independent cities merge with their enclosing county as indivisible units. | $O(V)$ Union-Find `StateGraph::satisfies_rule4_per_block` enforced in every LNS, Pass H, Rule 3, MBO, set-partitioning, and verification gate. |
| **Rule 5 — Minimal Sub-Unit Splits** | Applies only to counties fully subdivided into congruent municipalities/townships (`IL` 85 township counties, `IN, ME, MI, MN, NH, NJ, NY` outside NYC, `OH, PA, WI`), with multi-county cities split at county lines and per-block acyclic L2 forests. | Per-county TIGER `COUSUB` congruence audit in `pipeline/ingest.py`, zero-L2 fast path across the 30 non-MCD states + NYC, and per-block L2 forest verification in `StateGraph::satisfies_rule5`. |

### National Summary (All 44 Multi-District States, 429 Congressional Districts)

Across all **44 multi-district states (429 districts, $4,290 prize pool)**, `least-perimeter` v2.0.0 + `pipeline/` achieves **44 / 44 independent raw-data `PASS`** with a combined WGS84 geodesic perimeter of **`144,295.05 mi`** (`-1,502.28 mi` shorter than v1.1.0's `145,797.33 mi` even while repairing all 21 states disqualified by the Dec 15 FAQ — including all 7 prison-adjusted states, all 14 cyclic Rule 4 states, all 5 MCD-excess states, and keeping Cobb County, GA 100% whole). All **7 / 7 two-seat states** (`HI, ID, ME, MT, NH, RI, WV`) are mathematically certified **0.0000% globally optimal**.

![Showcase States — District Geometry and Whole-County Structure](docs/images/showcase_states.png)

---

## Architecture & Design Patterns

```mermaid
flowchart TD
    IN["graph.txt v3 (dra_geod) + geoids.txt"] --> IO["StateGraph::load (src/graph.rs)"]
    IO --> FACADE["Solver::solve Facade (src/lib.rs)"]
    FACADE -->|"POP_EXEMPT (Cobb GA)"| EX["Native Whole-County Lock + Remainder Stitch"]
    FACADE -->|"K = 2"| S2["2-Seat Solver + Two-Level Donut-Aware Dual-A* Prover (src/prover.rs)"]
    FACADE -->|"Rule 3 Mega-Counties"| R3["Multi-Block Rule 3 Core Decomposition + Power Diagrams (src/rule3.rs, src/power_diagram.rs)"]
    FACADE -->|"K >= 3 General"| SK["Acyclic County-Tree BitSet512 SA + O(K) Leaf-Peeling (src/macro_solver.rs)"]
    EX --> R3
    S2 --> MICRO["Rule 5 Carving + Zero-L2 Fast Path (src/micro_solver.rs)"]
    R3 --> MICRO
    SK --> MICRO
    MICRO --> DUAL["Planar Dual-A* + Simple-Path Pareto Dominance (src/dual_cut.rs)"]
    DUAL --> LNS["Block-Bridging Pass H + 2-Opt/3-Opt ReCom ILS + MBO + Dinic (src/micro_solver.rs, src/mbo_anneal.rs, src/maxflow.rs)"]
    LNS --> VAL["StateGraph::validate_plan + DRA CSV + DistrictPool JSONL (src/io.rs)"]
```

### Rust Crate Modules (`src/`, 0 External Dependencies)

| Module | Responsibility & Key Patterns |
| :--- | :--- |
| [`src/lib.rs`](src/lib.rs) | Public facade (`Solver`, `SolveOutcome`), `POP_EXEMPT` native decomposition with `DistrictPool::merge_remapped`, warm-start validation & ILS orchestration. |
| [`src/config.rs`](src/config.rs) | Typestate-validated `SolveConfig` / `SolveConfigBuilder` with `lock_whole_l1`, `prove`, `deep`, `ultra`, `trials_override`, and `lns_seconds`. |
| [`src/error.rs`](src/error.rs) | Typed `SolverError` enum implementing `std::error::Error` and `Display` (zero `.unwrap()`/`.expect()`/`panic!`). |
| [`src/cli.rs`](src/cli.rs) & [`src/main.rs`](src/main.rs) | Zero-dependency CLI parser returning `CliAction` (`Help`, `Version`, `Run`) and thin `ExitCode` binary. |
| [`src/graph.rs`](src/graph.rs) | Single-metric `graph.txt` v3 loader, exact `i128` Rule 3 quotas, $O(V)$ Union-Find `satisfies_rule4_per_block` & `satisfies_rule5`, `pop_exempt_whole_l1`, and `PlanValidation`. |
| [`src/bitset.rs`](src/bitset.rs) | Fixed-size 512-bit `[u64; 8]` set (`BitSet512`) with stack-allocated BFS contiguity checks. |
| [`src/heap.rs`](src/heap.rs) | Total-ordered `OrderedF64` (`f64::total_cmp`) and deterministic `MinHeapEntry<T>` priority-queue wrapper. |
| [`src/maxflow.rs`](src/maxflow.rs) | Exact blocking-flow Dinic max-flow / `s`-`t` min-cut solver for zero-population VTD polishing. |
| [`src/dual_cut.rs`](src/dual_cut.rs) | Planar dual-graph constrained shortest-path A* with spanning-tree flux, `ExactSimpleDomTable`, primal-barrier trapped-pop cutoff, forced-edge reduction, and complete 1/2/3+-edge & boundary-tangent donut-cycle search. |
| [`src/prover.rs`](src/prover.rs) | Two-level macro-first exact 2-seat certifier (`prove_2seat_exact_with_budget`) with dual-face macro adjacency, island bridge pinning, and explicit `proven_exhaustive` tracking. |
| [`src/power_diagram.rs`](src/power_diagram.rs) | Multi-source Dijkstra graph-geodesic power diagrams with damped Kantorovich dual ascent and Lloyd centroid recentering. |
| [`src/macro_solver.rs`](src/macro_solver.rs) | Exact 2-seat B&B warm seeder, zero-allocation bitmask county-tree SA with $O(K)$ leaf-peeling and block-bridging split-open moves, and hierarchical `K`-seat realization. |
| [`src/micro_solver.rs`](src/micro_solver.rs) | FNV-1a `CarveCache`, 2-way/`k`-way carving, block-aware Pass H (`block_id[d1] != block_id[d2]`), zero-L2 fast path, 2-opt/3-opt `ReCom` ILS, cyclic ejection, and water-unit polish. |
| [`src/mbo_anneal.rs`](src/mbo_anneal.rs) | Multi-basin MBO / spectral annealing with strict forest-acyclicity gating. |
| [`src/rule3.rs`](src/rule3.rs) | Mega-county Rule 3 decomposition, balanced multi-component remainder solving, recursive bisection with power-diagram fallback, and `DistrictPool` JSONL export. |
| [`src/io.rs`](src/io.rs) | `GEOID20` loaders (`.txt` and `metadata.json`), warm-start DRA CSV reader, and DRA CSV writer (`GEOID20,District`). |

### Companion Python Pipeline (`pipeline/`, Excluded from Crate)

- [`pipeline/state_config.py`](pipeline/state_config.py) — Canonical 44-state parameters (`PRISON_ADJ_STATES`, `MCD_11_STATES`, `TOWN_L1_STATES`, `POP_EXEMPT_WHOLE_L1`), `GraphV3` loader, bipartite cycle finder, and mixed VTD/block CSV I/O.
- [`pipeline/download_state.py`](pipeline/download_state.py) — Automated DRA `v07`/`v08` VTD + TIGER `COUSUB` / `TABBLOCK20` downloader.
- [`pipeline/ingest.py`](pipeline/ingest.py) — Builds `graph.txt` v3, runs per-county TIGER `COUSUB` congruence audits, contracts VA enclaved independent cities, optionally splits FAQ 4 non-contiguous land VTDs, and emits `POP_EXEMPT` trailers.
- [`pipeline/verify.py`](pipeline/verify.py) — Independent raw-data verifier across all 5 Dec 15 FAQ rules (`--all`, `--package`, plus `--dra-check` to cross-validate against DRA's official `rdapy` engine, Karney `GeographicLib` WGS84 perimeter, and live `dra2020/dra-types` dataset defaults).
- [`pipeline/set_partition_ultra.py`](pipeline/set_partition_ultra.py) — HiGHS exact set-partitioning MIP (up to 24,000 columns) with lazy minimal-cycle elimination cuts for both Rule 4 and Rule 5.
- [`pipeline/polish_mip.py`](pipeline/polish_mip.py) — Unified HiGHS seam MIP (up to 2,800 units), 3-district chain MIP (up to 700 VTDs), and FAQ 4 Tier 2 exact Dinic seam water-block min-cut polisher.
- [`pipeline/prove_2seat_exact.py`](pipeline/prove_2seat_exact.py) & [`pipeline/prove_kseat_benders.py`](pipeline/prove_kseat_benders.py) — Independent HiGHS SCF 2-seat certifier and `K = 3, 4` forest-cut Benders lower-bound certifier.
- [`pipeline/cloud_worker.py`](pipeline/cloud_worker.py) & [`pipeline/build_viz_bundle.py`](pipeline/build_viz_bundle.py) — Multi-seed EPYC worker orchestrator and 44-state visualization/election bundle generator.

---

## Quickstart

### Prerequisites

- **Rust `1.87+`** (tested on `rustc 1.100.0`). Zero external crates or system C libraries are required to build and test `least-perimeter`.
- Optional Python `3.12+` environment (`pip install -r pipeline/requirements.txt`) for data ingestion, independent verification, and HiGHS MIP polishing.

### 1. Build & Run the Bundled Rhode Island Example

Real 2020 Census data for **Rhode Island** (423 VTDs, 39 towns/cities, WGS84 geodesic edge lengths in `graph.txt` v3 format) is bundled in [`examples/data/`](examples/data/):

```bash
git clone https://github.com/matt-w-horn/least-perimeter-rs.git
cd least-perimeter-rs

# Build optimized release binary (opt-level = 3, fat LTO, single codegen unit)
cargo build --locked --release

# Run the self-contained Rhode Island exact optimality certification example
cargo run --locked --release --example solve_ri
```

Example output:

```text
[2-Seat 0-Split] Seed in 0.033s | cut=46.8051 mi | total=314.7159 mi | bnb_exhausted=true
[2-Seat 1-Split] Best in 0.322s (deep=false, ultra=false, threads=4) | cut=34.5739 mi | total=290.2536 mi | splits=1 | split_l1=18
[Prover 2-Seat] Done in 0.01s | total=290.2536 mi | cut=34.5739 mi | splits=1 | proven_optimal=true

=== Rhode Island Summary ===
Global optimum  : 290.2536 mi (cut 34.5739 mi, splits=1, proven=true)
Rule compliance : valid=true, contiguous=true, balanced=true (max dev 0.0134%), rule3=true, rule4_acyclic=true, rule5=true
DRA CSV preview (first 4 lines):
  GEOID20,District
  44001440101,1
  44001440102,1
  44001440103,1
```

### 2. Run the CLI

```bash
# Certify bundled Rhode Island to 0.0000% global optimality (including donut-hole check)
./target/release/least-perimeter \
  --graph examples/data/ri_graph.txt \
  --geoids examples/data/ri_geoids.txt \
  --prove \
  --out ri_districts.csv

# High-compute multi-core search with district-pool export for set-partitioning
./target/release/least-perimeter \
  --graph data/CA/graph.txt \
  --geoids data/CA/geoids.txt \
  --ultra \
  --threads 16 \
  --lns-seconds 60 \
  --trials 24 \
  --dump-pool ca_pool.jsonl \
  --out ca_districts.csv

# View all CLI flags
./target/release/least-perimeter --help
```

### 3. Use as a Rust Library

```rust
use least_perimeter::io::{format_dra_csv, load_geoids};
use least_perimeter::{SolveConfig, Solver, StateGraph};

fn main() -> least_perimeter::Result<()> {
    let graph = StateGraph::load("examples/data/ri_graph.txt")?;
    let geoids = load_geoids("examples/data/ri_geoids.txt")?;

    let config = SolveConfig::builder()
        .threads(4)
        .seed(42)
        .prove(true)
        .verbose(false)
        .build()?;

    let outcome = Solver::new(&graph, config).solve()?;
    let audit = graph.validate_plan(&outcome.primary.assign)?;
    assert!(audit.is_fully_valid());
    assert!(outcome.primary.proven_optimal);

    let csv = format_dra_csv(&geoids, &outcome.primary.assign)?;
    println!("Global optimum: {:.4} mi ({} rows)",
        outcome.primary.total_perim_miles(),
        csv.lines().count() - 1,
    );
    Ok(())
}
```

---

## Input & Output Data Formats

### Preprocessed `graph.txt` v3 Format

`StateGraph::load` reads a compact single-metric (`dra_geod` in meters) whitespace-delimited planar graph file with optional `POP_EXEMPT` trailer:

```text
<N> <M> <n_l1> <n_l2> <seats> <lo_pop> <hi_pop> <n_dv> <n_de>
# N VTD rows (0..N-1):
<pop> <l1_id> <l2_id> <is_water> <lon> <lat> <ext_dra_geod_m>
# M undirected rook-adjacency edge rows:
<u> <v> <w_dra_geod_m>
# n_dv dual vertex coordinates:
<dv_lon> <dv_lat>
# n_de planar dual edge rows (-1 denotes outer exterior face):
<u_dv> <v_dv> <left_face> <right_face> <w_dra_geod_m>
# Optional FAQ 7 trailer (e.g., Cobb County, GA):
POP_EXEMPT <count> <l1_idx_1> ...
```

### DRA Precinct Assignment CSV Output

`write_dra_csv` emits a UTF-8 CSV directly importable into Dave's Redistricting App (`Export/Import -> Precinct Assignment`):

```csv
GEOID20,District
44001440101,1
44001440102,1
```

> **Note on DRA Population Datasets (Dec 15 FAQ 5):** Leave DRA's default Congressional dataset untouched when importing. In the 7 states where DRA defaults to prison-adjusted Congressional counts (`CA`, `MD`, `NJ`, `NV`, `PA`, `VA`, `WA`), `pipeline/ingest.py` and `pipeline/verify.py` use `T_20_CENS_ADJ_Total`; the remaining 37 states use unadjusted `T_20_CENS_Total`.

---

## Measured Exact 2-Seat Certification Benchmarks

Measured on Linux x86_64 (`rustc 1.100.0`, `--release` with `opt-level = 3`, `lto = "fat"`, 4 worker threads):

| State | VTDs (`N`) | L1 / L2 Units | Total WGS84 Perimeter | Internal Cut | Prover Time | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Rhode Island** (bundled) | 423 | 39 towns / 0 | **290.2536 mi** | 34.5739 mi | **0.01 s** | **Proven optimal** (Rust Dual-A*) |
| **New Hampshire** | 326 | 10 counties / 259 MCDs | **800.4787 mi** | 98.6804 mi | **0.01 s** | **Proven optimal** (Rust Dual-A*, `-13.48 mi` vs. v1.1) |
| **Maine** | 591 | 16 counties / 530 MCDs | **1,410.1651 mi** | 151.0669 mi | **0.00 s** | **Proven optimal** (Rust Dual-A*) |
| **West Virginia** | 1,639 | 55 counties / 0 | **1,643.9750 mi** | 196.1059 mi | **0.91 s** | **Proven optimal** (Rust Dual-A*, `-46.33 mi` vs. v1.1) |
| **Montana** | 666 | 56 counties / 0 | **2,833.0863 mi** | 438.9889 mi | **0.28 s** | **Proven optimal** (Rust Dual-A*) |
| **Idaho** | 931 | 44 counties / 0 | **2,492.1311 mi** | 328.9871 mi | **3.70 s + HiGHS** | **Proven optimal** (Rust Dual-A* + HiGHS Ada, `-1.97 mi` vs. v1.1) |
| **Hawaii** | 1,083 | 5 counties / 0 | **1,560.3510 mi** | 74.8686 mi | HiGHS SCF | **Proven optimal** (Rule 3 Honolulu nested seat) |

---

## Code Quality, Linters & CI

This repository enforces strict Rust engineering standards via [`Cargo.toml`](Cargo.toml), [`rustfmt.toml`](rustfmt.toml), [`clippy.toml`](clippy.toml), [`deny.toml`](deny.toml), [`.editorconfig`](.editorconfig), and GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

- **`#![forbid(unsafe_code)]`** — zero `unsafe` blocks anywhere in the crate.
- **Strict Rustc & Clippy Lints:** `clippy::all`, `clippy::pedantic`, `clippy::nursery`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::dbg_macro`, `clippy::todo`, `clippy::unimplemented`, `missing_docs`, `missing_debug_implementations`, `rust_2018_idioms`, `unreachable_pub`, and `unused_qualifications`.
- **Complexity Caps (`clippy.toml`):** `too-many-arguments-threshold = 7`, `too-many-lines-threshold = 120`, `cognitive-complexity-threshold = 30`.
- **Supply-Chain & License Hygiene (`deny.toml`):** Verifies zero external crate dependencies and SPDX license compliance.

Run the complete local verification suite:

```bash
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets --all-features
cargo test --locked --doc
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --document-private-items
```

---

## Citations & References

### Citing This Software

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) (supported natively by GitHub's *"Cite this repository"* button):

```bibtex
@software{horn_least_perimeter_rs_2026,
  title   = {least-perimeter: Zero-Dependency Rust Solver and Exact Optimality Certifier for Least-Perimeter Congressional Redistricting},
  author  = {Horn, Matt},
  version = {2.0.0},
  year    = {2026},
  url     = {https://github.com/matt-w-horn/least-perimeter-rs},
  license = {MIT OR Apache-2.0}
}
```

### Academic & Algorithmic Literature

1. **County-Split Minimization & Whole-County Decomposition:**
   M. Shahmizad and A. Buchanan (2025). *Political Districting to Minimize County Splits.* **Operations Research**, 73(2): 752–774. DOI: [10.1287/opre.2023.0094](https://doi.org/10.1287/opre.2023.0094).
2. **Contiguity Modeling in Political Districting:**
   H. Validi, A. Buchanan, and E. Lykhovyd (2022). *Imposing Contiguity Constraints in Political Districting Models.* **Operations Research**, 70(2): 867–892. DOI: [10.1287/opre.2021.2141](https://doi.org/10.1287/opre.2021.2141).
3. **Recombination (`ReCom`) Districting Moves:**
   D. DeFord, M. Duchin, and J. Solomon (2021). *Recombination: A Family of Markov Chains for Redistricting.* **Harvard Data Science Review**, 3(1). DOI: [10.1162/99608f92.eb30390f](https://doi.org/10.1162/99608f92.eb30390f).
4. **WGS84 Ellipsoidal Geodesic Boundary Lengths:**
   C. F. F. Karney (2013). *Algorithms for geodesics.* **Journal of Geodesy**, 87(1): 43–55. DOI: [10.1007/s00190-012-0578-z](https://doi.org/10.1007/s00190-012-0578-z).
5. **Maximum-Flow / Minimum-Cut Zero-Population Polishing:**
   E. A. Dinic (1970). *Algorithm for solution of a problem of maximum flow in networks with power estimation.* **Soviet Mathematics Doklady**, 11: 1277–1280.
6. **Planar Dual-Graph Constrained Shortest-Path A\* Search:**
   P. E. Hart, N. J. Nilsson, and B. Raphael (1968). *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.* **IEEE Transactions on Systems Science and Cybernetics**, 4(2): 100–107. DOI: [10.1109/tssc.1968.300136](https://doi.org/10.1109/tssc.1968.300136).
7. **Simulated Annealing:**
   S. Kirkpatrick, C. D. Gelatt Jr., and M. P. Vecchi (1983). *Optimization by Simulated Annealing.* **Science**, 220(4598): 671–680. DOI: [10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671).
8. **Large Neighborhood Search (LNS):**
   P. Shaw (1998). *Using Constraint Programming and Local Search Methods to Solve Vehicle Routing Problems.* In **Principles and Practice of Constraint Programming — CP98** (LNCS 1520), pp. 417–431, Springer.
9. **Deterministic `xorshift64` PRNG:**
   G. Marsaglia (2003). *Xorshift RNGs.* **Journal of Statistical Software**, 8(14): 1–6. DOI: [10.18637/jss.v008.i14](https://doi.org/10.18637/jss.v008.i14).
10. **SplitMix64 Mixing Constants (Open-Addressed Flux Dominance Table):**
    G. L. Steele Jr., D. Lea, and C. H. Flood (2014). *Fast Splittable Pseudorandom Number Generators.* In **Proceedings of OOPSLA '14**, pp. 453–472, ACM. DOI: [10.1145/2660193.2660195](https://doi.org/10.1145/2660193.2660195).
11. **FNV-1a 64-Bit Non-Cryptographic Hash (County-Carve & District-Pool Signatures):**
    G. Fowler, L. C. Noll, and K.-P. Vo (1991/2012). *The FNV Non-Cryptographic Hash Algorithm.* [http://www.isthe.com/chongo/tech/comp/fnv/](http://www.isthe.com/chongo/tech/comp/fnv/).
12. **Power Diagrams & Weighted Voronoi Partitioning:**
    F. Aurenhammer (1987). *Power Diagrams: Properties, Algorithms and Applications.* **SIAM Journal on Computing**, 16(1): 78–96. DOI: [10.1137/0216006](https://doi.org/10.1137/0216006).
13. **Capacity-Constrained Power Diagrams (Semi-Discrete Optimal Transport):**
    F. Aurenhammer, F. Hoffmann, and B. Aronov (1998). *Minkowski-Type Theorems and Least-Squares Clustering.* **Algorithmica**, 20(1): 61–76.

### Competition, Platform & Data Sources

- **Competition Specification:** David Wasserman (`@Redistrict`), *Least-Perimeter Redistricting Competition* (2026–2027), [official rules document](https://docs.google.com/document/d/17kUsmMzgySYyJ4xTwX6voWUs9Lj_1-tQ0rFx-ziJbGM/edit?usp=sharing) and December 15, 2026 Official FAQ.
- **Redistricting Platform & Precinct Schema:** Dave's Redistricting App (DRA 2020), [davesredistricting.org](https://davesredistricting.org) and [github.com/dra2020](https://github.com/dra2020).
- **Geographic & Demographic Data:** U.S. Census Bureau (2021), *2020 Decennial Census P.L. 94-171 Redistricting Data Summary Files* and *2020 TIGER/Line Shapefiles*.

---

## Contributing & Changelog

- Contribution guidelines, lint requirements, and PR checklist: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Release history and refactoring changelog: [`CHANGELOG.md`](CHANGELOG.md)

## License

Dual-licensed under either of:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
