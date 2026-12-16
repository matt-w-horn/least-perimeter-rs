# `least-perimeter`

**Zero-dependency Rust solver and exact optimality certifier for least-perimeter U.S. Congressional redistricting.**

[![CI](https://github.com/matt-w-horn/least-perimeter-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/matt-w-horn/least-perimeter-rs/actions/workflows/ci.yml)
[![Rust 1.87+](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](https://www.rust-lang.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20external%20crates-brightgreen.svg)](#architecture--design-patterns)
[![Unsafe Code Forbidden](https://img.shields.io/badge/unsafe__code-forbid-blue.svg)](Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Citation: CFF 1.2.0](https://img.shields.io/badge/citation-CITATION.cff-informational.svg)](CITATION.cff)

`least-perimeter` computes minimum-perimeter single-member congressional district plans directly on 2020 U.S. Census Voting Tabulation Districts (VTDs), enforcing contiguity, strict `±0.10%` population equality, whole-county seats, minimal county splits, and minimal municipal/sub-unit splits — and produces mathematical global-optimality proofs via planar dual-graph A*, `BitSet512` branch-and-bound, and combinatorial pigeonhole pruning.

![Least-Perimeter U.S. Congressional Redistricting — All 44 Contested States](docs/images/us_44_states_atlas.png)

---

## Highlights

- **Pure Standard-Library Rust (`0` external crates):** Compiles offline in seconds with `#![forbid(unsafe_code)]`, panic-free error propagation (`SolverError`), and zero C/FFI toolchain requirements.
- **Exact & Hierarchical Solvers:** Combines graph-geodesic Kantorovich power diagrams (`src/power_diagram.rs`), planar dual-graph constrained shortest-path A* (Discrete Green's Theorem spanning-tree flux), 512-bit SIMD-friendly bitset branch-and-bound, zero-allocation county-tree simulated annealing with $O(K)$ leaf-peeling feasibility checks, Rule 3 mega-county decomposition, FNV-1a memoized Rule 5 micro-carving, multi-trajectory 2-opt/3-opt `ReCom` Iterated Local Search (ILS), and exact Dinic `s`-`t` min-cut zero-population polishing.
- **Mathematical Optimality Certification:** Includes a dedicated certification module ([`src/prover.rs`](src/prover.rs)) that proves exact global optimality for 0-split plans (`K >= 2`) via zero-false-pruning dual enumeration and pigeonhole-bounded branch-and-bound, as well as 2-seat 1-split certification.
- **Deterministic Parallel Execution:** Uses `std::thread::scope` with per-thread output slots and `BTreeMap` canonical ordering so identical seeds yield bit-reproducible plans regardless of thread scheduling.
- **Live DRA-Compatible Exports:** Writes Precinct Assignment CSV files with the exact `GEOID20,District` header and 1-based district labels expected by [Dave's Redistricting App (DRA 2020)](https://davesredistricting.org).

---

## Competition Rules & National Results

Built for the **Least-Perimeter Redistricting Competition** (David Wasserman, 2026–2027), the solver directly encodes all five redistricting constraints:

| Rule | Requirement | Enforcement in `least-perimeter` |
| :--- | :--- | :--- |
| **Rule 1 — Contiguity** | Every district must be a single rook-contiguous component (water-bridge aware) without splitting VTDs. | Checked at every move via `BitSet512` BFS (`src/bitset.rs`) and full VTD BFS (`StateGraph::all_districts_contiguous`). |
| **Rule 2 — Population Balance** | Every district within `±0.10%` of ideal quota using unadjusted 2020 Census **Total Population**. | Hard bounds `[lo_pop, hi_pop]` in all primal, dual, carving, and validation passes. |
| **Rule 3 — Whole-County Seats** | A county/L1 unit with population `>= m × quota` (or `min_pop`) must contain at least `m` districts wholly within it. | Exact Rule 3 core decomposition (`src/rule3.rs`) supporting both `target` and `min_pop` thresholds. |
| **Rule 4 — Minimal County Splits** | Do not split counties (towns/cities in New England) more than necessary (`0`-split when feasible, or up to `K - 1` cap). | Exact whole-county cluster detection, deep 0-split solver, and configurable `--max-splits` / `--pure-perimeter` modes. |
| **Rule 5 — Minimal Sub-Unit Splits** | Preserve municipalities / Level-2 places (each contiguous component treated independently when annexed exclaves occur). | Hierarchical municipal-unit contraction with strict and relaxed fallback carving (`src/micro_solver.rs`). |

### Showcase States (District Geometry & County Boundaries)

![Showcase States — District Geometry and Whole-County Structure](docs/images/showcase_states.png)

### Rule 4 County-Split Trade-Offs & Population Compliance

Across all **44 multi-district states (429 congressional districts)**, optimizing under the Rule 4 `K - 1` split ceiling reduces aggregate WGS84 geodesic perimeter from `171,720.25 mi` (strict minimum splits) to **`145,797.33 mi`** (`-25,922.92 mi` vs. strict minimum splits; `-14,367.22 mi` below v1.0.0), with **44 / 44 states achieving zero Rule 3 waivers**, **429 / 429 districts (100%)** strictly inside `±0.100%` population deviation, **all 7 / 7 two-seat states (`HI`, `ID`, `ME`, `MT`, `NH`, `RI`, `WV`) mathematically proven 0.0000% globally optimal**, and a nationwide median seam tortuosity of **`τ = 1.117`** (within ~12% of straight Euclidean chords across real VTD polygons, with `TX = 1.08`, `FL/PA/NC = 1.12`, and `CA = 1.15`).

![Rule 4 County-Split Trade-offs and Population Deviation Distribution](docs/images/rule4_and_deviations.png)

---

## Architecture & Design Patterns

```mermaid
flowchart TD
    IN["graph.txt + geoids (.txt / metadata.json)"] --> IO["StateGraph::load_with_threshold (src/graph.rs)"]
    IO --> FACADE["Solver::solve Facade (src/lib.rs)"]
    FACADE -->|"K = 2"| S2["2-Seat Exact Solver: Dual-A* + BitSet512 B&B (src/macro_solver.rs)"]
    FACADE -->|"Rule 3 Mega-Counties"| R3["Rule 3 Core Decomposition + Power Diagrams (src/rule3.rs, src/power_diagram.rs)"]
    FACADE -->|"K >= 3 General"| SK["County-Tree BitSet512 SA + O(K) Leaf-Peeling (src/macro_solver.rs)"]
    S2 --> MICRO["Rule 5 County Carving + FNV-1a Cache (src/micro_solver.rs)"]
    R3 --> MICRO
    SK --> MICRO
    MICRO --> DUAL["Planar Dual-Graph A* + Green's Theorem Flux (src/dual_cut.rs)"]
    DUAL --> LNS["Multi-Trajectory 2-Opt/3-Opt ReCom ILS + Dinic Polish (src/micro_solver.rs, src/maxflow.rs)"]
    LNS --> PROVE["Optional Exact Optimality Certifier (src/prover.rs)"]
    PROVE --> VAL["StateGraph::validate_plan + DRA GEOID20,District CSV (src/io.rs)"]
```

### Module Structure

| Module | Responsibility & Key Patterns |
| :--- | :--- |
| [`src/lib.rs`](src/lib.rs) | Public crate facade (`Solver`, `SolveOutcome`), warm-start multi-trajectory ILS orchestration, re-exports, and crate-level docs. |
| [`src/config.rs`](src/config.rs) | Typestate-validated `SolveConfig` / `SolveConfigBuilder`, `Metric` (`dra_geod`, `dra_hav`, `tiger_geod`), and `Rule3Threshold`. |
| [`src/error.rs`](src/error.rs) | Typed `SolverError` enum implementing `std::error::Error` and `Display` (zero panicking `.unwrap()`/`.expect()` in library code). |
| [`src/cli.rs`](src/cli.rs) & [`src/main.rs`](src/main.rs) | Zero-dependency argument parser returning `CliAction` (`Help`, `Version`, `Run`) and thin `ExitCode`-returning binary. |
| [`src/graph.rs`](src/graph.rs) | `StateGraph` loader, deterministic `BTreeMap` macro-adjacency aggregation, `u128` bitmasks, L2-promoted subgraphs, and `PlanValidation` auditor. |
| [`src/bitset.rs`](src/bitset.rs) | Fixed-size 512-bit `[u64; 8]` set (`BitSet512`) with `IntoIterator`, bitwise traits, and stack-allocated BFS contiguity checks. |
| [`src/heap.rs`](src/heap.rs) | Total-ordered `OrderedF64` (`f64::total_cmp`) and deterministic `MinHeapEntry<T>` priority-queue wrapper. |
| [`src/maxflow.rs`](src/maxflow.rs) | Exact blocking-flow Dinic max-flow / `s`-`t` min-cut solver (guarded against `s == t` and self-loops) for zero-population VTD polishing. |
| [`src/dual_cut.rs`](src/dual_cut.rs) | Planar dual-graph constrained shortest-path A* using spanning-tree flux (Discrete Green's Theorem), `FastFluxTable` (SplitMix64 hashing), deterministic `xorshift64` PRNG, and multi-start primal SA. |
| [`src/power_diagram.rs`](src/power_diagram.rs) | Multi-source Dijkstra graph-geodesic power diagrams (additively weighted Voronoi partitions) with damped Kantorovich dual ascent, Lloyd centroid recentering, `want_pop` fine-tuning, and municipal-unit preservation. |
| [`src/macro_solver.rs`](src/macro_solver.rs) | Exact 2-seat B&B, zero-allocation bitmask county-tree SA with $O(K)$ tree-flow leaf-peeling, deep `(2+2)`/`(1+3)` 0-split search, and hierarchical `K`-seat realization. |
| [`src/micro_solver.rs`](src/micro_solver.rs) | Rule 5 sub-unit contraction, thread-safe FNV-1a `CarveCache`, 2-way & `k`-way county carving, `lns_kick_plan`, and 2-opt/3-opt `ReCom` ILS full-plan polisher. |
| [`src/rule3.rs`](src/rule3.rs) | Mega-county Rule 3 core/spillover decomposition, recursive `K`-way bisection with geodesic power-diagram fallback, and deterministic `BTreeMap`-backed `DistrictPool` JSONL exporter. |
| [`src/prover.rs`](src/prover.rs) | Exact mathematical certifier: `prove_2seat_1split_exact` and `prove_0split_kseat_exact` (with exact pigeonhole cut bound $\max(2C/r, C/2)$ for $r$ remaining seats). |
| [`src/io.rs`](src/io.rs) | `GEOID20` loaders (`.txt` and `metadata.json`), warm-start DRA CSV reader, DRA CSV serializer (`GEOID20,District`), and whole-county cluster subgraph extractor. |

---

## Quickstart

### Prerequisites

- **Rust `1.87+`** (tested on `rustc 1.100.0`). No external crates or system C libraries are required.

### 1. Build & Run the Bundled Rhode Island Example

Real 2020 Census data for **Rhode Island** (423 VTDs, 39 towns/cities, WGS84 geodesic edge lengths) is bundled in [`examples/data/`](examples/data/) so you can run the solver immediately with zero downloads:

```bash
git clone https://github.com/matt-w-horn/least-perimeter-rs.git
cd least-perimeter-rs

# Build optimized release binary (opt-level = 3, fat LTO, single codegen unit)
cargo build --locked --release

# Run the self-contained Rhode Island library example
cargo run --locked --release --example solve_ri
```

Example output:

```text
[2-Seat 0-Split] Found in 0.123s | cut=46.8051 mi | total=314.7159 mi | proven_optimal=true (contracted_leaf=true)
[2-Seat 1-Split] Best in 1.464s (deep=false, threads=2) | cut=34.5739 mi | total=290.2536 mi | split_l1=18

=== Rhode Island Summary ===
0-split optimum : 314.7159 mi (cut 46.8051 mi, splits=0, proven=true)
Rule compliance : contiguous=true, balanced=true (max dev 0.0821%), rule3=true, rule5=true
1-split compare : 290.2536 mi (cut 34.5739 mi, savings 24.46 mi)
DRA CSV preview (first 4 lines):
  GEOID20,District
  44001440101,2
  44001440102,2
  44001440103,2
```

### 2. Run the CLI

```bash
# Solve bundled Rhode Island with exact optimality certification and 1-split comparison
./target/release/least-perimeter \
  --graph examples/data/ri_graph.txt \
  --geoids examples/data/ri_geoids.txt \
  --also-1split \
  --prove \
  --out ri_districts.csv

# Solve a 4-seat state (e.g., Kansas) for proven-optimal 0-split districts
./target/release/least-perimeter \
  --graph path/to/KS/graph.txt \
  --geoids path/to/KS/metadata.json \
  --max-splits 0 \
  --prove \
  --out ks_0split.csv

# Warm-start multi-trajectory ultra ILS polish with district-pool export
./target/release/least-perimeter \
  --graph path/to/CA/graph.txt \
  --geoids path/to/CA/metadata.json \
  --init-csv path/to/CA_baseline.csv \
  --polish-only \
  --ultra \
  --threads 16 \
  --lns-seconds 180 \
  --dump-pool ca_pool.jsonl \
  --out ca_polished.csv

# View all CLI flags
./target/release/least-perimeter --help
```

### 3. Use as a Rust Library

```rust
use least_perimeter::io::{format_dra_csv, load_geoids};
use least_perimeter::{Metric, SolveConfig, Solver, StateGraph};

fn main() -> least_perimeter::Result<()> {
    let graph = StateGraph::load("examples/data/ri_graph.txt", Metric::DraGeod)?;
    let geoids = load_geoids("examples/data/ri_geoids.txt")?;

    let config = SolveConfig::builder()
        .threads(4)
        .seed(42)
        .also_one_split(true)
        .verbose(false)
        .build()?;

    let outcome = Solver::new(&graph, config).solve()?;
    let report = graph.validate_plan(&outcome.primary.assign)?;
    assert!(report.is_fully_valid());

    let csv = format_dra_csv(&geoids, &outcome.primary.assign)?;
    println!("Perimeter: {:.4} mi (proven={})",
        outcome.primary.total_perim_miles(),
        outcome.primary.proven_optimal,
    );
    println!("CSV rows: {}", csv.lines().count() - 1);
    Ok(())
}
```

---

## Input & Output Data Formats

### Preprocessed `graph.txt` Input Format

`StateGraph::load` reads a compact whitespace-delimited planar graph file representing a state's VTDs, Level-1 units (counties, or municipalities in New England), Level-2 units (places/sub-units), and shared border lengths in meters:

```text
<N> <K> <L1> <L2> <EXT_HAV_M> <EXT_DRA_GEOD_M> <EXT_TIGER_GEOD_M>
# N VTD rows (0..N-1):
<pop> <l1_id> <l2_id> <ext_hav> <ext_dra_geod> <ext_tiger_geod> <cx> <cy> <is_water>
<M>
# M undirected rook-adjacency edge rows:
<u> <v> <w_hav> <w_dra_geod> <w_tiger_geod> <is_bridge>
```

### DRA Precinct Assignment CSV Output

`write_dra_csv` emits a UTF-8 CSV directly importable into Dave's Redistricting App (`Export/Import -> Precinct Assignment`):

```csv
GEOID20,District
44001440101,2
44001440102,2
```

> **Note on DRA Population Datasets:** Competition scoring uses unadjusted 2020 Census **Total Population**. In prisoner-reallocated states (`CA`, `MD`, `NJ`, `NV`, `VA`, `WA`), DRA defaults congressional maps to `Total Pop (Adj) 2020`; switch the map's dataset setting to unadjusted `Total Pop 2020` when verifying exports inside DRA.

---

## Measured Benchmarks

Measured on Linux x86_64 (`rustc 1.100.0`, `--release` with `opt-level = 3`, `lto = "fat"`, 2 worker threads):

| Instance | Seats (`K`) | VTDs (`N`) | Counties / Towns (`L1`) | Mode | Total WGS84 Perimeter | Internal Cut | Wall Time | Status |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **Rhode Island** (bundled) | 2 | 423 | 39 towns | 0-split exact (`Dual-A*` + `BitSet512` B&B) | **314.7159 mi** | 46.8051 mi | **0.12 s** | **Proven optimal** |
| **Rhode Island** (bundled) | 2 | 423 | 39 towns | 1-split (`Dual-A*` + Rule 5 carve + LNS) | **290.2536 mi** | 34.5739 mi | **1.48 s** | **Proven optimal** (`-24.46 mi`) |
| **Kansas** | 4 | 4,240 | 105 counties | 0-split `(2+2)` Dual-A* discovery | **2,670.1255 mi** | 710.7159 mi | **5.10 s** | Global optimum found |
| **Kansas** | 4 | 4,240 | 105 counties | Exact 0-split optimality certificate (`--prove`) | **2,670.1255 mi** | 710.7159 mi | **1.71 s** | **Proven optimal** |

---

## Code Quality, Linters & CI

This repository enforces strict, production-grade Rust engineering standards via [`Cargo.toml`](Cargo.toml), [`rustfmt.toml`](rustfmt.toml), [`clippy.toml`](clippy.toml), [`deny.toml`](deny.toml), [`.editorconfig`](.editorconfig), and GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

- **`#![forbid(unsafe_code)]`** — zero `unsafe` blocks anywhere in the crate.
- **Strict Rustc & Clippy Lints:** `clippy::all`, `clippy::pedantic`, `clippy::nursery`, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::dbg_macro`, `clippy::todo`, `clippy::unimplemented`, `missing_docs`, `missing_debug_implementations`, `rust_2018_idioms`, `unreachable_pub`, and `unused_qualifications`.
- **Complexity Caps (`clippy.toml`):** `too-many-arguments-threshold = 7`, `too-many-lines-threshold = 120`, `cognitive-complexity-threshold = 30`.
- **Supply-Chain & License Hygiene (`deny.toml`):** Verifies zero external crate dependencies and SPDX license compliance.

Run the complete local verification suite:

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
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
  version = {1.1.0},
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

- **Competition Specification:** David Wasserman (`@Redistrict`), *Least-Perimeter Redistricting Competition* (2026–2027), [official rules document](https://docs.google.com/document/d/17kUsmMzgySYyJ4xTwX6voWUs9Lj_1-tQ0rFx-ziJbGM/edit?usp=sharing).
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
