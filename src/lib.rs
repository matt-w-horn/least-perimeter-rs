//! Zero-dependency Rust solver and exact optimality certifier for least-perimeter
//! congressional redistricting.
//!
//! `least_perimeter` partitions a state's Voting Tabulation District (VTD) graph into `K`
//! congressional districts minimizing total district perimeter (`state_ext_w + 2 * cut_length`)
//! subject to the five Least-Perimeter Redistricting Competition rules:
//!
//! 1. **Contiguity**: every district is contiguous under Dave's Redistricting App (DRA) adjacency.
//! 2. **Population Equality**: every district population lies within `±0.1%` of `total_pop / K`.
//! 3. **Whole-County Containment**: any Level-1 unit whose population qualifies for `m >= 1`
//!    districts must wholly contain at least `m` districts (configurable via [`Rule3Threshold`]).
//! 4. **County/Town Split Discipline**: minimize Level-1 splits (`<= K - 1` ceiling; exact 0-split
//!    certification where feasible).
//! 5. **Sub-Unit Preservation**: preserve contiguous Level-2 municipalities/MCDs and indivisible
//!    enclaves (such as Virginia independent cities) inside split counties.
//!
//! # Architecture
//!
//! - [`bitset::BitSet512`]: 64-byte cache-line bitset for ~25–40 ns contiguity checks up to 512 units.
//! - [`maxflow::Dinic`]: exact blocking-flow `s`-`t` min-cut (Dinic, 1970) for zero-population polishing.
//! - [`dual_cut`]: planar dual-graph constrained shortest-path A* (Hart, Nilsson & Raphael, 1968)
//!   with Discrete Green's Theorem spanning-tree flux, plus multi-start primal SA.
//! - [`macro_solver`]: exact [`bitset::BitSet512`] branch-and-bound, zero-allocation bitmask county-tree SA
//!   with O(K) stack leaf-peeling (inspired by Shahmizad & Buchanan, 2025), and deep 0-split search.
//! - [`micro_solver`]: Rule 5 county carving with FNV-1a memoization and exact 2-opt `ReCom` LNS
//!   (`DeFord`, Duchin & Solomon, 2021; Shaw, 1998).
//! - [`rule3`]: mega-county interior core carving, recursive balanced bisection, and deterministic
//!   [`rule3::DistrictPool`] export.
//! - [`prover`]: exact global optimality certification for 2-seat 1-split and `K`-seat 0-split maps.
//!
//! # Quick Example
//!
//! ```no_run
//! use least_perimeter::{Metric, SolveConfig, Solver, StateGraph};
//!
//! # fn main() -> least_perimeter::Result<()> {
//! let graph = StateGraph::load("examples/data/ri_graph.txt", Metric::DraGeod)?;
//! let config = SolveConfig::builder()
//!     .threads(2)
//!     .seed(42)
//!     .verbose(false)
//!     .build()?;
//!
//! let outcome = Solver::new(&graph, config).solve()?;
//! let audit = graph.validate_plan(&outcome.primary.assign)?;
//! assert!(audit.contiguous && audit.population_balanced);
//! println!(
//!     "Total perimeter: {:.2} mi (proven optimal: {})",
//!     outcome.primary.total_perim_miles(),
//!     outcome.primary.proven_optimal,
//! );
//! # Ok(())
//! # }
//! ```

pub mod bitset;
pub mod cli;
pub mod config;
pub mod dual_cut;
pub mod error;
pub mod graph;
pub mod heap;
pub mod io;
pub mod macro_solver;
pub mod maxflow;
pub mod micro_solver;
pub mod prover;
pub mod rule3;

pub use config::{Metric, Rule3Threshold, SolveConfig, SolveConfigBuilder, METERS_PER_MILE};
pub use error::{Result, SolverError};
pub use graph::{DualEdge, PlanValidation, PrimalEdge, RawGraphData, StateGraph};
pub use macro_solver::{FullPlan, MacroSkeleton, MacroSolveOptions};
pub use prover::{prove_0split_kseat_exact, prove_2seat_1split_exact};
pub use rule3::{DistrictPool, PooledDistrict, Rule3SolveOptions};

/// Complete output of a [`Solver::solve`] invocation.
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    /// Winning districting plan under the configured rules and objective.
    pub primary: FullPlan,
    /// Optional 1-split comparison plan for 2-seat states that also admit a 0-split optimum.
    pub one_split_comparison: Option<FullPlan>,
    /// Number of unique legal districts exported to `dump_pool_path` (`0` if pool export disabled).
    pub pool_size: usize,
}

/// High-level facade coordinating graph solving, exact proving, and district pool export.
#[derive(Clone, Debug)]
pub struct Solver<'a> {
    graph: &'a StateGraph,
    config: SolveConfig,
}

impl<'a> Solver<'a> {
    /// Creates a new [`Solver`] bound to `graph` and `config`.
    #[must_use]
    pub const fn new(graph: &'a StateGraph, config: SolveConfig) -> Self {
        Self { graph, config }
    }

    /// Executes the full solving (and optional proving) pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidConfig`] if configuration is invalid,
    /// [`SolverError::NoFeasiblePlan`] if no legal plan is found, or [`SolverError::Io`]
    /// if exporting the optional district pool fails.
    pub fn solve(&self) -> Result<SolveOutcome> {
        self.config.validate()?;
        let g = self.graph;
        let cfg = &self.config;

        let pool_storage = cfg.dump_pool_path.as_ref().map(|_| DistrictPool::new());
        let pool_ref = pool_storage.as_ref();

        let macro_opts = MacroSolveOptions {
            max_splits_override: cfg.max_splits,
            strict_rule5: cfg.strict_rule5,
            pure_perimeter: cfg.pure_perimeter,
            also_1split: cfg.also_1split,
            deep: cfg.deep,
            threads: cfg.threads,
            seed: cfg.seed,
            verbose: cfg.verbose,
        };

        let (winner, one_split_comparison) = if g.seats == 1 {
            let plan = FullPlan {
                assign: vec![0usize; g.n],
                cut_m: 0.0,
                total_perim_m: g.state_ext_w,
                l1_splits: 0,
                proven_optimal: true,
                note: "Single-seat whole-county cluster (0.00% optimal)".to_string(),
            };
            (Some(plan), None)
        } else if g.seats == 2 {
            let (p0, mut p1) = macro_solver::solve_2seat_exact(g, &macro_opts, pool_ref);
            if cfg.prove
                && (p0.is_none() || cfg.also_1split)
                && !g.req_whole_seats.iter().any(|&m| m >= 1)
            {
                let (p1_cert, _) =
                    prove_2seat_1split_exact(g, p1, cfg.strict_rule5, cfg.threads, cfg.verbose);
                p1 = p1_cert;
            }
            if p0.is_some() {
                (p0, p1)
            } else {
                (p1, None)
            }
        } else {
            let mut plan = macro_solver::solve_kseat_hierarchical(g, &macro_opts, pool_ref);
            if cfg.prove {
                if let Some(p) = plan.take() {
                    if p.l1_splits == 0 && !p.proven_optimal {
                        let (cert, _) = prove_0split_kseat_exact(g, p, cfg.threads, cfg.verbose);
                        plan = Some(cert);
                    } else {
                        plan = Some(p);
                    }
                }
            }
            (plan, None)
        };

        let primary = winner.ok_or_else(|| {
            SolverError::NoFeasiblePlan(format!(
                "no feasible {}-seat plan found for graph with {} VTDs",
                g.seats, g.n
            ))
        })?;

        let mut pool_size = 0usize;
        if let (Some(path), Some(pl)) = (cfg.dump_pool_path.as_ref(), pool_ref) {
            pl.record_plan(g, &primary.assign);
            pl.write_jsonl(path)?;
            pool_size = pl.len();
            if cfg.verbose {
                println!(
                    ">>> Exported {pool_size} unique valid districts to {}",
                    path.display()
                );
            }
        }

        Ok(SolveOutcome {
            primary,
            one_split_comparison,
            pool_size,
        })
    }
}
