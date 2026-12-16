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
//! - [`micro_solver`]: Rule 5 county carving with FNV-1a memoization, 2-opt/3-opt `ReCom` LNS
//!   (`DeFord`, Duchin & Solomon, 2021; Shaw, 1998), and multi-trajectory Iterated Local Search.
//! - [`power_diagram`]: graph-geodesic balanced power diagrams (additively weighted Voronoi
//!   partitions via damped Kantorovich dual ascent and Lloyd recentering; Aurenhammer, 1987).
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
pub mod power_diagram;
pub mod prover;
pub mod rule3;

pub use config::{Metric, Rule3Threshold, SolveConfig, SolveConfigBuilder, METERS_PER_MILE};
pub use error::{Result, SolverError};
pub use graph::{DualEdge, PlanValidation, PrimalEdge, RawGraphData, StateGraph};
pub use macro_solver::{FullPlan, MacroSkeleton, MacroSolveOptions};
pub use micro_solver::{lns_kick_plan, lns_polish_full_plan_with_opts, CarveCache, LnsOptions};
pub use prover::{
    prove_0split_kseat_exact, prove_0split_kseat_exact_with_budget, prove_2seat_1split_exact,
    prove_2seat_1split_exact_with_budget,
};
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

#[allow(clippy::too_many_lines)]
fn polish_warm_start(
    g: &StateGraph,
    init_assign: &[usize],
    cfg: &SolveConfig,
    pool: Option<&DistrictPool>,
) -> Result<FullPlan> {
    let audit = g.validate_plan(init_assign)?;
    if !audit.contiguous || !audit.population_balanced || !audit.rule3_ok {
        return Err(SolverError::ValidationFailed(format!(
            "warm-start assignment is infeasible (contiguous={}, balanced={}, rule3={})",
            audit.contiguous, audit.population_balanced, audit.rule3_ok
        )));
    }
    if let Some(pl) = pool {
        pl.record_plan(g, init_assign);
    }

    let t0 = std::time::Instant::now();
    let init_perim = audit.total_perim_m / METERS_PER_MILE;
    let init_splits = audit.l1_splits;
    let n_threads = cfg.threads.max(1);
    let n_chains = n_threads.clamp(1, if cfg.ultra { 16 } else { 4 });
    let limit_s = cfg
        .lns_seconds
        .unwrap_or(if cfg.ultra { 180.0 } else { 60.0 });
    let max_rounds = if cfg.ultra { 10_000 } else { 40 };
    let max_splits_opt = cfg
        .max_splits
        .or_else(|| cfg.pure_perimeter.then_some(g.seats.saturating_sub(1)));
    let cache = CarveCache::new();

    if cfg.verbose {
        println!(
            "[Warm-Start LNS] Polishing initial plan ({init_perim:.4} mi, splits={init_splits}, max_splits={}, r3={}, r5={}) across {n_chains} parallel ILS trajectories (ultra={}, limit={limit_s:.0}s)...",
            max_splits_opt.unwrap_or(init_splits),
            audit.rule3_ok,
            audit.rule5_ok,
            cfg.ultra,
        );
    }
    if limit_s == 0.0 {
        return Ok(FullPlan {
            assign: init_assign.to_vec(),
            cut_m: audit.cut_m,
            total_perim_m: audit.total_perim_m,
            l1_splits: init_splits,
            proven_optimal: false,
            note: "Warm-start exact evaluation (lns_seconds=0)".to_string(),
        });
    }

    let mut slots: Vec<Option<FullPlan>> = vec![None; n_chains];
    std::thread::scope(|s| {
        let cache_ref = &cache;
        for (cid, slot) in slots.iter_mut().enumerate() {
            s.spawn(move || {
                let chain_start = std::time::Instant::now();
                let mut cur_assign = init_assign.to_vec();
                let mut best_assign = cur_assign.clone();
                let mut best_cut = g.cut_length(&best_assign);
                let base_seed = cfg.seed ^ (cid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);

                // Chains 0..4 begin with pure steepest descent from init_assign;
                // chains 4..n_chains immediately explore distinct kicked basins in ultra mode.
                if cfg.ultra && cid >= 4 && limit_s >= 5.0 {
                    let _ = lns_kick_plan(
                        g,
                        &mut cur_assign,
                        cfg.strict_rule5,
                        max_splits_opt,
                        0.025,
                        base_seed ^ 0x4b1c_5eed,
                        pool,
                    );
                }

                let mut ils_iter = 0u64;
                loop {
                    let rem_s = limit_s - chain_start.elapsed().as_secs_f64();
                    if rem_s <= 0.05 {
                        break;
                    }
                    let nc = lns_polish_full_plan_with_opts(
                        g,
                        &mut cur_assign,
                        LnsOptions {
                            strict_rule5: cfg.strict_rule5,
                            max_splits: max_splits_opt,
                            max_rounds,
                            limit_s: rem_s,
                            ultra: cfg.ultra,
                            seed: base_seed ^ ils_iter.wrapping_mul(0x517c_c1b7_2722_0a95),
                        },
                        Some(cache_ref),
                        pool,
                    );
                    if let Some(pl) = pool {
                        pl.record_plan(g, &cur_assign);
                    }
                    if nc + 1e-6 < best_cut {
                        best_cut = nc;
                        best_assign.clone_from(&cur_assign);
                    }

                    // If converged before wall-clock budget in ultra mode, escape basin and continue!
                    if !cfg.ultra
                        || limit_s < 5.0
                        || chain_start.elapsed().as_secs_f64() >= limit_s * 0.90
                    {
                        break;
                    }
                    ils_iter += 1;
                    // Alternate kicking from the chain's global best vs. current basin
                    if ils_iter % 2 == 1 {
                        cur_assign.clone_from(&best_assign);
                    }
                    let kicked = lns_kick_plan(
                        g,
                        &mut cur_assign,
                        cfg.strict_rule5,
                        max_splits_opt,
                        0.03,
                        base_seed ^ ils_iter.wrapping_mul(0x94d0_49bb_1331_11eb),
                        pool,
                    );
                    if !kicked {
                        break;
                    }
                }

                let tot = g.total_perimeter(&best_assign);
                let sp = g.count_l1_splits(&best_assign);
                if let Some(pl) = pool {
                    pl.record_plan(g, &best_assign);
                }
                *slot = Some(FullPlan {
                    assign: best_assign,
                    cut_m: best_cut,
                    total_perim_m: tot,
                    l1_splits: sp,
                    proven_optimal: false,
                    note: "Warm-start multi-basin ILS ultra LNS".to_string(),
                });
            });
        }
    });

    let mut plans: Vec<FullPlan> = slots.into_iter().flatten().collect();
    plans.sort_by(|a, b| a.cut_m.total_cmp(&b.cut_m));
    let best = plans.into_iter().next().ok_or_else(|| {
        SolverError::NoFeasiblePlan("warm-start LNS produced no plan".to_string())
    })?;
    if cfg.verbose {
        let delta = init_perim - best.total_perim_miles();
        println!(
            "[Warm-Start LNS] Finished in {:.2}s | {:.4} mi -> {:.4} mi (saved {delta:+.4} mi, splits={})",
            t0.elapsed().as_secs_f64(),
            init_perim,
            best.total_perim_miles(),
            best.l1_splits,
        );
    }
    Ok(best)
}

fn plan_is_better(cand: &FullPlan, incumbent: &FullPlan, pure_perimeter: bool) -> bool {
    if pure_perimeter {
        cand.cut_m + 1e-6 < incumbent.cut_m
    } else {
        cand.l1_splits < incumbent.l1_splits
            || (cand.l1_splits == incumbent.l1_splits && cand.cut_m + 1e-6 < incumbent.cut_m)
    }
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
    #[allow(clippy::too_many_lines)]
    pub fn solve(&self) -> Result<SolveOutcome> {
        self.config.validate()?;
        let g = self.graph;
        let cfg = &self.config;

        let pool_storage = cfg.dump_pool_path.as_ref().map(|_| DistrictPool::new());
        let pool_ref = pool_storage.as_ref();

        let warm_plan = if let Some(ref init_assign) = cfg.init_assign {
            Some(polish_warm_start(g, init_assign, cfg, pool_ref)?)
        } else {
            None
        };

        if cfg.polish_only {
            let primary = warm_plan.ok_or_else(|| {
                SolverError::InvalidConfig("--polish-only requires init_assign".to_string())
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
            return Ok(SolveOutcome {
                primary,
                one_split_comparison: None,
                pool_size,
            });
        }

        let macro_opts = MacroSolveOptions {
            max_splits_override: cfg.max_splits,
            strict_rule5: cfg.strict_rule5,
            pure_perimeter: cfg.pure_perimeter,
            also_1split: cfg.also_1split,
            deep: cfg.deep,
            ultra: cfg.ultra,
            trials_override: cfg.trials_override,
            lns_seconds: cfg.lns_seconds,
            threads: cfg.threads,
            seed: cfg.seed,
            verbose: cfg.verbose,
        };

        let prove_budget_2seat = if cfg.ultra { 25_000_000 } else { 3_000_000 };
        let prove_budget_0split = if cfg.ultra { 20_000_000 } else { 4_000_000 };

        let (mut winner, one_split_comparison) = if g.seats == 1 {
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
            if let Some(ref wp) = warm_plan {
                if wp.l1_splits == 1
                    && p1
                        .as_ref()
                        .is_none_or(|cur| plan_is_better(wp, cur, cfg.pure_perimeter))
                {
                    p1 = Some(wp.clone());
                }
            }
            if cfg.prove
                && (p0.is_none() || cfg.also_1split)
                && !g.req_whole_seats.iter().any(|&m| m >= 1)
            {
                let (p1_cert, _) = prove_2seat_1split_exact_with_budget(
                    g,
                    p1,
                    cfg.strict_rule5,
                    prove_budget_2seat,
                    cfg.threads,
                    cfg.verbose,
                );
                p1 = p1_cert;
            }
            if p0.is_some() {
                (p0, p1)
            } else {
                (p1, None)
            }
        } else {
            let mut plan = macro_solver::solve_kseat_hierarchical(g, &macro_opts, pool_ref);
            if let Some(wp) = warm_plan {
                if plan
                    .as_ref()
                    .is_none_or(|cur| plan_is_better(&wp, cur, cfg.pure_perimeter))
                {
                    plan = Some(wp);
                }
            }
            if cfg.prove {
                if let Some(p) = plan.take() {
                    if p.l1_splits == 0 && !p.proven_optimal {
                        let (cert, _) = prove_0split_kseat_exact_with_budget(
                            g,
                            p,
                            prove_budget_0split,
                            cfg.threads,
                            cfg.verbose,
                        );
                        plan = Some(cert);
                    } else {
                        plan = Some(p);
                    }
                }
            }
            (plan, None)
        };

        if let Some(ref wp) = cfg.init_assign {
            if let Some(pl) = pool_ref {
                pl.record_plan(g, wp);
            }
        }

        let primary = winner.take().ok_or_else(|| {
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
