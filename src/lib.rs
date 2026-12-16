//! Zero-dependency Rust solver and exact optimality certifier for least-perimeter
//! congressional redistricting under the December 15, 2026 competition rules.
//!
//! `least_perimeter` partitions a state's Voting Tabulation District (VTD) graph into `K`
//! congressional districts minimizing total district perimeter (`state_ext_w + 2 * cut_length`)
//! using DRA WGS84 ellipsoidal geodesic boundary lengths subject to the five competition rules:
//!
//! 1. **Contiguity**: every district is contiguous under Dave's Redistricting App (DRA) adjacency
//!    (donut-hole districts are explicitly permitted).
//! 2. **Population Equality**: every non-exempt district population lies within `±0.1%` of
//!    `total_pop / K` on DRA's default dataset (with explicit whole-county exceptions such as
//!    Cobb County, GA via `POP_EXEMPT` / [`SolveConfig::lock_whole_l1`]).
//! 3. **Whole-County Containment**: any Level-1 unit with `county_pop >= m * (total_pop / K)`
//!    (exact integer `i128` arithmetic) must wholly contain at least `m` districts.
//! 4. **Per-Block Acyclic Split Ceiling**: every whole-county block of `k_b` districts has at most
//!    `k_b - 1` county/town splits (acyclic county–district forest; no credit for fewer splits).
//! 5. **Sub-Unit Preservation**: in fully subdivided congruent MCD counties (the 11 MCD states),
//!    municipal splits inside each split county also obey per-block forest acyclicity (`<= k_c - 1`).
//!
//! # Architecture
//!
//! - [`bitset::BitSet512`]: 64-byte cache-line bitset for ~25–40 ns contiguity checks up to 512 units.
//! - [`maxflow::Dinic`]: exact blocking-flow `s`-`t` min-cut (Dinic, 1970) for zero-population polishing.
//! - [`dual_cut`]: complete donut-hole-aware planar dual-graph constrained shortest-path A*
//!   (Hart, Nilsson & Raphael, 1968) with MWST Discrete Green's flux and sound walk-dominance certification.
//! - [`macro_solver`]: exact [`bitset::BitSet512`] branch-and-bound, two-pass O(K) arc-consistent
//!   tree belief propagation, and zero-allocation bitmask county-tree SA (Shahmizad & Buchanan, 2025).
//! - [`micro_solver`]: collision-free budget-aware county carving, block-bridging 2-opt/3-opt `ReCom`
//!   (`DeFord`, Duchin & Solomon, 2021; Shaw, 1998), Dinic water cuts, and multi-basin ILS.
//! - [`power_diagram`]: perimeter-normalized graph-geodesic balanced power diagrams (Aurenhammer, 1987).
//! - [`rule3`]: mega-county interior core carving, multi-block remainder decomposition, recursive
//!   balanced bisection, and deterministic [`rule3::DistrictPool`] export.
//! - [`prover`]: exact global optimality certification for 2-seat states (0-split, 1-split, donuts,
//!   and bridge-pinned islands).
//!
//! # Quick Example
//!
//! ```no_run
//! use least_perimeter::{SolveConfig, Solver, StateGraph};
//!
//! # fn main() -> least_perimeter::Result<()> {
//! let graph = StateGraph::load("examples/data/ri_graph.txt")?;
//! let config = SolveConfig::builder()
//!     .threads(2)
//!     .seed(42)
//!     .prove(true)
//!     .verbose(false)
//!     .build()?;
//!
//! let outcome = Solver::new(&graph, config).solve()?;
//! let audit = graph.validate_plan(&outcome.primary.assign)?;
//! assert!(audit.is_fully_valid());
//! println!(
//!     "Total perimeter: {:.4} mi (proven optimal: {})",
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

pub use config::{METERS_PER_MILE, SolveConfig, SolveConfigBuilder};
pub use error::{Result, SolverError};
pub use graph::{DualEdge, PlanValidation, PrimalEdge, RawGraphData, Rule4BlockAudit, StateGraph};
pub use macro_solver::{FullPlan, MacroSkeleton, MacroSolveOptions};
pub use micro_solver::{
    CarveCache, CarveKey, LnsOptions, lns_kick_plan, lns_polish_full_plan_with_opts,
};
pub use prover::{prove_2seat_exact, prove_2seat_exact_with_budget};
pub use rule3::{DistrictPool, PooledDistrict, Rule3SolveOptions};

use std::borrow::Cow;
use std::collections::HashSet;

/// Complete output of a [`Solver::solve`] invocation.
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    /// Winning districting plan minimizing total WGS84 geodesic perimeter under all FAQ rules.
    pub primary: FullPlan,
    /// Number of unique legal districts exported to `dump_pool_path` (`0` if pool export disabled).
    pub pool_size: usize,
}

/// High-level facade coordinating graph solving, exact proving, and district pool export.
#[derive(Clone, Debug)]
pub struct Solver<'a> {
    graph: &'a StateGraph,
    config: SolveConfig,
}

fn run_warm_start_chain(
    g: &StateGraph,
    init_assign: &[usize],
    cfg: &SolveConfig,
    cid: usize,
    limit_s: f64,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
) -> FullPlan {
    let max_rounds = if cfg.ultra { 10_000 } else { 40 };
    let chain_start = std::time::Instant::now();
    let mut cur_assign = init_assign.to_vec();
    let mut best_assign = cur_assign.clone();
    let mut best_cut = g.cut_length(&best_assign);
    let base_seed = cfg.seed ^ (cid as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);

    if cfg.ultra && cid >= 4 && limit_s >= 5.0 {
        let _ = lns_kick_plan(g, &mut cur_assign, 0.025, base_seed ^ 0x4b1c_5eed, pool);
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
                max_rounds,
                limit_s: rem_s,
                ultra: cfg.ultra,
                seed: base_seed ^ ils_iter.wrapping_mul(0x517c_c1b7_2722_0a95),
            },
            Some(cache),
            pool,
        );
        if let Some(pl) = pool {
            pl.record_plan(g, &cur_assign);
        }
        if nc + 1e-6 < best_cut && g.is_feasible_plan(&cur_assign) {
            best_cut = nc;
            best_assign.clone_from(&cur_assign);
        }

        if !cfg.ultra || limit_s < 5.0 || chain_start.elapsed().as_secs_f64() >= limit_s * 0.90 {
            break;
        }
        ils_iter += 1;
        if ils_iter % 2 == 1 {
            cur_assign.clone_from(&best_assign);
        }
        if !lns_kick_plan(
            g,
            &mut cur_assign,
            0.03,
            base_seed ^ ils_iter.wrapping_mul(0x94d0_49bb_1331_11eb),
            pool,
        ) {
            break;
        }
    }

    let tot = g.total_perimeter(&best_assign);
    let sp = g.count_l1_splits(&best_assign);
    if let Some(pl) = pool {
        pl.record_plan(g, &best_assign);
    }
    FullPlan {
        assign: best_assign,
        cut_m: best_cut,
        total_perim_m: tot,
        l1_splits: sp,
        proven_optimal: false,
        note: "Warm-start multi-basin ILS ultra LNS".to_string(),
    }
}

fn polish_warm_start(
    g: &StateGraph,
    init_assign: &[usize],
    cfg: &SolveConfig,
    pool: Option<&DistrictPool>,
) -> Result<FullPlan> {
    let audit = g.validate_plan(init_assign)?;
    if !audit.is_fully_valid() {
        return Err(SolverError::ValidationFailed(format!(
            "warm-start assignment violates competition rules (contiguous={}, balanced={}, pop_exempt={}, rule3={}, rule4_acyclic={}, rule5={})",
            audit.contiguous,
            audit.population_balanced,
            audit.pop_exempt_ok,
            audit.rule3_ok,
            audit.rule4_acyclic,
            audit.rule5_ok,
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
    let cache = CarveCache::new();

    if cfg.verbose {
        println!(
            "[Warm-Start LNS] Polishing initial plan ({init_perim:.4} mi, splits={init_splits}, blocks={}) across {n_chains} parallel ILS trajectories (ultra={}, limit={limit_s:.0}s)...",
            audit.rule4_blocks, cfg.ultra,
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
                *slot = Some(run_warm_start_chain(
                    g,
                    init_assign,
                    cfg,
                    cid,
                    limit_s,
                    cache_ref,
                    pool,
                ));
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

fn find_vtd_components(g: &StateGraph, vtds: &[usize]) -> Vec<Vec<usize>> {
    let vset: HashSet<usize> = vtds.iter().copied().collect();
    let mut vis: HashSet<usize> = HashSet::with_capacity(vtds.len());
    let mut comps = Vec::new();
    for &start in vtds {
        if !vis.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut stk = vec![start];
        while let Some(u) = stk.pop() {
            comp.push(u);
            for e in &g.adj[u] {
                if vset.contains(&e.to) && vis.insert(e.to) {
                    stk.push(e.to);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

/// Native FAQ 7 decomposition: locks each `pop_exempt_whole_l1` county (e.g., Cobb County, GA)
/// as its own dedicated whole-county district, extracts the complementary subgraph(s) inheriting
/// statewide `[lo_pop, hi_pop]` and `req_whole_seats`, solves them, and stitches back cleanly.
fn solve_with_pop_exempt_decomposition(
    g: &StateGraph,
    cfg: &SolveConfig,
    pool: Option<&DistrictPool>,
) -> Result<FullPlan> {
    let locked_l1s: Vec<usize> = (0..g.n_l1).filter(|&c| g.pop_exempt_whole_l1[c]).collect();
    let rem_seats = g.seats.checked_sub(locked_l1s.len()).ok_or_else(|| {
        SolverError::NoFeasiblePlan(format!(
            "{} pop-exempt locked counties exceed {} seats",
            locked_l1s.len(),
            g.seats
        ))
    })?;

    if cfg.verbose {
        println!(
            "[POP_EXEMPT] Locking {} whole-county district(s) ({locked_l1s:?}) and solving remaining {rem_seats} seat(s) with <= {} splits...",
            locked_l1s.len(),
            rem_seats.saturating_sub(1),
        );
    }

    let mut full_assign = vec![usize::MAX; g.n];
    for (idx, &c) in locked_l1s.iter().enumerate() {
        for &v in &g.macro_vtds[c] {
            full_assign[v] = rem_seats + idx;
        }
    }

    let rem_vtds: Vec<usize> = (0..g.n).filter(|&v| full_assign[v] == usize::MAX).collect();
    if rem_seats == 0 {
        if !rem_vtds.is_empty() {
            return Err(SolverError::NoFeasiblePlan(
                "unassigned VTDs remain when all seats are pop-exempt locked".to_string(),
            ));
        }
    } else {
        let comps = find_vtd_components(g, &rem_vtds);
        let mut comp_seats: Vec<(Vec<usize>, usize)> = Vec::with_capacity(comps.len());
        let mut sum_k = 0usize;
        for comp in comps {
            let cp: i64 = comp.iter().map(|&v| g.pop[v]).sum();
            let kc = (1..=rem_seats)
                .find(|&k| cp >= (k as i64) * g.lo_pop && cp <= (k as i64) * g.hi_pop)
                .ok_or_else(|| {
                    SolverError::NoFeasiblePlan(format!(
                        "pop-exempt remainder component (pop={cp}) cannot fit an integer seat count"
                    ))
                })?;
            sum_k += kc;
            comp_seats.push((comp, kc));
        }
        if sum_k != rem_seats {
            return Err(SolverError::NoFeasiblePlan(format!(
                "pop-exempt remainder components sum to {sum_k} seats != {rem_seats}"
            )));
        }

        let mut next_d = 0usize;
        let mut all_proven = true;
        for (ci, (comp_vtds, kc)) in comp_seats.into_iter().enumerate() {
            let (sub_g, map_v) = g.extract_subgraph(&comp_vtds, kc, false)?;
            let mut sub_cfg = cfg.clone();
            sub_cfg.init_assign = None;
            sub_cfg.polish_only = false;
            sub_cfg.lock_whole_l1.clear();
            sub_cfg.dump_pool_path = None;
            sub_cfg.seed = cfg.seed ^ ((ci as u64 + 1) * 0x517c_c1b7);
            let sub_pool = pool.map(|_| DistrictPool::new());
            let sub_out = Solver::new(&sub_g, sub_cfg).solve_with_pool(sub_pool.as_ref())?;
            if let (Some(dst_pool), Some(sp)) = (pool, sub_pool.as_ref()) {
                dst_pool.merge_remapped(g, sp, &map_v);
            }
            all_proven &= sub_out.primary.proven_optimal;
            for (i, &orig_v) in map_v.iter().enumerate() {
                full_assign[orig_v] = next_d + sub_out.primary.assign[i];
            }
            next_d += kc;
        }
        if next_d != rem_seats {
            return Err(SolverError::NoFeasiblePlan(
                "pop-exempt stitch seat mismatch".to_string(),
            ));
        }
        let _ = all_proven;
    }

    let audit = g.validate_plan(&full_assign)?;
    if !audit.is_fully_valid() {
        return Err(SolverError::ValidationFailed(format!(
            "stitched pop-exempt plan failed validation (contig={}, bal={}, exempt={}, r3={}, r4={}, r5={})",
            audit.contiguous,
            audit.population_balanced,
            audit.pop_exempt_ok,
            audit.rule3_ok,
            audit.rule4_acyclic,
            audit.rule5_ok,
        )));
    }
    if let Some(pl) = pool {
        pl.record_plan(g, &full_assign);
    }
    Ok(FullPlan {
        assign: full_assign,
        cut_m: audit.cut_m,
        total_perim_m: audit.total_perim_m,
        l1_splits: audit.l1_splits,
        proven_optimal: false,
        note: format!(
            "Native POP_EXEMPT decomposition ({} locked + {rem_seats} solved)",
            locked_l1s.len()
        ),
    })
}

fn export_pool_if_configured(
    g: &StateGraph,
    cfg: &SolveConfig,
    pool: Option<&DistrictPool>,
    assign: &[usize],
) -> Result<usize> {
    if let (Some(path), Some(pl)) = (cfg.dump_pool_path.as_ref(), pool) {
        pl.record_plan(g, assign);
        pl.write_jsonl(path)?;
        let pool_size = pl.len();
        if cfg.verbose {
            println!(
                ">>> Exported {pool_size} unique valid districts to {}",
                path.display()
            );
        }
        return Ok(pool_size);
    }
    Ok(0)
}

impl<'a> Solver<'a> {
    /// Creates a new [`Solver`] bound to `graph` and `config`.
    #[must_use]
    pub const fn new(graph: &'a StateGraph, config: SolveConfig) -> Self {
        Self { graph, config }
    }

    /// Executes the full solving (and optional exact proving) pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidConfig`] if configuration is invalid,
    /// [`SolverError::NoFeasiblePlan`] if no legal plan is found, [`SolverError::ValidationFailed`]
    /// if a warm-start CSV violates competition rules, or [`SolverError::Io`] if pool export fails.
    pub fn solve(&self) -> Result<SolveOutcome> {
        self.solve_with_pool(None)
    }

    fn solve_with_pool(&self, external_pool: Option<&DistrictPool>) -> Result<SolveOutcome> {
        self.config.validate()?;
        let cfg = &self.config;

        // Merge any `cfg.lock_whole_l1` overrides without mutating `self.graph`.
        let needs_lock = cfg
            .lock_whole_l1
            .iter()
            .any(|&c| c >= self.graph.n_l1 || !self.graph.pop_exempt_whole_l1[c]);
        let g_cow: Cow<'_, StateGraph> = if needs_lock {
            let mut owned = self.graph.clone();
            owned.set_pop_exempt_whole_l1(&cfg.lock_whole_l1)?;
            Cow::Owned(owned)
        } else {
            Cow::Borrowed(self.graph)
        };
        let g: &StateGraph = g_cow.as_ref();

        let owned_pool = if external_pool.is_none() && cfg.dump_pool_path.is_some() {
            Some(DistrictPool::new())
        } else {
            None
        };
        let pool_ref = external_pool.or(owned_pool.as_ref());

        let warm_plan = if let Some(ref init_assign) = cfg.init_assign {
            Some(polish_warm_start(g, init_assign, cfg, pool_ref)?)
        } else {
            None
        };

        if cfg.polish_only {
            let primary = warm_plan.ok_or_else(|| {
                SolverError::InvalidConfig("--polish-only requires init_assign".to_string())
            })?;
            let pool_size = export_pool_if_configured(g, cfg, pool_ref, &primary.assign)?;
            return Ok(SolveOutcome { primary, pool_size });
        }

        // FAQ 7 native decomposition whenever any Level-1 unit carries `POP_EXEMPT` (e.g., Cobb GA).
        if g.pop_exempt_whole_l1.iter().any(|&b| b) {
            let mut primary = solve_with_pop_exempt_decomposition(g, cfg, pool_ref)?;
            if let Some(wp) = warm_plan
                && wp.cut_m + 1e-6 < primary.cut_m
            {
                primary = wp;
            }
            let pool_size = export_pool_if_configured(g, cfg, pool_ref, &primary.assign)?;
            return Ok(SolveOutcome { primary, pool_size });
        }

        let macro_opts = MacroSolveOptions {
            deep: cfg.deep,
            ultra: cfg.ultra,
            trials_override: cfg.trials_override,
            lns_seconds: cfg.lns_seconds,
            threads: cfg.threads,
            seed: cfg.seed,
            verbose: cfg.verbose,
        };
        let prove_budget_2seat = if cfg.ultra { 25_000_000 } else { 3_000_000 };

        let mut winner = if g.seats == 1 {
            Some(FullPlan {
                assign: vec![0usize; g.n],
                cut_m: 0.0,
                total_perim_m: g.state_ext_w,
                l1_splits: 0,
                proven_optimal: true,
                note: "Single-seat whole-county cluster (0.00% optimal)".to_string(),
            })
        } else if g.seats == 2 {
            let mut best = macro_solver::solve_2seat_exact(g, &macro_opts, pool_ref);
            if let Some(wp) = warm_plan
                && best.as_ref().is_none_or(|cur| wp.cut_m + 1e-6 < cur.cut_m)
            {
                best = Some(wp);
            }
            if cfg.prove && !g.req_whole_seats.iter().any(|&m| m >= 1) {
                let (cert, _) = prove_2seat_exact_with_budget(
                    g,
                    best,
                    prove_budget_2seat,
                    cfg.threads,
                    cfg.verbose,
                );
                best = cert;
            }
            best
        } else {
            let mut plan = macro_solver::solve_kseat_hierarchical(g, &macro_opts, pool_ref);
            if let Some(wp) = warm_plan
                && plan.as_ref().is_none_or(|cur| wp.cut_m + 1e-6 < cur.cut_m)
            {
                plan = Some(wp);
            }
            plan
        };

        if let (Some(wp), Some(pl)) = (cfg.init_assign.as_ref(), pool_ref) {
            pl.record_plan(g, wp);
        }

        let primary = winner.take().ok_or_else(|| {
            SolverError::NoFeasiblePlan(format!(
                "no feasible {}-seat plan found for graph with {} VTDs",
                g.seats, g.n
            ))
        })?;
        let pool_size = export_pool_if_configured(g, cfg, pool_ref, &primary.assign)?;
        Ok(SolveOutcome { primary, pool_size })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pop_exempt_decomposition_locks_cobb_and_solves_remainder() -> Result<()> {
        // 3 seats, ideal = 1000, [999, 1001].
        // County 0 (VTD 0, pop 1003, +0.3%, POP_EXEMPT) -- County 1 (VTD 1, pop 999) -- County 2 (VTD 2, pop 999).
        let edges = vec![(0, 1, 10.0), (1, 2, 10.0)];
        let mut adj = vec![Vec::new(); 3];
        for &(u, v, w) in &edges {
            adj[u].push(PrimalEdge { to: v, w });
            adj[v].push(PrimalEdge { to: u, w });
        }
        let g = StateGraph::from_raw(RawGraphData {
            n: 3,
            n_l1: 3,
            n_l2: 0,
            seats: 3,
            lo_pop: 999,
            hi_pop: 1001,
            total_pop: 3001,
            pop: vec![1003, 999, 999],
            l1: vec![0, 1, 2],
            l2: vec![-1; 3],
            is_water: vec![false; 3],
            cx: vec![0.0, 1.0, 2.0],
            cy: vec![0.0; 3],
            ext_w: vec![10.0; 3],
            state_ext_w: 30.0,
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![true, false, false],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s: vec![Vec::new(); 3],
        })?;

        let cfg = SolveConfig::builder()
            .threads(1)
            .seed(42)
            .verbose(false)
            .build()?;
        let out = Solver::new(&g, cfg).solve()?;
        let audit = g.validate_plan(&out.primary.assign)?;
        assert!(audit.is_fully_valid());
        assert!(audit.pop_exempt_ok);
        assert_ne!(out.primary.assign[0], out.primary.assign[1]);
        assert_ne!(out.primary.assign[1], out.primary.assign[2]);
        Ok(())
    }
}
