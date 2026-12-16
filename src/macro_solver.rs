//! Macro-level county/town skeleton optimization, exact 2-seat B&B, and hierarchical K-seat solving.
//!
//! Combines:
//! - [`exact_bnb_2way_macro`]: Exact [`BitSet512`] branch-and-bound for 0-split bipartitions.
//! - [`solve_2seat_exact`]: Exact 0-split certification + parallel 1-split Dual-A* search.
//! - [`sa_optimize_macro_skeleton`]: Zero-allocation bitmask county-tree simulated annealing
//!   coupled with an O(K) stack bipartite-forest leaf-peeling feasibility oracle (inspired by
//!   the county-cluster / county-split framework of Shahmizad & Buchanan, 2025).
//! - [`solve_0split_kseat_deep`]: Parallel deduplicated `(2+2)` and `(1+3)` Dual-A* + 2-swap SA.
//! - [`solve_kseat_hierarchical`]: End-to-end hierarchical solver uniting Rule 3 decomposition,
//!   0-split deep search, macro SA, micro VTD realization, recursive bisection, and 2-opt LNS.

use crate::bitset::BitSet512;
use crate::config::METERS_PER_MILE;
use crate::dual_cut::{
    build_subproblem_from_vtd_groups, solve_dual_astar, solve_primal_2way, CutSolution, Rng,
    SubProblemSpec,
};
use crate::graph::StateGraph;
use crate::micro_solver::{
    carve_county_2way, carve_county_kway, lns_polish_full_plan_with_opts,
    precompute_county_split_costs, Carve2WayRequest, CarveCache, KWayPart, LnsOptions,
};
use crate::rule3::{
    solve_recursive_bisection_kway_ex, solve_with_rule3_decomposition, DistrictPool,
    Rule3SolveOptions,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering as AtomOrd};
use std::time::Instant;

/// Complete VTD-level redistricting plan returned by the solver.
#[derive(Clone, Debug)]
pub struct FullPlan {
    /// Zero-based district assignment (`0..seats`) for each VTD (`0..n`).
    pub assign: Vec<usize>,
    /// Total internal district-boundary cut length in meters.
    pub cut_m: f64,
    /// Total district perimeter in meters (`state_ext_w + 2 * cut_m`).
    pub total_perim_m: f64,
    /// Total Level-1 county/town splits (`sum_c max(0, touches(c) - 1)`).
    pub l1_splits: usize,
    /// `true` iff this plan was mathematically certified globally optimal.
    pub proven_optimal: bool,
    /// Human-readable description of the algorithm that produced this plan.
    pub note: String,
}

impl FullPlan {
    /// Returns total district perimeter in international statute miles.
    #[must_use]
    pub fn total_perim_miles(&self) -> f64 {
        self.total_perim_m / METERS_PER_MILE
    }

    /// Returns internal cut length in international statute miles.
    #[must_use]
    pub fn cut_miles(&self) -> f64 {
        self.cut_m / METERS_PER_MILE
    }
}

/// Options controlling macro and hierarchical solving.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug)]
pub struct MacroSolveOptions {
    /// Optional explicit upper bound on Level-1 splits (`None` = competition default).
    pub max_splits_override: Option<usize>,
    /// Enforce strict Rule 5 sub-unit preservation inside split counties.
    pub strict_rule5: bool,
    /// Minimize perimeter directly under `<= K - 1` splits rather than minimizing splits first.
    pub pure_perimeter: bool,
    /// For 2-seat states with a 0-split optimum, also solve the best 1-split comparison plan.
    pub also_1split: bool,
    /// Enable deeper multi-restart SA and wider candidate budgets.
    pub deep: bool,
    /// Enable ultra high-compute search across all solver stages.
    pub ultra: bool,
    /// Optional explicit override for multi-start trial counts.
    pub trials_override: Option<usize>,
    /// Optional explicit per-plan LNS time limit in seconds.
    pub lns_seconds: Option<f64>,
    /// Worker thread count (`>= 1`).
    pub threads: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Emit progress logs to standard output.
    pub verbose: bool,
}

/// Compact bitmask macro skeleton (`c_dmask[c]` has bit `d` set iff macro `c` touches district `d`).
#[derive(Clone, Debug)]
pub struct MacroSkeleton {
    /// Per-macro-unit district membership bitmask.
    pub c_dmask: Vec<u64>,
    /// Estimated total internal cut in meters.
    pub est_cut: f64,
    /// Number of Level-1 splits induced by this skeleton.
    pub l1_splits: usize,
}

impl MacroSkeleton {
    fn to_county_dists(&self) -> Vec<Vec<usize>> {
        self.c_dmask
            .iter()
            .map(|&mask| {
                let mut v = Vec::new();
                let mut m = mask;
                while m != 0 {
                    let d = m.trailing_zeros() as usize;
                    v.push(d);
                    m &= m - 1;
                }
                v
            })
            .collect()
    }
}

/// Canonical [`BitSet512`] signature of a 2-way cut (invariant to `0`/`1` side swap).
fn cut_mask_sig(side: &[u8]) -> BitSet512 {
    let flip = side[0] == 1;
    let mut m = BitSet512::empty();
    for (i, &s) in side.iter().enumerate() {
        if (s == 1) ^ flip {
            m.set(i);
        }
    }
    m
}

struct BnbCtx<'a> {
    g: &'a StateGraph,
    anchor: usize,
    all_mask: BitSet512,
    best_cut: f64,
    best_mask: Option<BitSet512>,
    visited: usize,
    budget: usize,
    hit_budget: bool,
}

#[derive(Clone, Copy)]
struct BnbState {
    in_a: BitSet512,
    excluded: BitSet512,
    frontier: BitSet512,
    pop_a: i64,
    pop_rem_max: i64,
    perm_cut: f64,
    cur_cut: f64,
}

fn bnb_dfs(ctx: &mut BnbCtx<'_>, st: BnbState) {
    if ctx.visited >= ctx.budget {
        ctx.hit_budget = true;
        return;
    }
    ctx.visited += 1;

    if st.perm_cut >= ctx.best_cut - 1e-6
        || st.pop_a > ctx.g.hi_pop
        || st.pop_rem_max < ctx.g.lo_pop
    {
        return;
    }

    if st.pop_a >= ctx.g.lo_pop && st.pop_a <= ctx.g.hi_pop && st.cur_cut + 1e-6 < ctx.best_cut {
        let in_b = ctx.all_mask.and_not(&st.in_a);
        if !in_b.is_empty() && in_b.is_connected(&ctx.g.macro_adj_mask) {
            ctx.best_cut = st.cur_cut;
            ctx.best_mask = Some(st.in_a);
        }
    }

    let mut best_u = usize::MAX;
    let mut best_w_in_a = -1.0f64;
    for u in st.frontier.iter_ones() {
        let mut w_a = 0.0;
        for &(v, w) in &ctx.g.macro_adj[u] {
            if st.in_a.get(v) {
                w_a += w;
            }
        }
        if w_a > best_w_in_a {
            best_w_in_a = w_a;
            best_u = u;
        }
    }
    if best_u == usize::MAX {
        return;
    }

    let u = best_u;
    let mut next_frontier_base = st.frontier;
    next_frontier_base.clear(u);

    let mut w_to_in_a = 0.0;
    let mut w_to_excl = 0.0;
    let mut w_to_undec = 0.0;
    for &(v, w) in &ctx.g.macro_adj[u] {
        if st.in_a.get(v) {
            w_to_in_a += w;
        } else if st.excluded.get(v) {
            w_to_excl += w;
        } else {
            w_to_undec += w;
        }
    }

    // Branch 1: INCLUDE u in Side A.
    let new_pop_a = st.pop_a + ctx.g.macro_pop[u];
    let new_perm_inc = st.perm_cut + w_to_excl;
    if new_pop_a <= ctx.g.hi_pop && new_perm_inc < ctx.best_cut - 1e-6 {
        let mut new_in_a = st.in_a;
        new_in_a.set(u);
        let mut new_frontier = next_frontier_base;
        let nbrs_u = ctx.g.macro_adj_mask[u]
            .and_not(&new_in_a)
            .and_not(&st.excluded);
        new_frontier.or_assign(&nbrs_u);
        bnb_dfs(
            ctx,
            BnbState {
                in_a: new_in_a,
                excluded: st.excluded,
                frontier: new_frontier,
                pop_a: new_pop_a,
                pop_rem_max: st.pop_rem_max,
                perm_cut: new_perm_inc,
                cur_cut: st.cur_cut - w_to_in_a + w_to_excl + w_to_undec,
            },
        );
    }

    // Branch 2: EXCLUDE u from Side A.
    let new_perm_exc = st.perm_cut + w_to_in_a;
    if new_perm_exc < ctx.best_cut - 1e-6 {
        let mut new_excl = st.excluded;
        new_excl.set(u);
        let allowed = ctx.all_mask.and_not(&new_excl);
        let reach = allowed.component_of(ctx.anchor, &ctx.g.macro_adj_mask);
        let new_rem_max: i64 = reach.iter_ones().map(|x| ctx.g.macro_pop[x]).sum();
        if new_rem_max >= ctx.g.lo_pop {
            bnb_dfs(
                ctx,
                BnbState {
                    in_a: st.in_a,
                    excluded: new_excl,
                    frontier: next_frontier_base,
                    pop_a: st.pop_a,
                    pop_rem_max: new_rem_max,
                    perm_cut: new_perm_exc,
                    cur_cut: st.cur_cut,
                },
            );
        }
    }
}

/// Exact [`BitSet512`] branch-and-bound for 0-split bipartition of up to 512 macro units.
///
/// Fixes `anchor` in Side A by symmetry and prunes with an exact monotonic permanent-cut
/// lower bound. Returns `(best_cut_m, best_side_a_mask, proven_exhausted)`.
#[must_use]
pub fn exact_bnb_2way_macro(
    g: &StateGraph,
    anchor: usize,
    init_best_cut: f64,
    init_best_mask: Option<BitSet512>,
    node_budget: usize,
) -> (f64, Option<BitSet512>, bool) {
    let mut all_mask = BitSet512::empty();
    for i in 0..g.n_macro {
        all_mask.set(i);
    }

    let mut in_a = BitSet512::empty();
    in_a.set(anchor);
    let init_cut: f64 = g.macro_adj[anchor].iter().map(|&(_, w)| w).sum();

    let mut ctx = BnbCtx {
        g,
        anchor,
        all_mask,
        best_cut: init_best_cut,
        best_mask: init_best_mask,
        visited: 0,
        budget: node_budget,
        hit_budget: false,
    };
    bnb_dfs(
        &mut ctx,
        BnbState {
            in_a,
            excluded: BitSet512::empty(),
            frontier: g.macro_adj_mask[anchor],
            pop_a: g.macro_pop[anchor],
            pop_rem_max: g.total_pop,
            perm_cut: 0.0,
            cur_cut: init_cut,
        },
    );
    (ctx.best_cut, ctx.best_mask, !ctx.hit_budget)
}

fn solve_2seat_zero_split(
    g: &StateGraph,
    opts: &MacroSolveOptions,
    t0: Instant,
) -> Option<FullPlan> {
    if g.n_l1 == 0 {
        return None;
    }
    let mut macro_remap: Vec<usize> = (0..g.n_macro).collect();
    let mut contracted_any = false;
    for u in 0..g.n_macro {
        if g.macro_adj[u].len() == 1 && g.macro_adj[u][0].1 == 0.0 {
            macro_remap[u] = g.macro_adj[u][0].0;
            contracted_any = true;
        }
    }
    let mut unique_ids: Vec<usize> = Vec::new();
    let mut id_to_eff = vec![0usize; g.n_macro];
    for u in 0..g.n_macro {
        let r = macro_remap[u];
        if let Some(pos) = unique_ids.iter().position(|&x| x == r) {
            id_to_eff[u] = pos;
        } else {
            id_to_eff[u] = unique_ids.len();
            unique_ids.push(r);
        }
    }
    let m_eff = unique_ids.len();
    let vtd_group: Vec<i32> = (0..g.n)
        .map(|v| id_to_eff[g.macro_of_vtd[v]] as i32)
        .collect();

    let prob0 = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vtd_group,
            m: m_eff,
            lo_a: g.lo_pop,
            hi_a: g.hi_pop,
            pinned: vec![-1i8; m_eff],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let primal0 = solve_primal_2way(&prob0, 64, 5000, opts.seed);
    let dual0 = solve_dual_astar(&prob0, primal0, 3_000_000);

    let anchor = (0..g.n_l1).max_by_key(|&c| g.macro_pop[c]).unwrap_or(0);
    let (init_cut, init_mask) = dual0.as_ref().map_or((f64::INFINITY, None), |sol| {
        let anchor_side = sol.side[id_to_eff[anchor]];
        let mut mask = BitSet512::empty();
        for u in 0..g.n_macro {
            if sol.side[id_to_eff[u]] == anchor_side {
                mask.set(u);
            }
        }
        (sol.cost, Some(mask))
    });

    let (_bnb_cut, bnb_mask, bnb_proven) =
        exact_bnb_2way_macro(g, anchor, init_cut, init_mask, 50_000_000);

    bnb_mask.map_or_else(
        || {
            if opts.verbose {
                println!(
                    "[2-Seat 0-Split] NO 0-split partition exists (proven={bnb_proven}) in {:.3}s",
                    t0.elapsed().as_secs_f64()
                );
            }
            None
        },
        |mask| {
            let assign: Vec<usize> = (0..g.n)
                .map(|v| usize::from(!mask.get(g.macro_of_vtd[v])))
                .collect();
            let cut_m = g.cut_length(&assign);
            let tot_m = g.total_perimeter(&assign);
            if opts.verbose {
                println!(
                    "[2-Seat 0-Split] Found in {:.3}s | cut={:.4} mi | total={:.4} mi | proven_optimal={bnb_proven} (contracted_leaf={contracted_any})",
                    t0.elapsed().as_secs_f64(),
                    cut_m / METERS_PER_MILE,
                    tot_m / METERS_PER_MILE,
                );
            }
            Some(FullPlan {
                assign,
                cut_m,
                total_perim_m: tot_m,
                l1_splits: 0,
                proven_optimal: bnb_proven,
                note: "Exact 0-split global optimum (Dual-A* + BitSet512 B&B)".to_string(),
            })
        },
    )
}

#[allow(clippy::too_many_lines)]
fn search_2seat_1split_county(
    g: &StateGraph,
    c_split: usize,
    opts: &MacroSolveOptions,
    cache: &CarveCache,
    local_best: &mut Option<(f64, usize, Vec<usize>)>,
) {
    if g.macro_vtds[c_split].len() < 2 {
        return;
    }
    let c_pop = g.macro_pop[c_split];
    let lo_rem = (g.lo_pop - c_pop).max(0);
    let hi_rem = g.hi_pop.min(g.total_pop - c_pop);
    if lo_rem > hi_rem {
        return;
    }

    let n_borders = if opts.ultra {
        24usize
    } else if opts.deep {
        12usize
    } else {
        3usize
    };
    let dual_b_macro = if opts.ultra {
        1_500_000usize
    } else if opts.deep {
        500_000usize
    } else {
        80_000usize
    };
    let dual_b_micro = if opts.ultra {
        1_200_000usize
    } else if opts.deep {
        400_000usize
    } else {
        100_000usize
    };

    let mut idx_map = vec![usize::MAX; g.n_macro];
    let mut mr = 0usize;
    for (u, slot) in idx_map.iter_mut().enumerate().take(g.n_macro) {
        if u != c_split {
            *slot = mr;
            mr += 1;
        }
    }
    let mut vg = vec![-1i32; g.n];
    for v in 0..g.n {
        let mu = g.macro_of_vtd[v];
        if mu != c_split {
            vg[v] = idx_map[mu] as i32;
        }
    }
    let prob_rem = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vg,
            m: mr,
            lo_a: lo_rem,
            hi_a: hi_rem,
            pinned: vec![-1i8; mr],
            require_touch_a: false,
            require_touch_b: false,
        },
    );

    let mut macro_cands: Vec<CutSolution> = Vec::new();
    let mut seen_m: HashSet<BitSet512> = HashSet::new();
    if let Some(opt_m) = solve_dual_astar(
        &prob_rem,
        solve_primal_2way(&prob_rem, 24, 3000, opts.seed ^ (c_split as u64 * 997)),
        dual_b_macro,
    ) {
        if seen_m.insert(cut_mask_sig(&opt_m.side)) {
            macro_cands.push(opt_m);
        }
    }
    for bi in 0..n_borders {
        if let Some(sr) = solve_primal_2way(
            &prob_rem,
            8,
            2500,
            opts.seed ^ ((c_split as u64 + 1) * 10_007 + (bi as u64) * 31_337),
        ) {
            if seen_m.insert(cut_mask_sig(&sr.side)) {
                macro_cands.push(sr);
            }
        }
    }
    macro_cands.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    macro_cands.truncate(if opts.ultra {
        12
    } else if opts.deep {
        6
    } else {
        2
    });

    for (mi, sol_r) in macro_cands.iter().enumerate() {
        if local_best.as_ref().is_some_and(|b| sol_r.cost >= b.0) {
            continue;
        }
        let mut ext_a = HashSet::new();
        let mut ext_b = HashSet::new();
        let mut pop_a_ext = 0i64;
        let mut pop_b_ext = 0i64;
        for v in 0..g.n {
            let mu = g.macro_of_vtd[v];
            if mu == c_split {
                continue;
            }
            if sol_r.side[idx_map[mu]] == 0 {
                ext_a.insert(v);
                pop_a_ext += g.pop[v];
            } else {
                ext_b.insert(v);
                pop_b_ext += g.pop[v];
            }
        }
        let lo_c = (g.lo_pop - pop_a_ext).max(c_pop - (g.hi_pop - pop_b_ext));
        let hi_c = (g.hi_pop - pop_a_ext).min(c_pop - (g.lo_pop - pop_b_ext));
        if lo_c > hi_c {
            continue;
        }
        let req = Carve2WayRequest {
            county: c_split,
            ext_a_vtds: &ext_a,
            ext_b_vtds: &ext_b,
            lo_a: lo_c,
            hi_a: hi_c,
            strict_rule5_min_splits: opts.strict_rule5,
            dual_budget: dual_b_micro,
            seed: opts.seed ^ ((c_split as u64) * 12_345 + mi as u64 * 97),
        };
        if let Some(carve) = carve_county_2way(g, &req, Some(cache)) {
            let mut assign = vec![0usize; g.n];
            for &v in &ext_b {
                assign[v] = 1;
            }
            for &(v, side_v) in &carve.vtd_side {
                assign[v] = side_v as usize;
            }
            if g.all_districts_contiguous(&assign) {
                let cut_m = g.cut_length(&assign);
                if local_best.as_ref().is_none_or(|b| cut_m + 1e-6 < b.0) {
                    *local_best = Some((cut_m, c_split, assign));
                }
            }
        }
    }
}

fn solve_2seat_one_split(
    g: &StateGraph,
    opts: &MacroSolveOptions,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    let t1 = Instant::now();
    let threads = opts.threads.max(1);

    let mut slot_best: Vec<Option<(f64, usize, Vec<usize>)>> = vec![None; threads];
    std::thread::scope(|s| {
        for (tid, slot) in slot_best.iter_mut().enumerate() {
            s.spawn(move || {
                let mut local_best: Option<(f64, usize, Vec<usize>)> = None;
                for c_split in (tid..g.n_l1).step_by(threads) {
                    search_2seat_1split_county(g, c_split, opts, cache, &mut local_best);
                }
                *slot = local_best;
            });
        }
    });

    let mut town_results: Vec<(f64, usize, Vec<usize>)> = slot_best.into_iter().flatten().collect();
    town_results.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (_, best_town, mut assign) = town_results.into_iter().next()?;

    let cut_m = lns_polish_full_plan_with_opts(
        g,
        &mut assign,
        LnsOptions {
            strict_rule5: opts.strict_rule5,
            max_splits: opts.max_splits_override,
            max_rounds: if opts.ultra {
                500
            } else if opts.deep {
                20
            } else {
                10
            },
            limit_s: opts
                .lns_seconds
                .unwrap_or(if opts.ultra { 90.0 } else { 60.0 }),
            ultra: opts.ultra,
            seed: opts.seed ^ 0xBEEF,
        },
        Some(cache),
        pool,
    );
    let tot_m = g.total_perimeter(&assign);
    let mut sp_town = best_town;
    for (c, vtds) in g.macro_vtds.iter().enumerate().take(g.n_l1) {
        if let Some(&first_v) = vtds.first() {
            let first_d = assign[first_v];
            if vtds.iter().any(|&v| assign[v] != first_d) {
                sp_town = c;
                break;
            }
        }
    }
    if opts.verbose {
        println!(
            "[2-Seat 1-Split] Best in {:.3}s (deep={}, ultra={}, threads={threads}) | cut={:.4} mi | total={:.4} mi | split_l1={sp_town}",
            t1.elapsed().as_secs_f64(),
            opts.deep,
            opts.ultra,
            cut_m / METERS_PER_MILE,
            tot_m / METERS_PER_MILE,
        );
    }
    Some(FullPlan {
        assign,
        cut_m,
        total_perim_m: tot_m,
        l1_splits: 1,
        proven_optimal: false,
        note: format!("Deep 1-split optimum (split L1 #{sp_town})"),
    })
}

/// Exact solver for 2-seat states (e.g., Rhode Island, Hawaii, Idaho, Maine, Montana, NH, WV).
///
/// 1. Certifies exact 0-split global optimality via Planar Dual-A* + [`BitSet512`] B&B.
/// 2. Parallelizes 1-split search across all Level-1 units when needed or when `also_1split` is set.
#[must_use]
pub fn solve_2seat_exact(
    g: &StateGraph,
    opts: &MacroSolveOptions,
    pool: Option<&DistrictPool>,
) -> (Option<FullPlan>, Option<FullPlan>) {
    let t0 = Instant::now();
    if g.seats != 2 {
        return (None, None);
    }
    let cache = CarveCache::new();
    let plan0 = solve_2seat_zero_split(g, opts, t0);

    let mut plan1 = if plan0.is_none() || opts.also_1split {
        solve_2seat_one_split(g, opts, &cache, pool)
    } else {
        None
    };

    if g.req_whole_seats.iter().any(|&m| m >= 1) {
        let r3_opts = Rule3SolveOptions {
            max_splits_override: Some(1),
            strict_rule5: opts.strict_rule5,
            deep: opts.deep,
            ultra: opts.ultra,
            trials_override: opts.trials_override,
            lns_seconds: opts.lns_seconds,
            threads: opts.threads,
            seed: opts.seed ^ 0x3333,
            verbose: opts.verbose,
        };
        if let Some(r3_p) = solve_with_rule3_decomposition(g, &r3_opts, pool) {
            let take_r3 = plan1
                .as_ref()
                .is_none_or(|p| !g.satisfies_rule3(&p.assign, true) || r3_p.cut_m + 1e-6 < p.cut_m);
            if take_r3 {
                plan1 = Some(r3_p);
            }
        }
    }

    if let Some(pl) = pool {
        if let Some(ref p) = plan0 {
            pl.record_plan(g, &p.assign);
        }
        if let Some(ref p) = plan1 {
            pl.record_plan(g, &p.assign);
        }
    }
    (plan0, plan1)
}

/// Checks whether a `K`-seat state admits a whole-county cluster of size `k` (`1 <= k <= K / 2`).
#[must_use]
pub fn check_whole_county_cluster(g: &StateGraph, k: usize, seed: u64) -> Option<CutSolution> {
    let lo_k = (k as i64) * g.lo_pop;
    let hi_k = (k as i64) * g.hi_pop;
    let lo_c = ((g.seats - k) as i64) * g.lo_pop;
    let hi_c = ((g.seats - k) as i64) * g.hi_pop;
    let eff_lo = lo_k.max(g.total_pop - hi_c);
    let eff_hi = hi_k.min(g.total_pop - lo_c);
    if eff_lo > eff_hi {
        return None;
    }

    let vg: Vec<i32> = (0..g.n).map(|v| g.macro_of_vtd[v] as i32).collect();
    let prob = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vg,
            m: g.n_macro,
            lo_a: eff_lo,
            hi_a: eff_hi,
            pinned: vec![-1i8; g.n_macro],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let pr = solve_primal_2way(&prob, 120, 8000, seed ^ (k as u64 * 0x00ab_cdef));
    solve_dual_astar(&prob, pr, 1_500_000)
}

/// Zero-allocation O(K) stack bipartite-forest leaf-peeling feasibility oracle.
///
/// Verifies whether `c_dmask[0..n_macro]` (`<= 64` districts and `<= 64` split counties)
/// admits continuous tree flows balancing every district into `[g.lo_pop, g.hi_pop]`.
#[inline]
fn peel_tree_feasible_fast(g: &StateGraph, c_dmask: &[u64]) -> bool {
    let k = g.seats;
    if k > 64 {
        return false;
    }

    let mut intact_pop = [0i64; 64];
    let mut split_cs = [0usize; 64];
    let mut s = 0usize;

    for (c, &dm) in c_dmask.iter().enumerate().take(g.n_macro) {
        if dm == 0 {
            return false;
        }
        if dm.is_power_of_two() {
            intact_pop[dm.trailing_zeros() as usize] += g.macro_pop[c];
        } else {
            if s >= 64 {
                return false;
            }
            split_cs[s] = c;
            s += 1;
        }
    }

    let nb = k + s;
    let mut need_lo = [0i64; 128];
    let mut need_hi = [0i64; 128];
    let mut deg = [0u8; 128];
    let mut adj_d = [0u64; 64];
    let mut adj_s = [0u64; 64];

    for d in 0..k {
        need_lo[d] = g.lo_pop - intact_pop[d];
        need_hi[d] = g.hi_pop - intact_pop[d];
    }
    for (si, &c) in split_cs.iter().enumerate().take(s) {
        let u = k + si;
        need_lo[u] = -g.macro_pop[c];
        need_hi[u] = -g.macro_pop[c];
        let mut dm = c_dmask[c];
        adj_s[si] = dm;
        deg[u] = dm.count_ones() as u8;
        while dm != 0 {
            let d = dm.trailing_zeros() as usize;
            adj_d[d] |= 1u64 << si;
            deg[d] += 1;
            dm &= dm - 1;
        }
    }

    for d in 0..k {
        if deg[d] == 0 && (need_lo[d] > 0 || need_hi[d] < 0) {
            return false;
        }
    }

    let mut removed = [false; 128];
    let mut remaining = nb;

    while remaining > 0 {
        let Some(leaf) = (0..nb).find(|&u| !removed[u] && deg[u] <= 1) else {
            return false;
        };
        removed[leaf] = true;
        remaining -= 1;

        if deg[leaf] == 0 {
            if need_lo[leaf] > 0 || need_hi[leaf] < 0 {
                return false;
            }
            continue;
        }

        if leaf < k {
            let mut sm = adj_d[leaf];
            let mut v_si = usize::MAX;
            while sm != 0 {
                let si = sm.trailing_zeros() as usize;
                if !removed[k + si] {
                    v_si = si;
                    break;
                }
                sm &= sm - 1;
            }
            if v_si == usize::MAX {
                return false;
            }
            let c = split_cs[v_si];
            let f_lo = need_lo[leaf].max(0);
            let f_hi = need_hi[leaf].min(g.macro_pop[c]);
            if f_lo > f_hi {
                return false;
            }
            let v = k + v_si;
            need_lo[v] += f_lo;
            need_hi[v] += f_hi;
            deg[v] -= 1;
        } else {
            let si = leaf - k;
            let c = split_cs[si];
            let mut dm = adj_s[si];
            let mut v_d = usize::MAX;
            while dm != 0 {
                let d = dm.trailing_zeros() as usize;
                if !removed[d] {
                    v_d = d;
                    break;
                }
                dm &= dm - 1;
            }
            if v_d == usize::MAX {
                return false;
            }
            let f_lo = (-need_hi[leaf]).max(0);
            let f_hi = (-need_lo[leaf]).min(g.macro_pop[c]);
            if f_lo > f_hi {
                return false;
            }
            need_lo[v_d] -= f_hi;
            need_hi[v_d] -= f_lo;
            deg[v_d] -= 1;
        }
    }
    true
}

/// Computes exact `(lo, hi)` population-allocation intervals for every `(split_county, district)`
/// edge in an acyclic county–district incidence graph.
#[must_use]
pub fn peel_tree_flows(
    g: &StateGraph,
    county_dists: &[Vec<usize>],
) -> Option<HashMap<(usize, usize), (i64, i64)>> {
    let k = g.seats;
    let mut intact_pop = vec![0i64; k];
    let mut split_cs: Vec<usize> = Vec::new();
    for (c, ds) in county_dists.iter().enumerate().take(g.n_macro) {
        if ds.is_empty() {
            return None;
        }
        if ds.len() == 1 {
            intact_pop[ds[0]] += g.macro_pop[c];
        } else {
            split_cs.push(c);
        }
    }

    let s = split_cs.len();
    let nb = k + s;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut deg = vec![0usize; nb];
    let mut need_lo = vec![0i64; nb];
    let mut need_hi = vec![0i64; nb];

    for d in 0..k {
        need_lo[d] = g.lo_pop - intact_pop[d];
        need_hi[d] = g.hi_pop - intact_pop[d];
    }
    for (si, &c) in split_cs.iter().enumerate() {
        let u = k + si;
        need_lo[u] = -g.macro_pop[c];
        need_hi[u] = -g.macro_pop[c];
        for &d in &county_dists[c] {
            adj[u].push(d);
            adj[d].push(u);
            deg[u] += 1;
            deg[d] += 1;
        }
    }
    for d in 0..k {
        if deg[d] == 0 && (need_lo[d] > 0 || need_hi[d] < 0) {
            return None;
        }
    }

    let mut removed = vec![false; nb];
    let mut flows: HashMap<(usize, usize), (i64, i64)> = HashMap::new();
    let mut remaining = nb;

    while remaining > 0 {
        let leaf = (0..nb).find(|&u| !removed[u] && deg[u] <= 1)?;
        removed[leaf] = true;
        remaining -= 1;

        if deg[leaf] == 0 {
            if need_lo[leaf] > 0 || need_hi[leaf] < 0 {
                return None;
            }
            continue;
        }

        let &v = adj[leaf].iter().find(|&&x| !removed[x])?;
        if leaf < k {
            let c = split_cs[v - k];
            let f_lo = need_lo[leaf].max(0);
            let f_hi = need_hi[leaf].min(g.macro_pop[c]);
            if f_lo > f_hi {
                return None;
            }
            flows.insert((c, leaf), (f_lo, f_hi));
            need_lo[v] += f_lo;
            need_hi[v] += f_hi;
        } else {
            let c = split_cs[leaf - k];
            let f_lo = (-need_hi[leaf]).max(0);
            let f_hi = (-need_lo[leaf]).min(g.macro_pop[c]);
            if f_lo > f_hi {
                return None;
            }
            flows.insert((c, v), (f_lo, f_hi));
            need_lo[v] -= f_hi;
            need_hi[v] -= f_lo;
        }
        deg[v] -= 1;
    }

    Some(flows)
}

struct RealizeCtx<'a> {
    g: &'a StateGraph,
    skel: &'a MacroSkeleton,
    county_dists: Vec<Vec<usize>>,
    flows: HashMap<(usize, usize), (i64, i64)>,
    base_assign: Vec<usize>,
    base_ext: Vec<HashSet<usize>>,
    split_cs: Vec<usize>,
    strict_rule5: bool,
    dual_budget: usize,
    seed: u64,
    cache: Option<&'a CarveCache>,
}

impl RealizeCtx<'_> {
    fn try_order(&self, ord_try: usize) -> Option<FullPlan> {
        let g = self.g;
        let mut assign = self.base_assign.clone();
        let mut dist_ext_vtds = self.base_ext.clone();
        let mut carved = vec![false; self.split_cs.len()];
        let mut dist_pop_so_far = vec![0i64; g.seats];
        for (v, &d) in assign.iter().enumerate() {
            if d != usize::MAX {
                dist_pop_so_far[d] += g.pop[v];
            }
        }
        let mut uncarved_deg_d = vec![0usize; g.seats];
        for &c in &self.split_cs {
            for &d in &self.county_dists[c] {
                uncarved_deg_d[d] += 1;
            }
        }

        for step in 0..self.split_cs.len() {
            let mut leaf_cands: Vec<usize> = Vec::new();
            for (si, &c) in self.split_cs.iter().enumerate() {
                if carved[si] {
                    continue;
                }
                let leaf_ds = self.county_dists[c]
                    .iter()
                    .filter(|&&d| uncarved_deg_d[d] == 1)
                    .count();
                if leaf_ds + 1 >= self.county_dists[c].len() {
                    leaf_cands.push(si);
                }
            }
            let pick_si = if leaf_cands.is_empty() {
                (0..self.split_cs.len()).find(|&i| !carved[i])?
            } else if ord_try == 0 {
                *leaf_cands.first()?
            } else {
                *leaf_cands.last()?
            };
            carved[pick_si] = true;
            let c = self.split_cs[pick_si];
            let ds = &self.county_dists[c];

            let mut parts: Vec<KWayPart> = Vec::new();
            for &d in ds {
                let (fl_lo, fl_hi) = if uncarved_deg_d[d] == 1 {
                    (
                        (g.lo_pop - dist_pop_so_far[d]).max(0),
                        (g.hi_pop - dist_pop_so_far[d]).min(g.macro_pop[c]),
                    )
                } else {
                    self.flows
                        .get(&(c, d))
                        .copied()
                        .unwrap_or((0, g.macro_pop[c]))
                };
                parts.push(KWayPart {
                    district: d,
                    ext_vtds: dist_ext_vtds[d].clone(),
                    lo_pop: fl_lo,
                    hi_pop: fl_hi,
                });
            }
            parts.sort_by_key(|p| p.hi_pop - p.lo_pop);

            let carved_vtds = carve_county_kway(
                g,
                c,
                &parts,
                self.strict_rule5,
                self.dual_budget,
                self.seed ^ ((step as u64 + 1) * 0x517c_c1b7 + (ord_try as u64) * 99_991),
                self.cache,
            )?;

            for (v, d) in carved_vtds {
                assign[v] = d;
                dist_pop_so_far[d] += g.pop[v];
                dist_ext_vtds[d].insert(v);
            }
            for &d in ds {
                uncarved_deg_d[d] -= 1;
            }
        }

        if assign.contains(&usize::MAX)
            || dist_pop_so_far
                .iter()
                .any(|&p| p < g.lo_pop || p > g.hi_pop)
            || !g.all_districts_contiguous(&assign)
        {
            return None;
        }
        let cut_m = g.cut_length(&assign);
        let total_perim_m = g.total_perimeter(&assign);
        Some(FullPlan {
            assign,
            cut_m,
            total_perim_m,
            l1_splits: self.skel.l1_splits,
            proven_optimal: false,
            note: format!(
                "Realized from macro skeleton (est {:.2} mi)",
                self.skel.est_cut / METERS_PER_MILE
            ),
        })
    }
}

/// Realizes a feasible [`MacroSkeleton`] into a concrete VTD-level [`FullPlan`].
#[must_use]
pub fn realize_macro_skeleton(
    g: &StateGraph,
    skel: &MacroSkeleton,
    strict_rule5: bool,
    dual_budget: usize,
    seed: u64,
    cache: Option<&CarveCache>,
) -> Option<FullPlan> {
    let county_dists = skel.to_county_dists();
    let flows = peel_tree_flows(g, &county_dists)?;

    let mut base_assign = vec![usize::MAX; g.n];
    let mut base_ext: Vec<HashSet<usize>> = vec![HashSet::new(); g.seats];
    let mut split_cs: Vec<usize> = Vec::new();
    for (c, ds) in county_dists.iter().enumerate().take(g.n_macro) {
        if ds.len() == 1 {
            let d = ds[0];
            for &v in &g.macro_vtds[c] {
                base_assign[v] = d;
                base_ext[d].insert(v);
            }
        } else {
            split_cs.push(c);
        }
    }

    let n_orders = if split_cs.len() >= 2 { 2 } else { 1 };
    let ctx = RealizeCtx {
        g,
        skel,
        county_dists,
        flows,
        base_assign,
        base_ext,
        split_cs,
        strict_rule5,
        dual_budget,
        seed,
        cache,
    };
    (0..n_orders).find_map(|ord_try| ctx.try_order(ord_try))
}

#[inline]
fn edge_cut_contrib(du: u64, dv: u64, w: f64) -> f64 {
    let single_u = du.is_power_of_two();
    let single_v = dv.is_power_of_two();
    if single_u && single_v {
        if du == dv {
            0.0
        } else {
            w
        }
    } else if (du & dv) == 0 {
        w
    } else if single_u || single_v {
        0.35 * w
    } else {
        0.5 * w
    }
}

fn eval_macro_fast(g: &StateGraph, c_dmask: &[u64], split_est: &[f64]) -> Option<(f64, usize)> {
    let k = g.seats;
    let mut dist_masks = [BitSet512::empty(); 64];
    let mut splits = 0usize;
    for (c, &dm) in c_dmask.iter().enumerate().take(g.n_macro) {
        if dm == 0 {
            return None;
        }
        let cnt = dm.count_ones() as usize;
        if !g.macro_is_water[c] && cnt > 1 {
            splits += cnt - 1;
        }
        let mut m = dm;
        while m != 0 {
            let d = m.trailing_zeros() as usize;
            dist_masks[d].set(c);
            m &= m - 1;
        }
    }
    for dm in dist_masks.iter().take(k) {
        if dm.is_empty() || !dm.is_connected(&g.macro_adj_mask) {
            return None;
        }
    }
    if !peel_tree_feasible_fast(g, c_dmask) {
        return None;
    }

    let mut cut = 0.0;
    for u in 0..g.n_macro {
        let du = c_dmask[u];
        let cnt = du.count_ones() as usize;
        if cnt > 1 {
            cut += split_est[u] * ((cnt - 1) as f64);
        }
        for &(v, w) in &g.macro_adj[u] {
            if u < v {
                cut += edge_cut_contrib(du, c_dmask[v], w);
            }
        }
    }
    Some((cut, splits))
}

const fn uf_find(uf: &mut [usize], mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

fn greedy_balance_owner(
    g: &StateGraph,
    own: &mut [usize],
    d_pop: &mut [i64],
    d_mask: &mut [BitSet512],
    target: i64,
) {
    let m = g.n_macro;
    for _ in 0..150 {
        let mut best_move: Option<(i64, usize, usize)> = None;
        let cur_err: i64 = d_pop.iter().map(|&p| (p - target).abs()).sum();
        for c in 0..m {
            if g.macro_is_water[c] {
                continue;
            }
            let d_old = own[c];
            if d_mask[d_old].count_ones() <= 1 {
                continue;
            }
            let mut seen_d = 0u64;
            for &(nb, _) in &g.macro_adj[c] {
                let d_new = own[nb];
                if d_new == d_old || (seen_d & (1u64 << d_new)) != 0 {
                    continue;
                }
                seen_d |= 1u64 << d_new;
                let new_err =
                    cur_err - (d_pop[d_old] - target).abs() - (d_pop[d_new] - target).abs()
                        + (d_pop[d_old] - g.macro_pop[c] - target).abs()
                        + (d_pop[d_new] + g.macro_pop[c] - target).abs();
                if new_err < cur_err && best_move.is_none_or(|bm| new_err < bm.0) {
                    let mut test_m = d_mask[d_old];
                    test_m.clear(c);
                    if test_m.is_connected(&g.macro_adj_mask) {
                        best_move = Some((new_err, c, d_new));
                    }
                }
            }
        }
        let Some((_, c, d_new)) = best_move else {
            break;
        };
        let d_old = own[c];
        own[c] = d_new;
        d_pop[d_old] -= g.macro_pop[c];
        d_pop[d_new] += g.macro_pop[c];
        d_mask[d_old].clear(c);
        d_mask[d_new].set(c);
    }
}

fn add_splits_for_owner(
    g: &StateGraph,
    own: &[usize],
    d_pop: &[i64],
    split_est: &[f64],
    max_splits: usize,
    rng: &mut Rng,
) -> Option<MacroSkeleton> {
    let m = g.n_macro;
    let k = g.seats;
    let target = g.total_pop / (k as i64);
    let base_dm: Vec<u64> = own.iter().map(|&d| 1u64 << d).collect();

    let mut dist_adj_counties: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); k]; k];
    for c in 0..m {
        if g.macro_is_water[c] {
            continue;
        }
        let d0 = own[c];
        for &(nb, _) in &g.macro_adj[c] {
            let d1 = own[nb];
            if d1 != d0 && !dist_adj_counties[d0][d1].contains(&c) {
                dist_adj_counties[d0][d1].push(c);
            }
        }
    }

    let mut best_skel: Option<MacroSkeleton> = None;
    for attempt in 0..16 {
        let mut cur_dm = base_dm.clone();
        let mut rem_pop = d_pop.to_vec();
        let mut uf: Vec<usize> = (0..k).collect();
        let mut splits_used = 0usize;

        for _ in 0..max_splits {
            if let Some((cut, sp)) = eval_macro_fast(g, &cur_dm, split_est) {
                if sp <= max_splits && best_skel.as_ref().is_none_or(|b| cut < b.est_cut) {
                    best_skel = Some(MacroSkeleton {
                        c_dmask: cur_dm.clone(),
                        est_cut: cut,
                        l1_splits: sp,
                    });
                }
            }
            let mut candidates: Vec<(f64, usize, usize, usize)> = Vec::new();
            for d_from in 0..k {
                for d_to in 0..k {
                    if d_from == d_to
                        || uf_find(&mut uf, d_from) == uf_find(&mut uf, d_to)
                        || dist_adj_counties[d_from][d_to].is_empty()
                    {
                        continue;
                    }
                    let surplus = rem_pop[d_from] - target;
                    let deficit = target - rem_pop[d_to];
                    for &c in &dist_adj_counties[d_from][d_to] {
                        if cur_dm[c].count_ones() > 1 {
                            continue;
                        }
                        let mut score = split_est[c];
                        if surplus > 0 && deficit > 0 {
                            score -= 50_000.0;
                            if g.macro_pop[c] >= surplus.min(deficit) {
                                score -= 30_000.0;
                            }
                        }
                        if attempt > 0 {
                            score += (rng.next_f64() - 0.5) * 40_000.0;
                        }
                        candidates.push((score, c, d_from, d_to));
                    }
                }
            }
            if candidates.is_empty() {
                break;
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (_, c, d_from, d_to) = candidates[0];
            cur_dm[c] |= 1u64 << d_to;
            let transfer = (rem_pop[d_from] - target).max(0).min(g.macro_pop[c]);
            rem_pop[d_from] -= transfer;
            rem_pop[d_to] += transfer;
            let rf = uf_find(&mut uf, d_from);
            let rt = uf_find(&mut uf, d_to);
            uf[rf] = rt;
            splits_used += 1;
            if splits_used >= max_splits {
                break;
            }
        }
        if let Some((cut, sp)) = eval_macro_fast(g, &cur_dm, split_est) {
            if sp <= max_splits && best_skel.as_ref().is_none_or(|b| cut < b.est_cut) {
                best_skel = Some(MacroSkeleton {
                    c_dmask: cur_dm,
                    est_cut: cut,
                    l1_splits: sp,
                });
            }
        }
    }
    best_skel
}

fn owner_to_valid_skeleton(
    g: &StateGraph,
    owner: &[usize],
    split_est: &[f64],
    max_splits: usize,
    rng: &mut Rng,
) -> Option<MacroSkeleton> {
    let m = g.n_macro;
    let k = g.seats;
    let mut d_pop = vec![0i64; k];
    let mut d_mask = vec![BitSet512::empty(); k];
    for c in 0..m {
        d_pop[owner[c]] += g.macro_pop[c];
        d_mask[owner[c]].set(c);
    }
    if d_mask
        .iter()
        .any(|dm| dm.is_empty() || !dm.is_connected(&g.macro_adj_mask))
    {
        return None;
    }

    let mut own = owner.to_vec();
    let target = g.total_pop / (k as i64);
    greedy_balance_owner(g, &mut own, &mut d_pop, &mut d_mask, target);

    let base_dm: Vec<u64> = own.iter().map(|&d| 1u64 << d).collect();
    if let Some((cut, sp)) = eval_macro_fast(g, &base_dm, split_est) {
        if sp <= max_splits {
            return Some(MacroSkeleton {
                c_dmask: base_dm,
                est_cut: cut,
                l1_splits: sp,
            });
        }
    }

    add_splits_for_owner(g, &own, &d_pop, split_est, max_splits, rng)
}

fn build_recursive_macro_skeletons(
    g: &StateGraph,
    split_est: &[f64],
    max_splits: usize,
    n_trials: usize,
    seed: u64,
) -> Vec<MacroSkeleton> {
    let mut out = Vec::new();
    let mut rng = Rng::new(seed);
    let m = g.n_macro;
    let k = g.seats;
    if g.n_l1 < k {
        return out;
    }

    let mut top_pop_counties: Vec<usize> = (0..g.n_l1).collect();
    top_pop_counties.sort_by_key(|&c| Reverse(g.macro_pop[c]));

    for trial in 0..n_trials {
        let mut seeds_d: Vec<usize> = Vec::with_capacity(k);
        if trial < n_trials / 4 {
            let n_hubs = (trial % 2) + 1;
            for _ in 0..n_hubs.min(k) {
                let pick = top_pop_counties[rng.next_usize(6.min(g.n_l1))];
                if !seeds_d.contains(&pick) {
                    seeds_d.push(pick);
                }
            }
        }
        while seeds_d.len() < k {
            let c = rng.next_usize(g.n_l1);
            if !seeds_d.contains(&c) {
                seeds_d.push(c);
            }
        }

        let mut owner = vec![usize::MAX; m];
        let mut d_pop = vec![0i64; k];
        let mut assigned = 0usize;
        for (d, &sc) in seeds_d.iter().enumerate() {
            owner[sc] = d;
            d_pop[d] += g.macro_pop[sc];
            assigned += 1;
        }
        if trial % 7 == 0 && k >= 2 && seeds_d[0] == top_pop_counties[0] {
            if let Some(&(best_nb, _)) = g.macro_adj[seeds_d[0]]
                .iter()
                .filter(|&&(nb, _)| owner[nb] == usize::MAX)
                .max_by_key(|&&(nb, _)| g.macro_pop[nb])
            {
                owner[best_nb] = 0;
                d_pop[0] += g.macro_pop[best_nb];
                assigned += 1;
            }
        }

        while assigned < m {
            let mut order_d: Vec<usize> = (0..k).collect();
            order_d.sort_by_key(|&d| d_pop[d]);
            let mut progressed = false;
            for d in order_d {
                let mut best_c = usize::MAX;
                let mut best_sc = f64::NEG_INFINITY;
                for c in 0..m {
                    if owner[c] != usize::MAX {
                        continue;
                    }
                    let mut shared_d = 0.0;
                    let mut touches_d = false;
                    for &(nb, w) in &g.macro_adj[c] {
                        if owner[nb] == d {
                            touches_d = true;
                            shared_d += w;
                        }
                    }
                    if !touches_d {
                        continue;
                    }
                    let dist2 = (g.macro_cx[c] - g.macro_cx[seeds_d[d]]).powi(2)
                        + (g.macro_cy[c] - g.macro_cy[seeds_d[d]]).powi(2);
                    let sc = shared_d - 80_000.0 * dist2.sqrt() + (rng.next_f64() - 0.5) * 30_000.0;
                    if sc > best_sc {
                        best_sc = sc;
                        best_c = c;
                    }
                }
                if best_c != usize::MAX {
                    owner[best_c] = d;
                    d_pop[d] += g.macro_pop[best_c];
                    assigned += 1;
                    progressed = true;
                    break;
                }
            }
            if !progressed {
                break;
            }
        }
        if assigned == m {
            if let Some(skel) = owner_to_valid_skeleton(g, &owner, split_est, max_splits, &mut rng)
            {
                out.push(skel);
            }
        }
    }
    out
}

#[inline]
const fn pick_random_bit(mask: u64, rng: &mut Rng) -> usize {
    let cnt = mask.count_ones() as usize;
    let mut skip = rng.next_usize(cnt);
    let mut t = mask;
    loop {
        let b = t.trailing_zeros() as usize;
        if skip == 0 {
            return b;
        }
        skip -= 1;
        t &= t - 1;
    }
}

struct MacroSaState<'a> {
    g: &'a StateGraph,
    split_est: &'a [f64],
    c_dmask: [u64; 512],
    d_cmask: [BitSet512; 64],
    cur_cut: f64,
    cur_splits: usize,
    max_splits: usize,
    split_pen: f64,
}

impl MacroSaState<'_> {
    fn delta_cut_1(&self, c: usize, old_dm: u64, new_dm: u64) -> f64 {
        let mut d = 0.0;
        let oc = old_dm.count_ones() as usize;
        let nc = new_dm.count_ones() as usize;
        if oc != nc {
            d += self.split_est[c] * ((nc as f64 - 1.0).max(0.0) - (oc as f64 - 1.0).max(0.0));
        }
        for &(v, w) in &self.g.macro_adj[c] {
            let dv = self.c_dmask[v];
            d += edge_cut_contrib(new_dm, dv, w) - edge_cut_contrib(old_dm, dv, w);
        }
        d
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_cut_2(&self, c1: usize, old1: u64, new1: u64, c2: usize, old2: u64, new2: u64) -> f64 {
        let mut d = 0.0;
        let o1 = old1.count_ones() as usize;
        let n1 = new1.count_ones() as usize;
        if o1 != n1 {
            d += self.split_est[c1] * ((n1 as f64 - 1.0).max(0.0) - (o1 as f64 - 1.0).max(0.0));
        }
        let o2 = old2.count_ones() as usize;
        let n2 = new2.count_ones() as usize;
        if o2 != n2 {
            d += self.split_est[c2] * ((n2 as f64 - 1.0).max(0.0) - (o2 as f64 - 1.0).max(0.0));
        }
        for &(v, w) in &self.g.macro_adj[c1] {
            if v == c2 {
                d += edge_cut_contrib(new1, new2, w) - edge_cut_contrib(old1, old2, w);
            } else {
                let dv = self.c_dmask[v];
                d += edge_cut_contrib(new1, dv, w) - edge_cut_contrib(old1, dv, w);
            }
        }
        for &(v, w) in &self.g.macro_adj[c2] {
            if v != c1 {
                let dv = self.c_dmask[v];
                d += edge_cut_contrib(new2, dv, w) - edge_cut_contrib(old2, dv, w);
            }
        }
        d
    }

    fn try_flip_intact(&mut self, temp: f64, rng: &mut Rng) {
        let m = self.g.n_macro;
        let c = rng.next_usize(m);
        let old_dm = self.c_dmask[c];
        if old_dm & (old_dm - 1) != 0 || self.g.macro_adj[c].is_empty() {
            return;
        }
        let d_old = old_dm.trailing_zeros() as usize;
        let nb = self.g.macro_adj[c][rng.next_usize(self.g.macro_adj[c].len())].0;
        let d_new = pick_random_bit(self.c_dmask[nb], rng);
        if d_new == d_old {
            return;
        }
        let new_dm = 1u64 << d_new;

        let d_cut = self.delta_cut_1(c, old_dm, new_dm);
        if d_cut > 0.0 && rng.next_f64() >= (-d_cut / temp).exp() {
            return;
        }

        let mut nm_old = self.d_cmask[d_old];
        nm_old.clear(c);
        if nm_old.is_empty() || !nm_old.is_connected(&self.g.macro_adj_mask) {
            return;
        }

        self.c_dmask[c] = new_dm;
        if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m]) {
            self.c_dmask[c] = old_dm;
            return;
        }
        self.d_cmask[d_old] = nm_old;
        self.d_cmask[d_new].set(c);
        self.cur_cut += d_cut;
    }

    fn try_rotate_or_add_split(&mut self, temp: f64, rng: &mut Rng, split_buf: &mut [usize; 64]) {
        let m = self.g.n_macro;
        let mut n_sp = 0usize;
        for c in 0..m {
            if !self.g.macro_is_water[c]
                && self.c_dmask[c].count_ones() > 1
                && n_sp < split_buf.len()
            {
                split_buf[n_sp] = c;
                n_sp += 1;
            }
        }
        if n_sp == 0 {
            if self.cur_splits >= self.max_splits {
                return;
            }
            let c = rng.next_usize(m);
            if self.g.macro_is_water[c] || self.g.macro_adj[c].is_empty() {
                return;
            }
            let nb = self.g.macro_adj[c][rng.next_usize(self.g.macro_adj[c].len())].0;
            let d_add = pick_random_bit(self.c_dmask[nb], rng);
            let old_dm = self.c_dmask[c];
            if (old_dm & (1u64 << d_add)) != 0 {
                return;
            }
            let new_dm = old_dm | (1u64 << d_add);
            let d_cut = self.delta_cut_1(c, old_dm, new_dm);
            let d_obj = d_cut + self.split_pen;
            if d_obj > 0.0 && rng.next_f64() >= (-d_obj / temp).exp() {
                return;
            }
            self.c_dmask[c] = new_dm;
            if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m]) {
                self.c_dmask[c] = old_dm;
                return;
            }
            self.d_cmask[d_add].set(c);
            self.cur_cut += d_cut;
            self.cur_splits += 1;
            return;
        }

        let c_old = split_buf[rng.next_usize(n_sp)];
        let old1 = self.c_dmask[c_old];
        let drop_d = pick_random_bit(old1, rng);
        let new1 = old1 & !(1u64 << drop_d);
        let mut nm_drop = self.d_cmask[drop_d];
        nm_drop.clear(c_old);
        if nm_drop.is_empty() || !nm_drop.is_connected(&self.g.macro_adj_mask) {
            return;
        }

        if rng.next_usize(5) == 0 {
            let d_cut = self.delta_cut_1(c_old, old1, new1);
            let d_obj = d_cut - self.split_pen;
            if d_obj > 0.0 && rng.next_f64() >= (-d_obj / temp).exp() {
                return;
            }
            self.c_dmask[c_old] = new1;
            if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m]) {
                self.c_dmask[c_old] = old1;
                return;
            }
            self.d_cmask[drop_d] = nm_drop;
            self.cur_cut += d_cut;
            self.cur_splits -= 1;
        } else {
            let c_new = rng.next_usize(m);
            if c_new == c_old || self.g.macro_is_water[c_new] || self.g.macro_adj[c_new].is_empty()
            {
                return;
            }
            let nb = self.g.macro_adj[c_new][rng.next_usize(self.g.macro_adj[c_new].len())].0;
            let d_add = pick_random_bit(self.c_dmask[nb], rng);
            let old2 = self.c_dmask[c_new];
            if (old2 & (1u64 << d_add)) != 0 {
                return;
            }
            let new2 = old2 | (1u64 << d_add);

            let d_cut = self.delta_cut_2(c_old, old1, new1, c_new, old2, new2);
            if d_cut > 0.0 && rng.next_f64() >= (-d_cut / temp).exp() {
                return;
            }

            let mut nm_add = if d_add == drop_d {
                nm_drop
            } else {
                self.d_cmask[d_add]
            };
            nm_add.set(c_new);
            if !nm_add.is_connected(&self.g.macro_adj_mask) {
                return;
            }

            self.c_dmask[c_old] = new1;
            self.c_dmask[c_new] = new2;
            if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m]) {
                self.c_dmask[c_old] = old1;
                self.c_dmask[c_new] = old2;
                return;
            }
            self.d_cmask[drop_d] = nm_drop;
            self.d_cmask[d_add] = nm_add;
            self.cur_cut += d_cut;
        }
    }

    fn try_two_county_swap(&mut self, temp: f64, rng: &mut Rng) {
        let m = self.g.n_macro;
        let c1 = rng.next_usize(m);
        let old1 = self.c_dmask[c1];
        if old1 & (old1 - 1) != 0 || self.g.macro_adj[c1].is_empty() {
            return;
        }
        let d1 = old1.trailing_zeros() as usize;
        let nb = self.g.macro_adj[c1][rng.next_usize(self.g.macro_adj[c1].len())].0;
        let d2 = pick_random_bit(self.c_dmask[nb], rng);
        if d2 == d1 {
            return;
        }
        let mut bnd2 = BitSet512::empty();
        for u in self.d_cmask[d1].iter_ones() {
            bnd2.or_assign(&self.g.macro_adj_mask[u]);
        }
        bnd2 = bnd2.and(&self.d_cmask[d2]);
        let cnt2 = bnd2.count_ones() as usize;
        if cnt2 == 0 {
            return;
        }
        let skip = rng.next_usize(cnt2);
        let Some(c2) = bnd2.iter_ones().nth(skip) else {
            return;
        };
        if c2 == c1 || self.c_dmask[c2] != (1u64 << d2) {
            return;
        }
        let old2 = 1u64 << d2;
        let d_cut = self.delta_cut_2(c1, old1, old2, c2, old2, old1);
        if d_cut > 0.0 && rng.next_f64() >= (-d_cut / temp).exp() {
            return;
        }

        let mut nm1 = self.d_cmask[d1];
        nm1.clear(c1);
        nm1.set(c2);
        let mut nm2 = self.d_cmask[d2];
        nm2.clear(c2);
        nm2.set(c1);
        if !nm1.is_connected(&self.g.macro_adj_mask) || !nm2.is_connected(&self.g.macro_adj_mask) {
            return;
        }

        self.c_dmask[c1] = old2;
        self.c_dmask[c2] = old1;
        if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m]) {
            self.c_dmask[c1] = old1;
            self.c_dmask[c2] = old2;
            return;
        }
        self.d_cmask[d1] = nm1;
        self.d_cmask[d2] = nm2;
        self.cur_cut += d_cut;
    }
}

/// Zero-allocation flat-bitmask county-tree simulated annealing.
#[must_use]
pub fn sa_optimize_macro_skeleton(
    g: &StateGraph,
    init: &MacroSkeleton,
    split_est: &[f64],
    max_splits: usize,
    pure_perimeter: bool,
    iters: usize,
    seed: u64,
) -> MacroSkeleton {
    const T_START: f64 = 120_000.0;
    const T_END: f64 = 80.0;

    let m = g.n_macro;
    let mut rng = Rng::new(seed);
    let mut c_dmask = [0u64; 512];
    let mut d_cmask = [BitSet512::empty(); 64];
    for (c, &dm) in init.c_dmask.iter().enumerate().take(m) {
        c_dmask[c] = dm;
        let mut t = dm;
        while t != 0 {
            let d = t.trailing_zeros() as usize;
            d_cmask[d].set(c);
            t &= t - 1;
        }
    }

    let mut st = MacroSaState {
        g,
        split_est,
        c_dmask,
        d_cmask,
        cur_cut: init.est_cut,
        cur_splits: init.l1_splits,
        max_splits,
        split_pen: if pure_perimeter { 0.0 } else { 5000.0 },
    };

    let mut best_dm = init.c_dmask.clone();
    let mut best_cut = st.cur_cut;
    let mut best_splits = st.cur_splits;
    let mut split_buf = [0usize; 64];

    for it in 0..iters {
        let frac = (it as f64) / (iters.max(1) as f64);
        let temp = T_START * (T_END / T_START).powf(frac);
        let mv = rng.next_usize(100);
        if mv < 50 {
            st.try_flip_intact(temp, &mut rng);
        } else if mv < 80 {
            st.try_rotate_or_add_split(temp, &mut rng, &mut split_buf);
        } else {
            st.try_two_county_swap(temp, &mut rng);
        }

        let better = if pure_perimeter {
            st.cur_cut + 1e-6 < best_cut
        } else {
            st.cur_splits < best_splits
                || (st.cur_splits == best_splits && st.cur_cut + 1e-6 < best_cut)
        };
        if better {
            best_cut = st.cur_cut;
            best_splits = st.cur_splits;
            best_dm[..m].copy_from_slice(&st.c_dmask[..m]);
        }
    }

    let (exact_cut, exact_splits) =
        eval_macro_fast(g, &best_dm, split_est).unwrap_or((best_cut, best_splits));
    MacroSkeleton {
        c_dmask: best_dm,
        est_cut: exact_cut,
        l1_splits: exact_splits,
    }
}

fn is_valid_0split(g: &StateGraph, owner: &[usize]) -> bool {
    let mut d_pop = vec![0i64; g.seats];
    let mut d_mask = vec![BitSet512::empty(); g.seats];
    for (c, &d) in owner.iter().enumerate().take(g.n_macro) {
        if d >= g.seats {
            return false;
        }
        d_pop[d] += g.macro_pop[c];
        d_mask[d].set(c);
    }
    for d in 0..g.seats {
        if d_pop[d] < g.lo_pop || d_pop[d] > g.hi_pop || !d_mask[d].is_connected(&g.macro_adj_mask)
        {
            return false;
        }
    }
    true
}

fn eval_owner_cut(g: &StateGraph, own: &[usize]) -> f64 {
    let mut c = 0.0;
    for u in 0..g.n_macro {
        for &(v, w) in &g.macro_adj[u] {
            if u < v && own[u] != own[v] {
                c += w;
            }
        }
    }
    c
}

fn lns_0split_pair_pass(
    g: &StateGraph,
    owner: &mut Vec<usize>,
    cur_cut: &mut f64,
    pair_budget: usize,
    round_seed: u64,
) -> bool {
    let m = g.n_macro;
    let k = g.seats;
    for d1 in 0..k {
        for d2 in (d1 + 1)..k {
            let mut touches = false;
            let mut old_pair_cut = 0.0;
            for u in 0..m {
                if owner[u] == d1 {
                    for &(v, w) in &g.macro_adj[u] {
                        if owner[v] == d2 {
                            touches = true;
                            old_pair_cut += w;
                        }
                    }
                }
            }
            if !touches {
                continue;
            }
            let mut sub_cs = Vec::new();
            let mut c_to_sub = vec![-1i32; m];
            let mut tot_pair = 0i64;
            for c in 0..m {
                if owner[c] == d1 || owner[c] == d2 {
                    c_to_sub[c] = sub_cs.len() as i32;
                    sub_cs.push(c);
                    tot_pair += g.macro_pop[c];
                }
            }
            let lo_a = g.lo_pop.max(tot_pair - g.hi_pop);
            let hi_a = g.hi_pop.min(tot_pair - g.lo_pop);
            if lo_a > hi_a {
                continue;
            }
            let ms = sub_cs.len();
            let vg: Vec<i32> = (0..g.n).map(|v| c_to_sub[g.macro_of_vtd[v]]).collect();
            let prob = build_subproblem_from_vtd_groups(
                g,
                SubProblemSpec {
                    vtd_group: &vg,
                    m: ms,
                    lo_a,
                    hi_a,
                    pinned: vec![-1i8; ms],
                    require_touch_a: false,
                    require_touch_b: false,
                },
            );
            let init_side: Vec<u8> = sub_cs.iter().map(|&c| u8::from(owner[c] != d1)).collect();
            let init_pa: i64 = sub_cs
                .iter()
                .filter(|&&c| owner[c] == d1)
                .map(|&c| g.macro_pop[c])
                .sum();
            let init_sol = CutSolution {
                side: init_side,
                pop_a: init_pa,
                cost: old_pair_cut,
                proven_optimal: false,
            };
            let pr = solve_primal_2way(&prob, 32, 3500, round_seed ^ (d1 * 17 + d2) as u64);
            let warm = match pr {
                Some(p) if p.cost + 1e-6 < init_sol.cost => Some(p),
                _ => Some(init_sol),
            };
            if let Some(best_s) = solve_dual_astar(&prob, warm, pair_budget) {
                if best_s.cost + 1e-6 < old_pair_cut {
                    let mut cand = owner.clone();
                    for (si, &c) in sub_cs.iter().enumerate() {
                        cand[c] = if best_s.side[si] == 0 { d1 } else { d2 };
                    }
                    if is_valid_0split(g, &cand) {
                        *owner = cand;
                        *cur_cut = eval_owner_cut(g, owner);
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn lns_0split_triple_pass(
    g: &StateGraph,
    owner: &mut Vec<usize>,
    cur_cut: &mut f64,
    triple_budget: usize,
    round_seed: u64,
) -> bool {
    let m = g.n_macro;
    let k = g.seats;
    if k != 4 {
        return false;
    }
    for d_out in 0..k {
        let ds: Vec<usize> = (0..k).filter(|&d| d != d_out).collect();
        let mut sub_cs = Vec::new();
        let mut c_to_sub = vec![-1i32; m];
        let mut mask3 = BitSet512::empty();
        let mut tot3 = 0i64;
        for c in 0..m {
            if owner[c] != d_out {
                c_to_sub[c] = sub_cs.len() as i32;
                sub_cs.push(c);
                mask3.set(c);
                tot3 += g.macro_pop[c];
            }
        }
        if !mask3.is_connected(&g.macro_adj_mask) {
            continue;
        }
        let lo1 = g.lo_pop.max(tot3 - 2 * g.hi_pop);
        let hi1 = g.hi_pop.min(tot3 - 2 * g.lo_pop);
        if lo1 > hi1 {
            continue;
        }
        let ms = sub_cs.len();
        let vg: Vec<i32> = (0..g.n).map(|v| c_to_sub[g.macro_of_vtd[v]]).collect();
        let prob1 = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &vg,
                m: ms,
                lo_a: lo1,
                hi_a: hi1,
                pinned: vec![-1i8; ms],
                require_touch_a: false,
                require_touch_b: false,
            },
        );
        let mut seen_t = HashSet::new();
        for try_i in 0..5u64 {
            let Some(s1) =
                solve_primal_2way(&prob1, 16, 2500, round_seed ^ ((d_out as u64) * 31 + try_i))
            else {
                continue;
            };
            let s1_opt = if try_i == 0 {
                solve_dual_astar(&prob1, Some(s1.clone()), triple_budget).unwrap_or(s1)
            } else {
                s1
            };
            if !seen_t.insert(cut_mask_sig(&s1_opt.side)) {
                continue;
            }
            let mut sub2 = Vec::new();
            let mut c2sub = vec![-1i32; m];
            let mut tot2 = 0i64;
            for (si, &c) in sub_cs.iter().enumerate() {
                if s1_opt.side[si] == 1 {
                    c2sub[c] = sub2.len() as i32;
                    sub2.push(c);
                    tot2 += g.macro_pop[c];
                }
            }
            let lo2 = g.lo_pop.max(tot2 - g.hi_pop);
            let hi2 = g.hi_pop.min(tot2 - g.lo_pop);
            if lo2 > hi2 {
                continue;
            }
            let m2 = sub2.len();
            let vg2: Vec<i32> = (0..g.n).map(|v| c2sub[g.macro_of_vtd[v]]).collect();
            let prob2 = build_subproblem_from_vtd_groups(
                g,
                SubProblemSpec {
                    vtd_group: &vg2,
                    m: m2,
                    lo_a: lo2,
                    hi_a: hi2,
                    pinned: vec![-1i8; m2],
                    require_touch_a: false,
                    require_touch_b: false,
                },
            );
            let pr2 = solve_primal_2way(&prob2, 24, 2500, round_seed ^ (try_i * 777 + 13));
            if let Some(s2) = solve_dual_astar(&prob2, pr2, triple_budget) {
                let mut cand = owner.clone();
                for (si, &c) in sub_cs.iter().enumerate() {
                    if s1_opt.side[si] == 0 {
                        cand[c] = ds[0];
                    }
                }
                for (si, &c) in sub2.iter().enumerate() {
                    cand[c] = if s2.side[si] == 0 { ds[1] } else { ds[2] };
                }
                let nc = eval_owner_cut(g, &cand);
                if nc + 1e-6 < *cur_cut && is_valid_0split(g, &cand) {
                    *owner = cand;
                    *cur_cut = nc;
                    return true;
                }
            }
        }
    }
    false
}

fn lns_0split_macro(g: &StateGraph, owner: &mut Vec<usize>, deep: bool, seed: u64) -> f64 {
    let pair_budget = if deep { 2_000_000 } else { 1_200_000 };
    let triple_budget = if deep { 800_000 } else { 400_000 };
    let mut cur_cut = eval_owner_cut(g, owner);

    for round in 0..12 {
        let r_seed = seed ^ ((round as u64) * 1009);
        if lns_0split_pair_pass(g, owner, &mut cur_cut, pair_budget, r_seed) {
            continue;
        }
        if !lns_0split_triple_pass(g, owner, &mut cur_cut, triple_budget, r_seed ^ 0x997) {
            break;
        }
    }
    cur_cut
}

fn harvest_unique_2way_cuts(
    prob: &crate::dual_cut::SubProblem,
    n_seeds: u64,
    threads: usize,
    seed: u64,
    step_mul: u64,
) -> Vec<CutSolution> {
    let mut cuts: Vec<CutSolution> = Vec::new();
    let mut seen: HashSet<BitSet512> = HashSet::new();
    if let Some(opt) = solve_dual_astar(prob, solve_primal_2way(prob, 40, 4000, seed), 1_500_000) {
        if seen.insert(cut_mask_sig(&opt.side)) {
            cuts.push(opt);
        }
    }

    let mut slots: Vec<Vec<CutSolution>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        for (tid, slot) in slots.iter_mut().enumerate() {
            s.spawn(move || {
                for r in (tid as u64..n_seeds).step_by(threads) {
                    if let Some(sol) =
                        solve_primal_2way(prob, 6, 2500, seed ^ ((r + 1).wrapping_mul(step_mul)))
                    {
                        slot.push(sol);
                    }
                }
            });
        }
    });

    let mut extra: Vec<CutSolution> = slots.into_iter().flatten().collect();
    extra.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    for sol in extra {
        if seen.insert(cut_mask_sig(&sol.side)) {
            cuts.push(sol);
        }
    }
    cuts
}

fn run_0split_k4_two_plus_two(
    g: &StateGraph,
    vg_all: &[i32],
    deep: bool,
    threads: usize,
    seed: u64,
) -> (usize, Vec<(f64, Vec<usize>)>) {
    let m = g.n_macro;
    let lo_h = (2 * g.lo_pop).max(g.total_pop - 2 * g.hi_pop);
    let hi_h = (2 * g.hi_pop).min(g.total_pop - 2 * g.lo_pop);
    let prob_half = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: vg_all,
            m,
            lo_a: lo_h,
            hi_a: hi_h,
            pinned: vec![-1i8; m],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let half_cuts = harvest_unique_2way_cuts(
        &prob_half,
        if deep { 48 } else { 20 },
        threads,
        seed,
        0x9e37_79b9_7f4a_7c15,
    );
    let n_uniq = half_cuts.len();

    let mut slots: Vec<Vec<(f64, Vec<usize>)>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        let hc_ref = &half_cuts;
        for (tid, slot) in slots.iter_mut().enumerate() {
            s.spawn(move || {
                for hi_idx in (tid..hc_ref.len()).step_by(threads) {
                    let hc = &hc_ref[hi_idx];
                    let mut halves_ok = true;
                    let mut owner = vec![0usize; m];
                    for side_val in 0..2u8 {
                        let sub_cs: Vec<usize> =
                            (0..m).filter(|&c| hc.side[c] == side_val).collect();
                        let tot_s: i64 = sub_cs.iter().map(|&c| g.macro_pop[c]).sum();
                        let lo_s = g.lo_pop.max(tot_s - g.hi_pop);
                        let hi_s = g.hi_pop.min(tot_s - g.lo_pop);
                        if lo_s > hi_s {
                            halves_ok = false;
                            break;
                        }
                        let mut c2s = vec![-1i32; m];
                        for (i, &c) in sub_cs.iter().enumerate() {
                            c2s[c] = i as i32;
                        }
                        let vg: Vec<i32> = (0..g.n).map(|v| c2s[g.macro_of_vtd[v]]).collect();
                        let ps = build_subproblem_from_vtd_groups(
                            g,
                            SubProblemSpec {
                                vtd_group: &vg,
                                m: sub_cs.len(),
                                lo_a: lo_s,
                                hi_a: hi_s,
                                pinned: vec![-1i8; sub_cs.len()],
                                require_touch_a: false,
                                require_touch_b: false,
                            },
                        );
                        let pr = solve_primal_2way(
                            &ps,
                            24,
                            3000,
                            seed ^ ((hi_idx as u64) * 97 + u64::from(side_val)),
                        );
                        if let Some(sol) = solve_dual_astar(&ps, pr, 1_000_000) {
                            let d_base = (side_val as usize) * 2;
                            for (i, &c) in sub_cs.iter().enumerate() {
                                owner[c] = d_base + sol.side[i] as usize;
                            }
                        } else {
                            halves_ok = false;
                            break;
                        }
                    }
                    if halves_ok && is_valid_0split(g, &owner) {
                        let c =
                            lns_0split_macro(g, &mut owner, deep, seed ^ (hi_idx as u64 * 1337));
                        if is_valid_0split(g, &owner) {
                            slot.push((c, owner));
                        }
                    }
                }
            });
        }
    });
    (n_uniq, slots.into_iter().flatten().collect())
}

fn expand_k4_one_plus_three_cut(
    g: &StateGraph,
    c1: &CutSolution,
    k1_idx: usize,
    deep: bool,
    seed: u64,
    out: &mut Vec<(f64, Vec<usize>)>,
) {
    let m = g.n_macro;
    let rem3: Vec<usize> = (0..m).filter(|&c| c1.side[c] == 1).collect();
    let tot3: i64 = rem3.iter().map(|&c| g.macro_pop[c]).sum();
    let lo_1b = g.lo_pop.max(tot3 - 2 * g.hi_pop);
    let hi_1b = g.hi_pop.min(tot3 - 2 * g.lo_pop);
    if lo_1b > hi_1b {
        return;
    }
    let mut c2r3 = vec![-1i32; m];
    for (i, &c) in rem3.iter().enumerate() {
        c2r3[c] = i as i32;
    }
    let vg3: Vec<i32> = (0..g.n).map(|v| c2r3[g.macro_of_vtd[v]]).collect();
    let prob3 = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vg3,
            m: rem3.len(),
            lo_a: lo_1b,
            hi_a: hi_1b,
            pinned: vec![-1i8; rem3.len()],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let mut seen_s3 = HashSet::new();
    let n_sub = if deep { 5u64 } else { 3u64 };
    for sub_try in 0..n_sub {
        let pr3 = solve_primal_2way(&prob3, 12, 2500, seed ^ ((k1_idx as u64) * 313 + sub_try));
        let s3_opt = if sub_try == 0 {
            solve_dual_astar(&prob3, pr3, 600_000)
        } else {
            pr3
        };
        let Some(s3) = s3_opt else {
            continue;
        };
        if !seen_s3.insert(cut_mask_sig(&s3.side)) {
            continue;
        }
        let rem2: Vec<usize> = rem3
            .iter()
            .enumerate()
            .filter(|&(i, _)| s3.side[i] == 1)
            .map(|(_, &c)| c)
            .collect();
        let tot2: i64 = rem2.iter().map(|&c| g.macro_pop[c]).sum();
        let lo2 = g.lo_pop.max(tot2 - g.hi_pop);
        let hi2 = g.hi_pop.min(tot2 - g.lo_pop);
        if lo2 > hi2 {
            continue;
        }
        let mut c2r2 = vec![-1i32; m];
        for (i, &c) in rem2.iter().enumerate() {
            c2r2[c] = i as i32;
        }
        let vg2: Vec<i32> = (0..g.n).map(|v| c2r2[g.macro_of_vtd[v]]).collect();
        let prob2 = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &vg2,
                m: rem2.len(),
                lo_a: lo2,
                hi_a: hi2,
                pinned: vec![-1i8; rem2.len()],
                require_touch_a: false,
                require_touch_b: false,
            },
        );
        let pr2 = solve_primal_2way(&prob2, 20, 2500, seed ^ ((k1_idx as u64) * 719 + sub_try));
        if let Some(s2) = solve_dual_astar(&prob2, pr2, 800_000) {
            let mut owner = vec![0usize; m];
            for (i, &c) in rem3.iter().enumerate() {
                if s3.side[i] == 0 {
                    owner[c] = 1;
                }
            }
            for (i, &c) in rem2.iter().enumerate() {
                owner[c] = if s2.side[i] == 0 { 2 } else { 3 };
            }
            if is_valid_0split(g, &owner) {
                let c = lns_0split_macro(
                    g,
                    &mut owner,
                    deep,
                    seed ^ ((k1_idx as u64) * 2027 + sub_try),
                );
                if is_valid_0split(g, &owner) {
                    out.push((c, owner));
                }
            }
        }
    }
}

fn run_0split_k4_one_plus_three(
    g: &StateGraph,
    vg_all: &[i32],
    deep: bool,
    threads: usize,
    seed: u64,
) -> (usize, Vec<(f64, Vec<usize>)>) {
    let m = g.n_macro;
    let lo_1 = g.lo_pop.max(g.total_pop - 3 * g.hi_pop);
    let hi_1 = g.hi_pop.min(g.total_pop - 3 * g.lo_pop);
    let prob_1 = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: vg_all,
            m,
            lo_a: lo_1,
            hi_a: hi_1,
            pinned: vec![-1i8; m],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let k1_cuts = harvest_unique_2way_cuts(
        &prob_1,
        if deep { 48 } else { 20 },
        threads,
        seed ^ 0xCAFE,
        0x517c_c1b7_2722_0a95,
    );
    let n_uniq = k1_cuts.len();

    let mut slots: Vec<Vec<(f64, Vec<usize>)>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        let k1_ref = &k1_cuts;
        for (tid, slot) in slots.iter_mut().enumerate() {
            s.spawn(move || {
                for k1_idx in (tid..k1_ref.len()).step_by(threads) {
                    expand_k4_one_plus_three_cut(g, &k1_ref[k1_idx], k1_idx, deep, seed, slot);
                }
            });
        }
    });
    (n_uniq, slots.into_iter().flatten().collect())
}

struct ZeroSplitSaState<'a> {
    g: &'a StateGraph,
    owner: Vec<usize>,
    d_mask: Vec<BitSet512>,
    d_pop: Vec<i64>,
    cur_cut: f64,
    cur_viol: i64,
}

impl<'a> ZeroSplitSaState<'a> {
    const fn pop_viol_one(&self, p: i64) -> i64 {
        if p < self.g.lo_pop {
            self.g.lo_pop - p
        } else if p > self.g.hi_pop {
            p - self.g.hi_pop
        } else {
            0
        }
    }

    fn init_random(g: &'a StateGraph, rng: &mut Rng) -> Option<Self> {
        let m = g.n_macro;
        let k = g.seats;
        let mut owner = vec![usize::MAX; m];
        let mut d_mask = vec![BitSet512::empty(); k];
        let mut d_pop = vec![0i64; k];
        let mut seeds_d = Vec::with_capacity(k);
        while seeds_d.len() < k {
            let c = rng.next_usize(m);
            if !seeds_d.contains(&c) {
                seeds_d.push(c);
            }
        }
        let mut assigned = 0usize;
        for (d, &sc) in seeds_d.iter().enumerate() {
            owner[sc] = d;
            d_mask[d].set(sc);
            d_pop[d] += g.macro_pop[sc];
            assigned += 1;
        }
        while assigned < m {
            let mut ord: Vec<usize> = (0..k).collect();
            ord.sort_by_key(|&d| d_pop[d]);
            let mut prog = false;
            for d in ord {
                let cand: Vec<usize> = (0..m)
                    .filter(|&c| {
                        owner[c] == usize::MAX && d_mask[d].intersects(&g.macro_adj_mask[c])
                    })
                    .collect();
                if !cand.is_empty() {
                    let pick = cand[rng.next_usize(cand.len())];
                    owner[pick] = d;
                    d_mask[d].set(pick);
                    d_pop[d] += g.macro_pop[pick];
                    assigned += 1;
                    prog = true;
                    break;
                }
            }
            if !prog {
                break;
            }
        }
        if assigned < m {
            return None;
        }
        let cur_cut = eval_owner_cut(g, &owner);
        let mut st = Self {
            g,
            owner,
            d_mask,
            d_pop,
            cur_cut,
            cur_viol: 0,
        };
        st.cur_viol = st.d_pop.iter().map(|&p| st.pop_viol_one(p)).sum();
        Some(st)
    }

    fn try_single_flip(&mut self, temp: f64, pen: f64, rng: &mut Rng) {
        let c = rng.next_usize(self.g.n_macro);
        let d_old = self.owner[c];
        let deg = self.g.macro_adj[c].len();
        if deg == 0 || self.d_mask[d_old].count_ones() <= 1 {
            return;
        }
        let nb = self.g.macro_adj[c][rng.next_usize(deg)].0;
        let d_new = self.owner[nb];
        if d_new == d_old {
            return;
        }
        let mut d_cut = 0.0;
        for &(v, w) in &self.g.macro_adj[c] {
            if self.owner[v] == d_old {
                d_cut += w;
            } else if self.owner[v] == d_new {
                d_cut -= w;
            }
        }
        let p_c = self.g.macro_pop[c];
        let d_viol = self.pop_viol_one(self.d_pop[d_old] - p_c)
            + self.pop_viol_one(self.d_pop[d_new] + p_c)
            - self.pop_viol_one(self.d_pop[d_old])
            - self.pop_viol_one(self.d_pop[d_new]);
        let d_obj = d_cut + pen * (d_viol as f64);
        if d_obj > 0.0 && rng.next_f64() >= (-d_obj / temp).exp() {
            return;
        }
        let mut new_old_mask = self.d_mask[d_old];
        new_old_mask.clear(c);
        if !new_old_mask.is_connected(&self.g.macro_adj_mask) {
            return;
        }
        self.owner[c] = d_new;
        self.d_mask[d_old] = new_old_mask;
        self.d_mask[d_new].set(c);
        self.d_pop[d_old] -= p_c;
        self.d_pop[d_new] += p_c;
        self.cur_cut += d_cut;
        self.cur_viol += d_viol;
    }

    fn try_two_swap(&mut self, temp: f64, pen: f64, rng: &mut Rng) {
        let c1 = rng.next_usize(self.g.n_macro);
        let d1 = self.owner[c1];
        let deg1 = self.g.macro_adj[c1].len();
        if deg1 == 0 || self.d_mask[d1].count_ones() <= 1 {
            return;
        }
        let nb1 = self.g.macro_adj[c1][rng.next_usize(deg1)].0;
        let d2 = self.owner[nb1];
        if d2 == d1 || self.d_mask[d2].count_ones() <= 1 {
            return;
        }
        let mut bnd2_mask = BitSet512::empty();
        for u in self.d_mask[d1].iter_ones() {
            bnd2_mask.or_assign(&self.g.macro_adj_mask[u]);
        }
        bnd2_mask = bnd2_mask.and(&self.d_mask[d2]);
        let cnt2 = bnd2_mask.count_ones() as usize;
        if cnt2 == 0 {
            return;
        }
        let Some(c2) = bnd2_mask.iter_ones().nth(rng.next_usize(cnt2)) else {
            return;
        };
        let p1 = self.g.macro_pop[c1];
        let p2 = self.g.macro_pop[c2];
        let d_viol = self.pop_viol_one(self.d_pop[d1] - p1 + p2)
            + self.pop_viol_one(self.d_pop[d2] - p2 + p1)
            - self.pop_viol_one(self.d_pop[d1])
            - self.pop_viol_one(self.d_pop[d2]);
        let mut d_cut = 0.0;
        for &(v, w) in &self.g.macro_adj[c1] {
            if v != c2 {
                if self.owner[v] == d1 {
                    d_cut += w;
                } else if self.owner[v] == d2 {
                    d_cut -= w;
                }
            }
        }
        for &(v, w) in &self.g.macro_adj[c2] {
            if v != c1 {
                if self.owner[v] == d2 {
                    d_cut += w;
                } else if self.owner[v] == d1 {
                    d_cut -= w;
                }
            }
        }
        let d_obj = d_cut + pen * (d_viol as f64);
        if d_obj > 0.0 && rng.next_f64() >= (-d_obj / temp).exp() {
            return;
        }
        let mut nm1 = self.d_mask[d1];
        nm1.clear(c1);
        nm1.set(c2);
        let mut nm2 = self.d_mask[d2];
        nm2.clear(c2);
        nm2.set(c1);
        if !nm1.is_connected(&self.g.macro_adj_mask) || !nm2.is_connected(&self.g.macro_adj_mask) {
            return;
        }
        self.owner[c1] = d2;
        self.owner[c2] = d1;
        self.d_mask[d1] = nm1;
        self.d_mask[d2] = nm2;
        self.d_pop[d1] = self.d_pop[d1] - p1 + p2;
        self.d_pop[d2] = self.d_pop[d2] - p2 + p1;
        self.cur_cut += d_cut;
        self.cur_viol += d_viol;
    }
}

fn run_0split_sa_chain(g: &StateGraph, iters: usize, rng: &mut Rng) -> Option<Vec<usize>> {
    const T_START: f64 = 160_000.0;
    const T_END: f64 = 120.0;

    let mut st = ZeroSplitSaState::init_random(g, rng)?;
    let mut best_local_cut = f64::INFINITY;
    let mut best_local_own: Option<Vec<usize>> = None;

    for it in 0..iters {
        let frac = (it as f64) / (iters.max(1) as f64);
        let temp = T_START * (T_END / T_START).powf(frac);
        let pen = 1.0 + 180.0 * frac * frac * frac;

        if rng.next_usize(10) < 7 {
            st.try_single_flip(temp, pen, rng);
        } else {
            st.try_two_swap(temp, pen, rng);
        }

        if st.cur_viol == 0 && st.cur_cut + 1e-6 < best_local_cut {
            best_local_cut = st.cur_cut;
            best_local_own = Some(st.owner.clone());
        }
    }
    best_local_own
}

fn dedup_top_0split_owners(
    g: &StateGraph,
    mut found_owners: Vec<(f64, Vec<usize>)>,
    max_keep: usize,
) -> Vec<(f64, Vec<usize>)> {
    found_owners.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut top_unique: Vec<(f64, Vec<usize>)> = Vec::new();
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    for (cut, own) in found_owners {
        if !is_valid_0split(g, &own) {
            continue;
        }
        let mut map = HashMap::new();
        let mut nxt = 0usize;
        let sig: Vec<usize> = own
            .iter()
            .map(|&d| {
                *map.entry(d).or_insert_with(|| {
                    let x = nxt;
                    nxt += 1;
                    x
                })
            })
            .collect();
        if seen.insert(sig) {
            top_unique.push((cut, own));
            if top_unique.len() >= max_keep {
                break;
            }
        }
    }
    top_unique
}

/// Parallel deduplicated 0-split solver combining `(2+2)`/`(1+3)` Dual-A* with 2-swap SA.
#[must_use]
pub fn solve_0split_kseat_deep(
    g: &StateGraph,
    deep: bool,
    num_threads: usize,
    seed: u64,
    verbose: bool,
) -> Option<FullPlan> {
    let t0 = Instant::now();
    let threads = num_threads.max(1);
    if verbose {
        println!(
            "[0-Split Deep] Launching parallel deduplicated (2+2) & (1+3) Dual-A* + 2-Swap BitSet512 SA (deep={deep}, threads={threads})..."
        );
    }

    let mut found_owners: Vec<(f64, Vec<usize>)> = Vec::new();
    if g.seats == 4 {
        let vg_all: Vec<i32> = (0..g.n).map(|v| g.macro_of_vtd[v] as i32).collect();
        let (n_h, h_res) = run_0split_k4_two_plus_two(g, &vg_all, deep, threads, seed);
        found_owners.extend(h_res);
        if verbose {
            let best_cut = found_owners
                .iter()
                .map(|x| x.0)
                .fold(f64::INFINITY, f64::min)
                / METERS_PER_MILE;
            println!(
                "  [0-Split (2+2)] {n_h} unique k=2 cuts -> {} valid plans in {:.2}s | best cut={best_cut:.4} mi",
                found_owners.len(),
                t0.elapsed().as_secs_f64(),
            );
        }

        let (n_k1, k1_res) = run_0split_k4_one_plus_three(g, &vg_all, deep, threads, seed);
        found_owners.extend(k1_res);
        if verbose {
            let best_cut = found_owners
                .iter()
                .map(|x| x.0)
                .fold(f64::INFINITY, f64::min)
                / METERS_PER_MILE;
            println!(
                "  [0-Split (1+3)] {n_k1} unique k=1 cuts -> total {} valid plans in {:.2}s | best cut={best_cut:.4} mi",
                found_owners.len(),
                t0.elapsed().as_secs_f64(),
            );
        }
    }

    let chains_per_thread = if deep { 500usize } else { 200usize };
    let iters_per_chain = if deep { 220_000usize } else { 120_000usize };
    let mut sa_slots: Vec<Vec<(f64, Vec<usize>)>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        for (tid, slot) in sa_slots.iter_mut().enumerate() {
            s.spawn(move || {
                let mut rng = Rng::new(seed ^ (tid as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03));
                for ch in 0..chains_per_thread {
                    if let Some(mut own) = run_0split_sa_chain(g, iters_per_chain, &mut rng) {
                        if is_valid_0split(g, &own) {
                            let polished_cut = lns_0split_macro(
                                g,
                                &mut own,
                                false,
                                seed ^ ((tid as u64) * 99_991 + ch as u64),
                            );
                            if is_valid_0split(g, &own) {
                                slot.push((polished_cut, own));
                            }
                        }
                    }
                }
            });
        }
    });

    found_owners.extend(sa_slots.into_iter().flatten());
    if found_owners.is_empty() {
        if verbose {
            println!(
                "[0-Split Deep] No 0-split plan found in {:.2}s",
                t0.elapsed().as_secs_f64()
            );
        }
        return None;
    }

    let top_unique = dedup_top_0split_owners(g, found_owners, 12);
    if verbose {
        println!(
            "[0-Split Deep] Finished in {:.2}s | {} unique VALID 0-split plans | Top 5:",
            t0.elapsed().as_secs_f64(),
            top_unique.len()
        );
        for (i, (cut, _)) in top_unique.iter().take(5).enumerate() {
            let tot = g.state_ext_w + 2.0 * cut;
            println!(
                "  0-Split #{}: total={:.4} mi | internal cut={:.4} mi",
                i + 1,
                tot / METERS_PER_MILE,
                cut / METERS_PER_MILE
            );
        }
    }

    let (_, best_own) = top_unique.into_iter().next()?;
    let assign: Vec<usize> = (0..g.n).map(|v| best_own[g.macro_of_vtd[v]]).collect();
    let cut_m = g.cut_length(&assign);
    let total_perim_m = g.total_perimeter(&assign);
    Some(FullPlan {
        assign,
        cut_m,
        total_perim_m,
        l1_splits: 0,
        proven_optimal: false,
        note: "Deep 0-split Parallel (2+2)/(1+3) Dual-A* + 2-Swap BitSet512 SA".to_string(),
    })
}

fn canonical_sig_dm(cdm: &[u64]) -> Vec<u64> {
    let mut map = [u8::MAX; 64];
    let mut nxt = 0u8;
    let mut out = Vec::with_capacity(cdm.len());
    for &mask in cdm {
        let mut m = mask;
        let mut nmask = 0u64;
        while m != 0 {
            let d = m.trailing_zeros() as usize;
            if map[d] == u8::MAX {
                map[d] = nxt;
                nxt += 1;
            }
            nmask |= 1u64 << map[d];
            m &= m - 1;
        }
        out.push(nmask);
    }
    out
}

fn compare_skeletons(
    a: &MacroSkeleton,
    b: &MacroSkeleton,
    pure_perimeter: bool,
) -> std::cmp::Ordering {
    if pure_perimeter {
        a.est_cut.total_cmp(&b.est_cut)
    } else {
        a.l1_splits
            .cmp(&b.l1_splits)
            .then_with(|| a.est_cut.total_cmp(&b.est_cut))
    }
}

fn compare_plans(a: &FullPlan, b: &FullPlan, pure_perimeter: bool) -> std::cmp::Ordering {
    if pure_perimeter {
        a.cut_m.total_cmp(&b.cut_m)
    } else {
        a.l1_splits
            .cmp(&b.l1_splits)
            .then_with(|| a.cut_m.total_cmp(&b.cut_m))
    }
}

fn optimize_and_dedup_skeletons(
    g: &StateGraph,
    split_est: &[f64],
    mut seeds_pool: Vec<MacroSkeleton>,
    max_splits: usize,
    opts: &MacroSolveOptions,
    t0: Instant,
) -> Vec<MacroSkeleton> {
    seeds_pool.sort_by(|a, b| compare_skeletons(a, b, opts.pure_perimeter));
    let n_jobs = seeds_pool.len().min(if opts.ultra {
        384
    } else if opts.deep {
        160
    } else {
        80
    });
    let reps_per_seed = if opts.ultra {
        4
    } else if opts.deep {
        3
    } else {
        2
    };
    let sa_iters = if opts.ultra {
        700_000
    } else if opts.deep {
        350_000
    } else {
        120_000
    };
    let threads = opts.threads.max(1);

    let mut opt_slots: Vec<Vec<MacroSkeleton>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        let pool_ref = &seeds_pool;
        for (tid, slot) in opt_slots.iter_mut().enumerate() {
            s.spawn(move || {
                for j in (tid..n_jobs).step_by(threads) {
                    for rep in 0..reps_per_seed {
                        let s_seed = opts.seed
                            ^ ((j as u64) * 1_000_003 + (rep as u64) * 9187 + (tid as u64) * 37);
                        slot.push(sa_optimize_macro_skeleton(
                            g,
                            &pool_ref[j],
                            split_est,
                            max_splits,
                            opts.pure_perimeter,
                            sa_iters,
                            s_seed,
                        ));
                    }
                }
            });
        }
    });

    let mut optimized_skels: Vec<MacroSkeleton> = opt_slots.into_iter().flatten().collect();
    optimized_skels.sort_by(|a, b| compare_skeletons(a, b, opts.pure_perimeter));
    let n_keep = if opts.ultra {
        160
    } else if opts.deep {
        70
    } else {
        30
    };
    let mut unique_skels: Vec<MacroSkeleton> = Vec::new();
    let mut seen_sigs: HashSet<Vec<u64>> = HashSet::new();
    for sk in optimized_skels {
        if seen_sigs.insert(canonical_sig_dm(&sk.c_dmask)) {
            unique_skels.push(sk);
            if unique_skels.len() >= n_keep {
                break;
            }
        }
    }

    if opts.verbose {
        println!(
            "[Macro] Zero-alloc SA finished in {:.2}s ({}M moves!) | {} unique top skeletons (best est cut={:.2} mi, splits={})",
            t0.elapsed().as_secs_f64(),
            (n_jobs * reps_per_seed * sa_iters) / 1_000_000,
            unique_skels.len(),
            unique_skels.first().map_or(0.0, |s| s.est_cut / METERS_PER_MILE),
            unique_skels.first().map_or(0, |s| s.l1_splits),
        );
        for (i, sk) in unique_skels.iter().take(8).enumerate() {
            let sp_ids: Vec<usize> = (0..g.n_macro)
                .filter(|&c| sk.c_dmask[c].count_ones() > 1)
                .collect();
            println!(
                "  Skel #{}: splits={}, est_cut={:.2} mi, split_counties={sp_ids:?}",
                i + 1,
                sk.l1_splits,
                sk.est_cut / METERS_PER_MILE,
            );
        }
    }
    unique_skels
}

fn realize_skeletons_parallel(
    g: &StateGraph,
    unique_skels: &[MacroSkeleton],
    opts: &MacroSolveOptions,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
    t0: Instant,
) -> Vec<FullPlan> {
    let threads = opts.threads.max(1);
    let micro_dual_b = if opts.ultra {
        350_000
    } else if opts.deep {
        200_000
    } else {
        120_000
    };
    let next_idx = AtomicUsize::new(0);
    let mut rel_slots: Vec<Vec<(usize, FullPlan)>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        for slot in &mut rel_slots {
            let next_ref = &next_idx;
            s.spawn(move || loop {
                let j = next_ref.fetch_add(1, AtomOrd::Relaxed);
                if j >= unique_skels.len() {
                    break;
                }
                if let Some(plan) = realize_macro_skeleton(
                    g,
                    &unique_skels[j],
                    opts.strict_rule5,
                    micro_dual_b,
                    opts.seed ^ ((j as u64) * 55_555 + 17),
                    Some(cache),
                ) {
                    if let Some(pl) = pool {
                        pl.record_plan(g, &plan.assign);
                    }
                    slot.push((j, plan));
                }
            });
        }
    });

    let mut indexed_realized: Vec<(usize, FullPlan)> = rel_slots.into_iter().flatten().collect();
    indexed_realized
        .sort_by(|a, b| compare_plans(&a.1, &b.1, opts.pure_perimeter).then_with(|| a.0.cmp(&b.0)));
    let realized: Vec<FullPlan> = indexed_realized.into_iter().map(|(_, p)| p).collect();
    if opts.verbose {
        println!(
            "[Micro] Realized {}/{} valid VTD plans in {:.2}s | best pre-LNS total={:.3} mi (cut={:.3} mi)",
            realized.len(),
            unique_skels.len(),
            t0.elapsed().as_secs_f64(),
            realized.first().map_or(0.0, FullPlan::total_perim_miles),
            realized.first().map_or(0.0, FullPlan::cut_miles),
        );
    }
    realized
}

fn polish_plans_parallel(
    g: &StateGraph,
    realized: &[FullPlan],
    opts: &MacroSolveOptions,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
    t0: Instant,
) -> Option<FullPlan> {
    let threads = opts.threads.max(1);
    let n_polish = realized.len().min(if opts.ultra {
        threads.clamp(16, 32)
    } else if opts.deep {
        16
    } else {
        10
    });
    let lns_rounds = if opts.ultra {
        45
    } else if opts.deep {
        18
    } else {
        12
    };
    let limit_s = opts.lns_seconds.unwrap_or(if opts.ultra {
        120.0
    } else if g.seats >= 25 {
        30.0
    } else if g.seats >= 13 {
        22.0
    } else {
        60.0
    });
    let next_pol = AtomicUsize::new(0);
    let mut pol_slots: Vec<Vec<(usize, FullPlan)>> = vec![Vec::new(); threads];
    std::thread::scope(|s| {
        for slot in &mut pol_slots {
            let next_ref = &next_pol;
            s.spawn(move || loop {
                let j = next_ref.fetch_add(1, AtomOrd::Relaxed);
                if j >= n_polish {
                    break;
                }
                let mut p = realized[j].clone();
                let new_cut = lns_polish_full_plan_with_opts(
                    g,
                    &mut p.assign,
                    LnsOptions {
                        strict_rule5: opts.strict_rule5,
                        max_splits: opts.max_splits_override,
                        max_rounds: if opts.ultra { 1000 } else { lns_rounds },
                        limit_s,
                        ultra: opts.ultra,
                        seed: opts.seed ^ (j as u64 * 999_983),
                    },
                    Some(cache),
                    pool,
                );
                p.cut_m = new_cut;
                p.total_perim_m = g.total_perimeter(&p.assign);
                p.l1_splits = g.count_l1_splits(&p.assign);
                if let Some(pl) = pool {
                    pl.record_plan(g, &p.assign);
                }
                slot.push((j, p));
            });
        }
    });

    let mut indexed_pol: Vec<(usize, FullPlan)> = pol_slots.into_iter().flatten().collect();
    indexed_pol
        .sort_by(|a, b| compare_plans(&a.1, &b.1, opts.pure_perimeter).then_with(|| a.0.cmp(&b.0)));
    let polished: Vec<FullPlan> = indexed_pol.into_iter().map(|(_, p)| p).collect();

    if opts.verbose {
        println!(
            "[LNS] Finished in {:.2}s | Top 5 polished plans:",
            t0.elapsed().as_secs_f64()
        );
        for (i, p) in polished.iter().take(5).enumerate() {
            println!(
                "  Plan #{}: total={:.4} mi | cut={:.4} mi | L1_splits={}",
                i + 1,
                p.total_perim_miles(),
                p.cut_miles(),
                p.l1_splits
            );
        }
    }

    polished.into_iter().next()
}

fn probe_whole_county_clusters(g: &StateGraph, opts: &MacroSolveOptions) -> bool {
    let k = g.seats;
    if opts.verbose {
        println!(
            "[Macro] Checking whole-county clusters (k=1..={})...",
            k / 2
        );
    }
    let mut found_cluster = false;
    for ks in 1..=(k / 2) {
        if let Some(sol) = check_whole_county_cluster(g, ks, opts.seed ^ (ks as u64 * 777)) {
            if opts.verbose {
                println!(
                    "  [Cluster] FOUND whole-county cluster k={ks} | pop_A={} | cut={:.3} mi (proven={})",
                    sol.pop_a,
                    sol.cost / METERS_PER_MILE,
                    sol.proven_optimal
                );
            }
            found_cluster = true;
        } else if opts.verbose {
            println!("  [Cluster] k={ks}: no whole-county cluster found");
        }
    }
    found_cluster
}

/// Full hierarchical solver for `K >= 3` states (e.g., Kansas, Iowa, Georgia, Texas, California).
#[must_use]
pub fn solve_kseat_hierarchical(
    g: &StateGraph,
    opts: &MacroSolveOptions,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    let t0 = Instant::now();
    let k = g.seats;
    let threads = opts.threads.max(1);

    if opts.max_splits_override == Some(0) {
        let p0 = solve_0split_kseat_deep(g, opts.deep, threads, opts.seed, opts.verbose);
        if let (Some(pl), Some(ref p)) = (pool, &p0) {
            pl.record_plan(g, &p.assign);
        }
        return p0;
    }

    if g.req_whole_seats.iter().any(|&m| m >= 1) {
        let r3_opts = Rule3SolveOptions {
            max_splits_override: opts.max_splits_override,
            strict_rule5: opts.strict_rule5,
            deep: opts.deep,
            ultra: opts.ultra,
            trials_override: opts.trials_override,
            lns_seconds: opts.lns_seconds,
            threads,
            seed: opts.seed,
            verbose: opts.verbose,
        };
        if let Some(r3_plan) = solve_with_rule3_decomposition(g, &r3_opts, pool) {
            return Some(r3_plan);
        }
    }

    let split_est = precompute_county_split_costs(g, threads, opts.seed);
    let cache = CarveCache::new();

    let found_cluster =
        opts.max_splits_override.is_none() && k <= 6 && probe_whole_county_clusters(g, opts);

    if !opts.pure_perimeter && opts.max_splits_override.is_none() && found_cluster {
        if let Some(p0) = solve_0split_kseat_deep(g, opts.deep, threads, opts.seed, opts.verbose) {
            if let Some(pl) = pool {
                pl.record_plan(g, &p0.assign);
            }
            return Some(p0);
        }
    }

    let max_splits = opts.max_splits_override.unwrap_or_else(|| {
        if found_cluster && !opts.pure_perimeter {
            k - 2
        } else {
            k - 1
        }
    });
    let n_seed_trials = if opts.ultra {
        3600
    } else if opts.deep {
        1200
    } else {
        500
    };
    if opts.verbose {
        println!(
            "[Macro] Target max L1 splits = {max_splits} (K={k}, pure_perimeter={}, deep={}, ultra={}), building initial macro seeds...",
            opts.pure_perimeter, opts.deep, opts.ultra
        );
    }

    let raw_skels =
        build_recursive_macro_skeletons(g, &split_est, max_splits, n_seed_trials, opts.seed);
    if opts.verbose {
        println!(
            "[Macro] Generated {} feasible initial county-tree skeletons in {:.2}s; running zero-alloc BitSet512 SA...",
            raw_skels.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    let unique_skels = optimize_and_dedup_skeletons(g, &split_est, raw_skels, max_splits, opts, t0);
    let mut realized = realize_skeletons_parallel(g, &unique_skels, opts, &cache, pool, t0);

    if realized.is_empty() || k >= 7 || opts.ultra {
        let rb_lns_s = if realized.is_empty() {
            opts.lns_seconds
        } else {
            Some(0.0)
        };
        if let Some(rb) = solve_recursive_bisection_kway_ex(
            g,
            opts.strict_rule5,
            opts.deep,
            opts.ultra,
            opts.trials_override,
            rb_lns_s,
            threads,
            opts.seed ^ 0x55aa_55aa,
            pool,
        ) {
            if rb.l1_splits <= max_splits {
                if opts.verbose {
                    println!(
                        "[Bisection Hybrid] Found valid plan: total={:.4} mi | cut={:.4} mi | splits={}",
                        rb.total_perim_miles(),
                        rb.cut_miles(),
                        rb.l1_splits
                    );
                }
                realized.push(rb);
                realized.sort_by(|a, b| compare_plans(a, b, opts.pure_perimeter));
            }
        }
    }
    if realized.is_empty() {
        return None;
    }

    polish_plans_parallel(g, &realized, opts, &cache, pool, t0)
}
