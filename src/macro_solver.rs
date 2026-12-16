//! Macro-level county/town skeleton optimization, exact 2-seat B&B, and hierarchical K-seat solving.
//!
//! Combines:
//! - [`exact_bnb_2way_macro`]: Exact [`BitSet512`] branch-and-bound for 0-split bipartitions
//!   (used as a fast warm-start seeder for 2-seat states).
//! - [`solve_2seat_exact`]: Parallel 0-split and 1-split search across every Level-1 unit.
//! - [`peel_tree_flows`]: Two-pass O(K) arc-consistent tree belief propagation for exact
//!   per-edge population bounds on acyclic county–district forests.
//! - [`sa_optimize_macro_skeleton`]: Zero-allocation bitmask county-tree simulated annealing
//!   with explicit acyclic block-bridging split addition (Shahmizad & Buchanan, 2025).
//! - [`solve_kseat_hierarchical`]: End-to-end hierarchical solver uniting Rule 3 decomposition,
//!   macro SA, residual-repeeled micro VTD realization, recursive bisection, and 2-opt LNS.

use crate::bitset::BitSet512;
use crate::config::METERS_PER_MILE;
use crate::dual_cut::{
    CutSolution, Rng, SubProblemSpec, build_subproblem_from_vtd_groups, solve_dual_astar,
    solve_primal_2way,
};
use crate::graph::StateGraph;
use crate::micro_solver::{
    Carve2WayRequest, CarveCache, KWayPart, LnsOptions, carve_county_2way, carve_county_kway,
    lns_polish_full_plan_with_opts, precompute_county_split_costs,
};
use crate::rule3::{
    DistrictPool, Rule3SolveOptions, solve_recursive_bisection_kway_ex,
    solve_with_rule3_decomposition,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomOrd};
use std::time::Instant;

const METERS_PER_DEG_LAT: f64 = 111_320.0;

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
#[derive(Clone, Copy, Debug)]
pub struct MacroSolveOptions {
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
    let flip = side.first().copied() == Some(1);
    let mut m = BitSet512::empty();
    for (i, &s) in side.iter().enumerate() {
        if (s == 1) ^ flip {
            m.set(i);
        }
    }
    m
}

/// Canonical district-label-invariant signature of a macro skeleton (sorted district county bitsets).
fn canonical_sig_dm(cdm: &[u64], k: usize) -> Vec<BitSet512> {
    let mut d_cmask = vec![BitSet512::empty(); k];
    for (c, &mask) in cdm.iter().enumerate() {
        let mut m = mask;
        while m != 0 {
            let d = m.trailing_zeros() as usize;
            if d < k {
                d_cmask[d].set(c);
            }
            m &= m - 1;
        }
    }
    d_cmask.sort_unstable_by_key(|b| b.0);
    d_cmask
}

struct BnbCtx<'a> {
    g: &'a StateGraph,
    anchor: usize,
    eff_lo: i64,
    eff_hi: i64,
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

    if st.perm_cut >= ctx.best_cut - 1e-6 || st.pop_a > ctx.eff_hi || st.pop_rem_max < ctx.eff_lo {
        return;
    }

    if st.pop_a >= ctx.eff_lo && st.pop_a <= ctx.eff_hi && st.cur_cut + 1e-6 < ctx.best_cut {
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
    if new_pop_a <= ctx.eff_hi && new_perm_inc < ctx.best_cut - 1e-6 {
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
        if new_rem_max >= ctx.eff_lo {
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
/// Fixes `anchor` in Side A by symmetry, enforces exact Side A & Side B population bounds,
/// and prunes with a monotonic permanent-cut lower bound.
/// Returns `(best_cut_m, best_side_a_mask, proven_exhausted)`.
#[must_use]
pub fn exact_bnb_2way_macro(
    g: &StateGraph,
    anchor: usize,
    init_best_cut: f64,
    init_best_mask: Option<BitSet512>,
    node_budget: usize,
) -> (f64, Option<BitSet512>, bool) {
    let eff_lo = g.lo_pop.max(g.total_pop - g.hi_pop);
    let eff_hi = g.hi_pop.min(g.total_pop - g.lo_pop);
    if eff_lo > eff_hi || anchor >= g.n_macro {
        return (init_best_cut, init_best_mask, true);
    }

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
        eff_lo,
        eff_hi,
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
    let eff_lo = g.lo_pop.max(g.total_pop - g.hi_pop);
    let eff_hi = g.hi_pop.min(g.total_pop - g.lo_pop);
    if eff_lo > eff_hi {
        return None;
    }

    // Contract degree-1 zero-weight bridge leaves (e.g., Block Island) safely via union-find.
    let mut parent: Vec<usize> = (0..g.n_macro).collect();
    for u in 0..g.n_macro {
        if g.macro_adj[u].len() == 1 && g.macro_adj[u][0].1 == 0.0 {
            let nb = g.macro_adj[u][0].0;
            // Avoid cyclic contraction when two nodes share only each other.
            if g.macro_adj[nb].len() > 1 || u > nb {
                let ru = uf_find(&mut parent, u);
                let rnb = uf_find(&mut parent, nb);
                if ru != rnb {
                    parent[ru] = rnb;
                }
            }
        }
    }
    let mut unique_ids: Vec<usize> = Vec::new();
    let mut id_to_eff = vec![0usize; g.n_macro];
    for (u, slot) in id_to_eff.iter_mut().enumerate().take(g.n_macro) {
        let r = uf_find(&mut parent, u);
        if let Some(pos) = unique_ids.iter().position(|&x| x == r) {
            *slot = pos;
        } else {
            *slot = unique_ids.len();
            unique_ids.push(r);
        }
    }
    let m_eff = unique_ids.len();
    let vtd_group: Vec<i32> = (0..g.n)
        .map(|v| id_to_eff[g.macro_of_vtd[v]] as i32)
        .collect();

    let (init_cut, init_mask) = if m_eff >= 2 {
        let prob0 = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &vtd_group,
                m: m_eff,
                lo_a: eff_lo,
                hi_a: eff_hi,
                pinned: vec![-1i8; m_eff],
                require_touch_a: false,
                require_touch_b: false,
            },
        );
        let primal0 = solve_primal_2way(&prob0, 64, 5000, opts.seed);
        let dual0 = solve_dual_astar(&prob0, primal0, 2_000_000);
        let anchor = (0..g.n_l1).max_by_key(|&c| g.macro_pop[c]).unwrap_or(0);
        dual0.best.map_or((f64::INFINITY, None), |sol| {
            let anchor_side = sol.side[id_to_eff[anchor]];
            let mut mask = BitSet512::empty();
            for u in 0..g.n_macro {
                if sol.side[id_to_eff[u]] == anchor_side {
                    mask.set(u);
                }
            }
            (sol.cost, Some(mask))
        })
    } else {
        (f64::INFINITY, None)
    };

    let anchor = (0..g.n_l1).max_by_key(|&c| g.macro_pop[c]).unwrap_or(0);
    let (_bnb_cut, bnb_mask, bnb_proven) =
        exact_bnb_2way_macro(g, anchor, init_cut, init_mask, 50_000_000);

    let mask = bnb_mask?;
    let assign: Vec<usize> = (0..g.n)
        .map(|v| usize::from(!mask.get(g.macro_of_vtd[v])))
        .collect();
    if !g.is_feasible_plan(&assign) {
        return None;
    }
    let cut_m = g.cut_length(&assign);
    let tot_m = g.total_perimeter(&assign);
    if opts.verbose {
        println!(
            "[2-Seat 0-Split] Seed in {:.3}s | cut={:.4} mi | total={:.4} mi | bnb_exhausted={bnb_proven}",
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
        proven_optimal: false,
        note: "0-split warm start (Dual-A* + BitSet512 B&B)".to_string(),
    })
}

/// Finds connected components of `G_macro \ {c_split}` and returns component macro node lists.
fn macro_complement_components(g: &StateGraph, c_split: usize) -> Vec<Vec<usize>> {
    let mut rem = BitSet512::empty();
    for u in 0..g.n_macro {
        if u != c_split {
            rem.set(u);
        }
    }
    let mut comps = Vec::new();
    while let Some(start) = rem.first_one() {
        let comp = rem.component_of(start, &g.macro_adj_mask);
        rem = rem.and_not(&comp);
        comps.push(comp.iter_ones().collect());
    }
    comps
}

fn build_2seat_1split_macro_candidates(
    g: &StateGraph,
    c_split: usize,
    idx_map: &[usize],
    mr: usize,
    opts: &MacroSolveOptions,
) -> Vec<CutSolution> {
    let c_pop = g.macro_pop[c_split];
    let lo_rem = (g.lo_pop - c_pop).max(0);
    let hi_rem = g.hi_pop.min(g.total_pop - c_pop);
    if lo_rem > hi_rem {
        return Vec::new();
    }

    let mut macro_cands: Vec<CutSolution> = Vec::new();
    let mut seen_m: HashSet<BitSet512> = HashSet::new();

    // Case A: `c_pop >= lo_pop` allows an entire district inside `c_split` (`ext_a == empty`).
    let rem_pop = g.total_pop - c_pop;
    if c_pop >= g.lo_pop && rem_pop <= g.hi_pop {
        let all_b = vec![1u8; mr];
        if seen_m.insert(cut_mask_sig(&all_b)) {
            macro_cands.push(CutSolution {
                side: all_b,
                pop_a: 0,
                cost: 0.0,
                proven_optimal: false,
            });
        }
    }

    let rem_comps = macro_complement_components(g, c_split);
    if rem_comps.len() >= 2 && rem_comps.len() <= 16 {
        // Articulation county: enumerate exact subset-sum assignments of disconnected components!
        let comp_pops: Vec<i64> = rem_comps
            .iter()
            .map(|cs| cs.iter().map(|&u| g.macro_pop[u]).sum())
            .collect();
        let n_masks = 1usize << rem_comps.len();
        for mask in 1..(n_masks - 1) {
            let mut pa = 0i64;
            for (ci, &cp) in comp_pops.iter().enumerate() {
                if ((mask >> ci) & 1) == 0 {
                    pa += cp;
                }
            }
            let pb = rem_pop - pa;
            if pa >= lo_rem && pa <= hi_rem && pb >= lo_rem && pb <= hi_rem {
                let mut side = vec![1u8; mr];
                for (ci, cs) in rem_comps.iter().enumerate() {
                    let s = ((mask >> ci) & 1) as u8;
                    for &u in cs {
                        side[idx_map[u]] = s;
                    }
                }
                if seen_m.insert(cut_mask_sig(&side)) {
                    macro_cands.push(CutSolution {
                        side,
                        pop_a: pa,
                        cost: 0.0,
                        proven_optimal: false,
                    });
                }
            }
        }
    } else if mr >= 2 {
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
        let init_p = solve_primal_2way(&prob_rem, 24, 3000, opts.seed ^ (c_split as u64 * 997));
        if let Some(opt_m) = solve_dual_astar(&prob_rem, init_p, dual_b_macro).best
            && seen_m.insert(cut_mask_sig(&opt_m.side))
        {
            macro_cands.push(opt_m);
        }
        for bi in 0..n_borders {
            if let Some(sr) = solve_primal_2way(
                &prob_rem,
                8,
                2500,
                opts.seed ^ ((c_split as u64 + 1) * 10_007 + (bi as u64) * 31_337),
            ) && seen_m.insert(cut_mask_sig(&sr.side))
            {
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
        3
    });
    macro_cands
}

fn search_2seat_1split_county(
    g: &StateGraph,
    c_split: usize,
    opts: &MacroSolveOptions,
    cache: &CarveCache,
    shared_best_bits: &AtomicU64,
    local_best: &mut Option<(f64, usize, Vec<usize>)>,
) {
    if g.macro_vtds[c_split].len() < 2 || g.macro_is_water[c_split] {
        return;
    }
    let c_pop = g.macro_pop[c_split];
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

    let macro_cands = build_2seat_1split_macro_candidates(g, c_split, &idx_map, mr, opts);
    for (mi, sol_r) in macro_cands.iter().enumerate() {
        let global_ub = f64::from_bits(shared_best_bits.load(AtomOrd::Relaxed));
        if sol_r.cost >= global_ub - 1e-6 {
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
        let lo_c = (g.lo_pop - pop_a_ext)
            .max(c_pop - (g.hi_pop - pop_b_ext))
            .max(0);
        let hi_c = (g.hi_pop - pop_a_ext)
            .min(c_pop - (g.lo_pop - pop_b_ext))
            .min(c_pop);
        if lo_c > hi_c {
            continue;
        }
        let req = Carve2WayRequest {
            county: c_split,
            ext_a_vtds: &ext_a,
            ext_b_vtds: &ext_b,
            lo_a: lo_c,
            hi_a: hi_c,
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
            if g.is_feasible_plan(&assign) {
                let cut_m = g.cut_length(&assign);
                if local_best.as_ref().is_none_or(|b| cut_m + 1e-6 < b.0) {
                    *local_best = Some((cut_m, c_split, assign));
                    let mut prev = shared_best_bits.load(AtomOrd::Relaxed);
                    loop {
                        if cut_m >= f64::from_bits(prev) {
                            break;
                        }
                        match shared_best_bits.compare_exchange_weak(
                            prev,
                            cut_m.to_bits(),
                            AtomOrd::Relaxed,
                            AtomOrd::Relaxed,
                        ) {
                            Ok(_) => break,
                            Err(actual) => prev = actual,
                        }
                    }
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
    init_ub: f64,
) -> Option<FullPlan> {
    let t1 = Instant::now();
    let threads = opts.threads.max(1);
    let shared_best_bits = AtomicU64::new(init_ub.to_bits());
    let next_c = AtomicUsize::new(0);

    let mut slot_best: Vec<Option<(f64, usize, Vec<usize>)>> = vec![None; threads];
    std::thread::scope(|s| {
        let next_ref = &next_c;
        let ub_ref = &shared_best_bits;
        for slot in &mut slot_best {
            s.spawn(move || {
                let mut local_best: Option<(f64, usize, Vec<usize>)> = None;
                loop {
                    let c_split = next_ref.fetch_add(1, AtomOrd::Relaxed);
                    if c_split >= g.n_l1 {
                        break;
                    }
                    search_2seat_1split_county(g, c_split, opts, cache, ub_ref, &mut local_best);
                }
                *slot = local_best;
            });
        }
    });

    let mut town_results: Vec<(f64, usize, Vec<usize>)> = slot_best.into_iter().flatten().collect();
    town_results.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let (_, best_town, mut assign) = town_results.into_iter().next()?;

    let cut_m = lns_polish_full_plan_with_opts(
        g,
        &mut assign,
        LnsOptions {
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
    if !g.is_feasible_plan(&assign) {
        return None;
    }
    let tot_m = g.total_perimeter(&assign);
    let actual_splits = g.count_l1_splits(&assign);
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
            "[2-Seat 1-Split] Best in {:.3}s (deep={}, ultra={}, threads={threads}) | cut={:.4} mi | total={:.4} mi | splits={actual_splits} | split_l1={sp_town}",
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
        l1_splits: actual_splits,
        proven_optimal: false,
        note: format!("Deep 2-seat warm start (splits={actual_splits}, split L1 #{sp_town})"),
    })
}

/// Solves a 2-seat state, returning the shortest feasible 0-split or 1-split plan purely on perimeter.
#[must_use]
pub fn solve_2seat_exact(
    g: &StateGraph,
    opts: &MacroSolveOptions,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    let t0 = Instant::now();
    if g.seats != 2 {
        return None;
    }
    let cache = CarveCache::new();
    let mut best = solve_2seat_zero_split(g, opts, t0);
    let init_ub = best.as_ref().map_or(f64::INFINITY, |p| p.cut_m);

    if let Some(p1) = solve_2seat_one_split(g, opts, &cache, pool, init_ub)
        && best.as_ref().is_none_or(|b| p1.cut_m + 1e-6 < b.cut_m)
    {
        best = Some(p1);
    }

    if g.req_whole_seats.iter().any(|&m| m >= 1) {
        let r3_opts = Rule3SolveOptions {
            deep: opts.deep,
            ultra: opts.ultra,
            trials_override: opts.trials_override,
            lns_seconds: opts.lns_seconds,
            threads: opts.threads,
            seed: opts.seed ^ 0x3333,
            verbose: opts.verbose,
        };
        if let Some(r3_p) = solve_with_rule3_decomposition(g, &r3_opts, pool)
            && best.as_ref().is_none_or(|b| r3_p.cut_m + 1e-6 < b.cut_m)
        {
            best = Some(r3_p);
        }
    }

    if let (Some(pl), Some(p)) = (pool, &best) {
        pl.record_plan(g, &p.assign);
    }
    best
}

/// Fast stack O(K) Union-Find pre-filter verifying that `c_dmask[0..n_macro]` is an acyclic forest.
#[inline]
fn is_acyclic_dmask(k: usize, n_macro: usize, c_dmask: &[u64]) -> bool {
    if k > 64 {
        return false;
    }
    let mut parent = [0u8; 64];
    for (i, slot) in parent.iter_mut().enumerate().take(k) {
        *slot = i as u8;
    }
    let find = |p: &mut [u8; 64], mut x: usize| -> usize {
        while usize::from(p[x]) != x {
            let par = usize::from(p[x]);
            p[x] = p[par];
            x = par;
        }
        x
    };
    for &dm in c_dmask.iter().take(n_macro) {
        if dm == 0 {
            return false;
        }
        if dm.is_power_of_two() {
            continue;
        }
        let d0 = dm.trailing_zeros() as usize;
        let mut rest = dm & (dm - 1);
        while rest != 0 {
            let d = rest.trailing_zeros() as usize;
            let r0 = find(&mut parent, d0);
            let r1 = find(&mut parent, d);
            if r0 == r1 {
                return false;
            }
            if r0 < r1 {
                parent[r1] = r0 as u8;
            } else {
                parent[r0] = r1 as u8;
            }
            rest &= rest - 1;
        }
    }
    true
}

/// Zero-allocation O(K) stack bipartite-forest leaf-peeling feasibility oracle.
///
/// Verifies that `c_dmask[0..n_macro]` (`<= 64` districts, `<= 64` split counties) is an acyclic
/// county–district forest admitting valid non-phantom flows balancing every district into
/// `[g.lo_pop, g.hi_pop]`.
#[inline]
fn peel_tree_feasible_fast(g: &StateGraph, c_dmask: &[u64], c_has_zero: &[bool]) -> bool {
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
    let mut rem_lo = [0i64; 128];
    let mut rem_hi = [0i64; 128];
    let mut deg = [0u8; 128];
    let mut adj_d = [0u64; 64];
    let mut adj_s = [0u64; 64];

    for d in 0..k {
        rem_lo[d] = g.lo_pop - intact_pop[d];
        rem_hi[d] = g.hi_pop - intact_pop[d];
    }
    for (si, &c) in split_cs.iter().enumerate().take(s) {
        let u = k + si;
        rem_lo[u] = g.macro_pop[c];
        rem_hi[u] = g.macro_pop[c];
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
        if deg[d] == 0 && (rem_lo[d] > 0 || rem_hi[d] < 0) {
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
            if rem_lo[leaf] > 0 || rem_hi[leaf] < 0 {
                return false;
            }
            continue;
        }

        let (parent, c) = if leaf < k {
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
            (k + v_si, split_cs[v_si])
        } else {
            let si = leaf - k;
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
            (v_d, split_cs[si])
        };

        let e_min = i64::from(!c_has_zero[c]);
        let f_lo = rem_lo[leaf].max(e_min);
        let f_hi = rem_hi[leaf].min(g.macro_pop[c]);
        if f_lo > f_hi {
            return false;
        }
        rem_lo[parent] -= f_hi;
        rem_hi[parent] -= f_lo;
        deg[parent] -= 1;
    }
    true
}

struct TreeFlowEdge {
    c: usize,
    d: usize,
    u_c: usize,
    e_min: i64,
    e_cap: i64,
}

/// Core two-pass O(K) exact arc-consistent tree belief propagation on a bipartite county–district forest.
///
/// Given base district populations `base_d_pop[0..K]` and active split counties `active_splits`
/// (each mapped to its incident districts `county_dists[c]`), returns exact marginal `[lo, hi]`
/// population intervals for every `(c, d)` edge. Every choice in `[lo, hi]` is guaranteed to extend
/// to a valid global flow across the entire forest.
fn peel_tree_flows_core(
    g: &StateGraph,
    base_d_pop: &[i64],
    active_splits: &[usize],
    county_dists: &[Vec<usize>],
) -> Option<HashMap<(usize, usize), (i64, i64)>> {
    let k = g.seats;
    let s = active_splits.len();
    let nb = k + s;

    let mut orig_lo = vec![0i64; nb];
    let mut orig_hi = vec![0i64; nb];
    for d in 0..k {
        orig_lo[d] = g.lo_pop - base_d_pop[d];
        orig_hi[d] = g.hi_pop - base_d_pop[d];
    }

    let mut edges: Vec<TreeFlowEdge> = Vec::new();
    let mut inc: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nb];
    let mut deg = vec![0usize; nb];

    for (si, &c) in active_splits.iter().enumerate() {
        let u_c = k + si;
        let cap = g.macro_pop[c];
        orig_lo[u_c] = cap;
        orig_hi[u_c] = cap;
        let has_zero = g.macro_vtds[c].iter().any(|&v| g.pop[v] == 0);
        let e_min = i64::from(!has_zero);
        for &d in &county_dists[c] {
            let eid = edges.len();
            edges.push(TreeFlowEdge {
                c,
                d,
                u_c,
                e_min,
                e_cap: cap,
            });
            inc[u_c].push((d, eid));
            inc[d].push((u_c, eid));
            deg[u_c] += 1;
            deg[d] += 1;
        }
    }

    for d in 0..k {
        if deg[d] == 0 && (orig_lo[d] > 0 || orig_hi[d] < 0) {
            return None;
        }
    }

    let mut rem_lo = orig_lo.clone();
    let mut rem_hi = orig_hi.clone();
    let mut removed = vec![false; nb];
    let mut up_lo = vec![0i64; edges.len()];
    let mut up_hi = vec![0i64; edges.len()];
    let mut parent_edge = vec![usize::MAX; nb];
    let mut peel_order: Vec<(usize, usize, usize)> = Vec::with_capacity(edges.len());

    // Pass 1: bottom-up leaf peeling.
    let mut remaining = nb;
    while remaining > 0 {
        let leaf = (0..nb).find(|&u| !removed[u] && deg[u] <= 1)?;
        removed[leaf] = true;
        remaining -= 1;

        if deg[leaf] == 0 {
            if rem_lo[leaf] > 0 || rem_hi[leaf] < 0 {
                return None;
            }
            continue;
        }

        let &(p, eid) = inc[leaf].iter().find(|&&(nb_u, _)| !removed[nb_u])?;
        let ed = &edges[eid];
        let u_lo = rem_lo[leaf].max(ed.e_min);
        let u_hi = rem_hi[leaf].min(ed.e_cap);
        if u_lo > u_hi {
            return None;
        }
        up_lo[eid] = u_lo;
        up_hi[eid] = u_hi;
        parent_edge[leaf] = eid;
        peel_order.push((leaf, p, eid));

        rem_lo[p] -= u_hi;
        rem_hi[p] -= u_lo;
        deg[p] -= 1;
    }

    // Pass 2: top-down message passing from roots back to leaves for exact arc-consistency.
    let mut down_lo = vec![0i64; edges.len()];
    let mut down_hi = vec![0i64; edges.len()];
    for &(_u, p, eid) in peel_order.iter().rev() {
        let pe = parent_edge[p];
        let mut other_lo = 0i64;
        let mut other_hi = 0i64;
        for &(_, oeid) in &inc[p] {
            if oeid == eid {
                continue;
            }
            if oeid == pe {
                other_lo += down_lo[oeid];
                other_hi += down_hi[oeid];
            } else {
                other_lo += up_lo[oeid];
                other_hi += up_hi[oeid];
            }
        }
        let ed = &edges[eid];
        let d_lo = (orig_lo[p] - other_hi).max(ed.e_min);
        let d_hi = (orig_hi[p] - other_lo).min(ed.e_cap);
        if d_lo > d_hi {
            return None;
        }
        down_lo[eid] = d_lo;
        down_hi[eid] = d_hi;
    }

    let mut flows: HashMap<(usize, usize), (i64, i64)> = HashMap::with_capacity(edges.len());
    for (eid, ed) in edges.iter().enumerate() {
        let _ = ed.u_c;
        let lo = up_lo[eid].max(down_lo[eid]);
        let hi = up_hi[eid].min(down_hi[eid]);
        if lo > hi {
            return None;
        }
        flows.insert((ed.c, ed.d), (lo, hi));
    }
    Some(flows)
}

/// Computes exact two-pass arc-consistent `(lo, hi)` population-allocation intervals for every
/// `(split_county, district)` edge in an acyclic county–district incidence graph.
#[must_use]
pub fn peel_tree_flows(
    g: &StateGraph,
    county_dists: &[Vec<usize>],
) -> Option<HashMap<(usize, usize), (i64, i64)>> {
    let mut intact_pop = vec![0i64; g.seats];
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
    peel_tree_flows_core(g, &intact_pop, &split_cs, county_dists)
}

struct RealizeCtx<'a> {
    g: &'a StateGraph,
    skel: &'a MacroSkeleton,
    county_dists: Vec<Vec<usize>>,
    base_assign: Vec<usize>,
    base_ext: Vec<HashSet<usize>>,
    split_cs: Vec<usize>,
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
            // Re-peel residual uncarved forest using exact realized populations after each carve!
            let remaining_cs: Vec<usize> = self
                .split_cs
                .iter()
                .enumerate()
                .filter_map(|(si, &c)| (!carved[si]).then_some(c))
                .collect();
            let cur_flows =
                peel_tree_flows_core(g, &dist_pop_so_far, &remaining_cs, &self.county_dists)?;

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

            let mut parts: Vec<KWayPart> = Vec::with_capacity(ds.len());
            for &d in ds {
                let (fl_lo, fl_hi) = cur_flows
                    .get(&(c, d))
                    .copied()
                    .unwrap_or((0, g.macro_pop[c]));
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

        if assign.contains(&usize::MAX) || !g.is_feasible_plan(&assign) {
            return None;
        }
        let cut_m = g.cut_length(&assign);
        let total_perim_m = g.total_perimeter(&assign);
        let actual_splits = g.count_l1_splits(&assign);
        Some(FullPlan {
            assign,
            cut_m,
            total_perim_m,
            l1_splits: actual_splits,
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
    dual_budget: usize,
    seed: u64,
    cache: Option<&CarveCache>,
) -> Option<FullPlan> {
    let county_dists = skel.to_county_dists();
    let _ = peel_tree_flows(g, &county_dists)?;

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
        base_assign,
        base_ext,
        split_cs,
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
        if du == dv { 0.0 } else { w }
    } else if (du & dv) == 0 {
        w
    } else if single_u || single_v {
        0.35 * w
    } else {
        0.5 * w
    }
}

fn eval_macro_fast(
    g: &StateGraph,
    c_dmask: &[u64],
    split_est: &[f64],
    c_has_zero: &[bool],
) -> Option<(f64, usize)> {
    let k = g.seats;
    let mut dist_masks = [BitSet512::empty(); 64];
    let mut splits = 0usize;
    for (c, &dm) in c_dmask.iter().enumerate().take(g.n_macro) {
        if dm == 0 {
            return None;
        }
        let cnt = dm.count_ones() as usize;
        if cnt > g.macro_vtds[c].len() {
            return None;
        }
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
    if !peel_tree_feasible_fast(g, c_dmask, c_has_zero) {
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
    c_has_zero: &[bool],
    rng: &mut Rng,
) -> Option<MacroSkeleton> {
    let m = g.n_macro;
    let k = g.seats;
    let max_splits = k.saturating_sub(1);
    let target = g.total_pop / (k as i64);
    let base_dm: Vec<u64> = own.iter().map(|&d| 1u64 << d).collect();

    let mut dist_adj_counties: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); k]; k];
    for c in 0..m {
        if g.macro_is_water[c] || g.macro_vtds[c].len() < 2 {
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
            if let Some((cut, sp)) = eval_macro_fast(g, &cur_dm, split_est, c_has_zero)
                && sp <= max_splits
                && best_skel.as_ref().is_none_or(|b| cut < b.est_cut)
            {
                best_skel = Some(MacroSkeleton {
                    c_dmask: cur_dm.clone(),
                    est_cut: cut,
                    l1_splits: sp,
                });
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
                        // Allow 3-way+ splits whenever county has enough VTDs and `d_to` is new.
                        let cur_cnt = cur_dm[c].count_ones() as usize;
                        if (cur_dm[c] & (1u64 << d_to)) != 0 || cur_cnt >= g.macro_vtds[c].len() {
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
        if let Some((cut, sp)) = eval_macro_fast(g, &cur_dm, split_est, c_has_zero)
            && sp <= max_splits
            && best_skel.as_ref().is_none_or(|b| cut < b.est_cut)
        {
            best_skel = Some(MacroSkeleton {
                c_dmask: cur_dm,
                est_cut: cut,
                l1_splits: sp,
            });
        }
    }
    best_skel
}

fn owner_to_valid_skeleton(
    g: &StateGraph,
    owner: &[usize],
    split_est: &[f64],
    c_has_zero: &[bool],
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
    if let Some((cut, sp)) = eval_macro_fast(g, &base_dm, split_est, c_has_zero) {
        return Some(MacroSkeleton {
            c_dmask: base_dm,
            est_cut: cut,
            l1_splits: sp,
        });
    }

    add_splits_for_owner(g, &own, &d_pop, split_est, c_has_zero, rng)
}

fn build_recursive_macro_skeletons(
    g: &StateGraph,
    split_est: &[f64],
    c_has_zero: &[bool],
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

    // Project macro centroids to equirectangular meters so distance & shared-border terms align.
    let is_geo = g.n_macro > 0
        && g.macro_cx
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= 360.0)
        && g.macro_cy.iter().all(|&y| y.is_finite() && y.abs() <= 90.0);
    let (scale_x, scale_y) = if is_geo {
        let mean_lat = (g.macro_cy.iter().sum::<f64>() / (g.n_macro as f64)).to_radians();
        (
            METERS_PER_DEG_LAT * mean_lat.cos().abs().max(0.1),
            METERS_PER_DEG_LAT,
        )
    } else {
        (1.0, 1.0)
    };
    let mx: Vec<f64> = g.macro_cx.iter().map(|&x| x * scale_x).collect();
    let my: Vec<f64> = g.macro_cy.iter().map(|&y| y * scale_y).collect();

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
        if trial % 7 == 0
            && k >= 2
            && seeds_d[0] == top_pop_counties[0]
            && let Some(&(best_nb, _)) = g.macro_adj[seeds_d[0]]
                .iter()
                .filter(|&&(nb, _)| owner[nb] == usize::MAX)
                .max_by_key(|&&(nb, _)| g.macro_pop[nb])
        {
            owner[best_nb] = 0;
            d_pop[0] += g.macro_pop[best_nb];
            assigned += 1;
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
                    let dist_m = (mx[c] - mx[seeds_d[d]]).hypot(my[c] - my[seeds_d[d]]);
                    let sc = shared_d - 0.75 * dist_m + (rng.next_f64() - 0.5) * 30_000.0;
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
        if assigned == m
            && let Some(skel) = owner_to_valid_skeleton(g, &owner, split_est, c_has_zero, &mut rng)
        {
            out.push(skel);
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
    splittable: [bool; 512],
    c_has_zero: [bool; 512],
    c_dmask: [u64; 512],
    d_cmask: [BitSet512; 64],
    cur_cut: f64,
    cur_splits: usize,
    max_splits: usize,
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

    fn delta_cut_2(&self, c1: usize, old_new1: (u64, u64), c2: usize, old_new2: (u64, u64)) -> f64 {
        let (old1, new1) = old_new1;
        let (old2, new2) = old_new2;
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
        if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m], &self.c_has_zero[..m]) {
            self.c_dmask[c] = old_dm;
            return;
        }
        self.d_cmask[d_old] = nm_old;
        self.d_cmask[d_new].set(c);
        self.cur_cut += d_cut;
    }

    /// Explicitly opens a new split bridging two distinct whole-county blocks whenever `cur_splits < max_splits`.
    fn try_add_split(&mut self, temp: f64, rng: &mut Rng) {
        if self.cur_splits >= self.max_splits {
            return;
        }
        let m = self.g.n_macro;
        let c = rng.next_usize(m);
        if !self.splittable[c] || self.g.macro_adj[c].is_empty() {
            return;
        }
        let old_dm = self.c_dmask[c];
        if (old_dm.count_ones() as usize) >= self.g.macro_vtds[c].len() {
            return;
        }
        let nb = self.g.macro_adj[c][rng.next_usize(self.g.macro_adj[c].len())].0;
        let d_add = pick_random_bit(self.c_dmask[nb], rng);
        if (old_dm & (1u64 << d_add)) != 0 {
            return;
        }
        let new_dm = old_dm | (1u64 << d_add);
        let d_cut = self.delta_cut_1(c, old_dm, new_dm);
        if d_cut > 0.0 && rng.next_f64() >= (-d_cut / temp).exp() {
            return;
        }

        self.c_dmask[c] = new_dm;
        if !is_acyclic_dmask(self.g.seats, m, &self.c_dmask[..m])
            || !peel_tree_feasible_fast(self.g, &self.c_dmask[..m], &self.c_has_zero[..m])
        {
            self.c_dmask[c] = old_dm;
            return;
        }
        self.d_cmask[d_add].set(c);
        self.cur_cut += d_cut;
        self.cur_splits += 1;
    }

    fn try_rotate_or_drop_split(&mut self, temp: f64, rng: &mut Rng, split_buf: &mut [usize; 64]) {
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
            self.try_add_split(temp, rng);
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
            if d_cut > 0.0 && rng.next_f64() >= (-d_cut / temp).exp() {
                return;
            }
            self.c_dmask[c_old] = new1;
            if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m], &self.c_has_zero[..m]) {
                self.c_dmask[c_old] = old1;
                return;
            }
            self.d_cmask[drop_d] = nm_drop;
            self.cur_cut += d_cut;
            self.cur_splits -= 1;
            return;
        }

        let c_new = rng.next_usize(m);
        if c_new == c_old || !self.splittable[c_new] || self.g.macro_adj[c_new].is_empty() {
            return;
        }
        let old2 = self.c_dmask[c_new];
        if (old2.count_ones() as usize) >= self.g.macro_vtds[c_new].len() {
            return;
        }
        let nb = self.g.macro_adj[c_new][rng.next_usize(self.g.macro_adj[c_new].len())].0;
        let d_add = pick_random_bit(self.c_dmask[nb], rng);
        if (old2 & (1u64 << d_add)) != 0 {
            return;
        }
        let new2 = old2 | (1u64 << d_add);

        let d_cut = self.delta_cut_2(c_old, (old1, new1), c_new, (old2, new2));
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
        if !is_acyclic_dmask(self.g.seats, m, &self.c_dmask[..m])
            || !peel_tree_feasible_fast(self.g, &self.c_dmask[..m], &self.c_has_zero[..m])
        {
            self.c_dmask[c_old] = old1;
            self.c_dmask[c_new] = old2;
            return;
        }
        self.d_cmask[drop_d] = nm_drop;
        self.d_cmask[d_add] = nm_add;
        self.cur_cut += d_cut;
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
        let Some(c2) = bnd2.iter_ones().nth(rng.next_usize(cnt2)) else {
            return;
        };
        if c2 == c1 || self.c_dmask[c2] != (1u64 << d2) {
            return;
        }
        let old2 = 1u64 << d2;
        let d_cut = self.delta_cut_2(c1, (old1, old2), c2, (old2, old1));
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
        if !peel_tree_feasible_fast(self.g, &self.c_dmask[..m], &self.c_has_zero[..m]) {
            self.c_dmask[c1] = old1;
            self.c_dmask[c2] = old2;
            return;
        }
        self.d_cmask[d1] = nm1;
        self.d_cmask[d2] = nm2;
        self.cur_cut += d_cut;
    }
}

/// Zero-allocation flat-bitmask county-tree simulated annealing minimizing estimated perimeter
/// directly under the exact acyclic county–district forest invariant (`<= k_b - 1` per block).
#[must_use]
pub fn sa_optimize_macro_skeleton(
    g: &StateGraph,
    init: &MacroSkeleton,
    split_est: &[f64],
    iters: usize,
    seed: u64,
) -> MacroSkeleton {
    const T_START: f64 = 120_000.0;
    const T_END: f64 = 80.0;

    let m = g.n_macro;
    let max_splits = g.seats.saturating_sub(1);
    let mut rng = Rng::new(seed);
    let mut c_dmask = [0u64; 512];
    let mut d_cmask = [BitSet512::empty(); 64];
    let mut splittable = [false; 512];
    let mut c_has_zero = [false; 512];
    for c in 0..m {
        splittable[c] = !g.macro_is_water[c] && g.macro_vtds[c].len() >= 2;
        c_has_zero[c] = g.macro_vtds[c].iter().any(|&v| g.pop[v] == 0);
        let dm = init.c_dmask[c];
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
        splittable,
        c_has_zero,
        c_dmask,
        d_cmask,
        cur_cut: init.est_cut,
        cur_splits: init.l1_splits,
        max_splits,
    };

    let mut best_dm = init.c_dmask.clone();
    let mut best_cut = st.cur_cut;
    let mut best_splits = st.cur_splits;
    let mut split_buf = [0usize; 64];

    let alpha = (T_END / T_START).powf(1.0 / (iters.max(1) as f64));
    let mut temp = T_START;
    for _ in 0..iters {
        let mv = rng.next_usize(100);
        if mv < 45 {
            st.try_flip_intact(temp, &mut rng);
        } else if mv < 60 {
            st.try_add_split(temp, &mut rng);
        } else if mv < 82 {
            st.try_rotate_or_drop_split(temp, &mut rng, &mut split_buf);
        } else {
            st.try_two_county_swap(temp, &mut rng);
        }

        if st.cur_cut + 1e-6 < best_cut {
            best_cut = st.cur_cut;
            best_splits = st.cur_splits;
            best_dm[..m].copy_from_slice(&st.c_dmask[..m]);
        }
        temp *= alpha;
    }

    let (exact_cut, exact_splits) = eval_macro_fast(g, &best_dm, split_est, &st.c_has_zero[..m])
        .unwrap_or((best_cut, best_splits));
    MacroSkeleton {
        c_dmask: best_dm,
        est_cut: exact_cut,
        l1_splits: exact_splits,
    }
}

fn optimize_and_dedup_skeletons(
    g: &StateGraph,
    split_est: &[f64],
    mut seeds_pool: Vec<MacroSkeleton>,
    opts: &MacroSolveOptions,
    t0: Instant,
) -> Vec<MacroSkeleton> {
    seeds_pool.sort_by(|a, b| a.est_cut.total_cmp(&b.est_cut));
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
                            sa_iters,
                            s_seed,
                        ));
                    }
                }
            });
        }
    });

    let mut optimized_skels: Vec<MacroSkeleton> = opt_slots.into_iter().flatten().collect();
    optimized_skels.sort_by(|a, b| a.est_cut.total_cmp(&b.est_cut));
    let n_keep = if opts.ultra {
        160
    } else if opts.deep {
        70
    } else {
        30
    };
    let mut unique_skels: Vec<MacroSkeleton> = Vec::new();
    let mut seen_sigs: HashSet<Vec<BitSet512>> = HashSet::new();
    for sk in optimized_skels {
        if seen_sigs.insert(canonical_sig_dm(&sk.c_dmask, g.seats)) {
            unique_skels.push(sk);
            if unique_skels.len() >= n_keep {
                break;
            }
        }
    }

    if opts.verbose {
        println!(
            "[Macro] Zero-alloc SA finished in {:.2}s ({}M moves) | {} unique top skeletons (best est cut={:.2} mi, splits={})",
            t0.elapsed().as_secs_f64(),
            (n_jobs * reps_per_seed * sa_iters) / 1_000_000,
            unique_skels.len(),
            unique_skels
                .first()
                .map_or(0.0, |s| s.est_cut / METERS_PER_MILE),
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
            s.spawn(move || {
                loop {
                    let j = next_ref.fetch_add(1, AtomOrd::Relaxed);
                    if j >= unique_skels.len() {
                        break;
                    }
                    if let Some(plan) = realize_macro_skeleton(
                        g,
                        &unique_skels[j],
                        micro_dual_b,
                        opts.seed ^ ((j as u64) * 55_555 + 17),
                        Some(cache),
                    ) {
                        if let Some(pl) = pool {
                            pl.record_plan(g, &plan.assign);
                        }
                        slot.push((j, plan));
                    }
                }
            });
        }
    });

    let mut indexed_realized: Vec<(usize, FullPlan)> = rel_slots.into_iter().flatten().collect();
    indexed_realized.sort_by(|a, b| a.1.cut_m.total_cmp(&b.1.cut_m).then_with(|| a.0.cmp(&b.0)));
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
        1000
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
            s.spawn(move || {
                loop {
                    let j = next_ref.fetch_add(1, AtomOrd::Relaxed);
                    if j >= n_polish {
                        break;
                    }
                    let mut p = realized[j].clone();
                    let new_cut = lns_polish_full_plan_with_opts(
                        g,
                        &mut p.assign,
                        LnsOptions {
                            max_rounds: lns_rounds,
                            limit_s,
                            ultra: opts.ultra,
                            seed: opts.seed ^ (j as u64 * 999_983),
                        },
                        Some(cache),
                        pool,
                    );
                    if !g.is_feasible_plan(&p.assign) {
                        continue;
                    }
                    p.cut_m = new_cut;
                    p.total_perim_m = g.total_perimeter(&p.assign);
                    p.l1_splits = g.count_l1_splits(&p.assign);
                    if let Some(pl) = pool {
                        pl.record_plan(g, &p.assign);
                    }
                    slot.push((j, p));
                }
            });
        }
    });

    let mut indexed_pol: Vec<(usize, FullPlan)> = pol_slots.into_iter().flatten().collect();
    indexed_pol.sort_by(|a, b| a.1.cut_m.total_cmp(&b.1.cut_m).then_with(|| a.0.cmp(&b.0)));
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

/// Full hierarchical solver for `K >= 3` states minimizing perimeter subject to the Dec 15 FAQ.
#[must_use]
pub fn solve_kseat_hierarchical(
    g: &StateGraph,
    opts: &MacroSolveOptions,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    let t0 = Instant::now();
    let k = g.seats;
    let threads = opts.threads.max(1);

    if g.req_whole_seats.iter().any(|&m| m >= 1) {
        let r3_opts = Rule3SolveOptions {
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
    let c_has_zero: Vec<bool> = (0..g.n_macro)
        .map(|c| g.macro_vtds[c].iter().any(|&v| g.pop[v] == 0))
        .collect();

    let n_seed_trials = if opts.ultra {
        3600
    } else if opts.deep {
        1200
    } else {
        500
    };
    if opts.verbose {
        println!(
            "[Macro] Acyclic forest ceiling <= {} splits (K={k}, deep={}, ultra={}), building initial macro seeds...",
            k.saturating_sub(1),
            opts.deep,
            opts.ultra
        );
    }

    let raw_skels =
        build_recursive_macro_skeletons(g, &split_est, &c_has_zero, n_seed_trials, opts.seed);
    if opts.verbose {
        println!(
            "[Macro] Generated {} feasible initial county-tree skeletons in {:.2}s; running zero-alloc BitSet512 SA...",
            raw_skels.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    let unique_skels = optimize_and_dedup_skeletons(g, &split_est, raw_skels, opts, t0);
    let mut realized = realize_skeletons_parallel(g, &unique_skels, opts, &cache, pool, t0);

    if realized.is_empty() || k >= 7 || opts.ultra {
        let rb_opts = Rule3SolveOptions {
            deep: opts.deep,
            ultra: opts.ultra,
            trials_override: opts.trials_override,
            lns_seconds: if realized.is_empty() {
                opts.lns_seconds
            } else {
                Some(0.0)
            },
            threads,
            seed: opts.seed ^ 0x55aa_55aa,
            verbose: opts.verbose,
        };
        if let Some(rb) = solve_recursive_bisection_kway_ex(g, &rb_opts, pool)
            && g.is_feasible_plan(&rb.assign)
        {
            if opts.verbose {
                println!(
                    "[Bisection Hybrid] Found valid plan: total={:.4} mi | cut={:.4} mi | splits={}",
                    rb.total_perim_miles(),
                    rb.cut_miles(),
                    rb.l1_splits
                );
            }
            realized.push(rb);
            realized.sort_by(|a, b| a.cut_m.total_cmp(&b.cut_m));
        }
    }
    if realized.is_empty() {
        return None;
    }

    polish_plans_parallel(g, &realized, opts, &cache, pool, t0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Result;
    use crate::graph::{PrimalEdge, RawGraphData};

    fn make_chain_state(
        county_vtd_pops: &[&[i64]],
        seats: usize,
        lo: i64,
        hi: i64,
    ) -> Result<StateGraph> {
        let mut pop = Vec::new();
        let mut l1 = Vec::new();
        let mut cx = Vec::new();
        let mut edges = Vec::new();
        let n_l1 = county_vtd_pops.len();
        for (c, vps) in county_vtd_pops.iter().enumerate() {
            for &p in *vps {
                let u = pop.len();
                pop.push(p);
                l1.push(c as i32);
                cx.push(u as f64);
                if u > 0 {
                    edges.push((u - 1, u, 100.0));
                }
            }
        }
        let n = pop.len();
        let mut adj = vec![Vec::new(); n];
        for &(u, v, w) in &edges {
            adj[u].push(PrimalEdge { to: v, w });
            adj[v].push(PrimalEdge { to: u, w });
        }
        let total_pop: i64 = pop.iter().sum();
        StateGraph::from_raw(RawGraphData {
            n,
            n_l1,
            n_l2: 0,
            seats,
            lo_pop: lo,
            hi_pop: hi,
            total_pop,
            pop,
            l1,
            l2: vec![-1; n],
            is_water: vec![false; n],
            cx,
            cy: vec![0.0; n],
            ext_w: vec![10.0; n],
            state_ext_w: 10.0 * (n as f64),
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![false; n_l1],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s: vec![Vec::new(); n_l1],
        })
    }

    #[test]
    fn two_pass_peel_tightens_chain_and_canonical_sig_merges_isomorphisms() -> Result<()> {
        // 3 seats, lo=100, hi=105, 2 split counties: C0=150 (2 VTDs), C1=163 (2 VTDs), total=313.
        // Path: D0 -- C0 -- D1 -- C1 -- D2.
        // Bottom-up alone gives f(C0, D1) in [45, 50] and f(C1, D1) in [58, 63],
        // but D1 <= 105 forces exact top-down arc-consistent intervals:
        // f(C0, D1) in [45, 47], f(C0, D0) in [103, 105], f(C1, D1) in [58, 60], f(C1, D2) in [103, 105].
        let g = make_chain_state(&[&[104, 46], &[59, 104]], 3, 100, 105)?;
        let county_dists = vec![vec![0, 1], vec![1, 2]];
        let Some(flows) = peel_tree_flows(&g, &county_dists) else {
            return Err(crate::error::SolverError::NoFeasiblePlan(
                "expected feasible tree flows".into(),
            ));
        };
        assert_eq!(flows.get(&(0, 0)), Some(&(103, 105)));
        assert_eq!(flows.get(&(0, 1)), Some(&(45, 47)));
        assert_eq!(flows.get(&(1, 1)), Some(&(58, 60)));
        assert_eq!(flows.get(&(1, 2)), Some(&(103, 105)));

        // Canonical signature merges relabeled districts identically even with shared split counties.
        let sig_a = canonical_sig_dm(&[0b011, 0b110], 3);
        let sig_b = canonical_sig_dm(&[0b101, 0b011], 3);
        assert_eq!(sig_a, sig_b);
        Ok(())
    }

    #[test]
    fn sa_adds_block_bridging_split_to_reduce_cut() -> Result<()> {
        // 4 counties in a chain, 3 seats (total 300, lo=95, hi=105):
        // C0={100}, C1={60, 40}, C2={50, 50} -> 3 counties for 3 seats (0-split initial),
        // or 4 counties: C0={100}, C1={50,50}, C2={50,50} with cheaper split than intact cut.
        let g = make_chain_state(&[&[95], &[50, 55], &[50, 50]], 3, 95, 105)?;
        // Initial skeleton: 0-split (C0->D0 (95), C1->D1 (105), C2->D2 (100)) has 0 splits.
        // With split_est = [1.0, 1.0, 1.0], opening a split between D0 and D1 in C1 is acyclic
        // and feasible (D0 takes 5 from C1 -> 100, D1 takes 100) and lowers cut!
        let init = MacroSkeleton {
            c_dmask: vec![1 << 0, 1 << 1, 1 << 2],
            est_cut: 200.0,
            l1_splits: 0,
        };
        let out = sa_optimize_macro_skeleton(&g, &init, &[1.0, 1.0, 1.0], 5000, 42);
        assert!(out.est_cut < init.est_cut);
        assert!(out.l1_splits >= 1 && out.l1_splits <= 2);
        assert!(is_acyclic_dmask(3, 3, &out.c_dmask));
        Ok(())
    }
}
