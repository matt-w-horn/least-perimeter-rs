//! Exact optimality certifiers using planar Dual-A* and pigeonhole branch-and-bound.
//!
//! Provides two mathematically sound global optimality provers:
//! - [`prove_2seat_1split_exact`]: Exhaustively certifies the globally shortest 1-split
//!   bipartition across every Level-1 unit of a 2-seat state, handling offshore island
//!   components via exact `2^(r-1)` mask branching.
//! - [`prove_0split_kseat_exact`]: Certifies 0-split global optimality for `K >= 3` states
//!   via recursive pigeonhole cut-budget enumeration (`enumerate_dual_cuts` with interior cycles).

use crate::bitset::BitSet512;
use crate::config::METERS_PER_MILE;
use crate::dual_cut::{
    build_subproblem_from_vtd_groups, enumerate_dual_cuts, solve_dual_astar, solve_primal_2way,
    CutSolution, SubProblemSpec,
};
use crate::graph::StateGraph;
use crate::macro_solver::FullPlan;
use crate::micro_solver::build_county_rule5_units;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomOrd};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

fn build_l1_groupings(g: &StateGraph, c: usize, strict_rule5: bool) -> Vec<Vec<i32>> {
    let r5 = build_county_rule5_units(g, c);
    let has_sub = !r5.atomic_units.is_empty()
        && (r5.atomic_units.len() > 1
            || !r5.free_vtds.is_empty()
            || r5.atomic_indiv.iter().any(|&x| x));

    let make_base_vg = || -> (Vec<i32>, usize) {
        let mut vg = vec![-1i32; g.n];
        let mut m = 0usize;
        for (oc, vtds) in g.macro_vtds.iter().enumerate().take(g.n_macro) {
            if oc == c {
                continue;
            }
            for &v in vtds {
                vg[v] = m as i32;
            }
            m += 1;
        }
        (vg, m)
    };

    let mut groupings = Vec::new();
    if !has_sub {
        let (mut vg, mut m) = make_base_vg();
        for &v in &g.macro_vtds[c] {
            vg[v] = m as i32;
            m += 1;
        }
        groupings.push(vg);
        return groupings;
    }

    let (mut vg0, mut m0) = make_base_vg();
    for unit in &r5.atomic_units {
        for &v in unit {
            vg0[v] = m0 as i32;
        }
        m0 += 1;
    }
    for &v in &r5.free_vtds {
        vg0[v] = m0 as i32;
        m0 += 1;
    }
    groupings.push(vg0);

    if !strict_rule5 {
        for (ui, unit) in r5.atomic_units.iter().enumerate() {
            if r5.atomic_indiv[ui] || unit.len() < 2 {
                continue;
            }
            let (mut vg1, mut m1) = make_base_vg();
            for (uj, u2) in r5.atomic_units.iter().enumerate() {
                if uj == ui {
                    for &v in u2 {
                        vg1[v] = m1 as i32;
                        m1 += 1;
                    }
                } else {
                    for &v in u2 {
                        vg1[v] = m1 as i32;
                    }
                    m1 += 1;
                }
            }
            for &v in &r5.free_vtds {
                vg1[v] = m1 as i32;
                m1 += 1;
            }
            groupings.push(vg1);
        }
    }
    groupings
}

fn find_dual_components(
    m: usize,
    dual_edges: &[(usize, usize, i32, i32, f64)],
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut geo_adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for &(_, _, lf, rf, _) in dual_edges {
        if lf >= 0 && rf >= 0 && lf != rf {
            let u = lf as usize;
            let v = rf as usize;
            geo_adj[u].push(v);
            geo_adj[v].push(u);
        }
    }
    let mut comp_id = vec![usize::MAX; m];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for s in 0..m {
        if comp_id[s] != usize::MAX {
            continue;
        }
        let cid = comps.len();
        let mut comp = Vec::new();
        let mut stk = vec![s];
        comp_id[s] = cid;
        while let Some(u) = stk.pop() {
            comp.push(u);
            for &nb in &geo_adj[u] {
                if comp_id[nb] == usize::MAX {
                    comp_id[nb] = cid;
                    stk.push(nb);
                }
            }
        }
        comps.push(comp);
    }
    (comp_id, comps)
}

struct SharedProveState<'a> {
    g: &'a StateGraph,
    best_cut_bits: &'a AtomicU64,
    all_proven: &'a AtomicBool,
    best_plan: &'a Mutex<Option<FullPlan>>,
    node_budget: usize,
}

impl SharedProveState<'_> {
    fn try_update_incumbent(&self, assign: Vec<usize>, note: String) {
        if !self.g.all_districts_contiguous(&assign) || !self.g.satisfies_rule3(&assign, false) {
            return;
        }
        let real_cut = self.g.cut_length(&assign);
        let mut guard = self
            .best_plan
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let prev_cut = guard.as_ref().map_or(f64::INFINITY, |p| p.cut_m);
        let better = real_cut + 1e-6 < prev_cut
            || ((real_cut - prev_cut).abs() <= 1e-6
                && guard.as_ref().is_some_and(|p| assign < p.assign));
        if better {
            let tot = self.g.total_perimeter(&assign);
            let sp = self.g.count_l1_splits(&assign);
            *guard = Some(FullPlan {
                assign,
                cut_m: real_cut,
                total_perim_m: tot,
                l1_splits: sp,
                proven_optimal: false,
                note,
            });
            self.best_cut_bits
                .store(real_cut.to_bits(), AtomOrd::Relaxed);
        }
    }
}

fn certify_single_component_grouping(
    shared: &SharedProveState<'_>,
    c: usize,
    vg: &[i32],
    prob: &crate::dual_cut::SubProblem,
) {
    let cur_ub = f64::from_bits(shared.best_cut_bits.load(AtomOrd::Relaxed));
    let dummy_init = if cur_ub.is_finite() {
        Some(CutSolution {
            side: vec![0u8; prob.m],
            pop_a: shared.g.lo_pop,
            cost: cur_ub,
            proven_optimal: false,
        })
    } else {
        solve_primal_2way(prob, 16, 2000, 0x2a ^ (c as u64 * 997))
    };

    if let Some(sol) = solve_dual_astar(prob, dummy_init, shared.node_budget) {
        if !sol.proven_optimal {
            shared.all_proven.store(false, AtomOrd::Relaxed);
        }
        if prob.is_feasible(&sol.side).is_some() {
            let assign: Vec<usize> = (0..shared.g.n)
                .map(|v| sol.side[vg[v] as usize] as usize)
                .collect();
            shared.try_update_incumbent(assign, format!("Exact 1-split Dual-A* (split L1 #{c})"));
        }
    }
}

fn certify_island_grouping(
    shared: &SharedProveState<'_>,
    c: usize,
    vg: &[i32],
    prob: &crate::dual_cut::SubProblem,
    comp_id: &[usize],
    comps: &[Vec<usize>],
) {
    let g = shared.g;
    let Some(main_cid) =
        (0..comps.len()).max_by_key(|&ci| comps[ci].iter().map(|&u| prob.pop[u]).sum::<i64>())
    else {
        shared.all_proven.store(false, AtomOrd::Relaxed);
        return;
    };

    let islands: Vec<usize> = (0..comps.len()).filter(|&ci| ci != main_cid).collect();
    let island_pops: Vec<i64> = islands
        .iter()
        .map(|&ci| comps[ci].iter().map(|&u| prob.pop[u]).sum::<i64>())
        .collect();
    let sum_isl: i64 = island_pops.iter().sum();
    if sum_isl >= g.lo_pop {
        shared.all_proven.store(false, AtomOrd::Relaxed);
        return;
    }

    let main_nodes = &comps[main_cid];
    let mm = main_nodes.len();
    let mut old_to_main = vec![-1i32; prob.m];
    for (mi, &u) in main_nodes.iter().enumerate() {
        old_to_main[u] = mi as i32;
    }
    let mut vg_main = vec![-1i32; g.n];
    for v in 0..g.n {
        let gu = vg[v];
        if gu >= 0 {
            vg_main[v] = old_to_main[gu as usize];
        }
    }

    let n_masks = 1usize << islands.len();
    for mask in 0..n_masks {
        let mut isl_pop_a = 0i64;
        for (bi, &ip) in island_pops.iter().enumerate() {
            if (mask >> bi) & 1 == 0 {
                isl_pop_a += ip;
            }
        }
        let m_lo = (g.lo_pop - isl_pop_a).max(0);
        let m_hi = (g.hi_pop - isl_pop_a).min(g.total_pop - sum_isl);
        if m_lo > m_hi {
            continue;
        }
        let m_prob = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &vg_main,
                m: mm,
                lo_a: m_lo,
                hi_a: m_hi,
                pinned: vec![-1i8; mm],
                require_touch_a: false,
                require_touch_b: false,
            },
        );
        let cur_ub = f64::from_bits(shared.best_cut_bits.load(AtomOrd::Relaxed));
        let dummy_init = if cur_ub.is_finite() {
            Some(CutSolution {
                side: vec![0u8; mm],
                pop_a: m_lo,
                cost: cur_ub,
                proven_optimal: false,
            })
        } else {
            solve_primal_2way(&m_prob, 16, 2000, 0x2a ^ (c as u64 * 997) ^ (mask as u64))
        };

        if let Some(sol) = solve_dual_astar(&m_prob, dummy_init, shared.node_budget) {
            if !sol.proven_optimal {
                shared.all_proven.store(false, AtomOrd::Relaxed);
            }
            if m_prob.is_feasible(&sol.side).is_some() {
                let mut assign = vec![0usize; g.n];
                let mut valid_map = true;
                for v in 0..g.n {
                    let gu = vg[v] as usize;
                    let cid = comp_id[gu];
                    if cid == main_cid {
                        assign[v] = sol.side[old_to_main[gu] as usize] as usize;
                    } else if let Some(bi) = islands.iter().position(|&x| x == cid) {
                        assign[v] = (mask >> bi) & 1;
                    } else {
                        valid_map = false;
                        break;
                    }
                }
                if valid_map {
                    shared.try_update_incumbent(
                        assign,
                        format!("Exact 1-split Dual-A* + island branch (split L1 #{c})"),
                    );
                }
            }
        }
    }
}

/// Exact 1-split global optimality prover for 2-seat states with explicit Dual-A* node budget.
#[must_use]
pub fn prove_2seat_1split_exact_with_budget(
    g: &StateGraph,
    init_plan: Option<FullPlan>,
    strict_rule5: bool,
    node_budget: usize,
    threads: usize,
    verbose: bool,
) -> (Option<FullPlan>, bool) {
    if g.seats != 2 {
        return (init_plan, false);
    }
    let t0 = Instant::now();

    let init_cut = init_plan.as_ref().map_or(f64::INFINITY, |p| p.cut_m);
    let best_cut_bits = AtomicU64::new(init_cut.to_bits());
    let all_proven = AtomicBool::new(true);
    let best_plan: Mutex<Option<FullPlan>> = Mutex::new(init_plan);

    let mut order: Vec<usize> = (0..g.n_l1)
        .filter(|&c| g.macro_vtds[c].len() >= 2 && !g.macro_is_water[c])
        .collect();
    order.sort_by_key(|&c| Reverse(g.macro_pop[c]));

    let n_threads = threads.max(1);
    let shared = SharedProveState {
        g,
        best_cut_bits: &best_cut_bits,
        all_proven: &all_proven,
        best_plan: &best_plan,
        node_budget,
    };

    std::thread::scope(|s| {
        for tid in 0..n_threads {
            let order_ref = &order;
            let shared_ref = &shared;
            s.spawn(move || {
                for idx in (tid..order_ref.len()).step_by(n_threads) {
                    let c = order_ref[idx];
                    for vg in build_l1_groupings(g, c, strict_rule5) {
                        let m = (*vg.iter().max().unwrap_or(&-1) + 1) as usize;
                        if !(2..=BitSet512::CAPACITY).contains(&m) {
                            shared_ref.all_proven.store(false, AtomOrd::Relaxed);
                            continue;
                        }
                        let prob = build_subproblem_from_vtd_groups(
                            g,
                            SubProblemSpec {
                                vtd_group: &vg,
                                m,
                                lo_a: g.lo_pop,
                                hi_a: g.hi_pop,
                                pinned: vec![-1i8; m],
                                require_touch_a: false,
                                require_touch_b: false,
                            },
                        );
                        let (comp_id, comps) = find_dual_components(m, &prob.dual_edges);
                        if comps.len() == 1 {
                            certify_single_component_grouping(shared_ref, c, &vg, &prob);
                        } else if comps.len() <= 6 {
                            certify_island_grouping(shared_ref, c, &vg, &prob, &comp_id, &comps);
                        } else {
                            shared_ref.all_proven.store(false, AtomOrd::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let proven = all_proven.load(AtomOrd::Relaxed);
    let mut final_plan = best_plan
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(ref mut p) = final_plan {
        if proven {
            p.proven_optimal = true;
            p.note = format!(
                "PROVABLY 0.00% OPTIMAL 1-split (Dual-A* across all {} L1 units)",
                g.n_l1
            );
        }
        if verbose {
            println!(
                "[Prover 2-Seat 1-Split] Done in {:.2}s | total={:.4} mi | cut={:.4} mi | proven_optimal={proven}",
                t0.elapsed().as_secs_f64(),
                p.total_perim_m / METERS_PER_MILE,
                p.cut_m / METERS_PER_MILE,
            );
        }
    }
    (final_plan, proven)
}

/// Exact 1-split global optimality prover for 2-seat states (e.g., RI, HI, ID, ME, MT, NH, WV).
///
/// Evaluates every candidate split Level-1 unit in parallel using exact planar Dual-A* pruned
/// by a shared atomic upper bound. Returns `(best_plan, proven_optimal)`.
#[must_use]
pub fn prove_2seat_1split_exact(
    g: &StateGraph,
    init_plan: Option<FullPlan>,
    strict_rule5: bool,
    threads: usize,
    verbose: bool,
) -> (Option<FullPlan>, bool) {
    prove_2seat_1split_exact_with_budget(g, init_plan, strict_rule5, 3_000_000, threads, verbose)
}

fn solve_2seat_component(
    g: &StateGraph,
    nodes: &[usize],
    vg: &[i32],
    pop_tot: i64,
    budget_internal_cut: f64,
    node_budget: usize,
    proven: &mut bool,
) -> Option<(f64, Vec<BitSet512>)> {
    let lo_a = g.lo_pop.max(pop_tot - g.hi_pop);
    let hi_a = g.hi_pop.min(pop_tot - g.lo_pop);
    if lo_a > hi_a {
        return None;
    }
    let m = nodes.len();
    let prob = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: vg,
            m,
            lo_a,
            hi_a,
            pinned: vec![-1i8; m],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let pr = solve_primal_2way(&prob, 24, 2500, 0x2a ^ (m as u64 * 131));
    let init_s = match pr {
        Some(s) if s.cost < budget_internal_cut => Some(s),
        _ => Some(CutSolution {
            side: vec![0u8; m],
            pop_a: lo_a,
            cost: budget_internal_cut + 1e-4,
            proven_optimal: false,
        }),
    };
    let sol = solve_dual_astar(&prob, init_s, node_budget)?;
    if !sol.proven_optimal {
        *proven = false;
    }
    if prob.is_feasible(&sol.side).is_some() && sol.cost <= budget_internal_cut + 1e-6 {
        let mut m0 = BitSet512::empty();
        let mut m1 = BitSet512::empty();
        for (i, &c) in nodes.iter().enumerate() {
            if sol.side[i] == 0 {
                m0.set(c);
            } else {
                m1.set(c);
            }
        }
        return Some((sol.cost, vec![m0, m1]));
    }
    None
}

fn decompose_remaining_components(
    g: &StateGraph,
    rem_mask: BitSet512,
    target_seats: usize,
) -> Option<Vec<(BitSet512, usize)>> {
    let mut comps: Vec<(BitSet512, usize)> = Vec::new();
    let mut left = rem_mask;
    let mut sum_kc = 0usize;

    while let Some(start) = left.first_one() {
        let comp = left.component_of(start, &g.macro_adj_mask);
        left = left.and_not(&comp);
        let cp: i64 = comp.iter_ones().map(|c| g.macro_pop[c]).sum();
        let found_kc = (1..=target_seats)
            .find(|&kc| cp >= (kc as i64) * g.lo_pop && cp <= (kc as i64) * g.hi_pop)?;
        sum_kc += found_kc;
        comps.push((comp, found_kc));
    }
    if sum_kc != target_seats {
        return None;
    }
    comps.sort_by_key(|&(_, kc)| kc);
    Some(comps)
}

fn solve_comp_exact(
    g: &StateGraph,
    mask: BitSet512,
    seats_rem: usize,
    budget_internal_cut: f64,
    node_budget: usize,
    proven: &mut bool,
) -> Option<(f64, Vec<BitSet512>)> {
    if budget_internal_cut < -1e-6 {
        return None;
    }
    let pop_tot: i64 = mask.iter_ones().map(|c| g.macro_pop[c]).sum();
    if pop_tot < (seats_rem as i64) * g.lo_pop || pop_tot > (seats_rem as i64) * g.hi_pop {
        return None;
    }
    if seats_rem == 1 {
        return mask
            .is_connected(&g.macro_adj_mask)
            .then(|| (0.0, vec![mask]));
    }

    let nodes: Vec<usize> = mask.iter_ones().collect();
    let m = nodes.len();
    let mut idx_of_c = vec![usize::MAX; g.n_macro];
    for (i, &c) in nodes.iter().enumerate() {
        idx_of_c[c] = i;
    }
    let mut vg = vec![-1i32; g.n];
    for v in 0..g.n {
        let c = g.macro_of_vtd[v];
        if idx_of_c[c] != usize::MAX {
            vg[v] = idx_of_c[c] as i32;
        }
    }

    if seats_rem == 2 {
        return solve_2seat_component(
            g,
            &nodes,
            &vg,
            pop_tot,
            budget_internal_cut,
            node_budget,
            proven,
        );
    }

    // Pigeonhole bound for connected K-district graphs (r >= 3):
    // at least one non-cut district has internal cut <= max(2*C/r, C/2).
    let pigeonhole_cap = |budget: f64| ((2.0 * budget) / (seats_rem as f64)).max(0.5 * budget);
    let max_d1_cut = pigeonhole_cap(budget_internal_cut);
    let prob1 = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vg,
            m,
            lo_a: g.lo_pop,
            hi_a: g.hi_pop,
            pinned: vec![-1i8; m],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let (cands, exhausted) = enumerate_dual_cuts(&prob1, max_d1_cut, true, node_budget);
    if !exhausted {
        *proven = false;
    }

    let mut best_local: Option<(f64, Vec<BitSet512>)> = None;
    let mut cur_budget = budget_internal_cut;

    for cand in cands {
        if cand.cost > pigeonhole_cap(cur_budget) + 1e-6 {
            break;
        }
        let mut d1_mask = BitSet512::empty();
        for (i, &c) in nodes.iter().enumerate() {
            if cand.side[i] == 0 {
                d1_mask.set(c);
            }
        }
        let rem_mask = mask.and_not(&d1_mask);
        let Some(comps) = decompose_remaining_components(g, rem_mask, seats_rem - 1) else {
            continue;
        };

        let mut rem_b = cur_budget - cand.cost;
        let mut sub_dists = vec![d1_mask];
        let mut sub_cut_sum = cand.cost;
        let mut all_ok = true;
        for (comp_m, kc) in comps {
            if let Some((cc, cdists)) = solve_comp_exact(g, comp_m, kc, rem_b, node_budget, proven)
            {
                sub_cut_sum += cc;
                rem_b -= cc;
                sub_dists.extend(cdists);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && sub_cut_sum + 1e-6 < cur_budget {
            cur_budget = sub_cut_sum;
            best_local = Some((sub_cut_sum, sub_dists));
        }
    }

    best_local
}

/// Exact pigeonhole Dual-A* branch-and-bound prover for 0-split `K`-seat states with explicit
/// Dual-A* node budget and parallel top-level branching across `threads`.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn prove_0split_kseat_exact_with_budget(
    g: &StateGraph,
    init_plan: FullPlan,
    node_budget: usize,
    threads: usize,
    verbose: bool,
) -> (FullPlan, bool) {
    let t0 = Instant::now();
    let k = g.seats;
    if k < 3 || g.n_macro > BitSet512::CAPACITY {
        return (init_plan, false);
    }

    let mut best_cut = init_plan.cut_m;
    let mut best_plan = init_plan;
    let mut all_mask = BitSet512::empty();
    for c in 0..g.n_macro {
        all_mask.set(c);
    }

    let search_budget = best_cut - 1e-4;
    let pigeonhole_cap = |budget: f64| ((2.0 * budget) / (k as f64)).max(0.5 * budget);
    let vg: Vec<i32> = (0..g.n).map(|v| g.macro_of_vtd[v] as i32).collect();
    let prob1 = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vg,
            m: g.n_macro,
            lo_a: g.lo_pop,
            hi_a: g.hi_pop,
            pinned: vec![-1i8; g.n_macro],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let (cands, exhausted) =
        enumerate_dual_cuts(&prob1, pigeonhole_cap(search_budget), true, node_budget);

    let proven_atomic = AtomicBool::new(exhausted);
    let best_bits = AtomicU64::new(search_budget.to_bits());
    let best_masks: Mutex<Option<(f64, Vec<BitSet512>)>> = Mutex::new(None);
    let n_threads = threads.max(1);

    std::thread::scope(|s| {
        let cands_ref = &cands;
        let proven_ref = &proven_atomic;
        let best_bits_ref = &best_bits;
        let best_masks_ref = &best_masks;
        for tid in 0..n_threads {
            s.spawn(move || {
                let mut local_proven = true;
                for idx in (tid..cands_ref.len()).step_by(n_threads) {
                    let cand = &cands_ref[idx];
                    let cur_b = f64::from_bits(best_bits_ref.load(AtomOrd::Relaxed));
                    if cand.cost > pigeonhole_cap(cur_b) + 1e-6 {
                        break;
                    }
                    let mut d1_mask = BitSet512::empty();
                    for (c, &side_c) in cand.side.iter().enumerate().take(g.n_macro) {
                        if side_c == 0 {
                            d1_mask.set(c);
                        }
                    }
                    let rem_mask = all_mask.and_not(&d1_mask);
                    let Some(comps) = decompose_remaining_components(g, rem_mask, k - 1) else {
                        continue;
                    };
                    let mut rem_b = cur_b - cand.cost;
                    let mut sub_dists = vec![d1_mask];
                    let mut sub_cut_sum = cand.cost;
                    let mut all_ok = true;
                    for (comp_m, kc) in comps {
                        if let Some((cc, cdists)) =
                            solve_comp_exact(g, comp_m, kc, rem_b, node_budget, &mut local_proven)
                        {
                            sub_cut_sum += cc;
                            rem_b -= cc;
                            sub_dists.extend(cdists);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && sub_cut_sum + 1e-6 < cur_b {
                        let mut guard = best_masks_ref
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        let prev = guard.as_ref().map_or(search_budget, |x| x.0);
                        if sub_cut_sum + 1e-6 < prev {
                            *guard = Some((sub_cut_sum, sub_dists));
                            best_bits_ref.store(sub_cut_sum.to_bits(), AtomOrd::Relaxed);
                        }
                    }
                }
                if !local_proven {
                    proven_ref.store(false, AtomOrd::Relaxed);
                }
            });
        }
    });

    let proven_all = proven_atomic.load(AtomOrd::Relaxed);
    if let Some((better_cut, dist_masks)) = best_masks
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        if better_cut + 1e-6 < best_cut && dist_masks.len() == k {
            let mut assign = vec![0usize; g.n];
            for (d, dm) in dist_masks.iter().enumerate() {
                for c in dm.iter_ones() {
                    for &v in &g.macro_vtds[c] {
                        assign[v] = d;
                    }
                }
            }
            if g.all_districts_contiguous(&assign) {
                let real_cut = g.cut_length(&assign);
                if real_cut + 1e-6 < best_cut {
                    best_cut = real_cut;
                    let tot_p = g.total_perimeter(&assign);
                    best_plan = FullPlan {
                        assign,
                        cut_m: real_cut,
                        total_perim_m: tot_p,
                        l1_splits: 0,
                        proven_optimal: proven_all,
                        note: "CERTIFIED 0-split optimum (Pigeonhole Dual-A* B&B)".to_string(),
                    };
                }
            }
        }
    }

    if proven_all {
        best_plan.proven_optimal = true;
        best_plan.note =
            "PROVABLY 0.00% OPTIMAL 0-split (Exact Pigeonhole Dual-A* B&B)".to_string();
    }
    if verbose {
        println!(
            "[Prover 0-Split K={k}] Done in {:.2}s | total={:.4} mi | cut={:.4} mi | proven_optimal={proven_all}",
            t0.elapsed().as_secs_f64(),
            best_plan.total_perim_miles(),
            best_cut / METERS_PER_MILE,
        );
    }
    (best_plan, proven_all)
}

/// Exact pigeonhole Dual-A* branch-and-bound prover for 0-split `K`-seat states (e.g., KS, IA, NE).
///
/// Certifies **0.00% proven global optimality** whenever all recursive branches exhaust within
/// the search budget.
#[must_use]
pub fn prove_0split_kseat_exact(
    g: &StateGraph,
    init_plan: FullPlan,
    threads: usize,
    verbose: bool,
) -> (FullPlan, bool) {
    prove_0split_kseat_exact_with_budget(g, init_plan, 4_000_000, threads, verbose)
}
