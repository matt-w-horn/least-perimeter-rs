//! Exact global optimality certifier for 2-seat states via planar Dual-A*.
//!
//! [`prove_2seat_exact`] exhaustively certifies the globally shortest valid bipartition
//! (0-split or 1-split, including interior donut-hole districts and Rule 5 MCD preservation)
//! across every Level-1 unit of a 2-seat state, handling offshore islands via exact
//! bridge-pinned mask branching.

use crate::config::METERS_PER_MILE;
use crate::dual_cut::{
    CutSolution, SubProblem, SubProblemSpec, build_subproblem_from_vtd_groups, solve_dual_astar_ex,
    solve_primal_2way,
};
use crate::graph::StateGraph;
use crate::macro_solver::FullPlan;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomOrd};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

fn make_base_vg(g: &StateGraph, skip_l1: Option<usize>) -> (Vec<i32>, usize) {
    let mut vg = vec![-1i32; g.n];
    let mut m = 0usize;
    for (oc, vtds) in g.macro_vtds.iter().enumerate().take(g.n_l1) {
        if Some(oc) == skip_l1 || vtds.is_empty() {
            continue;
        }
        for &v in vtds {
            vg[v] = m as i32;
        }
        m += 1;
    }
    // Offshore water VTDs (`l1 < 0`) do not count toward L1 splits, so expand each individually.
    for vtds in g.macro_vtds.iter().skip(g.n_l1) {
        for &v in vtds {
            vg[v] = m as i32;
            m += 1;
        }
    }
    (vg, m)
}

fn assign_split_c_groups(
    g: &StateGraph,
    c: usize,
    base_vg: &[i32],
    base_m: usize,
) -> Vec<Vec<i32>> {
    // Fast path for the 30 non-MCD states, CT/MA/RI, NYC, and IL commission counties.
    if g.n_l2 == 0 || g.l1_l2s[c].is_empty() {
        let mut vg = base_vg.to_vec();
        for (m, &v) in (base_m..).zip(&g.macro_vtds[c]) {
            vg[v] = m as i32;
        }
        return vec![vg];
    }

    let l2s: Vec<usize> = g.l1_l2s[c]
        .iter()
        .copied()
        .filter(|&s2| !g.l2_vtds[s2].is_empty())
        .collect();
    let free_vtds: Vec<usize> = g.macro_vtds[c]
        .iter()
        .copied()
        .filter(|&v| g.l2[v] < 0)
        .collect();
    let splittable_l2s: Vec<usize> = l2s
        .iter()
        .copied()
        .filter(|&s2| g.l2_vtds[s2].len() >= 2)
        .collect();

    if splittable_l2s.is_empty() {
        let mut vg = base_vg.to_vec();
        let mut m = base_m;
        for s2 in l2s {
            for &v in &g.l2_vtds[s2] {
                vg[v] = m as i32;
            }
            m += 1;
        }
        for v in free_vtds {
            vg[v] = m as i32;
            m += 1;
        }
        return vec![vg];
    }

    // Every 0-MCD-split partition is strictly contained in every 1-MCD-split grouping.
    let mut groupings = Vec::with_capacity(splittable_l2s.len());
    for split_s2 in splittable_l2s {
        let mut vg = base_vg.to_vec();
        let mut m = base_m;
        for &s2 in &l2s {
            if s2 == split_s2 {
                for &v in &g.l2_vtds[s2] {
                    vg[v] = m as i32;
                    m += 1;
                }
            } else {
                for &v in &g.l2_vtds[s2] {
                    vg[v] = m as i32;
                }
                m += 1;
            }
        }
        for &v in &free_vtds {
            vg[v] = m as i32;
            m += 1;
        }
        groupings.push(vg);
    }
    groupings
}

fn build_l1_groupings(g: &StateGraph, split_c: Option<usize>) -> Vec<Vec<i32>> {
    let Some(c) = split_c else {
        return vec![make_base_vg(g, None).0];
    };
    let (base_vg, base_m) = make_base_vg(g, Some(c));
    assign_split_c_groups(g, c, &base_vg, base_m)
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
    verbose: bool,
}

impl SharedProveState<'_> {
    fn try_update_incumbent(&self, assign: Vec<usize>, note: String) -> bool {
        if !self.g.is_feasible_plan(&assign) {
            return false;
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
        true
    }
}

fn make_init_solution(
    prob: &SubProblem,
    cur_ub: f64,
    lo_hint: i64,
    seed: u64,
) -> Option<CutSolution> {
    if cur_ub.is_finite() {
        Some(CutSolution {
            side: vec![0u8; prob.m],
            pop_a: lo_hint,
            cost: cur_ub,
            proven_optimal: false,
        })
    } else {
        solve_primal_2way(prob, 16, 2000, seed)
    }
}

fn certify_single_component_grouping(
    shared: &SharedProveState<'_>,
    label: &str,
    vg: &[i32],
    prob: &SubProblem,
    seed: u64,
) {
    let cur_ub = f64::from_bits(shared.best_cut_bits.load(AtomOrd::Relaxed));
    let init = make_init_solution(prob, cur_ub, shared.g.lo_pop, seed);
    let out = solve_dual_astar_ex(prob, init, shared.node_budget, true);
    if !out.proven_exhaustive {
        if shared.verbose {
            println!(
                "[Prover 2-Seat] Unproven ({label}): {}",
                out.unproven_reason.unwrap_or("unknown")
            );
        }
        shared.all_proven.store(false, AtomOrd::Relaxed);
    }
    if let Some(sol) = out.best
        && prob.is_feasible(&sol.side).is_some()
    {
        let assign: Vec<usize> = (0..shared.g.n)
            .map(|v| sol.side[vg[v] as usize] as usize)
            .collect();
        if !shared.try_update_incumbent(assign, format!("Exact 2-seat Dual-A* ({label})")) {
            shared.all_proven.store(false, AtomOrd::Relaxed);
        }
    }
}

struct IslandBridgeTopology {
    isl_adj_isl: Vec<Vec<usize>>,
    isl_adj_main: Vec<Vec<usize>>,
    any_nonzero_weight: bool,
}

fn build_island_topology(
    prob: &SubProblem,
    comp_id: &[usize],
    comps: &[Vec<usize>],
    main_cid: usize,
    islands: &[usize],
    old_to_main: &[i32],
) -> IslandBridgeTopology {
    let n_isl = islands.len();
    let mut cid_to_bi = vec![usize::MAX; comps.len()];
    for (bi, &cid) in islands.iter().enumerate() {
        cid_to_bi[cid] = bi;
    }

    let mut isl_adj_isl: Vec<Vec<usize>> = vec![Vec::new(); n_isl];
    let mut isl_adj_main: Vec<Vec<usize>> = vec![Vec::new(); n_isl];
    let mut any_nonzero_weight = false;

    for (bi, &cid) in islands.iter().enumerate() {
        for &u in &comps[cid] {
            for &(nb, w) in &prob.adj[u] {
                let nb_cid = comp_id[nb];
                if nb_cid == cid {
                    continue;
                }
                if w > 1e-9 {
                    any_nonzero_weight = true;
                }
                if nb_cid == main_cid {
                    let mi = old_to_main[nb] as usize;
                    isl_adj_main[bi].push(mi);
                } else {
                    let bj = cid_to_bi[nb_cid];
                    if bj != usize::MAX {
                        isl_adj_isl[bi].push(bj);
                    }
                }
            }
        }
        isl_adj_isl[bi].sort_unstable();
        isl_adj_isl[bi].dedup();
        isl_adj_main[bi].sort_unstable();
        isl_adj_main[bi].dedup();
    }

    IslandBridgeTopology {
        isl_adj_isl,
        isl_adj_main,
        any_nonzero_weight,
    }
}

/// Computes exact mainland bridge pins forced by an island assignment `mask`.
///
/// Returns `None` iff some island cluster is provably disconnected from the mainland
/// or forces contradictory pins on the same mainland supernode.
fn compute_island_bridge_pins(
    n_isl: usize,
    mask: usize,
    topo: &IslandBridgeTopology,
    mm: usize,
) -> Option<Vec<i8>> {
    let mut pinned = vec![-1i8; mm];
    let mut vis = vec![false; n_isl];
    let mut stk = Vec::with_capacity(n_isl);
    let mut main_nbs = Vec::new();

    for start in 0..n_isl {
        if vis[start] {
            continue;
        }
        let side = (mask >> start) & 1;
        vis[start] = true;
        stk.push(start);
        main_nbs.clear();

        while let Some(bi) = stk.pop() {
            main_nbs.extend_from_slice(&topo.isl_adj_main[bi]);
            for &bj in &topo.isl_adj_isl[bi] {
                if !vis[bj] && ((mask >> bj) & 1) == side {
                    vis[bj] = true;
                    stk.push(bj);
                }
            }
        }

        main_nbs.sort_unstable();
        main_nbs.dedup();
        if main_nbs.is_empty() {
            return None;
        }
        if main_nbs.len() == 1 {
            let u = main_nbs[0];
            let req = side as i8;
            if pinned[u] != -1 && pinned[u] != req {
                return None;
            }
            pinned[u] = req;
        }
    }
    Some(pinned)
}

struct IslandBranchCtx<'a> {
    shared: &'a SharedProveState<'a>,
    label: &'a str,
    vg: &'a [i32],
    comp_id: &'a [usize],
    main_cid: usize,
    old_to_main: &'a [i32],
    cid_to_bi: &'a [usize],
    islands: &'a [usize],
    island_pops: &'a [i64],
    island_pins: &'a [i8],
    base_main_pins: &'a [i8],
    sum_isl: i64,
    main_pop: i64,
    topo: &'a IslandBridgeTopology,
    seed_base: u64,
}

fn solve_island_mask(ctx: &IslandBranchCtx<'_>, m_prob: &mut SubProblem, mask: usize) {
    let g = ctx.shared.g;
    let mut isl_pop_a = 0i64;
    for (bi, &ip) in ctx.island_pops.iter().enumerate() {
        let side = ((mask >> bi) & 1) as i8;
        if ctx.island_pins[bi] != -1 && ctx.island_pins[bi] != side {
            return;
        }
        if side == 0 {
            isl_pop_a += ip;
        }
    }
    let isl_pop_b = ctx.sum_isl - isl_pop_a;
    let m_lo = (g.lo_pop - isl_pop_a)
        .max(ctx.main_pop - (g.hi_pop - isl_pop_b))
        .max(0);
    let m_hi = (g.hi_pop - isl_pop_a)
        .min(ctx.main_pop - (g.lo_pop - isl_pop_b))
        .min(ctx.main_pop);
    if m_lo > m_hi {
        return;
    }
    let Some(mut pinned) = compute_island_bridge_pins(ctx.islands.len(), mask, ctx.topo, m_prob.m)
    else {
        return;
    };
    for (u, &bp) in ctx.base_main_pins.iter().enumerate() {
        if bp != -1 {
            if pinned[u] != -1 && pinned[u] != bp {
                return;
            }
            pinned[u] = bp;
        }
    }

    m_prob.lo_a = m_lo;
    m_prob.hi_a = m_hi;
    m_prob.pinned = pinned;

    let cur_ub = f64::from_bits(ctx.shared.best_cut_bits.load(AtomOrd::Relaxed));
    let init = make_init_solution(m_prob, cur_ub, m_lo, ctx.seed_base ^ (mask as u64));
    let out = solve_dual_astar_ex(m_prob, init, ctx.shared.node_budget, true);
    if !out.proven_exhaustive {
        if ctx.shared.verbose {
            println!(
                "[Prover 2-Seat] Unproven ({} island mask {mask}): {}",
                ctx.label,
                out.unproven_reason.unwrap_or("unknown")
            );
        }
        ctx.shared.all_proven.store(false, AtomOrd::Relaxed);
    }
    if let Some(sol) = out.best
        && m_prob.is_feasible(&sol.side).is_some()
    {
        let mut assign = vec![0usize; g.n];
        let mut valid_map = true;
        for v in 0..g.n {
            let gu = ctx.vg[v] as usize;
            let cid = ctx.comp_id[gu];
            if cid == ctx.main_cid {
                assign[v] = sol.side[ctx.old_to_main[gu] as usize] as usize;
            } else {
                let bi = ctx.cid_to_bi[cid];
                if bi == usize::MAX {
                    valid_map = false;
                    break;
                }
                assign[v] = (mask >> bi) & 1;
            }
        }
        if !valid_map
            || !ctx.shared.try_update_incumbent(
                assign,
                format!("Exact 2-seat Dual-A* + island branch ({})", ctx.label),
            )
        {
            if ctx.shared.verbose {
                println!(
                    "[Prover 2-Seat] Unproven ({} island mask {mask}): incumbent_feasibility_failed",
                    ctx.label
                );
            }
            ctx.shared.all_proven.store(false, AtomOrd::Relaxed);
        }
    }
}

fn certify_island_grouping(
    shared: &SharedProveState<'_>,
    label: &str,
    vg: &[i32],
    prob: &SubProblem,
    comp_id: &[usize],
    comps: &[Vec<usize>],
    seed_base: u64,
) {
    let g = shared.g;
    let Some(main_cid) = (0..comps.len()).max_by_key(|&ci| {
        let p: i64 = comps[ci].iter().map(|&u| prob.pop[u]).sum();
        (p, comps[ci].len())
    }) else {
        shared.all_proven.store(false, AtomOrd::Relaxed);
        return;
    };

    let islands: Vec<usize> = (0..comps.len()).filter(|&ci| ci != main_cid).collect();
    if islands.len() > 8 {
        if shared.verbose {
            println!(
                "[Prover 2-Seat] Unproven ({label}): too_many_islands={}",
                islands.len()
            );
        }
        shared.all_proven.store(false, AtomOrd::Relaxed);
        return;
    }
    // Multi-supernode islands could be split internally; whole-island branching cannot prove optimality.
    if islands.iter().any(|&ci| comps[ci].len() > 1) {
        if shared.verbose {
            println!("[Prover 2-Seat] Unproven ({label}): multi_node_island");
        }
        shared.all_proven.store(false, AtomOrd::Relaxed);
    }

    let island_pops: Vec<i64> = islands
        .iter()
        .map(|&ci| comps[ci].iter().map(|&u| prob.pop[u]).sum::<i64>())
        .collect();
    let mut island_pins = vec![-1i8; islands.len()];
    for (bi, &cid) in islands.iter().enumerate() {
        let mut p = -1i8;
        for &u in &comps[cid] {
            let pu = prob.pinned[u];
            if pu != -1 {
                if p != -1 && p != pu {
                    return;
                }
                p = pu;
            }
        }
        island_pins[bi] = p;
    }

    let sum_isl: i64 = island_pops.iter().sum();
    if sum_isl >= g.lo_pop {
        if shared.verbose {
            println!("[Prover 2-Seat] Unproven ({label}): sum_isl_exceeds_lo");
        }
        shared.all_proven.store(false, AtomOrd::Relaxed);
        return;
    }

    let main_nodes = &comps[main_cid];
    let mm = main_nodes.len();
    let main_pop = g.total_pop - sum_isl;
    let mut old_to_main = vec![-1i32; prob.m];
    let mut base_main_pins = vec![-1i8; mm];
    for (mi, &u) in main_nodes.iter().enumerate() {
        old_to_main[u] = mi as i32;
        base_main_pins[mi] = prob.pinned[u];
    }
    let mut vg_main = vec![-1i32; g.n];
    for v in 0..g.n {
        let gu = vg[v];
        if gu >= 0 {
            vg_main[v] = old_to_main[gu as usize];
        }
    }

    let topo = build_island_topology(prob, comp_id, comps, main_cid, &islands, &old_to_main);
    if topo.any_nonzero_weight {
        if shared.verbose {
            println!("[Prover 2-Seat] Unproven ({label}): nonzero_island_bridge_weight");
        }
        shared.all_proven.store(false, AtomOrd::Relaxed);
    }

    // Hoist planar dual graph construction out of the island mask loop.
    let mut m_prob = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: &vg_main,
            m: mm,
            lo_a: 0,
            hi_a: main_pop,
            pinned: base_main_pins.clone(),
            require_touch_a: false,
            require_touch_b: false,
        },
    );

    let mut cid_to_bi = vec![usize::MAX; comps.len()];
    for (bi, &cid) in islands.iter().enumerate() {
        cid_to_bi[cid] = bi;
    }

    let ctx = IslandBranchCtx {
        shared,
        label,
        vg,
        comp_id,
        main_cid,
        old_to_main: &old_to_main,
        cid_to_bi: &cid_to_bi,
        islands: &islands,
        island_pops: &island_pops,
        island_pins: &island_pins,
        base_main_pins: &base_main_pins,
        sum_isl,
        main_pop,
        topo: &topo,
        seed_base,
    };

    // Symmetry halving applies only when no node is pre-pinned and lo + hi == total_pop.
    let any_pinned = prob.pinned.iter().any(|&p| p != -1);
    let symmetric = !any_pinned && g.lo_pop + g.hi_pop == g.total_pop && !islands.is_empty();
    let n_masks = if symmetric {
        1usize << (islands.len() - 1)
    } else {
        1usize << islands.len()
    };

    for mask in 0..n_masks {
        solve_island_mask(&ctx, &mut m_prob, mask);
    }
}

fn certify_grouping_with_pins(
    shared: &SharedProveState<'_>,
    label: &str,
    vg: &[i32],
    pinned: Vec<i8>,
    seed: u64,
) {
    let g = shared.g;
    let m = (*vg.iter().max().unwrap_or(&-1) + 1) as usize;
    if m < 2 || pinned.len() != m {
        shared.all_proven.store(false, AtomOrd::Relaxed);
        return;
    }
    let prob = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: vg,
            m,
            lo_a: g.lo_pop,
            hi_a: g.hi_pop,
            pinned,
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let (comp_id, comps) = find_dual_components(m, &prob.dual_edges);
    if comps.len() == 1 {
        certify_single_component_grouping(shared, label, vg, &prob, seed);
    } else {
        certify_island_grouping(shared, label, vg, &prob, &comp_id, &comps, seed);
    }
}

fn build_dual_macro_adj_u64(g: &StateGraph) -> Vec<u64> {
    let mut adj = vec![0u64; g.n_macro];
    for de in &g.dual_edges {
        if de.lf >= 0 && de.rf >= 0 {
            let mu = g.macro_of_vtd[de.lf as usize];
            let mv = g.macro_of_vtd[de.rf as usize];
            if mu != mv && mu < 64 && mv < 64 {
                adj[mu] |= 1u64 << mv;
                adj[mv] |= 1u64 << mu;
            }
        }
    }
    adj
}

#[inline]
const fn is_mask_connected_u64(adj: &[u64], mask: u64, seed_node: usize) -> bool {
    let mut vis = 1u64 << seed_node;
    let mut front = vis;
    while front != 0 {
        let mut next = 0u64;
        let mut f = front;
        while f != 0 {
            let u = f.trailing_zeros() as usize;
            f &= f - 1;
            next |= adj[u] & mask & !vis;
        }
        vis |= next;
        front = next;
    }
    vis == mask
}

struct MacroSplitBnb<'a> {
    split_c: usize,
    order: Vec<usize>,
    m_pop: &'a [i64],
    rem_pop_suf: Vec<i64>,
    prev_nbs: Vec<Vec<(usize, f64)>>,
    madj_bits: Vec<u64>,
    all_other_mask: u64,
    lo_w: i64,
    hi_w: i64,
    best_cut_bits: &'a AtomicU64,
    max_nodes: usize,
    nodes_vis: usize,
    aborted: bool,
    side: Vec<u8>,
    sols: Vec<(f64, u64)>,
}

impl MacroSplitBnb<'_> {
    fn dfs(&mut self, i: usize, pa: i64, pb: i64, cut: f64, a_mask: u64) {
        if self.aborted {
            return;
        }
        self.nodes_vis += 1;
        if self.nodes_vis > self.max_nodes {
            self.aborted = true;
            return;
        }
        let ub = f64::from_bits(self.best_cut_bits.load(AtomOrd::Relaxed));
        if cut >= ub - 1e-6 {
            return;
        }
        let rem = self.rem_pop_suf[i];
        if pa > self.hi_w || pb > self.hi_w || pa + rem < self.lo_w || pb + rem < self.lo_w {
            return;
        }
        if i == self.order.len() {
            let c_bit = 1u64 << self.split_c;
            let b_mask = self.all_other_mask & !a_mask;
            if is_mask_connected_u64(&self.madj_bits, a_mask | c_bit, self.split_c)
                && is_mask_connected_u64(&self.madj_bits, b_mask | c_bit, self.split_c)
            {
                self.sols.push((cut, a_mask));
            }
            return;
        }

        let u = self.order[i];
        let p = self.m_pop[u];
        let bit = 1u64 << u;

        // Symmetry break: `eff_lo + eff_hi == total_pop`, so fixing `order[0]` to Side A is exact.
        let mut dc0 = 0.0;
        let mut dc1 = 0.0;
        for &(j, w) in &self.prev_nbs[i] {
            if self.side[j] == 0 {
                dc1 += w;
            } else {
                dc0 += w;
            }
        }
        if i == 0 {
            self.side[0] = 0;
            self.dfs(1, pa + p, pb, cut + dc0, a_mask | bit);
            return;
        }
        // Explore lower incremental-cut branch first to find strong incumbents earliest.
        if dc0 <= dc1 {
            self.side[i] = 0;
            self.dfs(i + 1, pa + p, pb, cut + dc0, a_mask | bit);
            self.side[i] = 1;
            self.dfs(i + 1, pa, pb + p, cut + dc1, a_mask);
        } else {
            self.side[i] = 1;
            self.dfs(i + 1, pa, pb + p, cut + dc1, a_mask);
            self.side[i] = 0;
            self.dfs(i + 1, pa + p, pb, cut + dc0, a_mask | bit);
        }
    }
}

/// Enumerates all valid macro assignments `(A_whole, B_whole)` of `G_macro \ {split_c}` whose
/// inter-county cut outside `split_c` is strictly below `best_cut_bits`, returning `None` if
/// `n_macro > 64` or the branch-and-bound budget is exceeded.
fn enumerate_split_l1_macro_partitions(
    g: &StateGraph,
    split_c: usize,
    best_cut_bits: &AtomicU64,
    max_nodes: usize,
) -> Option<Vec<(f64, u64)>> {
    let nm = g.n_macro;
    if !(2..=64).contains(&nm) {
        return None;
    }
    let ub = f64::from_bits(best_cut_bits.load(AtomOrd::Relaxed));
    if !ub.is_finite() {
        return None;
    }

    // BFS ordering outward from `split_c` (heaviest border edges first) tightens cut pruning early.
    let mut order = Vec::with_capacity(nm - 1);
    let mut seen = vec![false; nm];
    let mut q = std::collections::VecDeque::with_capacity(nm);
    seen[split_c] = true;
    q.push_back(split_c);
    while let Some(u) = q.pop_front() {
        let mut nbs = g.macro_adj[u].clone();
        nbs.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (nb, _) in nbs {
            if !seen[nb] {
                seen[nb] = true;
                order.push(nb);
                q.push_back(nb);
            }
        }
    }
    for (u, &was_seen) in seen.iter().enumerate() {
        if !was_seen {
            order.push(u);
        }
    }

    let len = order.len();
    let mut pos = vec![usize::MAX; nm];
    for (i, &u) in order.iter().enumerate() {
        pos[u] = i;
    }
    let mut rem_pop_suf = vec![0i64; len + 1];
    for i in (0..len).rev() {
        rem_pop_suf[i] = rem_pop_suf[i + 1] + g.macro_pop[order[i]];
    }
    let mut prev_nbs = vec![Vec::new(); len];
    let mut madj_bits = vec![0u64; nm];
    for u in 0..nm {
        for &(nb, w) in &g.macro_adj[u] {
            madj_bits[u] |= 1u64 << nb;
            if u != split_c && nb != split_c && pos[nb] < pos[u] {
                prev_nbs[pos[u]].push((pos[nb], w));
            }
        }
    }

    // Effective symmetric population bounds: `eff_lo + eff_hi == g.total_pop` holds unconditionally.
    let eff_lo = g.lo_pop.max(g.total_pop - g.hi_pop);
    let eff_hi = g.hi_pop.min(g.total_pop - g.lo_pop);
    let lo_w = eff_lo - g.macro_pop[split_c];
    let all_other_mask = ((1u128 << nm) - 1) as u64 & !(1u64 << split_c);

    let mut bnb = MacroSplitBnb {
        split_c,
        order,
        m_pop: &g.macro_pop,
        rem_pop_suf,
        prev_nbs,
        madj_bits,
        all_other_mask,
        lo_w,
        hi_w: eff_hi,
        best_cut_bits,
        max_nodes,
        nodes_vis: 0,
        aborted: false,
        side: vec![0u8; len],
        sols: Vec::new(),
    };
    bnb.dfs(0, 0, 0, 0.0, 0);
    if bnb.aborted {
        return None;
    }
    bnb.sols.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(bnb.sols)
}

fn make_contracted_macro_vg(
    g: &StateGraph,
    split_c: usize,
    a_mask: u64,
    dual_madj: &[u64],
) -> (Vec<i32>, Vec<i8>) {
    let all_other = ((1u128 << g.n_macro) - 1) as u64 & !(1u64 << split_c);
    let side_masks = [a_mask, all_other & !a_mask];
    let mut base_vg = vec![-1i32; g.n];
    let mut base_pins: Vec<i8> = Vec::new();

    for (s, &smask) in side_masks.iter().enumerate() {
        let mut rem = smask;
        while rem != 0 {
            let start = rem.trailing_zeros() as usize;
            let mut comp = 1u64 << start;
            let mut front = comp;
            while front != 0 {
                let mut next = 0u64;
                let mut f = front;
                while f != 0 {
                    let u = f.trailing_zeros() as usize;
                    f &= f - 1;
                    next |= dual_madj[u] & rem & !comp;
                }
                comp |= next;
                front = next;
            }
            rem &= !comp;

            let gid = base_pins.len() as i32;
            let mut has_any_vtd = false;
            let mut c = comp;
            while c != 0 {
                let mu = c.trailing_zeros() as usize;
                c &= c - 1;
                for &v in &g.macro_vtds[mu] {
                    base_vg[v] = gid;
                    has_any_vtd = true;
                }
            }
            if has_any_vtd {
                base_pins.push(s as i8);
            }
        }
    }
    (base_vg, base_pins)
}

fn try_certify_split_macro_first(
    shared: &SharedProveState<'_>,
    split_c: usize,
    label: &str,
    seed_base: u64,
    dual_madj: &[u64],
) -> bool {
    const MACRO_BNB_MAX_NODES: usize = 2_000_000;
    let g = shared.g;
    let Some(sols) =
        enumerate_split_l1_macro_partitions(g, split_c, shared.best_cut_bits, MACRO_BNB_MAX_NODES)
    else {
        return false;
    };
    for (si, (cut_outside, a_mask)) in sols.into_iter().enumerate() {
        let cur_ub = f64::from_bits(shared.best_cut_bits.load(AtomOrd::Relaxed));
        if cut_outside >= cur_ub - 1e-6 {
            break;
        }
        let (base_vg, base_pins) = make_contracted_macro_vg(g, split_c, a_mask, dual_madj);
        let base_m = base_pins.len();
        for (gi, vg) in assign_split_c_groups(g, split_c, &base_vg, base_m)
            .into_iter()
            .enumerate()
        {
            let m = (*vg.iter().max().unwrap_or(&-1) + 1) as usize;
            let mut pinned = base_pins.clone();
            pinned.resize(m, -1i8);
            let seed =
                seed_base ^ ((si as u64).wrapping_mul(1_009)) ^ ((gi as u64).wrapping_mul(131));
            certify_grouping_with_pins(shared, label, &vg, pinned, seed);
        }
    }
    true
}

fn certify_task(shared: &SharedProveState<'_>, split_c: Option<usize>, dual_madj: &[u64]) {
    let g = shared.g;
    let label = split_c.map_or_else(|| "0-split".to_string(), |c| format!("split L1 #{c}"));
    let seed_base = 0x2a ^ (split_c.unwrap_or(0) as u64).wrapping_mul(997);

    if let Some(c) = split_c
        && !dual_madj.is_empty()
        && try_certify_split_macro_first(shared, c, &label, seed_base, dual_madj)
    {
        return;
    }

    for (gi, vg) in build_l1_groupings(g, split_c).into_iter().enumerate() {
        let m = (*vg.iter().max().unwrap_or(&-1) + 1) as usize;
        let seed = seed_base ^ ((gi as u64).wrapping_mul(131));
        certify_grouping_with_pins(shared, &label, &vg, vec![-1i8; m], seed);
    }
}

/// Exact global optimality prover for 2-seat states with explicit Dual-A* node budget.
///
/// Exhaustively certifies all legal 0-split and 1-split bipartitions (including Rule 5 MCD
/// preservation and interior donut-hole districts) in parallel via dynamic work-stealing.
#[must_use]
pub fn prove_2seat_exact_with_budget(
    g: &StateGraph,
    init_plan: Option<FullPlan>,
    node_budget: usize,
    threads: usize,
    verbose: bool,
) -> (Option<FullPlan>, bool) {
    if g.seats != 2
        || g.req_whole_seats.iter().any(|&m| m >= 1)
        || g.pop_exempt_whole_l1.iter().any(|&b| b)
    {
        return (init_plan, false);
    }
    let t0 = Instant::now();

    // Never seed the pruning upper bound from an infeasible warm start.
    let valid_init = init_plan.filter(|p| g.is_feasible_plan(&p.assign));
    let init_cut = valid_init.as_ref().map_or(f64::INFINITY, |p| p.cut_m);
    let best_cut_bits = AtomicU64::new(init_cut.to_bits());
    let all_proven = AtomicBool::new(true);
    let best_plan: Mutex<Option<FullPlan>> = Mutex::new(valid_init);

    let mut split_order: Vec<usize> = (0..g.n_l1)
        .filter(|&c| g.macro_vtds[c].len() >= 2 && !g.macro_is_water[c])
        .collect();
    split_order.sort_by_key(|&c| Reverse(g.macro_pop[c]));

    // Always include 0-split (`None`) alongside every splittable L1 unit so 0-split global
    // optima are certified even when macro-first decomposition restricts 1-split tasks to active splits.
    let mut tasks: Vec<Option<usize>> = Vec::with_capacity(split_order.len() + 1);
    tasks.push(None);
    tasks.extend(split_order.into_iter().map(Some));

    let dual_madj = if g.n_macro <= 64 {
        build_dual_macro_adj_u64(g)
    } else {
        Vec::new()
    };

    let n_threads = threads.max(1).min(tasks.len());
    let next_idx = AtomicUsize::new(0);
    let shared = SharedProveState {
        g,
        best_cut_bits: &best_cut_bits,
        all_proven: &all_proven,
        best_plan: &best_plan,
        node_budget,
        verbose,
    };

    std::thread::scope(|s| {
        let tasks_ref = &tasks;
        let next_ref = &next_idx;
        let shared_ref = &shared;
        let dual_madj_ref = &dual_madj;
        for _ in 0..n_threads {
            s.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, AtomOrd::Relaxed);
                    if idx >= tasks_ref.len() {
                        break;
                    }
                    certify_task(shared_ref, tasks_ref[idx], dual_madj_ref);
                }
            });
        }
    });

    let mut final_plan = best_plan
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    let proven = all_proven.load(AtomOrd::Relaxed) && final_plan.is_some();
    if let Some(ref mut p) = final_plan {
        if proven {
            p.proven_optimal = true;
            p.note = format!(
                "PROVABLY 0.00% OPTIMAL (Dual-A* across all {} L1 units)",
                g.n_l1
            );
        }
        if verbose {
            println!(
                "[Prover 2-Seat] Done in {:.2}s | total={:.4} mi | cut={:.4} mi | splits={} | proven_optimal={proven}",
                t0.elapsed().as_secs_f64(),
                p.total_perim_m / METERS_PER_MILE,
                p.cut_m / METERS_PER_MILE,
                p.l1_splits,
            );
        }
    }
    (final_plan, proven)
}

/// Exact global optimality prover for 2-seat states (e.g., RI, ID, ME, MT, NH, WV).
///
/// Evaluates every candidate split Level-1 unit in parallel using sound donut-hole-aware
/// planar Dual-A* pruned by a shared atomic upper bound. Returns `(best_plan, proven_optimal)`.
#[must_use]
pub fn prove_2seat_exact(
    g: &StateGraph,
    init_plan: Option<FullPlan>,
    threads: usize,
    verbose: bool,
) -> (Option<FullPlan>, bool) {
    prove_2seat_exact_with_budget(g, init_plan, 3_000_000, threads, verbose)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Result;
    use crate::graph::{DualEdge, PrimalEdge, RawGraphData};

    /// Builds a `3 cols x 2 rows` grid (6 VTDs: `y*3 + x`) with exact planar dual plus optional island VTD 6.
    #[expect(
        clippy::too_many_lines,
        reason = "Explicit planar dual grid test fixture"
    )]
    fn build_3x2_grid_with_optional_island(
        pops: [i64; 6],
        l1: [i32; 6],
        l2: [i32; 6],
        l2_parent_l1: Vec<usize>,
        island: Option<(i64, usize)>,
    ) -> Result<StateGraph> {
        let has_isl = island.is_some();
        let n = if has_isl { 7 } else { 6 };
        let n_l1 = (l1.iter().copied().max().unwrap_or(0) as usize) + 1 + usize::from(has_isl);
        let n_l2 = l2_parent_l1.len();

        let mut pop = pops.to_vec();
        let mut l1_v = l1.to_vec();
        let mut l2_v = l2.to_vec();
        let is_water = vec![false; n];
        let mut cx = vec![0.5, 1.5, 2.5, 0.5, 1.5, 2.5];
        let mut cy = vec![0.5, 0.5, 0.5, 1.5, 1.5, 1.5];
        let mut ext_w = vec![2.0, 1.0, 2.0, 2.0, 1.0, 2.0];

        let mut edges = Vec::new();
        // 4 cols x 3 rows of dual vertices: dv(x, y) = y * 4 + x
        let mut dual_xy = Vec::new();
        for y in 0..=2 {
            for x in 0..=3 {
                dual_xy.push((f64::from(x), f64::from(y)));
            }
        }
        let dv = |x: usize, y: usize| y * 4 + x;
        let mut dual_edges = Vec::new();

        // Horizontal dual edges (y = 0, 1, 2; x = 0..3)
        for y in 0..=2 {
            for x in 0..3 {
                let lf = if y < 2 { (y * 3 + x) as i32 } else { -1 };
                let rf = if y > 0 { ((y - 1) * 3 + x) as i32 } else { -1 };
                dual_edges.push(DualEdge {
                    dv1: dv(x, y),
                    dv2: dv(x + 1, y),
                    lf,
                    rf,
                    w: 1.0,
                });
                if lf >= 0 && rf >= 0 {
                    edges.push((rf as usize, lf as usize, 1.0));
                }
            }
        }
        // Vertical dual edges (x = 0, 1, 2, 3; y = 0..2)
        for x in 0..=3 {
            for y in 0..2 {
                let lf = if x > 0 { (y * 3 + (x - 1)) as i32 } else { -1 };
                let rf = if x < 3 { (y * 3 + x) as i32 } else { -1 };
                dual_edges.push(DualEdge {
                    dv1: dv(x, y),
                    dv2: dv(x, y + 1),
                    lf,
                    rf,
                    w: 1.0,
                });
                if lf >= 0 && rf >= 0 {
                    edges.push((lf as usize, rf as usize, 1.0));
                }
            }
        }

        if let Some((ipop, bridge_to)) = island {
            pop.push(ipop);
            l1_v.push((n_l1 - 1) as i32);
            l2_v.push(-1);
            cx.push(5.5);
            cy.push(0.5);
            ext_w.push(4.0);
            edges.push((bridge_to, 6, 0.0));
            let base = dual_xy.len();
            dual_xy.extend_from_slice(&[(5.0, 0.0), (6.0, 0.0), (6.0, 1.0), (5.0, 1.0)]);
            dual_edges.extend_from_slice(&[
                DualEdge {
                    dv1: base,
                    dv2: base + 1,
                    lf: 6,
                    rf: -1,
                    w: 1.0,
                },
                DualEdge {
                    dv1: base + 1,
                    dv2: base + 2,
                    lf: 6,
                    rf: -1,
                    w: 1.0,
                },
                DualEdge {
                    dv1: base + 2,
                    dv2: base + 3,
                    lf: 6,
                    rf: -1,
                    w: 1.0,
                },
                DualEdge {
                    dv1: base + 3,
                    dv2: base,
                    lf: 6,
                    rf: -1,
                    w: 1.0,
                },
            ]);
        }

        let total_pop: i64 = pop.iter().sum();
        let lo_pop = total_pop / 2;
        let hi_pop = total_pop - lo_pop;
        let mut adj = vec![Vec::new(); n];
        for &(u, v, w) in &edges {
            adj[u].push(PrimalEdge { to: v, w });
            adj[v].push(PrimalEdge { to: u, w });
        }
        let mut l1_l2s = vec![Vec::new(); n_l1];
        for (s2, &p1) in l2_parent_l1.iter().enumerate() {
            l1_l2s[p1].push(s2);
        }
        let state_ext_w = ext_w.iter().sum();
        StateGraph::from_raw(RawGraphData {
            n,
            n_l1,
            n_l2,
            seats: 2,
            lo_pop,
            hi_pop,
            total_pop,
            pop,
            l1: l1_v,
            l2: l2_v,
            is_water,
            cx,
            cy,
            ext_w,
            state_ext_w,
            l2_parent_l1,
            pop_exempt_whole_l1: vec![false; n_l1],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: dual_xy.len(),
            dual_xy,
            dual_edges,
            has_interior_holes: false,
            l1_l2s,
        })
    }

    #[test]
    fn prover_explores_1_l2_split_and_never_swallows_budget_exhaustion() -> Result<()> {
        // 3 vertical column counties: Col 0 = {0,3} (pop 600), Col 1 = {1,4} (pop 800, 1 MCD of 2 VTDs),
        // Col 2 = {2,5} (pop 600). Total = 2000, lo=hi=1000, req_whole_seats = [0, 0, 0].
        // Unique balanced 1-split splits County 1's 2-VTD MCD: {0,3,1} (1000) vs {4,2,5} (1000), cut = 3.0.
        let g = build_3x2_grid_with_optional_island(
            [300, 400, 300, 300, 400, 300],
            [0, 1, 2, 0, 1, 2],
            [0, 1, 2, 0, 1, 2],
            vec![0, 1, 2],
            None,
        )?;
        let grps = build_l1_groupings(&g, Some(1));
        assert_eq!(grps.len(), 1);
        assert_ne!(grps[0][1], grps[0][4]);

        let (plan, proven) = prove_2seat_exact(&g, None, 1, false);
        assert!(proven);
        let Some(p) = plan else {
            return Err(crate::error::SolverError::NoFeasiblePlan(
                "expected feasible plan".into(),
            ));
        };
        assert!(g.is_feasible_plan(&p.assign));
        assert_eq!(p.l1_splits, 1);
        assert!((p.cut_m - 3.0).abs() < 1e-6);

        // Zero node budget must NEVER falsely certify proven_optimal.
        let (_, proven_zero) = prove_2seat_exact_with_budget(&g, Some(p), 0, 1, false);
        assert!(!proven_zero);
        Ok(())
    }

    #[test]
    fn island_bridge_pinning_certifies_exact_optimum() -> Result<()> {
        // Col 0 = {0(300), 3(300)} (600), Col 1 = {1(300), 4(400)} (700), Col 2 = {2(300), 5(300)} (600),
        // Island 6 (pop 100) bridged ONLY to VTD 1 (in County 1). Total = 2000, lo=hi=1000.
        // Optimal 1-split puts {0,3,1,6} (1000) vs {4,2,5} (1000), cut = 3.0, with assign[6] == assign[1].
        let g = build_3x2_grid_with_optional_island(
            [300, 300, 300, 300, 400, 300],
            [0, 1, 2, 0, 1, 2],
            [-1; 6],
            Vec::new(),
            Some((100, 1)),
        )?;
        let (plan, proven) = prove_2seat_exact(&g, None, 1, false);
        assert!(proven);
        let Some(p) = plan else {
            return Err(crate::error::SolverError::NoFeasiblePlan(
                "expected feasible plan".into(),
            ));
        };
        assert!(g.is_feasible_plan(&p.assign));
        assert_eq!(p.assign[6], p.assign[1]);
        assert!((p.cut_m - 3.0).abs() < 1e-6);
        Ok(())
    }
}
