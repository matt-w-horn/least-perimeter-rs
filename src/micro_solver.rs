//! Micro-level Rule 5 county carving, memoization cache, and 2-district LNS polishing.
//!
//! Carves split Level-1 counties/towns at the VTD level while preserving Rule 5 sub-units
//! and indivisible enclaves, then polishes complete plans via four complementary Large
//! Neighborhood Search (Shaw, 1998) and exact 2-opt `ReCom` (`DeFord`, Duchin & Solomon, 2021)
//! passes backed by planar Dual-A*.

use crate::dual_cut::{
    build_subproblem_from_vtd_groups, polish_seam_corridor_dual_astar, solve_dual_astar,
    solve_multilevel_2way, solve_primal_2way, CutSolution, Rng, SubProblem, SubProblemSpec,
};
use crate::graph::StateGraph;
use crate::rule3::{repartition_3seat_subgraph, DistrictPool};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// Result of carving a single split Level-1 unit into two contiguous pieces (Side A / Side B).
#[derive(Clone, Debug)]
pub struct CountyCarveResult {
    /// Assignment of each VTD inside the carved county to `0` (Side A) or `1` (Side B).
    pub vtd_side: Vec<(usize, u8)>,
    /// Population assigned to Side A.
    pub pop_a: i64,
    /// Exact cut cost in meters (internal edges plus borders with external A / B).
    pub cost: f64,
    /// Number of contiguous Level-2 sub-units split (`0` or `1`).
    pub contig_l2_splits: usize,
}

/// Request parameters for a 2-way Rule 5 county carve via [`carve_county_2way`].
#[derive(Clone, Copy, Debug)]
pub struct Carve2WayRequest<'a> {
    /// Level-1 macro unit index to carve.
    pub county: usize,
    /// External VTDs belonging to District A.
    pub ext_a_vtds: &'a HashSet<usize>,
    /// External VTDs belonging to District B.
    pub ext_b_vtds: &'a HashSet<usize>,
    /// Lower population bound for Side A's share of `county`.
    pub lo_a: i64,
    /// Upper population bound for Side A's share of `county`.
    pub hi_a: i64,
    /// Prefer 0 contiguous Level-2 splits whenever feasible (Rule 5 strict mode).
    pub strict_rule5_min_splits: bool,
    /// Dual-A* expansion budget (`0` disables Dual-A*).
    pub dual_budget: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

/// Specification of one district's boundary attachment and population bounds during k-way carving.
#[derive(Clone, Debug)]
pub struct KWayPart {
    /// District index.
    pub district: usize,
    /// External VTDs already assigned to `district`.
    pub ext_vtds: HashSet<usize>,
    /// Minimum population this district must draw from the split county.
    pub lo_pop: i64,
    /// Maximum population this district may draw from the split county.
    pub hi_pop: i64,
}

/// Thread-safe memoization cache for county carvings keyed by an FNV-1a boundary signature.
///
/// Eliminates redundant Dual-A* / SA calls when distinct macro skeletons carve the same
/// county against identical external borders and population bounds.
#[derive(Debug)]
pub struct CarveCache {
    map: Mutex<HashMap<u64, Option<CountyCarveResult>>>,
}

impl Default for CarveCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CarveCache {
    /// Creates an empty [`CarveCache`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::with_capacity(1024)),
        }
    }

    /// Computes a 64-bit FNV-1a signature invariant to distant districts outside the county's border.
    #[must_use]
    pub fn key_2way(g: &StateGraph, req: &Carve2WayRequest<'_>, eff_lo: i64, eff_hi: i64) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, x: u64| {
            *h ^= x;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(&mut h, req.county as u64);
        mix(&mut h, eff_lo as u64);
        mix(&mut h, eff_hi as u64);
        mix(&mut h, u64::from(req.strict_rule5_min_splits));
        for &v in &g.macro_vtds[req.county] {
            let mut ta = false;
            let mut tb = false;
            for e in &g.adj[v] {
                if req.ext_a_vtds.contains(&e.to) {
                    ta = true;
                }
                if req.ext_b_vtds.contains(&e.to) {
                    tb = true;
                }
            }
            if ta || tb {
                mix(
                    &mut h,
                    ((v as u64) << 2) | (u64::from(ta) << 1) | u64::from(tb),
                );
            }
        }
        h
    }

    /// Retrieves a cached carve result if present.
    #[must_use]
    pub fn get(&self, key: u64) -> Option<Option<CountyCarveResult>> {
        let guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        guard.get(&key).cloned()
    }

    /// Inserts a carve result up to the cache cap (`65,536` entries).
    pub fn insert(&self, key: u64, val: Option<CountyCarveResult>) {
        let mut guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() < 65_536 {
            guard.insert(key, val);
        }
    }
}

/// Connected-core Rule 5 atomic units and unincorporated free VTDs inside a county.
#[derive(Clone, Debug)]
pub struct Rule5Units {
    /// Atomic sub-unit VTD clusters (contiguous L2 units, indivisible enclaves, and major cores).
    pub atomic_units: Vec<Vec<usize>>,
    /// Parallel flags marking strictly indivisible enclaves (e.g., Virginia independent cities).
    pub atomic_indiv: Vec<bool>,
    /// Unincorporated VTDs (`l2 < 0`) and singleton detached municipal parcels.
    pub free_vtds: Vec<usize>,
}

/// Builds connected-core Rule 5 atomic units and free VTDs for `county`.
#[must_use]
pub fn build_county_rule5_units(g: &StateGraph, county: usize) -> Rule5Units {
    let mut atomic_units: Vec<Vec<usize>> = Vec::new();
    let mut atomic_indiv: Vec<bool> = Vec::new();
    let mut free_vtds: Vec<usize> = Vec::new();

    let mut covered_l2 = HashSet::new();
    for &v in &g.macro_vtds[county] {
        if g.l2[v] < 0 {
            free_vtds.push(v);
        } else {
            covered_l2.insert(g.l2[v] as usize);
        }
    }

    let mut l2_list: Vec<usize> = if county < g.n_l1 {
        g.l1_l2s[county].clone()
    } else {
        Vec::new()
    };
    if l2_list.is_empty() && !covered_l2.is_empty() {
        l2_list = covered_l2.into_iter().collect();
        l2_list.sort_unstable();
    }

    for s2 in l2_list {
        let vs = &g.l2_vtds[s2];
        if vs.is_empty() {
            continue;
        }
        let indiv = s2 < g.l2_indivisible.len() && g.l2_indivisible[s2];
        if g.l2_is_contig[s2] || indiv {
            atomic_units.push(vs.clone());
            atomic_indiv.push(indiv);
        } else {
            let vset: HashSet<usize> = vs.iter().copied().collect();
            let mut vis: HashSet<usize> = HashSet::with_capacity(vs.len());
            for &start in vs {
                if !vis.insert(start) {
                    continue;
                }
                let mut comp = Vec::new();
                let mut stack = vec![start];
                while let Some(u) = stack.pop() {
                    comp.push(u);
                    for e in &g.adj[u] {
                        if vset.contains(&e.to) && vis.insert(e.to) {
                            stack.push(e.to);
                        }
                    }
                }
                if comp.len() >= 2 {
                    atomic_units.push(comp);
                    atomic_indiv.push(false);
                } else {
                    free_vtds.extend(comp);
                }
            }
        }
    }
    Rule5Units {
        atomic_units,
        atomic_indiv,
        free_vtds,
    }
}

/// Precomputes calibrated internal split perimeter estimates in parallel for Macro SA.
///
/// Replaces coarse perimeter heuristics with real VTD/Rule-5 balanced cut lengths on the
/// 24 largest splittable Level-1 units.
#[must_use]
pub fn precompute_county_split_costs(g: &StateGraph, threads: usize, seed: u64) -> Vec<f64> {
    let mut est = vec![0.0f64; g.n_macro];
    for c in 0..g.n_macro {
        let mut perim = g.macro_ext_w[c];
        for &(_, w) in &g.macro_adj[c] {
            perim += w;
        }
        est[c] = (perim * 0.25).max(1000.0);
    }

    let mut cands: Vec<(usize, i64)> = (0..g.n_l1)
        .filter(|&c| !g.macro_is_water[c] && g.macro_vtds[c].len() >= 4 && g.macro_pop[c] >= 5_000)
        .map(|c| (c, g.macro_pop[c]))
        .collect();
    cands.sort_by_key(|&(_, p)| std::cmp::Reverse(p));
    cands.truncate(24);
    if cands.is_empty() {
        return est;
    }

    let n_threads = threads.max(1);
    let mut slot_results: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_threads];
    let empty_ext: HashSet<usize> = HashSet::new();

    std::thread::scope(|s| {
        for (tid, slot) in slot_results.iter_mut().enumerate() {
            let cands_ref = &cands;
            let empty_ref = &empty_ext;
            s.spawn(move || {
                for idx in (tid..cands_ref.len()).step_by(n_threads) {
                    let (c, cpop) = cands_ref[idx];
                    let req = Carve2WayRequest {
                        county: c,
                        ext_a_vtds: empty_ref,
                        ext_b_vtds: empty_ref,
                        lo_a: (cpop as f64 * 0.28) as i64,
                        hi_a: (cpop as f64 * 0.72) as i64,
                        strict_rule5_min_splits: true,
                        dual_budget: 40_000,
                        seed: seed ^ (c as u64 * 0x9e37_79b9),
                    };
                    if let Some(r) = carve_county_2way(g, &req, None) {
                        if r.cost > 100.0 {
                            slot.push((c, r.cost));
                        }
                    }
                }
            });
        }
    });

    for (c, cost) in slot_results.into_iter().flatten() {
        est[c] = cost;
    }
    est
}

fn find_external_components(g: &StateGraph, ext_set: &HashSet<usize>) -> Vec<HashSet<usize>> {
    let mut ext_sorted: Vec<usize> = ext_set.iter().copied().collect();
    ext_sorted.sort_unstable();
    let mut comps = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for s in ext_sorted {
        if !seen.insert(s) {
            continue;
        }
        let mut comp = HashSet::new();
        let mut stk = vec![s];
        comp.insert(s);
        while let Some(u) = stk.pop() {
            for e in &g.adj[u] {
                if ext_set.contains(&e.to) && seen.insert(e.to) {
                    comp.insert(e.to);
                    stk.push(e.to);
                }
            }
        }
        comps.push(comp);
    }
    comps
}

fn pin_unique_bridge_groups(
    g: &StateGraph,
    ext_comps: &[HashSet<usize>],
    vtd_group: &[i32],
    pinned: &mut [i8],
    side_pin: i8,
) {
    if ext_comps.len() < 2 {
        return;
    }
    for comp in ext_comps {
        let mut touching = HashSet::new();
        for &ev in comp {
            for e in &g.adj[ev] {
                let gi = vtd_group[e.to];
                if gi >= 0 {
                    touching.insert(gi as usize);
                }
            }
        }
        if touching.len() == 1 {
            if let Some(&u) = touching.iter().next() {
                if pinned[u] == -1 {
                    pinned[u] = side_pin;
                }
            }
        }
    }
}

fn auto_pin_detached_exclaves(prob: &mut SubProblem) {
    let m = prob.m;
    let mut comp_id = vec![usize::MAX; m];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for start in 0..m {
        if comp_id[start] != usize::MAX {
            continue;
        }
        let cid = comps.len();
        let mut comp = Vec::new();
        let mut stk = vec![start];
        comp_id[start] = cid;
        while let Some(u) = stk.pop() {
            comp.push(u);
            for &(nb, _) in &prob.adj[u] {
                if comp_id[nb] == usize::MAX {
                    comp_id[nb] = cid;
                    stk.push(nb);
                }
            }
        }
        comps.push(comp);
    }
    if comps.len() < 2 {
        return;
    }
    let Some(main_cid) =
        (0..comps.len()).max_by_key(|&ci| comps[ci].iter().map(|&u| prob.pop[u]).sum::<i64>())
    else {
        return;
    };
    for (ci, comp) in comps.iter().enumerate() {
        if ci == main_cid {
            continue;
        }
        let ta = comp.iter().any(|&u| prob.touches_a[u]);
        let tb = comp.iter().any(|&u| prob.touches_b[u]);
        let pin_val = if ta && !tb {
            0
        } else if tb && !ta {
            1
        } else {
            continue;
        };
        for &u in comp {
            if prob.pinned[u] == -1 {
                prob.pinned[u] = pin_val;
            }
        }
    }
}

struct GroupingSolveCtx<'a> {
    g: &'a StateGraph,
    ext_a_comps: &'a [HashSet<usize>],
    ext_b_comps: &'a [HashSet<usize>],
    has_ext_a: bool,
    has_ext_b: bool,
    eff_lo: i64,
    eff_hi: i64,
}

fn solve_county_grouping(
    ctx: &GroupingSolveCtx<'_>,
    vtd_group: &[i32],
    m: usize,
    restarts: usize,
    iters: usize,
    dbudget: usize,
    seed: u64,
) -> Option<CutSolution> {
    if m < 2 {
        return None;
    }
    let mut pinned = vec![-1i8; m];
    pin_unique_bridge_groups(ctx.g, ctx.ext_a_comps, vtd_group, &mut pinned, 0);
    pin_unique_bridge_groups(ctx.g, ctx.ext_b_comps, vtd_group, &mut pinned, 1);

    let mut prob = build_subproblem_from_vtd_groups(
        ctx.g,
        SubProblemSpec {
            vtd_group,
            m,
            lo_a: ctx.eff_lo,
            hi_a: ctx.eff_hi,
            pinned,
            require_touch_a: ctx.has_ext_a,
            require_touch_b: ctx.has_ext_b,
        },
    );
    auto_pin_detached_exclaves(&mut prob);

    let high_budget = dbudget >= 120_000;
    let eff_restarts = if m > 1200 {
        restarts.min(if high_budget { 8 } else { 3 })
    } else if m > 800 {
        restarts.min(if high_budget { 12 } else { 5 })
    } else if m > 350 {
        restarts.min(if high_budget { 16 } else { 9 })
    } else if m > 200 {
        restarts.min(if high_budget { 20 } else { 14 })
    } else {
        restarts
    };
    let eff_iters = if m > 1200 {
        if high_budget {
            5000
        } else {
            3500
        }
    } else if m > 800 {
        if high_budget {
            5500
        } else {
            4500
        }
    } else if m > 350 {
        if high_budget {
            6000
        } else {
            5000
        }
    } else {
        iters.min(if high_budget { 6500 } else { 5500 })
    };
    let da_cap = if ctx.g.seats >= 13 && !high_budget {
        180
    } else {
        350
    };
    solve_multilevel_2way(&prob, None, eff_restarts, eff_iters, dbudget, da_cap, seed)
}

/// Carves a single split Level-1 unit into two contiguous pieces strictly enforcing Rule 5
/// and indivisible enclaves, with optional [`CarveCache`] memoization.
#[must_use]
pub fn carve_county_2way(
    g: &StateGraph,
    req: &Carve2WayRequest<'_>,
    cache: Option<&CarveCache>,
) -> Option<CountyCarveResult> {
    if g.macro_vtds[req.county].len() < 2 {
        return None;
    }
    let c_pop = g.macro_pop[req.county];
    let eff_lo = req.lo_a.max(0);
    let eff_hi = req.hi_a.min(c_pop);
    if eff_lo > eff_hi {
        return None;
    }

    let ckey = if let Some(cc) = cache {
        let k = CarveCache::key_2way(g, req, eff_lo, eff_hi);
        if let Some(hit) = cc.get(k) {
            return hit;
        }
        Some(k)
    } else {
        None
    };

    let result = carve_county_2way_uncached(g, req, eff_lo, eff_hi);
    if let (Some(cc), Some(k)) = (cache, ckey) {
        cc.insert(k, result.clone());
    }
    result
}

fn carve_county_2way_uncached(
    g: &StateGraph,
    req: &Carve2WayRequest<'_>,
    eff_lo: i64,
    eff_hi: i64,
) -> Option<CountyCarveResult> {
    let c_vtds = &g.macro_vtds[req.county];
    let mut base_group = vec![-1i32; g.n];
    for &v in req.ext_a_vtds {
        base_group[v] = -2;
    }
    for &v in req.ext_b_vtds {
        base_group[v] = -3;
    }

    let r5 = build_county_rule5_units(g, req.county);
    let has_subunits = !r5.atomic_units.is_empty()
        && (r5.atomic_units.len() > 1
            || !r5.free_vtds.is_empty()
            || r5.atomic_indiv.iter().any(|&x| x));

    let ext_a_comps = if req.ext_a_vtds.is_empty() {
        Vec::new()
    } else {
        find_external_components(g, req.ext_a_vtds)
    };
    let ext_b_comps = if req.ext_b_vtds.is_empty() {
        Vec::new()
    } else {
        find_external_components(g, req.ext_b_vtds)
    };

    let ctx = GroupingSolveCtx {
        g,
        ext_a_comps: &ext_a_comps,
        ext_b_comps: &ext_b_comps,
        has_ext_a: !req.ext_a_vtds.is_empty(),
        has_ext_b: !req.ext_b_vtds.is_empty(),
        eff_lo,
        eff_hi,
    };

    if !has_subunits {
        let mut vg = base_group;
        for (i, &v) in c_vtds.iter().enumerate() {
            vg[v] = i as i32;
        }
        let iters = if c_vtds.len() <= 150 { 3000 } else { 5500 };
        let sol = solve_county_grouping(
            &ctx,
            &vg,
            c_vtds.len(),
            20,
            iters,
            req.dual_budget,
            req.seed,
        )?;
        let vtd_side = c_vtds
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, sol.side[i]))
            .collect();
        return Some(CountyCarveResult {
            vtd_side,
            pop_a: sol.pop_a,
            cost: sol.cost,
            contig_l2_splits: 0,
        });
    }

    let t_carve = Instant::now();
    let best_0 = try_zero_subunit_split(&ctx, c_vtds, &base_group, &r5, req);
    if req.strict_rule5_min_splits && best_0.is_some() {
        return best_0;
    }

    try_single_subunit_splits(&ctx, c_vtds, &base_group, &r5, req, best_0, t_carve)
}

fn try_zero_subunit_split(
    ctx: &GroupingSolveCtx<'_>,
    c_vtds: &[usize],
    base_group: &[i32],
    r5: &Rule5Units,
    req: &Carve2WayRequest<'_>,
) -> Option<CountyCarveResult> {
    let mut vg = base_group.to_vec();
    let mut m = 0usize;
    for unit in &r5.atomic_units {
        for &v in unit {
            vg[v] = m as i32;
        }
        m += 1;
    }
    for &v in &r5.free_vtds {
        vg[v] = m as i32;
        m += 1;
    }
    if m < 2 {
        return None;
    }
    let iters = if m <= 120 { 3000 } else { 5000 };
    let sol = solve_county_grouping(ctx, &vg, m, 24, iters, req.dual_budget, req.seed ^ 0x1111)?;
    let vtd_side = c_vtds
        .iter()
        .map(|&v| (v, sol.side[vg[v] as usize]))
        .collect();
    Some(CountyCarveResult {
        vtd_side,
        pop_a: sol.pop_a,
        cost: sol.cost,
        contig_l2_splits: 0,
    })
}

fn try_single_subunit_splits(
    ctx: &GroupingSolveCtx<'_>,
    c_vtds: &[usize],
    base_group: &[i32],
    r5: &Rule5Units,
    req: &Carve2WayRequest<'_>,
    mut best: Option<CountyCarveResult>,
    t_carve: Instant,
) -> Option<CountyCarveResult> {
    let g = ctx.g;
    let mut candidates: Vec<(usize, i64)> = r5
        .atomic_units
        .iter()
        .enumerate()
        .filter_map(|(ui, unit)| {
            if r5.atomic_indiv[ui] || unit.len() < 2 {
                return None;
            }
            let p: i64 = unit.iter().map(|&v| g.pop[v]).sum();
            (p >= 100).then_some((ui, p))
        })
        .collect();
    candidates.sort_by_key(|&(_, p)| std::cmp::Reverse(p));
    let high_budget = req.dual_budget >= 120_000;
    let cand_cap = if high_budget {
        20
    } else if g.seats >= 13 {
        if c_vtds.len() > 200 {
            6
        } else {
            10
        }
    } else {
        20
    };
    candidates.truncate(cand_cap);

    for (ci, &(split_ui, _)) in candidates.iter().enumerate() {
        if g.seats >= 13 && !high_budget {
            let el = t_carve.elapsed().as_secs_f64();
            if (best.is_some() && el >= 3.0) || el >= 7.5 {
                break;
            }
        }
        let mut vg = base_group.to_vec();
        let mut m = 0usize;
        for (ui, unit) in r5.atomic_units.iter().enumerate() {
            if ui == split_ui {
                for &v in unit {
                    vg[v] = m as i32;
                    m += 1;
                }
            } else {
                for &v in unit {
                    vg[v] = m as i32;
                }
                m += 1;
            }
        }
        for &v in &r5.free_vtds {
            vg[v] = m as i32;
            m += 1;
        }
        let restarts = if m <= 80 { 16 } else { 20 };
        let iters = if m <= 80 { 2500 } else { 4000 };
        let db = if m <= 140 {
            req.dual_budget / 2
        } else {
            req.dual_budget / 4
        };
        let sol_seed = req.seed ^ ((ci as u64 + 1) * 0x9e37_79b9);
        if let Some(sol) = solve_county_grouping(ctx, &vg, m, restarts, iters, db, sol_seed) {
            if best.as_ref().is_none_or(|b| sol.cost + 1e-6 < b.cost) {
                let vtd_side = c_vtds
                    .iter()
                    .map(|&v| (v, sol.side[vg[v] as usize]))
                    .collect();
                let mut seen0 = false;
                let mut seen1 = false;
                for &v in &r5.atomic_units[split_ui] {
                    if sol.side[vg[v] as usize] == 0 {
                        seen0 = true;
                    } else {
                        seen1 = true;
                    }
                }
                best = Some(CountyCarveResult {
                    vtd_side,
                    pop_a: sol.pop_a,
                    cost: sol.cost,
                    contig_l2_splits: usize::from(seen0 && seen1),
                });
            }
        }
    }
    best
}

fn eval_kway_county_cut(
    g: &StateGraph,
    county: usize,
    assigned: &[(usize, usize)],
    parts: &[KWayPart],
) -> f64 {
    let c_map: HashMap<usize, usize> = assigned.iter().copied().collect();
    let mut tot_c = 0.0;
    for &v in &g.macro_vtds[county] {
        let Some(&dv) = c_map.get(&v) else {
            continue;
        };
        for e in &g.adj[v] {
            let d_nb = if let Some(&d2) = c_map.get(&e.to) {
                (v < e.to).then_some(d2)
            } else {
                parts
                    .iter()
                    .find(|p| p.ext_vtds.contains(&e.to))
                    .map(|p| p.district)
            };
            if let Some(d2) = d_nb {
                if d2 != dv {
                    tot_c += e.w;
                }
            }
        }
    }
    tot_c
}

/// Carves a county split across `k_c >= 2` districts sequentially, enforcing `<= k_c - 1`
/// contiguous Level-2 splits (Rule 5), indivisible enclaves, and DRA contiguity.
#[must_use]
pub fn carve_county_kway(
    g: &StateGraph,
    county: usize,
    parts: &[KWayPart],
    strict_rule5: bool,
    dual_budget: usize,
    seed: u64,
    cache: Option<&CarveCache>,
) -> Option<Vec<(usize, usize)>> {
    if parts.len() < 2 {
        return None;
    }
    if parts.len() == 2 {
        let req = Carve2WayRequest {
            county,
            ext_a_vtds: &parts[0].ext_vtds,
            ext_b_vtds: &parts[1].ext_vtds,
            lo_a: parts[0].lo_pop,
            hi_a: parts[0].hi_pop,
            strict_rule5_min_splits: strict_rule5,
            dual_budget,
            seed,
        };
        let res = carve_county_2way(g, &req, cache)?;
        return Some(
            res.vtd_side
                .into_iter()
                .map(|(v, s)| {
                    (
                        v,
                        if s == 0 {
                            parts[0].district
                        } else {
                            parts[1].district
                        },
                    )
                })
                .collect(),
        );
    }

    let mut best_assign: Option<(f64, Vec<(usize, usize)>)> = None;
    let try_limit = parts.len().min(4);
    for first_idx in 0..try_limit {
        let p0 = &parts[first_idx];
        let mut ext_rest: HashSet<usize> = HashSet::new();
        let mut rest_lo = 0i64;
        let mut rest_hi = 0i64;
        let mut rem_parts = Vec::new();
        for (j, p) in parts.iter().enumerate() {
            if j != first_idx {
                ext_rest.extend(&p.ext_vtds);
                rest_lo += p.lo_pop;
                rest_hi += p.hi_pop;
                rem_parts.push(p.clone());
            }
        }
        let c_pop = g.macro_pop[county];
        let eff_lo = p0.lo_pop.max(c_pop - rest_hi);
        let eff_hi = p0.hi_pop.min(c_pop - rest_lo);
        if eff_lo > eff_hi {
            continue;
        }
        let req = Carve2WayRequest {
            county,
            ext_a_vtds: &p0.ext_vtds,
            ext_b_vtds: &ext_rest,
            lo_a: eff_lo,
            hi_a: eff_hi,
            strict_rule5_min_splits: strict_rule5,
            dual_budget: dual_budget / 2,
            seed: seed ^ (first_idx as u64 * 0x1_2345),
        };
        let Some(res1) = carve_county_2way(g, &req, cache) else {
            continue;
        };

        let mut assigned: Vec<(usize, usize)> = Vec::new();
        let mut rem_vtds: Vec<usize> = Vec::new();
        for &(v, s) in &res1.vtd_side {
            if s == 0 {
                assigned.push((v, p0.district));
            } else {
                rem_vtds.push(v);
            }
        }

        if let Some(sub_assign) = carve_vtd_subset_kway(
            g,
            &rem_vtds,
            &rem_parts,
            strict_rule5,
            dual_budget / 4,
            seed ^ ((first_idx as u64 + 1) * 0x7777),
        ) {
            assigned.extend(sub_assign);
            let tot_c = eval_kway_county_cut(g, county, &assigned, parts);
            if best_assign.as_ref().is_none_or(|b| tot_c + 1e-6 < b.0) {
                best_assign = Some((tot_c, assigned));
            }
        }
    }

    best_assign.map(|(_, a)| a)
}

fn build_subset_l2_grouping(
    base_vg: &[i32],
    rem_by_l2: &BTreeMap<usize, Vec<usize>>,
    rem_free: &[usize],
    split_key: usize,
) -> (Vec<i32>, usize) {
    let mut cur_vg = base_vg.to_vec();
    let mut m = 0usize;
    for (&s2, vs) in rem_by_l2 {
        if s2 == split_key {
            for &v in vs {
                cur_vg[v] = m as i32;
                m += 1;
            }
        } else {
            for &v in vs {
                cur_vg[v] = m as i32;
            }
            m += 1;
        }
    }
    for &v in rem_free {
        cur_vg[v] = m as i32;
        m += 1;
    }
    (cur_vg, m)
}

fn carve_vtd_subset_kway(
    g: &StateGraph,
    rem_vtds: &[usize],
    parts: &[KWayPart],
    strict_rule5: bool,
    dual_budget: usize,
    seed: u64,
) -> Option<Vec<(usize, usize)>> {
    if parts.is_empty() || rem_vtds.is_empty() {
        return None;
    }
    if parts.len() == 1 {
        let p_tot: i64 = rem_vtds.iter().map(|&v| g.pop[v]).sum();
        if p_tot >= parts[0].lo_pop && p_tot <= parts[0].hi_pop {
            return Some(rem_vtds.iter().map(|&v| (v, parts[0].district)).collect());
        }
        return None;
    }

    let d0 = parts[0].district;
    let ext0 = &parts[0].ext_vtds;
    let mut ext_rest: HashSet<usize> = HashSet::new();
    let (mut rest_lo, mut rest_hi) = (0i64, 0i64);
    for p in parts.iter().skip(1) {
        ext_rest.extend(p.ext_vtds.iter().copied());
        rest_lo += p.lo_pop;
        rest_hi += p.hi_pop;
    }
    let tot_pop: i64 = rem_vtds.iter().map(|&v| g.pop[v]).sum();
    let r_lo = parts[0].lo_pop.max(tot_pop - rest_hi).max(0);
    let r_hi = parts[0].hi_pop.min(tot_pop - rest_lo).min(tot_pop);
    if r_lo > r_hi {
        return None;
    }

    let mut vg = vec![-1i32; g.n];
    for &v in ext0 {
        vg[v] = -2;
    }
    for &v in &ext_rest {
        vg[v] = -3;
    }
    let mut rem_by_l2: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut rem_free: Vec<usize> = Vec::new();
    for &v in rem_vtds {
        let s2 = g.l2[v];
        if s2 >= 0 && (g.l2_is_contig[s2 as usize] || g.l2_indivisible[s2 as usize]) {
            rem_by_l2.entry(s2 as usize).or_default().push(v);
        } else {
            rem_free.push(v);
        }
    }

    let mut l2_keys: Vec<usize> = rem_by_l2.keys().copied().collect();
    l2_keys
        .sort_by_key(|&k| std::cmp::Reverse(rem_by_l2[&k].iter().map(|&v| g.pop[v]).sum::<i64>()));
    l2_keys.truncate(16);

    let mut best_rem: Option<CutSolution> = None;
    let mut best_vg: Vec<i32> = Vec::new();

    for try_split in 0..=l2_keys.len() {
        if try_split > 0 && strict_rule5 && best_rem.is_some() {
            break;
        }
        let split_key = if try_split == 0 {
            usize::MAX
        } else {
            l2_keys[try_split - 1]
        };
        if split_key != usize::MAX
            && (g.l2_indivisible[split_key] || rem_by_l2[&split_key].len() < 2)
        {
            continue;
        }
        let (cur_vg, m) = build_subset_l2_grouping(&vg, &rem_by_l2, &rem_free, split_key);
        if m < 2 {
            continue;
        }
        let prob = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &cur_vg,
                m,
                lo_a: r_lo,
                hi_a: r_hi,
                pinned: vec![-1i8; m],
                require_touch_a: !ext0.is_empty(),
                require_touch_b: !ext_rest.is_empty(),
            },
        );
        let pr = solve_primal_2way(&prob, 14, 2200, seed ^ (try_split as u64 * 0x5555));
        let sol = if dual_budget > 0 && m <= 300 {
            solve_dual_astar(&prob, pr, dual_budget)
        } else {
            pr
        };
        if let Some(s) = sol {
            if best_rem.as_ref().is_none_or(|b| s.cost + 1e-6 < b.cost) {
                best_rem = Some(s);
                best_vg = cur_vg;
            }
        }
    }

    let s = best_rem?;
    let mut out = Vec::new();
    let mut next_rem = Vec::new();
    for &v in rem_vtds {
        if s.side[best_vg[v] as usize] == 0 {
            out.push((v, d0));
        } else {
            next_rem.push(v);
        }
    }
    let tail = carve_vtd_subset_kway(
        g,
        &next_rem,
        &parts[1..],
        strict_rule5,
        dual_budget,
        seed ^ 0xABCD,
    )?;
    out.extend(tail);
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn build_2opt_recom_grouping(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    d1: usize,
    d2: usize,
    collapse_all_l2: bool,
    extra_split_county: Option<usize>,
    max_m: usize,
) -> Option<(Vec<i32>, Vec<i8>, usize)> {
    let mut strict_c = Vec::new();
    let mut split_strict = Vec::new();
    let mut pinned_1 = Vec::new();
    let mut pinned_2 = Vec::new();

    for (c, ds) in county_dists.iter().enumerate() {
        let has1 = ds.contains(&d1);
        let has2 = ds.contains(&d2);
        if !has1 && !has2 {
            continue;
        }
        if ds.iter().all(|&d| d == d1 || d == d2) {
            if (ds.len() == 2 || extra_split_county == Some(c)) && !g.macro_is_water[c] {
                split_strict.push(c);
            } else {
                strict_c.push(c);
            }
        } else {
            if has1 {
                pinned_1.push(c);
            }
            if has2 {
                pinned_2.push(c);
            }
        }
    }
    if split_strict.len() > 2 {
        return None;
    }

    let mut vg = vec![-1i32; g.n];
    let mut pinned_vec: Vec<i8> = Vec::new();
    let mut m = 0usize;

    for (pin_cs, target_d, pin_side) in [(&pinned_1, d1, 0i8), (&pinned_2, d2, 1i8)] {
        let mut any = false;
        for &c in pin_cs {
            for &v in &g.macro_vtds[c] {
                if assign[v] == target_d {
                    vg[v] = m as i32;
                    any = true;
                }
            }
        }
        if any {
            pinned_vec.push(pin_side);
            m += 1;
        }
    }

    for &c in &strict_c {
        for &v in &g.macro_vtds[c] {
            vg[v] = m as i32;
        }
        pinned_vec.push(-1);
        m += 1;
    }

    for &c_sp in &split_strict {
        let r5 = build_county_rule5_units(g, c_sp);
        if r5.atomic_units.is_empty() {
            for &v in &g.macro_vtds[c_sp] {
                vg[v] = m as i32;
                pinned_vec.push(-1);
                m += 1;
            }
        } else {
            // If this is a newly opened split county, allow splitting its largest splittable
            // L2 sub-unit (unless collapse_all_l2 is requested, which tries a clean 0-L2-split).
            let open_expand_ui = if extra_split_county == Some(c_sp) && !collapse_all_l2 {
                r5.atomic_units
                    .iter()
                    .enumerate()
                    .filter(|&(ui, unit)| !r5.atomic_indiv[ui] && unit.len() >= 2)
                    .max_by_key(|(_, unit)| unit.iter().map(|&v| g.pop[v]).sum::<i64>())
                    .map(|(ui, _)| ui)
            } else {
                None
            };
            for (ui, unit) in r5.atomic_units.iter().enumerate() {
                let first_d = assign[unit[0]];
                let is_cur_split = !collapse_all_l2
                    && !r5.atomic_indiv[ui]
                    && (unit.iter().any(|&v| assign[v] != first_d) || open_expand_ui == Some(ui));
                if is_cur_split {
                    for &v in unit {
                        vg[v] = m as i32;
                        pinned_vec.push(-1);
                        m += 1;
                    }
                } else {
                    for &v in unit {
                        vg[v] = m as i32;
                    }
                    pinned_vec.push(-1);
                    m += 1;
                }
            }
            for &v in &r5.free_vtds {
                vg[v] = m as i32;
                pinned_vec.push(-1);
                m += 1;
            }
        }
    }

    (2..=max_m).contains(&m).then_some((vg, pinned_vec, m))
}

#[allow(clippy::too_many_arguments)]
fn solve_2opt_recom_grouping(
    g: &StateGraph,
    assign: &[usize],
    vg: &[i32],
    pinned_vec: Vec<i8>,
    m: usize,
    d1: usize,
    d2: usize,
    dual_budget: usize,
    ultra: bool,
    seed: u64,
) -> Option<Vec<usize>> {
    let mut pair_pop = 0i64;
    for v in 0..g.n {
        if vg[v] >= 0 {
            pair_pop += g.pop[v];
        }
    }
    let lo_a = g.lo_pop.max(pair_pop - g.hi_pop);
    let hi_a = g.hi_pop.min(pair_pop - g.lo_pop);
    if lo_a > hi_a {
        return None;
    }

    let prob = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: vg,
            m,
            lo_a,
            hi_a,
            pinned: pinned_vec,
            require_touch_a: false,
            require_touch_b: false,
        },
    );

    let mut init_side = vec![0u8; m];
    let mut group_uniform = true;
    let mut seen_side = vec![2u8; m];
    for v in 0..g.n {
        if vg[v] >= 0 {
            let gi = vg[v] as usize;
            let s = u8::from(assign[v] != d1);
            if seen_side[gi] == 2 {
                seen_side[gi] = s;
                init_side[gi] = s;
            } else if seen_side[gi] != s {
                group_uniform = false;
            }
        }
    }
    let cur_pair_cut = {
        let mut c = 0.0;
        for &(u, v, _, w) in &g.edges {
            if vg[u] >= 0 && vg[v] >= 0 && assign[u] != assign[v] {
                c += w;
            }
        }
        c
    };
    let init_side_ref = group_uniform.then_some(init_side.as_slice());
    let init_sol = if group_uniform {
        prob.is_feasible(&init_side).map(|pa| {
            let c = prob.eval_cost(&init_side);
            CutSolution {
                side: init_side.clone(),
                pop_a: pa,
                cost: c,
                proven_optimal: false,
            }
        })
    } else {
        None
    };

    let restarts = if ultra {
        if m <= 350 {
            26
        } else {
            20
        }
    } else if m <= 250 {
        12
    } else {
        8
    };
    let iters = if ultra {
        if m > 900 {
            28_000
        } else if m > 350 {
            18_000
        } else {
            10_000
        }
    } else {
        3_500
    };
    let da_cap = if ultra { 440 } else { 360 };
    let multi = solve_multilevel_2way(
        &prob,
        init_side_ref,
        restarts,
        iters,
        dual_budget,
        da_cap,
        seed,
    );
    let (mut sol, from_init) = match (init_sol, multi) {
        (Some(a), Some(b)) if b.cost + 1e-6 < a.cost => (b, false),
        (Some(a), _) => (a, true),
        (None, Some(b)) => (b, false),
        (None, None) => return None,
    };
    if from_init && dual_budget > 0 && m > da_cap {
        sol = polish_seam_corridor_dual_astar(&prob, &sol, dual_budget);
    }

    if sol.cost + 1e-6 >= cur_pair_cut {
        return None;
    }

    let mut cand = assign.to_vec();
    for v in 0..g.n {
        if vg[v] >= 0 {
            cand[v] = if sol.side[vg[v] as usize] == 0 {
                d1
            } else {
                d2
            };
        }
    }
    Some(cand)
}

#[allow(clippy::too_many_arguments)]
fn exact_2opt_recom_pair(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    d1: usize,
    d2: usize,
    dual_budget: usize,
    ultra: bool,
    seed: u64,
) -> Option<Vec<usize>> {
    let max_m = if ultra { 1800 } else { 350 };
    if let Some((vg, pinned_vec, m)) =
        build_2opt_recom_grouping(g, assign, county_dists, d1, d2, false, None, max_m)
    {
        if let Some(cand) = solve_2opt_recom_grouping(
            g,
            assign,
            &vg,
            pinned_vec,
            m,
            d1,
            d2,
            dual_budget,
            ultra,
            seed,
        ) {
            return Some(cand);
        }
    }
    if ultra {
        if let Some((vg, pinned_vec, m)) =
            build_2opt_recom_grouping(g, assign, county_dists, d1, d2, true, None, max_m)
        {
            return solve_2opt_recom_grouping(
                g,
                assign,
                &vg,
                pinned_vec,
                m,
                d1,
                d2,
                dual_budget / 2,
                ultra,
                seed ^ 0x55aa_1234,
            );
        }
    }
    None
}

/// Configuration for [`lns_polish_full_plan_with_opts`].
#[derive(Clone, Copy, Debug)]
pub struct LnsOptions {
    /// Enforce strict Rule 5 sub-unit preservation.
    pub strict_rule5: bool,
    /// Optional Rule 4 split ceiling (`None` defaults to `max(current_splits, seats - 1)` in
    /// ultra mode or `current_splits` otherwise).
    pub max_splits: Option<usize>,
    /// Maximum outer LNS rounds.
    pub max_rounds: usize,
    /// Wall-clock time limit in seconds.
    pub limit_s: f64,
    /// Enable ultra-mode passes (intra-mega-county `ReCom`, split-opening 2-opt, 3-district
    /// ruin-and-recreate, deeper Dual-A* budgets, and full VTD border swap sweeps).
    pub ultra: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

#[allow(clippy::struct_excessive_bools)]
struct LnsCtx<'a> {
    g: &'a StateGraph,
    strict_rule5: bool,
    ultra: bool,
    max_splits_allowed: usize,
    init_strict_r3: bool,
    init_r5: bool,
    t_start: Instant,
    limit_s: f64,
    cache: Option<&'a CarveCache>,
    pool: Option<&'a DistrictPool>,
}

impl LnsCtx<'_> {
    fn timed_out(&self) -> bool {
        self.t_start.elapsed().as_secs_f64() >= self.limit_s
    }

    fn is_legal_improvement(&self, cand: &[usize], cur_cut: f64) -> Option<f64> {
        let nc = self.g.cut_length(cand);
        if nc + 1e-6 < cur_cut
            && self.g.all_districts_contiguous(cand)
            && self.g.count_l1_splits(cand) <= self.max_splits_allowed
            && self.g.satisfies_rule3(cand, self.init_strict_r3)
            && (!self.init_r5 || self.g.satisfies_rule5(cand))
        {
            Some(nc)
        } else {
            None
        }
    }

    fn accept(&self, assign: &mut Vec<usize>, cur_cut: &mut f64, cand: Vec<usize>, nc: f64) {
        if let Some(pl) = self.pool {
            pl.record_plan(self.g, &cand);
        }
        *assign = cand;
        *cur_cut = nc;
    }
}

fn lns_pass_recarve_split_counties(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    dist_pops: &[i64],
    cur_cut: &mut f64,
    db_a: usize,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    let mut split_cs: Vec<usize> = (0..g.n_macro)
        .filter(|&c| county_dists[c].len() == 2 && !g.macro_is_water[c])
        .collect();
    if split_cs.len() > 1 {
        let rot = (round_seed as usize) % split_cs.len();
        split_cs.rotate_left(rot);
    }

    for c in split_cs {
        if ctx.timed_out() {
            break;
        }
        let d1 = county_dists[c][0];
        let d2 = county_dists[c][1];
        let mut ext1 = HashSet::new();
        let mut ext2 = HashSet::new();
        let mut c_pop_1 = 0i64;
        let mut c_pop_2 = 0i64;
        for v in 0..g.n {
            if g.macro_of_vtd[v] == c {
                if assign[v] == d1 {
                    c_pop_1 += g.pop[v];
                } else {
                    c_pop_2 += g.pop[v];
                }
            } else if assign[v] == d1 {
                ext1.insert(v);
            } else if assign[v] == d2 {
                ext2.insert(v);
            }
        }
        let base1 = dist_pops[d1] - c_pop_1;
        let base2 = dist_pops[d2] - c_pop_2;
        let lo1 = (g.lo_pop - base1).max(g.macro_pop[c] - (g.hi_pop - base2));
        let hi1 = (g.hi_pop - base1).min(g.macro_pop[c] - (g.lo_pop - base2));
        if lo1 > hi1 {
            continue;
        }
        let req = Carve2WayRequest {
            county: c,
            ext_a_vtds: &ext1,
            ext_b_vtds: &ext2,
            lo_a: lo1,
            hi_a: hi1,
            strict_rule5_min_splits: ctx.strict_rule5,
            dual_budget: db_a,
            seed: round_seed ^ (c as u64 * 131),
        };
        if let Some(res) = carve_county_2way(g, &req, ctx.cache) {
            let mut cand = assign.clone();
            for &(v, s) in &res.vtd_side {
                cand[v] = if s == 0 { d1 } else { d2 };
            }
            if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
        }
    }
    false
}

fn lns_pass_2opt_recom(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
    db_d: usize,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    let mut adj_pairs: HashSet<(usize, usize)> = HashSet::new();
    for &(u, v, in_dra, _) in &g.edges {
        if in_dra && assign[u] != assign[v] {
            adj_pairs.insert((assign[u].min(assign[v]), assign[u].max(assign[v])));
        }
    }
    let mut pair_list: Vec<(usize, usize)> = adj_pairs.into_iter().collect();
    pair_list.sort_unstable();
    if pair_list.len() > 1 {
        let rot = (round_seed as usize) % pair_list.len();
        pair_list.rotate_left(rot);
    }

    for (pi, &(d1, d2)) in pair_list.iter().enumerate() {
        if ctx.timed_out() {
            break;
        }
        if let Some(cand) = exact_2opt_recom_pair(
            g,
            assign,
            county_dists,
            d1,
            d2,
            db_d,
            ctx.ultra,
            round_seed ^ (pi as u64 * 97),
        ) {
            if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
        }
    }
    false
}

fn build_intra_county_pair_grouping(
    g: &StateGraph,
    assign: &[usize],
    c: usize,
    setup: &IntraCountyPairSetup,
    collapse_all: bool,
) -> (Vec<i32>, usize) {
    let mut vg = vec![-1i32; g.n];
    for &v in &setup.ext_a {
        vg[v] = -2;
    }
    for &v in &setup.ext_b {
        vg[v] = -3;
    }

    let r5 = build_county_rule5_units(g, c);
    let mut m = 0usize;
    let mut placed = HashSet::with_capacity(setup.sub_set.len());

    for (ui, unit) in r5.atomic_units.iter().enumerate() {
        let in_sub: Vec<usize> = unit
            .iter()
            .copied()
            .filter(|v| setup.sub_set.contains(v))
            .collect();
        if in_sub.is_empty() {
            continue;
        }
        let first_d = assign[in_sub[0]];
        let is_cur_split = in_sub.iter().any(|&v| assign[v] != first_d);
        let should_expand =
            !r5.atomic_indiv[ui] && in_sub.len() >= 2 && !collapse_all && is_cur_split;
        if should_expand {
            for &v in &in_sub {
                vg[v] = m as i32;
                placed.insert(v);
                m += 1;
            }
        } else {
            for &v in &in_sub {
                vg[v] = m as i32;
                placed.insert(v);
            }
            m += 1;
        }
    }
    for &v in &r5.free_vtds {
        if setup.sub_set.contains(&v) && placed.insert(v) {
            vg[v] = m as i32;
            m += 1;
        }
    }
    for &v in &setup.sub_vtds {
        if placed.insert(v) {
            vg[v] = m as i32;
            m += 1;
        }
    }
    (vg, m)
}

#[allow(clippy::too_many_arguments)]
fn try_solve_intra_county_grouping(
    ctx: &LnsCtx<'_>,
    assign: &[usize],
    sub_vtds: &[usize],
    ext_a: &HashSet<usize>,
    ext_b: &HashSet<usize>,
    vg: &[i32],
    m: usize,
    lo_a: i64,
    hi_a: i64,
    d1: usize,
    d2: usize,
    db_e: usize,
    seed: u64,
) -> Option<(Vec<usize>, f64)> {
    let g = ctx.g;
    if !(2..=2800).contains(&m) {
        return None;
    }
    let ext_a_comps = if ext_a.is_empty() {
        Vec::new()
    } else {
        find_external_components(g, ext_a)
    };
    let ext_b_comps = if ext_b.is_empty() {
        Vec::new()
    } else {
        find_external_components(g, ext_b)
    };
    let mut pinned = vec![-1i8; m];
    pin_unique_bridge_groups(g, &ext_a_comps, vg, &mut pinned, 0);
    pin_unique_bridge_groups(g, &ext_b_comps, vg, &mut pinned, 1);

    let mut prob = build_subproblem_from_vtd_groups(
        g,
        SubProblemSpec {
            vtd_group: vg,
            m,
            lo_a,
            hi_a,
            pinned,
            require_touch_a: !ext_a.is_empty(),
            require_touch_b: !ext_b.is_empty(),
        },
    );
    auto_pin_detached_exclaves(&mut prob);

    let mut init_side = vec![0u8; m];
    let mut seen_side = vec![2u8; m];
    let mut uniform = true;
    for &v in sub_vtds {
        let gi = vg[v] as usize;
        let s = u8::from(assign[v] != d1);
        if seen_side[gi] == 2 {
            seen_side[gi] = s;
            init_side[gi] = s;
        } else if seen_side[gi] != s {
            uniform = false;
        }
    }
    let init_side_ref = uniform.then_some(init_side.as_slice());
    let init_sol = if uniform {
        prob.is_feasible(&init_side).map(|pa| {
            let cost = prob.eval_cost(&init_side);
            CutSolution {
                side: init_side.clone(),
                pop_a: pa,
                cost,
                proven_optimal: false,
            }
        })
    } else {
        None
    };

    let (restarts, iters) = if ctx.ultra {
        if m > 900 {
            (24, 30_000)
        } else if m > 400 {
            (24, 22_000)
        } else {
            (22, 14_000)
        }
    } else if m > 400 {
        (10, 6_000)
    } else {
        (14, 5_000)
    };
    let da_cap = if ctx.ultra { 440 } else { 360 };
    let multi = solve_multilevel_2way(&prob, init_side_ref, restarts, iters, db_e, da_cap, seed);
    let (mut sol, from_init) = match (init_sol, multi) {
        (Some(a), Some(b)) if b.cost + 1e-6 < a.cost => (b, false),
        (Some(a), _) => (a, true),
        (None, Some(b)) => (b, false),
        (None, None) => return None,
    };
    if from_init && db_e > 0 && m > da_cap {
        sol = polish_seam_corridor_dual_astar(&prob, &sol, db_e);
    }

    let mut cand = assign.to_vec();
    for &v in sub_vtds {
        cand[v] = if sol.side[vg[v] as usize] == 0 {
            d1
        } else {
            d2
        };
    }
    let cur_cut = g.cut_length(assign);
    let nc = ctx.is_legal_improvement(&cand, cur_cut)?;
    Some((cand, nc))
}

struct IntraCountyPairSetup {
    sub_vtds: Vec<usize>,
    sub_set: HashSet<usize>,
    ext_a: HashSet<usize>,
    ext_b: HashSet<usize>,
    lo_a: i64,
    hi_a: i64,
}

impl IntraCountyPairSetup {
    fn build(
        g: &StateGraph,
        assign: &[usize],
        c: usize,
        d1: usize,
        d2: usize,
        min_vtds: usize,
    ) -> Option<Self> {
        let mut sub_vtds = Vec::new();
        let mut sub_pop = 0i64;
        for &v in &g.macro_vtds[c] {
            if assign[v] == d1 || assign[v] == d2 {
                sub_vtds.push(v);
                sub_pop += g.pop[v];
            }
        }
        if sub_vtds.len() < min_vtds {
            return None;
        }
        let sub_set: HashSet<usize> = sub_vtds.iter().copied().collect();
        let (mut ext_a, mut ext_b) = (HashSet::new(), HashSet::new());
        let (mut base1, mut base2) = (0i64, 0i64);
        for v in 0..g.n {
            if g.macro_of_vtd[v] == c {
                continue;
            }
            if assign[v] == d1 {
                ext_a.insert(v);
                base1 += g.pop[v];
            } else if assign[v] == d2 {
                ext_b.insert(v);
                base2 += g.pop[v];
            }
        }
        let lo_a = (g.lo_pop - base1).max(sub_pop - (g.hi_pop - base2)).max(0);
        let hi_a = (g.hi_pop - base1)
            .min(sub_pop - (g.lo_pop - base2))
            .min(sub_pop);
        if lo_a > hi_a || hi_a == 0 || lo_a == sub_pop {
            return None;
        }
        Some(Self {
            sub_vtds,
            sub_set,
            ext_a,
            ext_b,
            lo_a,
            hi_a,
        })
    }

    fn build_problem(
        &self,
        g: &StateGraph,
        assign: &[usize],
        c: usize,
        collapse_all: bool,
    ) -> Option<(Vec<i32>, SubProblem)> {
        let (vg, m) = build_intra_county_pair_grouping(g, assign, c, self, collapse_all);
        if !(2..=2800).contains(&m) {
            return None;
        }
        let mut pinned = vec![-1i8; m];
        if !self.ext_a.is_empty() {
            pin_unique_bridge_groups(
                g,
                &find_external_components(g, &self.ext_a),
                &vg,
                &mut pinned,
                0,
            );
        }
        if !self.ext_b.is_empty() {
            pin_unique_bridge_groups(
                g,
                &find_external_components(g, &self.ext_b),
                &vg,
                &mut pinned,
                1,
            );
        }
        let mut prob = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &vg,
                m,
                lo_a: self.lo_a,
                hi_a: self.hi_a,
                pinned,
                require_touch_a: !self.ext_a.is_empty(),
                require_touch_b: !self.ext_b.is_empty(),
            },
        );
        auto_pin_detached_exclaves(&mut prob);
        Some((vg, prob))
    }
}

/// Pass E: Intra-mega-county and multi-split-county 2-opt `ReCom`!
///
/// Re-optimizes every adjacent district pair `(d1, d2)` sharing a county touched by `>= 2`
/// districts (critical for mega-counties with 3–13+ districts like Los Angeles, Cook, Harris,
/// Maricopa, Dallas, San Diego, Orange, Miami-Dade, Queens, Kings, etc.).
fn lns_pass_multi_split_pair(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
    db_e: usize,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    let mut multi_cs: Vec<usize> = (0..g.n_macro)
        .filter(|&c| county_dists[c].len() >= 3 && !g.macro_is_water[c])
        .collect();
    if multi_cs.is_empty() {
        return false;
    }
    if multi_cs.len() > 1 {
        let rot = (round_seed as usize) % multi_cs.len();
        multi_cs.rotate_left(rot);
    }

    for c in multi_cs {
        if ctx.timed_out() {
            break;
        }
        let mut pair_set: HashSet<(usize, usize)> = HashSet::new();
        for &u in &g.macro_vtds[c] {
            let du = assign[u];
            for e in &g.adj[u] {
                if g.macro_of_vtd[e.to] == c && assign[e.to] != du {
                    pair_set.insert((du.min(assign[e.to]), du.max(assign[e.to])));
                }
            }
        }
        let mut pairs: Vec<(usize, usize)> = pair_set.into_iter().collect();
        pairs.sort_unstable();
        if pairs.len() > 1 {
            let rot = ((round_seed ^ (c as u64 * 131)) as usize) % pairs.len();
            pairs.rotate_left(rot);
        }

        for (pi, &(d1, d2)) in pairs.iter().enumerate() {
            if ctx.timed_out() {
                break;
            }
            let Some(setup) = IntraCountyPairSetup::build(g, assign, c, d1, d2, 4) else {
                continue;
            };
            let pair_seed = round_seed ^ ((c as u64) * 7919 + (pi as u64) * 1009);
            let (vg, m) = build_intra_county_pair_grouping(g, assign, c, &setup, false);
            if let Some((cand, nc)) = try_solve_intra_county_grouping(
                ctx,
                assign,
                &setup.sub_vtds,
                &setup.ext_a,
                &setup.ext_b,
                &vg,
                m,
                setup.lo_a,
                setup.hi_a,
                d1,
                d2,
                db_e,
                pair_seed,
            ) {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }

            // In ultra mode, also try collapsing all L2s (0-L2-split) to eliminate redundant sub-unit splits
            if ctx.ultra {
                let (vg0, m0) = build_intra_county_pair_grouping(g, assign, c, &setup, true);
                if m0 != m {
                    if let Some((cand, nc)) = try_solve_intra_county_grouping(
                        ctx,
                        assign,
                        &setup.sub_vtds,
                        &setup.ext_a,
                        &setup.ext_b,
                        &vg0,
                        m0,
                        setup.lo_a,
                        setup.hi_a,
                        d1,
                        d2,
                        db_e / 2,
                        pair_seed ^ 0x2222,
                    ) {
                        ctx.accept(assign, cur_cut, cand, nc);
                        return true;
                    }
                }
            }
        }
    }
    false
}

type PairBorderMap = HashMap<(usize, usize), (Vec<(f64, usize)>, Vec<(f64, usize)>)>;

/// Pass G: Exhaustive Rule-4/5-safe unit border 1-flip and coupled 2-unit border swap sweep.
///
/// Exhausts all greedy 1-unit flips and non-overlapping 2-unit swaps within a single call so
/// outer LNS rounds are never starved by individual VTD flips on large states (e.g. CA, TX).
#[allow(clippy::too_many_lines)]
fn lns_pass_vtd_border_polish(
    ctx: &LnsCtx<'_>,
    assign: &mut [usize],
    county_dists: &[Vec<usize>],
    dist_pops_in: &[i64],
    cur_cut: &mut f64,
) -> bool {
    let g = ctx.g;
    let mut units: Vec<Vec<usize>> = Vec::new();
    let mut vtd_unit = vec![usize::MAX; g.n];

    for c in 0..g.n_macro {
        if g.macro_is_water[c] || g.macro_vtds[c].is_empty() {
            continue;
        }
        if county_dists[c].len() == 1 {
            let ui = units.len();
            for &v in &g.macro_vtds[c] {
                vtd_unit[v] = ui;
            }
            units.push(g.macro_vtds[c].clone());
        } else {
            let r5 = build_county_rule5_units(g, c);
            let mut placed = HashSet::with_capacity(g.macro_vtds[c].len());
            for (ai, unit) in r5.atomic_units.iter().enumerate() {
                if unit.is_empty() {
                    continue;
                }
                let first_d = assign[unit[0]];
                let is_split = !r5.atomic_indiv[ai] && unit.iter().any(|&v| assign[v] != first_d);
                if is_split {
                    for &v in unit {
                        let ui = units.len();
                        vtd_unit[v] = ui;
                        placed.insert(v);
                        units.push(vec![v]);
                    }
                } else {
                    let ui = units.len();
                    for &v in unit {
                        vtd_unit[v] = ui;
                        placed.insert(v);
                    }
                    units.push(unit.clone());
                }
            }
            for &v in &r5.free_vtds {
                if placed.insert(v) {
                    let ui = units.len();
                    vtd_unit[v] = ui;
                    units.push(vec![v]);
                }
            }
            for &v in &g.macro_vtds[c] {
                if placed.insert(v) {
                    let ui = units.len();
                    vtd_unit[v] = ui;
                    units.push(vec![v]);
                }
            }
        }
    }

    let nu = units.len();
    if nu < 2 {
        return false;
    }
    let mut dist_pops = dist_pops_in.to_vec();
    let mut u_dist = vec![0usize; nu];
    let mut u_pop = vec![0i64; nu];
    for (ui, vs) in units.iter().enumerate() {
        u_dist[ui] = assign[vs[0]];
        u_pop[ui] = vs.iter().map(|&v| g.pop[v]).sum();
    }

    let mut u_adj_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nu];
    let mut u_ext_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nu];
    for &(u, v, _, w) in &g.edges {
        let uu = vtd_unit[u];
        let uv = vtd_unit[v];
        if uu != usize::MAX && uv != usize::MAX {
            if uu != uv {
                *u_adj_map[uu].entry(uv).or_insert(0.0) += w;
                *u_adj_map[uv].entry(uu).or_insert(0.0) += w;
            }
        } else if uu != usize::MAX {
            u_ext_edges[uu].push((v, w));
        } else if uv != usize::MAX {
            u_ext_edges[uv].push((u, w));
        }
    }
    let u_adj: Vec<Vec<(usize, f64)>> = u_adj_map
        .into_iter()
        .map(|m| m.into_iter().collect())
        .collect();

    let saved_assign = assign.to_vec();
    let old_cut = *cur_cut;
    let mut any_improved = false;

    // Step G1: Exhaustive greedy 1-unit border flips in-place (checking only the 2 touched districts)
    for _sweep in 0..24 {
        let mut sweep_improved = false;
        for ui in 0..nu {
            if ctx.timed_out() {
                break;
            }
            let d1 = u_dist[ui];
            let p1 = u_pop[ui];
            if dist_pops[d1] - p1 < g.lo_pop {
                continue;
            }
            let mut w_same = 0.0;
            let mut w_other: BTreeMap<usize, f64> = BTreeMap::new();
            for &(nb, w) in &u_adj[ui] {
                let dn = u_dist[nb];
                if dn == d1 {
                    w_same += w;
                } else {
                    *w_other.entry(dn).or_insert(0.0) += w;
                }
            }
            for &(ext_v, w) in &u_ext_edges[ui] {
                let dn = assign[ext_v];
                if dn == d1 {
                    w_same += w;
                } else {
                    *w_other.entry(dn).or_insert(0.0) += w;
                }
            }
            let mut best_d2: Option<(f64, usize)> = None;
            for (d2, w_to_d2) in w_other {
                let d_cut = w_same - w_to_d2;
                if d_cut < -1e-6
                    && dist_pops[d2] + p1 <= g.hi_pop
                    && best_d2.is_none_or(|b| {
                        d_cut < b.0 - 1e-12 || ((d_cut - b.0).abs() <= 1e-12 && d2 < b.1)
                    })
                {
                    best_d2 = Some((d_cut, d2));
                }
            }
            if let Some((_d_cut, d2)) = best_d2 {
                for &v in &units[ui] {
                    assign[v] = d2;
                }
                let legal = g.district_is_contiguous(assign, d1)
                    && g.district_is_contiguous(assign, d2)
                    && g.count_l1_splits(assign) <= ctx.max_splits_allowed
                    && g.satisfies_rule3(assign, ctx.init_strict_r3)
                    && (!ctx.init_r5 || g.satisfies_rule5(assign));
                if legal {
                    u_dist[ui] = d2;
                    dist_pops[d1] -= p1;
                    dist_pops[d2] += p1;
                    sweep_improved = true;
                    any_improved = true;
                } else {
                    for &v in &units[ui] {
                        assign[v] = d1;
                    }
                }
            }
        }
        if !sweep_improved || ctx.timed_out() {
            break;
        }
    }

    // Step G2: Coupled 2-unit border swaps across all adjacent district pairs (d1, d2)
    let mut bnd_by_pair: PairBorderMap = HashMap::new();
    for ui in 0..nu {
        let d1 = u_dist[ui];
        let mut w_same = 0.0;
        let mut w_other: BTreeMap<usize, f64> = BTreeMap::new();
        for &(nb, w) in &u_adj[ui] {
            let dn = u_dist[nb];
            if dn == d1 {
                w_same += w;
            } else {
                *w_other.entry(dn).or_insert(0.0) += w;
            }
        }
        for &(ext_v, w) in &u_ext_edges[ui] {
            let dn = assign[ext_v];
            if dn == d1 {
                w_same += w;
            } else {
                *w_other.entry(dn).or_insert(0.0) += w;
            }
        }
        for (d2, w_to_d2) in w_other {
            let single_dc = w_same - w_to_d2;
            if d1 < d2 {
                bnd_by_pair
                    .entry((d1, d2))
                    .or_default()
                    .0
                    .push((single_dc, ui));
            } else {
                bnd_by_pair
                    .entry((d2, d1))
                    .or_default()
                    .1
                    .push((single_dc, ui));
            }
        }
    }

    let cap = if ctx.ultra { 50 } else { 20 };
    let mut used_unit = vec![false; nu];
    let mut sorted_pairs: Vec<_> = bnd_by_pair.into_iter().collect();
    sorted_pairs.sort_unstable_by_key(|(pair, _)| *pair);
    for ((d1, d2), (mut b1, mut b2)) in sorted_pairs {
        if ctx.timed_out() {
            break;
        }
        if b1.is_empty() || b2.is_empty() {
            continue;
        }
        b1.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        b2.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        b1.truncate(cap);
        b2.truncate(cap);

        'pair_swaps: for &(dc1, u1) in &b1 {
            if used_unit[u1] || u_dist[u1] != d1 {
                continue;
            }
            let p1 = u_pop[u1];
            for &(dc2, u2) in &b2 {
                if used_unit[u2] || u_dist[u2] != d2 {
                    continue;
                }
                let p2 = u_pop[u2];
                let np1 = dist_pops[d1] - p1 + p2;
                let np2 = dist_pops[d2] - p2 + p1;
                if np1 < g.lo_pop || np1 > g.hi_pop || np2 < g.lo_pop || np2 > g.hi_pop {
                    continue;
                }
                let w12 = u_adj[u1]
                    .binary_search_by_key(&u2, |&(nb, _)| nb)
                    .map_or(0.0, |idx| u_adj[u1][idx].1);
                let est_dc = dc1 + dc2 + 2.0 * w12;
                if est_dc < -1e-6 {
                    for &v in &units[u1] {
                        assign[v] = d2;
                    }
                    for &v in &units[u2] {
                        assign[v] = d1;
                    }
                    let legal = g.district_is_contiguous(assign, d1)
                        && g.district_is_contiguous(assign, d2)
                        && g.count_l1_splits(assign) <= ctx.max_splits_allowed
                        && g.satisfies_rule3(assign, ctx.init_strict_r3)
                        && (!ctx.init_r5 || g.satisfies_rule5(assign));
                    if legal {
                        u_dist[u1] = d2;
                        u_dist[u2] = d1;
                        used_unit[u1] = true;
                        used_unit[u2] = true;
                        // Invalidate all neighbors whose precomputed dc1/dc2 changed!
                        for &(nb, _) in &u_adj[u1] {
                            used_unit[nb] = true;
                        }
                        for &(nb, _) in &u_adj[u2] {
                            used_unit[nb] = true;
                        }
                        dist_pops[d1] = np1;
                        dist_pops[d2] = np2;
                        any_improved = true;
                        continue 'pair_swaps;
                    }
                    for &v in &units[u1] {
                        assign[v] = d1;
                    }
                    for &v in &units[u2] {
                        assign[v] = d2;
                    }
                }
            }
        }
    }

    if any_improved {
        let new_cut = g.cut_length(assign);
        if new_cut + 1e-6 < old_cut {
            *cur_cut = new_cut;
            if let Some(pl) = ctx.pool {
                pl.record_plan(g, assign);
            }
            return true;
        }
        assign.copy_from_slice(&saved_assign);
    }
    false
}

/// Pass F: 3-district ruin-and-recreate LNS to break Y-junction / triple-point local optima.
fn lns_pass_3opt_ruin_recreate(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    cur_cut: &mut f64,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    if g.seats < 3 || !ctx.ultra {
        return false;
    }

    let mut d_adj: Vec<HashSet<usize>> = vec![HashSet::new(); g.seats];
    for &(u, v, in_dra, _) in &g.edges {
        if in_dra && assign[u] != assign[v] {
            d_adj[assign[u]].insert(assign[v]);
            d_adj[assign[v]].insert(assign[u]);
        }
    }

    let mut triangles: Vec<(usize, usize, usize)> = Vec::new();
    let mut paths: Vec<(usize, usize, usize)> = Vec::new();
    let mut seen_t: HashSet<(usize, usize, usize)> = HashSet::new();

    for d1 in 0..g.seats {
        for &d2 in &d_adj[d1] {
            if d2 <= d1 {
                continue;
            }
            for &d3 in &d_adj[d2] {
                if d3 == d1 {
                    continue;
                }
                let mut arr = [d1, d2, d3];
                arr.sort_unstable();
                let key: (usize, usize, usize) = arr.into();
                if !seen_t.insert(key) {
                    continue;
                }
                if d_adj[d1].contains(&d3) {
                    triangles.push(key);
                } else {
                    paths.push(key);
                }
            }
        }
    }
    triangles.sort_unstable();
    paths.sort_unstable();

    let mut rng = Rng::new(round_seed ^ 0x3333_7777);
    let shuffle = |vec: &mut Vec<(usize, usize, usize)>, rng: &mut Rng| {
        for i in (1..vec.len()).rev() {
            let j = rng.next_usize(i + 1);
            vec.swap(i, j);
        }
    };
    shuffle(&mut triangles, &mut rng);
    shuffle(&mut paths, &mut rng);
    triangles.extend(paths);
    triangles.truncate(20);

    for (ti, &(d1, d2, d3)) in triangles.iter().enumerate() {
        if ctx.timed_out() {
            break;
        }
        let mut sub_vtds = Vec::new();
        let mut first_l1: i32 = -2;
        let mut all_same_l1 = true;
        for (v, &d) in assign.iter().enumerate() {
            if d == d1 || d == d2 || d == d3 {
                sub_vtds.push(v);
                let c = g.l1[v];
                if c >= 0 {
                    if first_l1 == -2 {
                        first_l1 = c;
                    } else if first_l1 != c {
                        all_same_l1 = false;
                    }
                }
            }
        }
        if sub_vtds.len() < 6 {
            continue;
        }
        let Ok((sub_g, map_v)) = g.extract_subgraph(&sub_vtds, 3, all_same_l1) else {
            continue;
        };
        let tseed = round_seed ^ ((ti as u64 + 1) * 0x9e37_79b9);
        let Some(sub_assign) =
            repartition_3seat_subgraph(&sub_g, ctx.strict_rule5, ctx.ultra, tseed)
        else {
            continue;
        };
        let mut cand = assign.clone();
        let map_d = [d1, d2, d3];
        for (i, &ov) in map_v.iter().enumerate() {
            cand[ov] = map_d[sub_assign[i]];
        }
        if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
            ctx.accept(assign, cur_cut, cand, nc);
            return true;
        }
    }
    false
}

fn lns_pass_county_shift(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
    db_b: usize,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    for c_old in 0..g.n_macro {
        if ctx.timed_out() {
            break;
        }
        if county_dists[c_old].len() != 2 || g.macro_is_water[c_old] {
            continue;
        }
        let d1 = county_dists[c_old][0];
        let d2 = county_dists[c_old][1];

        let mut intact_1 = Vec::new();
        let mut intact_2 = Vec::new();
        for c in 0..g.n_macro {
            if county_dists[c].len() == 1 && !g.macro_is_water[c] {
                if county_dists[c][0] == d1 {
                    intact_1.push(c);
                } else if county_dists[c][0] == d2 {
                    intact_2.push(c);
                }
            }
        }

        for give_to in 0..2 {
            let (target_d, other_d, donor_list) = if give_to == 0 {
                (d1, d2, &intact_1)
            } else {
                (d2, d1, &intact_2)
            };
            let mut temp_assign = assign.clone();
            for &v in &g.macro_vtds[c_old] {
                temp_assign[v] = target_d;
            }
            let (mut tpop1, mut tpop2) = (0i64, 0i64);
            for v in 0..g.n {
                if temp_assign[v] == d1 {
                    tpop1 += g.pop[v];
                } else if temp_assign[v] == d2 {
                    tpop2 += g.pop[v];
                }
            }
            if tpop1 >= g.lo_pop && tpop1 <= g.hi_pop && tpop2 >= g.lo_pop && tpop2 <= g.hi_pop {
                if let Some(nc) = ctx.is_legal_improvement(&temp_assign, *cur_cut) {
                    ctx.accept(assign, cur_cut, temp_assign, nc);
                    return true;
                }
            }

            let base_o = if other_d == d1 { tpop1 } else { tpop2 };
            let target_tot = if target_d == d1 { tpop1 } else { tpop2 };
            let deficit_other = g.lo_pop - base_o;
            let max_give = g.hi_pop - base_o;

            for &c_new in donor_list {
                if ctx.timed_out() {
                    return false;
                }
                if g.macro_pop[c_new] < deficit_other {
                    continue;
                }
                let touches_other = g.macro_vtds[c_new]
                    .iter()
                    .any(|&v| g.adj[v].iter().any(|e| temp_assign[e.to] == other_d));
                if !touches_other {
                    continue;
                }
                let mut ext_t = HashSet::new();
                let mut ext_o = HashSet::new();
                for v in 0..g.n {
                    if g.macro_of_vtd[v] == c_new {
                        continue;
                    }
                    if temp_assign[v] == target_d {
                        ext_t.insert(v);
                    } else if temp_assign[v] == other_d {
                        ext_o.insert(v);
                    }
                }
                let base_t = target_tot - g.macro_pop[c_new];
                let lo_o = (g.lo_pop - base_o).max(g.macro_pop[c_new] - (g.hi_pop - base_t));
                let hi_o = (g.hi_pop - base_o).min(g.macro_pop[c_new] - (g.lo_pop - base_t));
                if lo_o > hi_o || lo_o > max_give {
                    continue;
                }
                let req = Carve2WayRequest {
                    county: c_new,
                    ext_a_vtds: &ext_o,
                    ext_b_vtds: &ext_t,
                    lo_a: lo_o,
                    hi_a: hi_o,
                    strict_rule5_min_splits: ctx.strict_rule5,
                    dual_budget: db_b,
                    seed: round_seed ^ (c_new as u64 * 31),
                };
                if let Some(res) = carve_county_2way(g, &req, ctx.cache) {
                    let mut cand = temp_assign.clone();
                    for &(v, s) in &res.vtd_side {
                        cand[v] = if s == 0 { other_d } else { target_d };
                    }
                    if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                        ctx.accept(assign, cur_cut, cand, nc);
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn lns_pass_water_units(ctx: &LnsCtx<'_>, assign: &mut [usize], cur_cut: &mut f64) -> bool {
    let g = ctx.g;
    let mut improved = false;
    for c in 0..g.n_macro {
        if ctx.timed_out() {
            break;
        }
        if !g.macro_is_water[c] || g.macro_vtds[c].is_empty() {
            continue;
        }
        let old_d = assign[g.macro_vtds[c][0]];
        let mut best_d = old_d;
        let mut best_c = *cur_cut;
        for d in 0..g.seats {
            if d == old_d {
                continue;
            }
            let mut cand = assign.to_vec();
            for &v in &g.macro_vtds[c] {
                cand[v] = d;
            }
            let nc = g.cut_length(&cand);
            if nc + 1e-6 < best_c && g.all_districts_contiguous(&cand) {
                best_c = nc;
                best_d = d;
            }
        }
        if best_d != old_d {
            for &v in &g.macro_vtds[c] {
                assign[v] = best_d;
            }
            *cur_cut = best_c;
            improved = true;
        }
    }
    improved
}

/// Pass H: Split-opening 2-opt `ReCom` when unused county/town splits remain (`splits < max_splits`).
///
/// Ranks unsplit border counties along inter-district seams by shared boundary length and tests
/// opening a Rule-5-legal split inside the county whenever doing so strictly reduces perimeter.
fn lns_pass_open_split_2opt(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
    db_h: usize,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    if !ctx.ultra || g.count_l1_splits(assign) >= ctx.max_splits_allowed {
        return false;
    }

    let mut seam_w: HashMap<(usize, usize, usize), f64> = HashMap::new();
    for &(u, v, in_dra, w) in &g.edges {
        if !in_dra || assign[u] == assign[v] {
            continue;
        }
        let du = assign[u];
        let dv = assign[v];
        let pair = (du.min(dv), du.max(dv));
        for &node in &[u, v] {
            let c = g.macro_of_vtd[node];
            if county_dists[c].len() == 1
                && !g.macro_is_water[c]
                && g.macro_vtds[c].len() >= 4
                && g.req_whole_seats.get(c).copied().unwrap_or(0) == 0
            {
                *seam_w.entry((c, pair.0, pair.1)).or_insert(0.0) += w;
            }
        }
    }

    let mut cands: Vec<(f64, usize, usize, usize)> = seam_w
        .into_iter()
        .map(|((c, d1, d2), w)| (w, c, d1, d2))
        .collect();
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    cands.truncate(36);
    if cands.len() > 1 {
        let rot = (round_seed as usize) % cands.len().min(8);
        cands.rotate_left(rot);
    }

    for (ci, &(_, c_open, d1, d2)) in cands.iter().enumerate() {
        if ctx.timed_out() {
            break;
        }
        let cseed = round_seed ^ ((c_open as u64 + 1) * 1009 + (ci as u64) * 313);
        // Try 0-L2-split first (cleanest), then allow splitting the largest splittable L2 sub-unit
        for collapse_l2 in [true, false] {
            if ctx.timed_out() {
                break;
            }
            if let Some((vg, pinned_vec, m)) = build_2opt_recom_grouping(
                g,
                assign,
                county_dists,
                d1,
                d2,
                collapse_l2,
                Some(c_open),
                1800,
            ) {
                if let Some(cand) = solve_2opt_recom_grouping(
                    g,
                    assign,
                    &vg,
                    pinned_vec,
                    m,
                    d1,
                    d2,
                    db_h,
                    true,
                    cseed ^ (u64::from(collapse_l2) * 0x5151),
                ) {
                    if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                        ctx.accept(assign, cur_cut, cand, nc);
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn kick_pair_candidate(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    d1: usize,
    d2: usize,
    kseed: u64,
) -> Option<Vec<usize>> {
    if let Some((vg, pinned_vec, m)) =
        build_2opt_recom_grouping(g, assign, county_dists, d1, d2, false, None, 1800)
    {
        let pair_pop: i64 = (0..g.n).filter(|&v| vg[v] >= 0).map(|v| g.pop[v]).sum();
        let lo_a = g.lo_pop.max(pair_pop - g.hi_pop);
        let hi_a = g.hi_pop.min(pair_pop - g.lo_pop);
        if lo_a > hi_a {
            return None;
        }
        let prob = build_subproblem_from_vtd_groups(
            g,
            SubProblemSpec {
                vtd_group: &vg,
                m,
                lo_a,
                hi_a,
                pinned: pinned_vec,
                require_touch_a: false,
                require_touch_b: false,
            },
        );
        return solve_primal_2way(&prob, 6, 8_000, kseed).map(|sol| {
            let mut cand = assign.to_vec();
            for v in 0..g.n {
                if vg[v] >= 0 {
                    cand[v] = if sol.side[vg[v] as usize] == 0 {
                        d1
                    } else {
                        d2
                    };
                }
            }
            cand
        });
    }
    let c = (0..g.n_macro).find(|&c| {
        !g.macro_is_water[c]
            && county_dists[c].len() >= 3
            && county_dists[c].contains(&d1)
            && county_dists[c].contains(&d2)
    })?;
    let setup = IntraCountyPairSetup::build(g, assign, c, d1, d2, 8)?;
    let (vg, prob) = setup.build_problem(g, assign, c, false)?;
    solve_primal_2way(&prob, 6, 10_000, kseed).map(|sol| {
        let mut cand = assign.to_vec();
        for &v in &setup.sub_vtds {
            cand[v] = if sol.side[vg[v] as usize] == 0 {
                d1
            } else {
                d2
            };
        }
        cand
    })
}

/// Applies a controlled, Rule 1–5 legal basin-escape perturbation ("kick") to `assign` for
/// multi-basin Iterated Local Search (ILS).
///
/// Randomly re-partitions 1–2 adjacent district pairs (either cross-county or inside a
/// multi-district mega-county) from fresh primal seeds, accepting moves that differ materially
/// from `assign` while staying within `max_rel_slack` (e.g. `0.025` = +2.5% cut tolerance).
/// Returns `true` if at least one legal perturbation was applied.
pub fn lns_kick_plan(
    g: &StateGraph,
    assign: &mut Vec<usize>,
    strict_rule5: bool,
    max_splits: Option<usize>,
    max_rel_slack: f64,
    seed: u64,
    pool: Option<&DistrictPool>,
) -> bool {
    if g.seats < 2 {
        return false;
    }
    let init_strict_r3 = g.satisfies_rule3(assign, true);
    let init_r5 = strict_rule5 && g.satisfies_rule5(assign);
    let max_splits_allowed = max_splits
        .unwrap_or_else(|| g.seats.saturating_sub(1))
        .max(g.count_l1_splits(assign));
    let mut cur_cut = g.cut_length(assign);
    let slack_m = (cur_cut * max_rel_slack).min(80_000.0);

    let mut county_dists: Vec<Vec<usize>> = vec![Vec::new(); g.n_macro];
    for (v, &d) in assign.iter().enumerate() {
        let c = g.macro_of_vtd[v];
        if !county_dists[c].contains(&d) {
            county_dists[c].push(d);
        }
    }

    let mut adj_pairs: HashSet<(usize, usize)> = HashSet::new();
    for &(u, v, in_dra, _) in &g.edges {
        if in_dra && assign[u] != assign[v] {
            adj_pairs.insert((assign[u].min(assign[v]), assign[u].max(assign[v])));
        }
    }
    let mut pairs: Vec<(usize, usize)> = adj_pairs.into_iter().collect();
    pairs.sort_unstable();
    let mut rng = Rng::new(seed ^ 0x6c62_272e_07bb_0142);
    for i in (1..pairs.len()).rev() {
        let j = rng.next_usize(i + 1);
        pairs.swap(i, j);
    }

    let target_kicks = if g.seats >= 12 { 2 } else { 1 };
    let mut applied = 0usize;

    for (pi, &(d1, d2)) in pairs.iter().take(16).enumerate() {
        if applied >= target_kicks {
            break;
        }
        let kseed = seed ^ ((pi as u64 + 1) * 0x9e37_79b9);
        let cand_opt = kick_pair_candidate(g, assign, &county_dists, d1, d2, kseed);

        if let Some(cand) = cand_opt {
            let diff_cnt = cand
                .iter()
                .zip(assign.iter())
                .filter(|(&a, &b)| a != b)
                .count();
            if diff_cnt < 6 {
                continue;
            }
            let nc = g.cut_length(&cand);
            if nc <= cur_cut + slack_m
                && g.district_is_contiguous(&cand, d1)
                && g.district_is_contiguous(&cand, d2)
                && g.count_l1_splits(&cand) <= max_splits_allowed
                && g.satisfies_rule3(&cand, init_strict_r3)
                && (!init_r5 || g.satisfies_rule5(&cand))
            {
                if let Some(pl) = pool {
                    pl.record_plan(g, &cand);
                }
                *assign = cand;
                cur_cut = nc;
                applied += 1;
                for cd in &mut county_dists {
                    cd.clear();
                }
                for (v, &d) in assign.iter().enumerate() {
                    let c = g.macro_of_vtd[v];
                    if !county_dists[c].contains(&d) {
                        county_dists[c].push(d);
                    }
                }
            }
        }
    }
    applied > 0
}

/// Configurable Large Neighborhood Search (LNS) polish with intra-mega-county `ReCom`,
/// split-opening 2-opt, 3-district ruin-and-recreate, exhaustive border unit swaps, and
/// optional [`DistrictPool`] harvesting.
pub fn lns_polish_full_plan_with_opts(
    g: &StateGraph,
    assign: &mut Vec<usize>,
    opts: LnsOptions,
    cache: Option<&CarveCache>,
    pool: Option<&DistrictPool>,
) -> f64 {
    let mut cur_cut = g.cut_length(assign);
    let init_splits = g.count_l1_splits(assign);
    let max_splits_allowed = opts
        .max_splits
        .unwrap_or_else(|| {
            if opts.ultra {
                g.seats.saturating_sub(1)
            } else {
                init_splits
            }
        })
        .max(init_splits);
    let ctx = LnsCtx {
        g,
        strict_rule5: opts.strict_rule5,
        ultra: opts.ultra,
        max_splits_allowed,
        init_strict_r3: g.satisfies_rule3(assign, true),
        init_r5: opts.strict_rule5 && g.satisfies_rule5(assign),
        t_start: Instant::now(),
        limit_s: opts.limit_s,
        cache,
        pool,
    };

    let (db_a, db_d, db_e, db_b) = if opts.ultra {
        (300_000, 260_000, 260_000, 180_000)
    } else if g.seats >= 13 {
        (25_000, 20_000, 30_000, 12_000)
    } else {
        (250_000, 200_000, 150_000, 150_000)
    };

    for round in 0..opts.max_rounds {
        if ctx.timed_out() {
            break;
        }
        let mut county_dists: Vec<Vec<usize>> = vec![Vec::new(); g.n_macro];
        let mut dist_pops = vec![0i64; g.seats];
        for v in 0..g.n {
            let m = g.macro_of_vtd[v];
            let d = assign[v];
            if !county_dists[m].contains(&d) {
                county_dists[m].push(d);
            }
            dist_pops[d] += g.pop[v];
        }

        if lns_pass_vtd_border_polish(&ctx, assign, &county_dists, &dist_pops, &mut cur_cut) {
            continue;
        }

        let r_seed_a = opts.seed ^ ((round as u64) * 99_991);
        if lns_pass_recarve_split_counties(
            &ctx,
            assign,
            &county_dists,
            &dist_pops,
            &mut cur_cut,
            db_a,
            r_seed_a,
        ) {
            continue;
        }

        let r_seed_e = opts.seed ^ ((round as u64) * 53_173);
        if lns_pass_multi_split_pair(&ctx, assign, &county_dists, &mut cur_cut, db_e, r_seed_e) {
            continue;
        }

        let r_seed_d = opts.seed ^ ((round as u64) * 31_337);
        if lns_pass_2opt_recom(&ctx, assign, &county_dists, &mut cur_cut, db_d, r_seed_d) {
            continue;
        }

        let r_seed_h = opts.seed ^ ((round as u64) * 41_117);
        if lns_pass_open_split_2opt(
            &ctx,
            assign,
            &county_dists,
            &mut cur_cut,
            db_d / 2,
            r_seed_h,
        ) {
            continue;
        }

        if lns_pass_cyclic_ejection(&ctx, assign, &county_dists, &mut cur_cut) {
            continue;
        }

        let r_seed_b = opts.seed ^ ((round as u64) * 777);
        if lns_pass_county_shift(&ctx, assign, &county_dists, &mut cur_cut, db_b, r_seed_b) {
            continue;
        }

        if lns_pass_water_units(&ctx, assign, &mut cur_cut) {
            continue;
        }

        let r_seed_f = opts.seed ^ ((round as u64) * 19_997);
        if !lns_pass_3opt_ruin_recreate(&ctx, assign, &mut cur_cut, r_seed_f) {
            break;
        }
    }

    cur_cut
}

struct EjectionEdge {
    delta_cut: f64,
    vtds: Vec<usize>,
}

fn find_negative_cycle(k: usize, edges: &[(usize, usize, f64)]) -> Option<Vec<(usize, usize)>> {
    if k < 3 || edges.is_empty() {
        return None;
    }
    let mut dist = vec![0.0f64; k];
    let mut parent = vec![usize::MAX; k];
    let mut relaxed: Vec<usize> = Vec::new();

    for iter in 0..k {
        let mut any = false;
        if iter + 1 == k {
            relaxed.clear();
        }
        for &(u, v, w) in edges {
            if dist[u] + w < dist[v] - 1e-3 {
                dist[v] = dist[u] + w;
                parent[v] = u;
                any = true;
                if iter + 1 == k {
                    relaxed.push(v);
                }
            }
        }
        if !any {
            return None;
        }
    }

    let mut seen_anchor = vec![false; k];
    for start_v in relaxed {
        let mut cur = start_v;
        for _ in 0..k {
            cur = parent[cur];
            if cur == usize::MAX {
                break;
            }
        }
        if cur == usize::MAX || seen_anchor[cur] {
            continue;
        }
        seen_anchor[cur] = true;
        let start = cur;
        let mut cycle_nodes = vec![start];
        cur = parent[start];
        while cur != start && cycle_nodes.len() <= 8 {
            if cur == usize::MAX {
                break;
            }
            cycle_nodes.push(cur);
            cur = parent[cur];
        }
        if cur == start && (3..=6).contains(&cycle_nodes.len()) {
            cycle_nodes.reverse();
            let mut cycle_edges = Vec::with_capacity(cycle_nodes.len());
            for i in 0..cycle_nodes.len() {
                cycle_edges.push((cycle_nodes[i], cycle_nodes[(i + 1) % cycle_nodes.len()]));
            }
            return Some(cycle_edges);
        }
    }
    None
}

fn evaluate_ejection_unit(
    g: &StateGraph,
    assign: &mut [usize],
    vtds: &[usize],
    d1: usize,
    best_edges: &mut BTreeMap<(usize, usize), EjectionEdge>,
) {
    let mut w_same = 0.0;
    let mut w_to: BTreeMap<usize, f64> = BTreeMap::new();
    let vset: HashSet<usize> = vtds.iter().copied().collect();
    for &u in vtds {
        for e in &g.adj[u] {
            if vset.contains(&e.to) {
                continue;
            }
            let dn = assign[e.to];
            if dn == d1 {
                w_same += e.w;
            } else {
                *w_to.entry(dn).or_insert(0.0) += e.w;
            }
        }
    }
    let Some(&first_d2) = w_to.keys().next() else {
        return;
    };
    for &v in vtds {
        assign[v] = first_d2;
    }
    let stays_contig = g.district_is_contiguous(assign, d1);
    for &v in vtds {
        assign[v] = d1;
    }
    if !stays_contig {
        return;
    }
    for (d2, wt) in w_to {
        let dc = w_same - wt;
        let replace = best_edges
            .get(&(d1, d2))
            .is_none_or(|cur| dc + 1e-6 < cur.delta_cut);
        if replace {
            best_edges.insert(
                (d1, d2),
                EjectionEdge {
                    delta_cut: dc,
                    vtds: vtds.to_vec(),
                },
            );
        }
    }
}

fn collect_ejection_edges_for_quantum(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    lo_q: i64,
    hi_q: i64,
    scratch: &mut [usize],
) -> BTreeMap<(usize, usize), EjectionEdge> {
    let mut best_edges: BTreeMap<(usize, usize), EjectionEdge> = BTreeMap::new();
    for c in 0..g.n_macro {
        if g.macro_is_water[c] {
            continue;
        }
        if county_dists[c].len() == 1 {
            if g.req_whole_seats.get(c).copied().unwrap_or(0) == 0
                && (lo_q..=hi_q).contains(&g.macro_pop[c])
            {
                let d1 = county_dists[c][0];
                evaluate_ejection_unit(g, scratch, &g.macro_vtds[c], d1, &mut best_edges);
            }
        } else if county_dists[c].len() >= 2 {
            let r5 = build_county_rule5_units(g, c);
            for unit in &r5.atomic_units {
                if unit.is_empty() {
                    continue;
                }
                let d1 = assign[unit[0]];
                if unit.iter().all(|&v| assign[v] == d1) {
                    let upop: i64 = unit.iter().map(|&v| g.pop[v]).sum();
                    if (lo_q..=hi_q).contains(&upop) {
                        evaluate_ejection_unit(g, scratch, unit, d1, &mut best_edges);
                    }
                }
            }
            for &v in &r5.free_vtds {
                if (lo_q..=hi_q).contains(&g.pop[v]) {
                    evaluate_ejection_unit(g, scratch, &[v], assign[v], &mut best_edges);
                }
            }
        }
    }
    best_edges
}

/// Pass I: Cyclic Ejection Chains (Bellman-Ford multi-district population flow transfers, L=3..6).
fn lns_pass_cyclic_ejection(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
) -> bool {
    let g = ctx.g;
    if g.seats < 3 || !ctx.ultra {
        return false;
    }

    let mut quanta: Vec<i64> = vec![8_000, 22_000, 55_000, 110_000];
    let mut border_cpops: Vec<i64> = (0..g.n_macro)
        .filter(|&c| {
            county_dists[c].len() == 1
                && !g.macro_is_water[c]
                && g.req_whole_seats.get(c).copied().unwrap_or(0) == 0
                && (2_500..=250_000).contains(&g.macro_pop[c])
        })
        .map(|c| g.macro_pop[c])
        .collect();
    border_cpops.sort_unstable();
    border_cpops.dedup();
    for step_idx in 0..4usize {
        if !border_cpops.is_empty() {
            quanta.push(border_cpops[(step_idx * border_cpops.len()) / 4]);
        }
    }
    quanta.sort_unstable();
    quanta.dedup();

    let mut scratch = assign.clone();
    for q in quanta {
        if ctx.timed_out() {
            break;
        }
        let pop_band = (g.hi_pop - g.lo_pop).max(1);
        let tol = (q / 12).min(pop_band * 2).max(pop_band);
        let best_edges = collect_ejection_edges_for_quantum(
            g,
            assign,
            county_dists,
            (q - tol).max(1),
            q + tol,
            &mut scratch,
        );
        let bf_edges: Vec<(usize, usize, f64)> = best_edges
            .iter()
            .map(|(&(u, v), e)| (u, v, e.delta_cut))
            .collect();
        let Some(cycle) = find_negative_cycle(g.seats, &bf_edges) else {
            continue;
        };

        let mut cand = assign.clone();
        let mut touched = HashSet::new();
        let mut disjoint = true;
        for &(d1, d2) in &cycle {
            let Some(edge) = best_edges.get(&(d1, d2)) else {
                disjoint = false;
                break;
            };
            for &v in &edge.vtds {
                if !touched.insert(v) {
                    disjoint = false;
                    break;
                }
                cand[v] = d2;
            }
        }
        if !disjoint {
            continue;
        }
        let mut pops = vec![0i64; g.seats];
        for (v, &d) in cand.iter().enumerate() {
            pops[d] += g.pop[v];
        }
        if pops.iter().any(|&p| p < g.lo_pop || p > g.hi_pop) {
            continue;
        }
        if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
            ctx.accept(assign, cur_cut, cand, nc);
            return true;
        }
    }
    false
}

/// Exact 2-district Large Neighborhood Search (LNS) polish on a valid VTD plan.
///
/// Runs complementary passes per round (border swaps, 2-way split county re-carving,
/// intra-mega-county 2-opt `ReCom`, cross-county 2-opt `ReCom`, county-shift LNS, and water
/// reassignment) while strictly preserving Rules 1–5.
pub fn lns_polish_full_plan(
    g: &StateGraph,
    assign: &mut Vec<usize>,
    strict_rule5: bool,
    max_rounds: usize,
    seed: u64,
    cache: Option<&CarveCache>,
) -> f64 {
    let limit_s = if g.seats >= 25 {
        30.0
    } else if g.seats >= 13 {
        22.0
    } else {
        60.0
    };
    lns_polish_full_plan_with_opts(
        g,
        assign,
        LnsOptions {
            strict_rule5,
            max_splits: None,
            max_rounds,
            limit_s,
            ultra: false,
            seed,
        },
        cache,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carve_cache_stores_and_retrieves_entries() {
        let cache = CarveCache::new();
        assert!(cache.get(123).is_none());
        cache.insert(
            123,
            Some(CountyCarveResult {
                vtd_side: vec![(0, 0), (1, 1)],
                pop_a: 500,
                cost: 42.5,
                contig_l2_splits: 0,
            }),
        );
        let hit = cache.get(123);
        assert!(hit.is_some());
        if let Some(Some(res)) = hit {
            assert_eq!(res.pop_a, 500);
            assert!((res.cost - 42.5).abs() < 1e-9);
        }
    }

    #[test]
    fn bellman_ford_detects_negative_3cycle() {
        let edges = vec![(0, 1, 5.0), (1, 2, -10.0), (2, 0, 2.0), (0, 2, 10.0)];
        let cyc = find_negative_cycle(3, &edges);
        assert_eq!(cyc.as_ref().map(Vec::len), Some(3));

        let pos_edges = vec![(0, 1, 5.0), (1, 2, 2.0), (2, 0, 1.0)];
        assert!(find_negative_cycle(3, &pos_edges).is_none());
    }
}
