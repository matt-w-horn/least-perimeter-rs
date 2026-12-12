//! Micro-level Rule 5 county carving, memoization cache, and 2-district LNS polishing.
//!
//! Carves split Level-1 counties/towns at the VTD level while preserving Rule 5 sub-units
//! and indivisible enclaves, then polishes complete plans via four complementary Large
//! Neighborhood Search (Shaw, 1998) and exact 2-opt `ReCom` (`DeFord`, Duchin & Solomon, 2021)
//! passes backed by planar Dual-A*.

use crate::dual_cut::{
    build_subproblem_from_vtd_groups, solve_dual_astar, solve_primal_2way, CutSolution,
    SubProblemSpec,
};
use crate::graph::StateGraph;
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

    /// Inserts a carve result up to the cache cap (`8,192` entries).
    pub fn insert(&self, key: u64, val: Option<CountyCarveResult>) {
        let mut guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() < 8_192 {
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
    let mut comps = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();
    for &s in ext_set {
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

fn auto_pin_detached_exclaves(prob: &mut crate::dual_cut::SubProblem) {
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

    let eff_restarts = if m > 1200 {
        restarts.min(3)
    } else if m > 800 {
        restarts.min(5)
    } else if m > 350 {
        restarts.min(9)
    } else if m > 200 {
        restarts.min(14)
    } else {
        restarts
    };
    let eff_iters = if m > 1200 {
        3500
    } else if m > 800 {
        4500
    } else if m > 350 {
        5000
    } else {
        iters.min(5500)
    };
    let primal = solve_primal_2way(&prob, eff_restarts, eff_iters, seed);
    let da_cap = if ctx.g.seats >= 13 { 180 } else { 350 };
    if dbudget > 0 && m <= da_cap {
        solve_dual_astar(&prob, primal, dbudget)
    } else {
        primal
    }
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
    let cand_cap = if g.seats >= 13 {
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
        if g.seats >= 13 {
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

fn build_2opt_recom_grouping(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    d1: usize,
    d2: usize,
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
            if ds.len() == 2 && !g.macro_is_water[c] {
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
    if split_strict.len() > 1 {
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

    if let Some(&c_sp) = split_strict.first() {
        let r5 = build_county_rule5_units(g, c_sp);
        if r5.atomic_units.is_empty() {
            for &v in &g.macro_vtds[c_sp] {
                vg[v] = m as i32;
                pinned_vec.push(-1);
                m += 1;
            }
        } else {
            for (ui, unit) in r5.atomic_units.iter().enumerate() {
                let first_d = assign[unit[0]];
                let is_cur_split =
                    !r5.atomic_indiv[ui] && unit.iter().any(|&v| assign[v] != first_d);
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

    (2..=350).contains(&m).then_some((vg, pinned_vec, m))
}

fn exact_2opt_recom_pair(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    d1: usize,
    d2: usize,
    dual_budget: usize,
    seed: u64,
) -> Option<Vec<usize>> {
    let (vg, pinned_vec, m) = build_2opt_recom_grouping(g, assign, county_dists, d1, d2)?;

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
            vtd_group: &vg,
            m,
            lo_a,
            hi_a,
            pinned: pinned_vec,
            require_touch_a: false,
            require_touch_b: false,
        },
    );

    let mut init_side = vec![0u8; m];
    for v in 0..g.n {
        if vg[v] >= 0 {
            init_side[vg[v] as usize] = u8::from(assign[v] != d1);
        }
    }
    let init_sol = prob.is_feasible(&init_side).map_or_else(
        || solve_primal_2way(&prob, 16, 2000, seed),
        |pa| {
            let c = prob.eval_cost(&init_side);
            Some(CutSolution {
                side: init_side,
                pop_a: pa,
                cost: c,
                proven_optimal: false,
            })
        },
    );
    let init_cost = init_sol.as_ref().map_or(f64::INFINITY, |s| s.cost);

    let sol = solve_dual_astar(&prob, init_sol, dual_budget)?;
    if sol.cost + 1e-6 >= init_cost {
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

struct LnsCtx<'a> {
    g: &'a StateGraph,
    strict_rule5: bool,
    max_splits_allowed: usize,
    init_strict_r3: bool,
    init_r5: bool,
    t_start: Instant,
    limit_s: f64,
    cache: Option<&'a CarveCache>,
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
    for c in 0..g.n_macro {
        if ctx.timed_out() {
            break;
        }
        if county_dists[c].len() != 2 || g.macro_is_water[c] {
            continue;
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
                *assign = cand;
                *cur_cut = nc;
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
            round_seed ^ (pi as u64 * 97),
        ) {
            if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                *assign = cand;
                *cur_cut = nc;
                return true;
            }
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
                    *assign = temp_assign;
                    *cur_cut = nc;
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
                        *assign = cand;
                        *cur_cut = nc;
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

/// Exact 2-district Large Neighborhood Search (LNS) polish on a valid VTD plan.
///
/// Runs four passes per round:
/// - **Pass A**: Re-carve every county split strictly between 2 districts (Dual-A* + Dinic).
/// - **Pass D**: Exact 2-opt planar Dual-A* `ReCom` across every adjacent district pair.
/// - **Pass B**: County-shift LNS (unsplit one county and split a neighboring donor county).
/// - **Pass C**: Reassign offshore water VTD groups (`l1 == -1`).
///
/// Strictly preserves Rules 1–5 (never increases county splits or breaks contiguity/Rule 3/Rule 5).
pub fn lns_polish_full_plan(
    g: &StateGraph,
    assign: &mut Vec<usize>,
    strict_rule5: bool,
    max_rounds: usize,
    seed: u64,
    cache: Option<&CarveCache>,
) -> f64 {
    let mut cur_cut = g.cut_length(assign);
    let ctx = LnsCtx {
        g,
        strict_rule5,
        max_splits_allowed: g.count_l1_splits(assign),
        init_strict_r3: g.satisfies_rule3(assign, true),
        init_r5: strict_rule5 && g.satisfies_rule5(assign),
        t_start: Instant::now(),
        limit_s: if g.seats >= 25 {
            30.0
        } else if g.seats >= 13 {
            22.0
        } else {
            60.0
        },
        cache,
    };

    let db_a = if g.seats >= 13 { 25_000 } else { 250_000 };
    let db_d = if g.seats >= 13 { 20_000 } else { 200_000 };
    let db_b = if g.seats >= 13 { 12_000 } else { 150_000 };

    for round in 0..max_rounds {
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

        let r_seed_a = seed ^ ((round as u64) * 99_991);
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

        let r_seed_d = seed ^ ((round as u64) * 31_337);
        if lns_pass_2opt_recom(&ctx, assign, &county_dists, &mut cur_cut, db_d, r_seed_d) {
            continue;
        }

        let r_seed_b = seed ^ ((round as u64) * 777);
        if lns_pass_county_shift(&ctx, assign, &county_dists, &mut cur_cut, db_b, r_seed_b) {
            continue;
        }

        if !lns_pass_water_units(&ctx, assign, &mut cur_cut) {
            break;
        }
    }

    cur_cut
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
}
