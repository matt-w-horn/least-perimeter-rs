//! Micro-level Rule 5 county carving, budget-aware memoization cache, and LNS polishing.
//!
//! Carves split Level-1 counties/towns at the VTD level under the Dec 15 FAQ (Rule 5 MCD
//! preservation in the 11 congruent MCD states, zero-L2 fast path in the 30 non-MCD states),
//! then polishes complete plans via complementary Large Neighborhood Search (Shaw, 1998),
//! exact Dinic `s`-`t` min-cut water assignment (Dinic, 1970), block-bridging split-opening
//! 2-opt `ReCom` (`DeFord`, Duchin & Solomon, 2021), bounded cyclic ejection chains, and
//! multi-basin Iterated Local Search.

use crate::dual_cut::{
    CutSolution, Rng, SubProblem, SubProblemSpec, build_subproblem_from_vtd_groups,
    solve_dual_astar, solve_multilevel_2way, solve_primal_2way,
};
use crate::graph::StateGraph;
use crate::maxflow::Dinic;
use crate::power_diagram::solve_geodesic_power_diagram;
use crate::rule3::{DistrictPool, repartition_3seat_subgraph};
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

/// Exact canonical cache key for 2-way county carving (collision-free `Eq + Hash`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CarveKey {
    county: usize,
    eff_lo: i64,
    eff_hi: i64,
    border_sig: Vec<(usize, u8)>,
}

/// Thread-safe, collision-free, budget-aware memoization cache for county carvings.
#[derive(Debug)]
pub struct CarveCache {
    map: Mutex<HashMap<CarveKey, (usize, Option<CountyCarveResult>)>>,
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

    /// Builds an exact canonical boundary key invariant to districts outside `req.county`'s border.
    #[must_use]
    pub fn key_2way(
        g: &StateGraph,
        req: &Carve2WayRequest<'_>,
        eff_lo: i64,
        eff_hi: i64,
    ) -> CarveKey {
        let mut border_sig = Vec::new();
        for &v in &g.macro_vtds[req.county] {
            let mut flags = 0u8;
            for e in &g.adj[v] {
                if req.ext_a_vtds.contains(&e.to) {
                    flags |= 1;
                }
                if req.ext_b_vtds.contains(&e.to) {
                    flags |= 2;
                }
            }
            if flags != 0 {
                border_sig.push((v, flags));
            }
        }
        CarveKey {
            county: req.county,
            eff_lo,
            eff_hi,
            border_sig,
        }
    }

    /// Retrieves a cached carve result iff it was computed with at least `min_budget`.
    #[must_use]
    pub fn get(&self, key: &CarveKey, min_budget: usize) -> Option<Option<CountyCarveResult>> {
        let guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        guard
            .get(key)
            .filter(|(b, _)| *b >= min_budget)
            .map(|(_, val)| val.clone())
    }

    /// Inserts or upgrades a cached carve result (up to 65,536 entries).
    pub fn insert(&self, key: CarveKey, budget: usize, val: Option<CountyCarveResult>) {
        let mut guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((old_b, old_val)) = guard.get_mut(&key) {
            let preserve_hit = old_val.is_some() && val.is_none();
            if budget >= *old_b && !preserve_hit {
                *old_b = budget;
                *old_val = val;
            }
        } else if guard.len() < 65_536 {
            guard.insert(key, (budget, val));
        }
    }
}

/// Returns `(l2_ids, free_vtds)` for `county`, short-circuiting in O(1) when `g.n_l2 == 0`.
fn county_l2_partition(g: &StateGraph, county: usize) -> (&[usize], Vec<usize>) {
    if g.n_l2 == 0 || county >= g.n_l1 || g.l1_l2s[county].is_empty() {
        return (&[], Vec::new());
    }
    let free_vtds: Vec<usize> = g.macro_vtds[county]
        .iter()
        .copied()
        .filter(|&v| g.l2[v] < 0)
        .collect();
    (&g.l1_l2s[county], free_vtds)
}

/// Precomputes calibrated internal split perimeter estimates in parallel for Macro SA.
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
        .filter(|&c| {
            !g.macro_is_water[c]
                && !g.pop_exempt_whole_l1[c]
                && g.macro_vtds[c].len() >= 4
                && g.macro_pop[c] >= 5_000
        })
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
                        dual_budget: 40_000,
                        seed: seed ^ (c as u64 * 0x9e37_79b9),
                    };
                    if let Some(r) = carve_county_2way(g, &req, None)
                        && r.cost > 100.0
                    {
                        slot.push((c, r.cost));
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

fn connected_vtd_components(g: &StateGraph, vtds: &[usize]) -> Vec<Vec<usize>> {
    if vtds.len() <= 1 {
        return if vtds.is_empty() {
            Vec::new()
        } else {
            vec![vtds.to_vec()]
        };
    }
    let vset: HashSet<usize> = vtds.iter().copied().collect();
    let mut seen: HashSet<usize> = HashSet::with_capacity(vtds.len());
    let mut comps = Vec::new();
    for &start in vtds {
        if !seen.insert(start) {
            continue;
        }
        let mut comp = Vec::new();
        let mut stk = vec![start];
        while let Some(u) = stk.pop() {
            comp.push(u);
            for e in &g.adj[u] {
                if vset.contains(&e.to) && seen.insert(e.to) {
                    stk.push(e.to);
                }
            }
        }
        comps.push(comp);
    }
    comps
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
        if touching.len() == 1
            && let Some(&u) = touching.iter().next()
            && pinned[u] == -1
        {
            pinned[u] = side_pin;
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
        if high_budget { 5000 } else { 3500 }
    } else if m > 800 {
        if high_budget { 5500 } else { 4500 }
    } else if m > 350 {
        if high_budget { 6000 } else { 5000 }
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

/// Carves a single split Level-1 unit into two contiguous pieces enforcing Rule 5 MCD preservation,
/// with optional collision-free budget-aware [`CarveCache`] memoization.
#[must_use]
pub fn carve_county_2way(
    g: &StateGraph,
    req: &Carve2WayRequest<'_>,
    cache: Option<&CarveCache>,
) -> Option<CountyCarveResult> {
    if g.macro_vtds[req.county].len() < 2
        || (req.county < g.n_l1 && g.pop_exempt_whole_l1[req.county])
    {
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
        if let Some(hit) = cc.get(&k, req.dual_budget) {
            return hit;
        }
        Some(k)
    } else {
        None
    };

    let (result, timed_out) = carve_county_2way_uncached(g, req, eff_lo, eff_hi);
    // Never poison the cache with a wall-clock-truncated search!
    if let (Some(cc), Some(k)) = (cache, ckey)
        && !timed_out
    {
        cc.insert(k, req.dual_budget, result.clone());
    }
    result
}

fn carve_county_2way_uncached(
    g: &StateGraph,
    req: &Carve2WayRequest<'_>,
    eff_lo: i64,
    eff_hi: i64,
) -> (Option<CountyCarveResult>, bool) {
    let c_vtds = &g.macro_vtds[req.county];
    let mut base_group = vec![-1i32; g.n];
    for &v in req.ext_a_vtds {
        base_group[v] = -2;
    }
    for &v in req.ext_b_vtds {
        base_group[v] = -3;
    }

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

    let (l2_ids, free_vtds) = county_l2_partition(g, req.county);
    if l2_ids.is_empty() {
        let mut vg = base_group;
        for (i, &v) in c_vtds.iter().enumerate() {
            vg[v] = i as i32;
        }
        let iters = if c_vtds.len() <= 150 { 3000 } else { 5500 };
        let Some(sol) = solve_county_grouping(
            &ctx,
            &vg,
            c_vtds.len(),
            20,
            iters,
            req.dual_budget,
            req.seed,
        ) else {
            return (None, false);
        };
        let vtd_side = c_vtds
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, sol.side[i]))
            .collect();
        return (
            Some(CountyCarveResult {
                vtd_side,
                pop_a: sol.pop_a,
                cost: sol.cost,
            }),
            false,
        );
    }

    let t_carve = Instant::now();
    let best_0 = try_zero_subunit_split(&ctx, c_vtds, &base_group, l2_ids, &free_vtds, req);
    try_single_subunit_splits(
        &ctx,
        c_vtds,
        &base_group,
        l2_ids,
        &free_vtds,
        req,
        best_0,
        t_carve,
    )
}

fn try_zero_subunit_split(
    ctx: &GroupingSolveCtx<'_>,
    c_vtds: &[usize],
    base_group: &[i32],
    l2_ids: &[usize],
    free_vtds: &[usize],
    req: &Carve2WayRequest<'_>,
) -> Option<CountyCarveResult> {
    let mut vg = base_group.to_vec();
    let mut m = 0usize;
    for &s2 in l2_ids {
        let vs = &ctx.g.l2_vtds[s2];
        if vs.is_empty() {
            continue;
        }
        for &v in vs {
            vg[v] = m as i32;
        }
        m += 1;
    }
    for &v in free_vtds {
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
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Internal helper threading county carve context and wall-clock guard"
)]
fn try_single_subunit_splits(
    ctx: &GroupingSolveCtx<'_>,
    c_vtds: &[usize],
    base_group: &[i32],
    l2_ids: &[usize],
    free_vtds: &[usize],
    req: &Carve2WayRequest<'_>,
    mut best: Option<CountyCarveResult>,
    t_carve: Instant,
) -> (Option<CountyCarveResult>, bool) {
    let g = ctx.g;
    // Seam-guided MCD ranking: prioritize MCDs touching BOTH external borders (tier 2),
    // then either external border (tier 1), then interior MCDs (tier 0), tie-broken by pop.
    let mut candidates: Vec<(u8, i64, usize)> = l2_ids
        .iter()
        .copied()
        .filter_map(|s2| {
            let unit = &g.l2_vtds[s2];
            if unit.len() < 2 {
                return None;
            }
            let mut ta = false;
            let mut tb = false;
            let mut p = 0i64;
            for &v in unit {
                p += g.pop[v];
                for e in &g.adj[v] {
                    if req.ext_a_vtds.contains(&e.to) {
                        ta = true;
                    }
                    if req.ext_b_vtds.contains(&e.to) {
                        tb = true;
                    }
                }
            }
            let tier = u8::from(ta) + u8::from(tb);
            Some((tier, p, s2))
        })
        .collect();
    candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let high_budget = req.dual_budget >= 120_000;
    let cand_cap = if high_budget {
        24
    } else if g.seats >= 13 {
        if c_vtds.len() > 200 { 8 } else { 12 }
    } else {
        24
    };
    candidates.truncate(cand_cap);

    let mut timed_out = false;
    for (ci, &(_, _, split_s2)) in candidates.iter().enumerate() {
        if g.seats >= 13 && !high_budget {
            let el = t_carve.elapsed().as_secs_f64();
            if (best.is_some() && el >= 3.0) || el >= 7.5 {
                timed_out = true;
                break;
            }
        }
        let mut vg = base_group.to_vec();
        let mut m = 0usize;
        for &s2 in l2_ids {
            let vs = &g.l2_vtds[s2];
            if vs.is_empty() {
                continue;
            }
            if s2 == split_s2 {
                for &v in vs {
                    vg[v] = m as i32;
                    m += 1;
                }
            } else {
                for &v in vs {
                    vg[v] = m as i32;
                }
                m += 1;
            }
        }
        for &v in free_vtds {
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
        if let Some(sol) = solve_county_grouping(ctx, &vg, m, restarts, iters, db, sol_seed)
            && best.as_ref().is_none_or(|b| sol.cost + 1e-6 < b.cost)
        {
            let vtd_side = c_vtds
                .iter()
                .map(|&v| (v, sol.side[vg[v] as usize]))
                .collect();
            best = Some(CountyCarveResult {
                vtd_side,
                pop_a: sol.pop_a,
                cost: sol.cost,
            });
        }
    }
    (best, timed_out)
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
            if let Some(d2) = d_nb
                && d2 != dv
            {
                tot_c += e.w;
            }
        }
    }
    tot_c
}

/// Carves a county split across `k_c >= 2` districts sequentially, enforcing Rule 5 MCD
/// preservation and DRA contiguity.
#[must_use]
pub fn carve_county_kway(
    g: &StateGraph,
    county: usize,
    parts: &[KWayPart],
    dual_budget: usize,
    seed: u64,
    cache: Option<&CarveCache>,
) -> Option<Vec<(usize, usize)>> {
    if parts.len() < 2 {
        return None;
    }
    let c_pop = g.macro_pop[county];
    if parts.len() == 2 {
        // Intersect Side A bounds with complementary Side B bounds!
        let eff_lo = parts[0].lo_pop.max(c_pop - parts[1].hi_pop).max(0);
        let eff_hi = parts[0].hi_pop.min(c_pop - parts[1].lo_pop).min(c_pop);
        if eff_lo > eff_hi {
            return None;
        }
        let req = Carve2WayRequest {
            county,
            ext_a_vtds: &parts[0].ext_vtds,
            ext_b_vtds: &parts[1].ext_vtds,
            lo_a: eff_lo,
            hi_a: eff_hi,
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
        let eff_lo = p0.lo_pop.max(c_pop - rest_hi).max(0);
        let eff_hi = p0.hi_pop.min(c_pop - rest_lo).min(c_pop);
        if eff_lo > eff_hi {
            continue;
        }
        let req = Carve2WayRequest {
            county,
            ext_a_vtds: &p0.ext_vtds,
            ext_b_vtds: &ext_rest,
            lo_a: eff_lo,
            hi_a: eff_hi,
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
    if g.n_l2 == 0 {
        rem_free.extend_from_slice(rem_vtds);
    } else {
        for &v in rem_vtds {
            let s2 = g.l2[v];
            if s2 >= 0 {
                rem_by_l2.entry(s2 as usize).or_default().push(v);
            } else {
                rem_free.push(v);
            }
        }
    }

    let mut l2_keys: Vec<usize> = rem_by_l2.keys().copied().collect();
    l2_keys
        .sort_by_key(|&k| std::cmp::Reverse(rem_by_l2[&k].iter().map(|&v| g.pop[v]).sum::<i64>()));
    l2_keys.truncate(16);

    let mut best_rem: Option<CutSolution> = None;
    let mut best_vg: Vec<i32> = Vec::new();

    for try_split in 0..=l2_keys.len() {
        let split_key = if try_split == 0 {
            usize::MAX
        } else {
            l2_keys[try_split - 1]
        };
        if split_key != usize::MAX && rem_by_l2[&split_key].len() < 2 {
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
            solve_dual_astar(&prob, pr, dual_budget).best
        } else {
            pr
        };
        if let Some(s) = sol
            && best_rem.as_ref().is_none_or(|b| s.cost + 1e-6 < b.cost)
        {
            best_rem = Some(s);
            best_vg = cur_vg;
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
    let tail = carve_vtd_subset_kway(g, &next_rem, &parts[1..], dual_budget, seed ^ 0xABCD)?;
    out.extend(tail);
    Some(out)
}

#[derive(Clone, Copy)]
struct RecomPairSpec {
    d1: usize,
    d2: usize,
    collapse_all_l2: bool,
    extra_split_county: Option<usize>,
    max_m: usize,
}

fn build_2opt_recom_grouping(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    spec: RecomPairSpec,
) -> Option<(Vec<i32>, Vec<i8>, usize)> {
    let mut strict_c = Vec::new();
    let mut split_strict = Vec::new();
    let mut pinned_1 = Vec::new();
    let mut pinned_2 = Vec::new();

    for (c, ds) in county_dists.iter().enumerate() {
        let has1 = ds.contains(&spec.d1);
        let has2 = ds.contains(&spec.d2);
        if !has1 && !has2 {
            continue;
        }
        if c < g.n_l1 && g.pop_exempt_whole_l1[c] {
            return None;
        }
        if ds.iter().all(|&d| d == spec.d1 || d == spec.d2) {
            if (ds.len() == 2 || spec.extra_split_county == Some(c)) && !g.macro_is_water[c] {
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

    // Decompose pinned VTDs into connected components so disjoint pinned counties never
    // create a non-planar hyper-vertex in the contracted dual graph!
    for (pin_cs, target_d, pin_side) in [(&pinned_1, spec.d1, 0i8), (&pinned_2, spec.d2, 1i8)] {
        let mut pin_vtds = Vec::new();
        for &c in pin_cs {
            for &v in &g.macro_vtds[c] {
                if assign[v] == target_d {
                    pin_vtds.push(v);
                }
            }
        }
        for comp in connected_vtd_components(g, &pin_vtds) {
            for v in comp {
                vg[v] = m as i32;
            }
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
        let (l2_ids, free_vtds) = county_l2_partition(g, c_sp);
        if l2_ids.is_empty() {
            for &v in &g.macro_vtds[c_sp] {
                vg[v] = m as i32;
                pinned_vec.push(-1);
                m += 1;
            }
        } else {
            let open_expand_s2 = if spec.extra_split_county == Some(c_sp) && !spec.collapse_all_l2 {
                l2_ids
                    .iter()
                    .copied()
                    .filter(|&s2| g.l2_vtds[s2].len() >= 2)
                    .max_by_key(|&s2| g.l2_vtds[s2].iter().map(|&v| g.pop[v]).sum::<i64>())
            } else {
                None
            };
            for &s2 in l2_ids {
                let unit = &g.l2_vtds[s2];
                if unit.is_empty() {
                    continue;
                }
                let first_d = assign[unit[0]];
                let is_cur_split = !spec.collapse_all_l2
                    && (unit.iter().any(|&v| assign[v] != first_d) || open_expand_s2 == Some(s2));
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
            for v in free_vtds {
                vg[v] = m as i32;
                pinned_vec.push(-1);
                m += 1;
            }
        }
    }

    (2..=spec.max_m).contains(&m).then_some((vg, pinned_vec, m))
}

#[derive(Clone, Copy)]
struct RecomSolveRun {
    m: usize,
    d1: usize,
    d2: usize,
    dual_budget: usize,
    ultra: bool,
    seed: u64,
}

fn solve_2opt_recom_grouping(
    g: &StateGraph,
    assign: &[usize],
    vg: &[i32],
    pinned_vec: Vec<i8>,
    run: RecomSolveRun,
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
            m: run.m,
            lo_a,
            hi_a,
            pinned: pinned_vec,
            require_touch_a: false,
            require_touch_b: false,
        },
    );

    let mut init_side = vec![0u8; run.m];
    let mut group_uniform = true;
    let mut seen_side = vec![2u8; run.m];
    for v in 0..g.n {
        if vg[v] >= 0 {
            let gi = vg[v] as usize;
            let s = u8::from(assign[v] != run.d1);
            if seen_side[gi] == 2 {
                seen_side[gi] = s;
                init_side[gi] = s;
            } else if seen_side[gi] != s {
                group_uniform = false;
            }
        }
    }
    let cur_pair_cut: f64 = g
        .edges
        .iter()
        .filter_map(|&(u, v, w)| (vg[u] >= 0 && vg[v] >= 0 && assign[u] != assign[v]).then_some(w))
        .sum();
    let init_side_ref = group_uniform.then_some(init_side.as_slice());

    let restarts = if run.ultra {
        if run.m <= 350 { 26 } else { 20 }
    } else if run.m <= 250 {
        12
    } else {
        8
    };
    let iters = if run.ultra {
        if run.m > 900 {
            28_000
        } else if run.m > 350 {
            18_000
        } else {
            10_000
        }
    } else {
        3_500
    };
    let da_cap = if run.ultra { 440 } else { 360 };
    // `solve_multilevel_2way` already runs `polish_seam_corridor_dual_astar` when `m > da_cap`.
    let sol = solve_multilevel_2way(
        &prob,
        init_side_ref,
        restarts,
        iters,
        run.dual_budget,
        da_cap,
        run.seed,
    )?;

    if sol.cost + 1e-6 >= cur_pair_cut {
        return None;
    }

    let mut cand = assign.to_vec();
    for v in 0..g.n {
        if vg[v] >= 0 {
            cand[v] = if sol.side[vg[v] as usize] == 0 {
                run.d1
            } else {
                run.d2
            };
        }
    }
    Some(cand)
}

fn exact_2opt_recom_pair(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    run: RecomSolveRun,
) -> Option<Vec<usize>> {
    let max_m = if run.ultra { 1800 } else { 350 };
    if let Some((vg, pinned_vec, m)) = build_2opt_recom_grouping(
        g,
        assign,
        county_dists,
        RecomPairSpec {
            d1: run.d1,
            d2: run.d2,
            collapse_all_l2: false,
            extra_split_county: None,
            max_m,
        },
    ) && let Some(cand) =
        solve_2opt_recom_grouping(g, assign, &vg, pinned_vec, RecomSolveRun { m, ..run })
    {
        return Some(cand);
    }
    // Zero-L2 fast path: skip redundant `collapse_all_l2 = true` pass when `g.n_l2 == 0`.
    if run.ultra
        && g.n_l2 > 0
        && let Some((vg, pinned_vec, m)) = build_2opt_recom_grouping(
            g,
            assign,
            county_dists,
            RecomPairSpec {
                d1: run.d1,
                d2: run.d2,
                collapse_all_l2: true,
                extra_split_county: None,
                max_m,
            },
        )
    {
        return solve_2opt_recom_grouping(
            g,
            assign,
            &vg,
            pinned_vec,
            RecomSolveRun {
                m,
                dual_budget: run.dual_budget / 2,
                seed: run.seed ^ 0x55aa_1234,
                ..run
            },
        );
    }
    None
}

/// Configuration for [`lns_polish_full_plan_with_opts`].
#[derive(Clone, Copy, Debug)]
pub struct LnsOptions {
    /// Maximum outer LNS rounds.
    pub max_rounds: usize,
    /// Wall-clock time limit in seconds.
    pub limit_s: f64,
    /// Enable ultra-mode passes (3-district ruin-and-recreate, deeper Dual-A* budgets, cyclic ejection).
    pub ultra: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

struct LnsCtx<'a> {
    g: &'a StateGraph,
    ultra: bool,
    t_start: Instant,
    limit_s: f64,
    cache: Option<&'a CarveCache>,
    pool: Option<&'a DistrictPool>,
}

impl LnsCtx<'_> {
    fn timed_out(&self) -> bool {
        self.t_start.elapsed().as_secs_f64() >= self.limit_s
    }

    fn remaining_s(&self) -> f64 {
        (self.limit_s - self.t_start.elapsed().as_secs_f64()).max(0.0)
    }

    fn is_legal_improvement(&self, cand: &[usize], cur_cut: f64) -> Option<f64> {
        let nc = self.g.cut_length(cand);
        if nc + 1e-6 < cur_cut && self.g.is_feasible_plan(cand) {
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
        .filter(|&c| {
            county_dists[c].len() == 2
                && !g.macro_is_water[c]
                && !(c < g.n_l1 && g.pop_exempt_whole_l1[c])
        })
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
    for &(u, v, _) in &g.edges {
        if assign[u] != assign[v] {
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
        if g.district_is_pop_exempt(assign, d1) || g.district_is_pop_exempt(assign, d2) {
            continue;
        }
        if let Some(cand) = exact_2opt_recom_pair(
            g,
            assign,
            county_dists,
            RecomSolveRun {
                m: 0,
                d1,
                d2,
                dual_budget: db_d,
                ultra: ctx.ultra,
                seed: round_seed ^ (pi as u64 * 97),
            },
        ) && let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut)
        {
            ctx.accept(assign, cur_cut, cand, nc);
            return true;
        }
    }
    false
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

    let (l2_ids, free_vtds) = county_l2_partition(g, c);
    if l2_ids.is_empty() {
        for (i, &v) in setup.sub_vtds.iter().enumerate() {
            vg[v] = i as i32;
        }
        return (vg, setup.sub_vtds.len());
    }

    let mut m = 0usize;
    let mut placed = HashSet::with_capacity(setup.sub_set.len());

    for &s2 in l2_ids {
        let in_sub: Vec<usize> = g.l2_vtds[s2]
            .iter()
            .copied()
            .filter(|v| setup.sub_set.contains(v))
            .collect();
        if in_sub.is_empty() {
            continue;
        }
        let first_d = assign[in_sub[0]];
        let is_cur_split = in_sub.iter().any(|&v| assign[v] != first_d);
        if !collapse_all && is_cur_split && in_sub.len() >= 2 {
            for v in in_sub {
                vg[v] = m as i32;
                placed.insert(v);
                m += 1;
            }
        } else {
            // Split disconnected fragments of `unit ∩ (d1 ∪ d2)` so dual graph stays planar!
            for comp in connected_vtd_components(g, &in_sub) {
                for v in comp {
                    vg[v] = m as i32;
                    placed.insert(v);
                }
                m += 1;
            }
        }
    }
    for v in free_vtds {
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

fn try_solve_intra_county_grouping(
    ctx: &LnsCtx<'_>,
    assign: &[usize],
    setup: &IntraCountyPairSetup,
    c: usize,
    collapse_all: bool,
    run: RecomSolveRun,
) -> Option<(Vec<usize>, f64)> {
    let g = ctx.g;
    let (vg, prob) = setup.build_problem(g, assign, c, collapse_all)?;
    let m = prob.m;

    let mut init_side = vec![0u8; m];
    let mut seen_side = vec![2u8; m];
    let mut uniform = true;
    for &v in &setup.sub_vtds {
        let gi = vg[v] as usize;
        let s = u8::from(assign[v] != run.d1);
        if seen_side[gi] == 2 {
            seen_side[gi] = s;
            init_side[gi] = s;
        } else if seen_side[gi] != s {
            uniform = false;
        }
    }
    let init_side_ref = uniform.then_some(init_side.as_slice());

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
    let sol = solve_multilevel_2way(
        &prob,
        init_side_ref,
        restarts,
        iters,
        run.dual_budget,
        da_cap,
        run.seed,
    )?;

    let mut cand = assign.to_vec();
    for &v in &setup.sub_vtds {
        cand[v] = if sol.side[vg[v] as usize] == 0 {
            run.d1
        } else {
            run.d2
        };
    }
    let cur_cut = g.cut_length(assign);
    let nc = ctx.is_legal_improvement(&cand, cur_cut)?;
    Some((cand, nc))
}

/// Pass E: Intra-mega-county and multi-split-county 2-opt `ReCom`.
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
        .filter(|&c| {
            county_dists[c].len() >= 3
                && !g.macro_is_water[c]
                && !(c < g.n_l1 && g.pop_exempt_whole_l1[c])
        })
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

        let has_l2 = g.n_l2 > 0 && c < g.n_l1 && !g.l1_l2s[c].is_empty();
        for (pi, &(d1, d2)) in pairs.iter().enumerate() {
            if ctx.timed_out() {
                break;
            }
            let Some(setup) = IntraCountyPairSetup::build(g, assign, c, d1, d2, 4) else {
                continue;
            };
            let pair_seed = round_seed ^ ((c as u64) * 7919 + (pi as u64) * 1009);
            if let Some((cand, nc)) = try_solve_intra_county_grouping(
                ctx,
                assign,
                &setup,
                c,
                false,
                RecomSolveRun {
                    m: 0,
                    d1,
                    d2,
                    dual_budget: db_e,
                    ultra: ctx.ultra,
                    seed: pair_seed,
                },
            ) {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
            if ctx.ultra
                && has_l2
                && let Some((cand, nc)) = try_solve_intra_county_grouping(
                    ctx,
                    assign,
                    &setup,
                    c,
                    true,
                    RecomSolveRun {
                        m: 0,
                        d1,
                        d2,
                        dual_budget: db_e / 2,
                        ultra: ctx.ultra,
                        seed: pair_seed ^ 0x2222,
                    },
                )
            {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
        }
    }
    false
}

/// Fast 1-ring non-articulation check on `g.adj` for a single VTD before running full BFS.
fn vtd_stays_contiguous_without(
    g: &StateGraph,
    assign: &[usize],
    d: usize,
    removed_v: usize,
) -> bool {
    let mut same_nbs = [0usize; 16];
    let mut n_same = 0usize;
    let mut overflow = false;
    for e in &g.adj[removed_v] {
        if assign[e.to] == d {
            if n_same < same_nbs.len() {
                same_nbs[n_same] = e.to;
                n_same += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }
    if !overflow {
        if n_same == 0 {
            return false;
        }
        if n_same == 1 {
            return true;
        }
        let mut reached = 1u16;
        let mut stk = [0usize; 16];
        stk[0] = 0;
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let cur = same_nbs[stk[sp]];
            for e in &g.adj[cur] {
                if e.to == removed_v {
                    continue;
                }
                for (idx, &cand) in same_nbs.iter().enumerate().take(n_same) {
                    if cand == e.to && (reached & (1u16 << idx)) == 0 {
                        reached |= 1u16 << idx;
                        stk[sp] = idx;
                        sp += 1;
                    }
                }
            }
        }
        if reached.count_ones() as usize == n_same {
            return true;
        }
    }
    g.district_is_contiguous(assign, d)
}

type PairBorderMap = HashMap<(usize, usize), (Vec<(f64, usize)>, Vec<(f64, usize)>)>;

struct BorderUnitsGraph {
    units: Vec<Vec<usize>>,
    u_dist: Vec<usize>,
    u_pop: Vec<i64>,
    u_adj: Vec<Vec<(usize, f64)>>,
    u_ext_edges: Vec<Vec<(usize, f64)>>,
}

impl BorderUnitsGraph {
    fn build(g: &StateGraph, assign: &[usize], county_dists: &[Vec<usize>]) -> Self {
        let mut units: Vec<Vec<usize>> = Vec::new();
        let mut vtd_unit = vec![usize::MAX; g.n];

        for c in 0..g.n_macro {
            if g.macro_is_water[c]
                || g.macro_vtds[c].is_empty()
                || (c < g.n_l1 && g.pop_exempt_whole_l1[c])
            {
                continue;
            }
            if county_dists[c].len() == 1 {
                let ui = units.len();
                for &v in &g.macro_vtds[c] {
                    vtd_unit[v] = ui;
                }
                units.push(g.macro_vtds[c].clone());
            } else {
                let (l2_ids, free_vtds) = county_l2_partition(g, c);
                if l2_ids.is_empty() {
                    for &v in &g.macro_vtds[c] {
                        let ui = units.len();
                        vtd_unit[v] = ui;
                        units.push(vec![v]);
                    }
                } else {
                    let mut placed = HashSet::with_capacity(g.macro_vtds[c].len());
                    for &s2 in l2_ids {
                        let unit = &g.l2_vtds[s2];
                        if unit.is_empty() {
                            continue;
                        }
                        let first_d = assign[unit[0]];
                        let is_split = unit.iter().any(|&v| assign[v] != first_d);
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
                    for v in free_vtds {
                        if placed.insert(v) {
                            let ui = units.len();
                            vtd_unit[v] = ui;
                            units.push(vec![v]);
                        }
                    }
                }
            }
        }

        let nu = units.len();
        let mut u_dist = vec![0usize; nu];
        let mut u_pop = vec![0i64; nu];
        for (ui, vs) in units.iter().enumerate() {
            u_dist[ui] = assign[vs[0]];
            u_pop[ui] = vs.iter().map(|&v| g.pop[v]).sum();
        }

        let mut u_adj_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nu];
        let mut u_ext_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nu];
        for &(u, v, w) in &g.edges {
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

        Self {
            units,
            u_dist,
            u_pop,
            u_adj,
            u_ext_edges,
        }
    }

    fn unit_border_weights(&self, assign: &[usize], ui: usize) -> (f64, BTreeMap<usize, f64>) {
        let d1 = self.u_dist[ui];
        let mut w_same = 0.0;
        let mut w_other: BTreeMap<usize, f64> = BTreeMap::new();
        for &(nb, w) in &self.u_adj[ui] {
            let dn = self.u_dist[nb];
            if dn == d1 {
                w_same += w;
            } else {
                *w_other.entry(dn).or_insert(0.0) += w;
            }
        }
        for &(ext_v, w) in &self.u_ext_edges[ui] {
            let dn = assign[ext_v];
            if dn == d1 {
                w_same += w;
            } else {
                *w_other.entry(dn).or_insert(0.0) += w;
            }
        }
        (w_same, w_other)
    }
}

fn pass_g1_single_flips(
    ctx: &LnsCtx<'_>,
    bug: &mut BorderUnitsGraph,
    assign: &mut [usize],
    dist_pops: &mut [i64],
) -> bool {
    let g = ctx.g;
    let nu = bug.units.len();
    let mut any_improved = false;
    for _sweep in 0..24 {
        let mut sweep_improved = false;
        for ui in 0..nu {
            if ctx.timed_out() {
                break;
            }
            let d1 = bug.u_dist[ui];
            let p1 = bug.u_pop[ui];
            if dist_pops[d1] - p1 < g.lo_pop {
                continue;
            }
            let (w_same, w_other) = bug.unit_border_weights(assign, ui);
            let mut best_d2: Option<(f64, usize)> = None;
            for (d2, w_to_d2) in w_other {
                let d_cut = w_same - w_to_d2;
                if d_cut < -1e-6
                    && dist_pops[d2] + p1 <= g.hi_pop
                    && !g.district_is_pop_exempt(assign, d2)
                    && best_d2.is_none_or(|b| {
                        d_cut < b.0 - 1e-12 || ((d_cut - b.0).abs() <= 1e-12 && d2 < b.1)
                    })
                {
                    best_d2 = Some((d_cut, d2));
                }
            }
            if let Some((_, d2)) = best_d2 {
                for &v in &bug.units[ui] {
                    assign[v] = d2;
                }
                let d1_ok = if bug.units[ui].len() == 1 {
                    vtd_stays_contiguous_without(g, assign, d1, bug.units[ui][0])
                } else {
                    g.district_is_contiguous(assign, d1)
                };
                let legal = d1_ok
                    && g.district_is_contiguous(assign, d2)
                    && g.satisfies_rule4_per_block(assign)
                    && g.satisfies_rule3(assign)
                    && g.satisfies_rule5(assign);
                if legal {
                    bug.u_dist[ui] = d2;
                    dist_pops[d1] -= p1;
                    dist_pops[d2] += p1;
                    sweep_improved = true;
                    any_improved = true;
                } else {
                    for &v in &bug.units[ui] {
                        assign[v] = d1;
                    }
                }
            }
        }
        if !sweep_improved || ctx.timed_out() {
            break;
        }
    }
    any_improved
}

fn pass_g2_coupled_swaps(
    ctx: &LnsCtx<'_>,
    bug: &mut BorderUnitsGraph,
    assign: &mut [usize],
    dist_pops: &mut [i64],
) -> bool {
    let g = ctx.g;
    let nu = bug.units.len();
    let mut bnd_by_pair: PairBorderMap = HashMap::new();
    for ui in 0..nu {
        let d1 = bug.u_dist[ui];
        let (w_same, w_other) = bug.unit_border_weights(assign, ui);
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
    let mut any_improved = false;

    for ((d1, d2), (mut b1, mut b2)) in sorted_pairs {
        if ctx.timed_out() {
            break;
        }
        if b1.is_empty()
            || b2.is_empty()
            || g.district_is_pop_exempt(assign, d1)
            || g.district_is_pop_exempt(assign, d2)
        {
            continue;
        }
        b1.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        b2.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        b1.truncate(cap);
        b2.truncate(cap);

        'pair_swaps: for &(dc1, u1) in &b1 {
            if used_unit[u1] || bug.u_dist[u1] != d1 {
                continue;
            }
            let p1 = bug.u_pop[u1];
            for &(dc2, u2) in &b2 {
                if used_unit[u2] || bug.u_dist[u2] != d2 {
                    continue;
                }
                let p2 = bug.u_pop[u2];
                let np1 = dist_pops[d1] - p1 + p2;
                let np2 = dist_pops[d2] - p2 + p1;
                if np1 < g.lo_pop || np1 > g.hi_pop || np2 < g.lo_pop || np2 > g.hi_pop {
                    continue;
                }
                let w12 = bug.u_adj[u1]
                    .binary_search_by_key(&u2, |&(nb, _)| nb)
                    .map_or(0.0, |idx| bug.u_adj[u1][idx].1);
                if dc1 + dc2 + 2.0 * w12 < -1e-6 {
                    for &v in &bug.units[u1] {
                        assign[v] = d2;
                    }
                    for &v in &bug.units[u2] {
                        assign[v] = d1;
                    }
                    let legal = g.district_is_contiguous(assign, d1)
                        && g.district_is_contiguous(assign, d2)
                        && g.satisfies_rule4_per_block(assign)
                        && g.satisfies_rule3(assign)
                        && g.satisfies_rule5(assign);
                    if legal {
                        bug.u_dist[u1] = d2;
                        bug.u_dist[u2] = d1;
                        used_unit[u1] = true;
                        used_unit[u2] = true;
                        for &(nb, _) in &bug.u_adj[u1] {
                            used_unit[nb] = true;
                        }
                        for &(nb, _) in &bug.u_adj[u2] {
                            used_unit[nb] = true;
                        }
                        dist_pops[d1] = np1;
                        dist_pops[d2] = np2;
                        any_improved = true;
                        continue 'pair_swaps;
                    }
                    for &v in &bug.units[u1] {
                        assign[v] = d1;
                    }
                    for &v in &bug.units[u2] {
                        assign[v] = d2;
                    }
                }
            }
        }
    }
    any_improved
}

/// Pass G: Exhaustive Rule-3/4/5-safe unit border 1-flip and coupled 2-unit border swap sweep.
fn lns_pass_vtd_border_polish(
    ctx: &LnsCtx<'_>,
    assign: &mut [usize],
    county_dists: &[Vec<usize>],
    dist_pops_in: &[i64],
    cur_cut: &mut f64,
) -> bool {
    let g = ctx.g;
    let mut bug = BorderUnitsGraph::build(g, assign, county_dists);
    if bug.units.len() < 2 {
        return false;
    }
    let mut dist_pops = dist_pops_in.to_vec();
    let saved_assign = assign.to_vec();
    let old_cut = *cur_cut;

    let g1 = pass_g1_single_flips(ctx, &mut bug, assign, &mut dist_pops);
    let g2 = !ctx.timed_out() && pass_g2_coupled_swaps(ctx, &mut bug, assign, &mut dist_pops);

    if g1 || g2 {
        let new_cut = g.cut_length(assign);
        if new_cut + 1e-6 < old_cut && g.is_feasible_plan(assign) {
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
fn collect_ranked_3opt_triples(
    g: &StateGraph,
    assign: &[usize],
    only_block_bridging: bool,
    limit: usize,
    round_seed: u64,
) -> Vec<(usize, usize, usize)> {
    struct RankedTriple {
        bridges: bool,
        is_tri: bool,
        cut_w: f64,
        key: (usize, usize, usize),
    }

    let mut pair_cut: HashMap<(usize, usize), f64> = HashMap::new();
    let mut d_adj: Vec<HashSet<usize>> = vec![HashSet::new(); g.seats];
    for &(u, v, w) in &g.edges {
        let du = assign[u];
        let dv = assign[v];
        if du != dv {
            d_adj[du].insert(dv);
            d_adj[dv].insert(du);
            let key = (du.min(dv), du.max(dv));
            *pair_cut.entry(key).or_insert(0.0) += w;
        }
    }

    let block_id = g.district_blocks(assign);
    let mut ranked: Vec<RankedTriple> = Vec::new();
    let mut seen: HashSet<(usize, usize, usize)> = HashSet::new();

    for d1 in 0..g.seats {
        if g.district_is_pop_exempt(assign, d1) {
            continue;
        }
        for &d2 in &d_adj[d1] {
            if d2 <= d1 || g.district_is_pop_exempt(assign, d2) {
                continue;
            }
            for &d3 in &d_adj[d2] {
                if d3 == d1 || g.district_is_pop_exempt(assign, d3) {
                    continue;
                }
                let mut arr = [d1, d2, d3];
                arr.sort_unstable();
                let key: (usize, usize, usize) = arr.into();
                if !seen.insert(key) {
                    continue;
                }
                let bridges = block_id[key.0] != block_id[key.1]
                    || block_id[key.0] != block_id[key.2]
                    || block_id[key.1] != block_id[key.2];
                if only_block_bridging && !bridges {
                    continue;
                }
                let is_tri = d_adj[key.0].contains(&key.1)
                    && d_adj[key.1].contains(&key.2)
                    && d_adj[key.0].contains(&key.2);
                let cut_w = pair_cut.get(&(key.0, key.1)).copied().unwrap_or(0.0)
                    + pair_cut.get(&(key.1, key.2)).copied().unwrap_or(0.0)
                    + pair_cut.get(&(key.0, key.2)).copied().unwrap_or(0.0);
                ranked.push(RankedTriple {
                    bridges,
                    is_tri,
                    cut_w,
                    key,
                });
            }
        }
    }

    ranked.sort_by(|a, b| {
        b.bridges
            .cmp(&a.bridges)
            .then_with(|| b.is_tri.cmp(&a.is_tri))
            .then_with(|| b.cut_w.total_cmp(&a.cut_w))
            .then_with(|| a.key.cmp(&b.key))
    });
    ranked.truncate(limit);
    let mut out: Vec<(usize, usize, usize)> = ranked.into_iter().map(|x| x.key).collect();
    if out.len() > 2 {
        let rot = (round_seed as usize) % out.len().min(8);
        out.rotate_left(rot);
    }
    out
}

fn try_repartition_3opt_triples(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    cur_cut: &mut f64,
    triples: &[(usize, usize, usize)],
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    for (ti, &(d1, d2, d3)) in triples.iter().enumerate() {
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
        let rem_s = ctx.remaining_s().min(12.0);
        let Some(sub_assign) = repartition_3seat_subgraph(&sub_g, ctx.ultra, rem_s, tseed) else {
            continue;
        };
        let mut cand = assign.clone();
        let map_d = [d1, d2, d3];
        for (i, &ov) in map_v.iter().enumerate() {
            cand[ov] = map_d[sub_assign[i]];
        }
        if let Some(pool) = ctx.pool
            && g.is_feasible_plan(&cand)
        {
            pool.record_plan(g, &cand);
        }
        if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
            ctx.accept(assign, cur_cut, cand, nc);
            return true;
        }
    }
    false
}

fn lns_pass_3opt_ruin_recreate(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    cur_cut: &mut f64,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    if g.seats < 4 || !ctx.ultra {
        return false;
    }
    let triples = collect_ranked_3opt_triples(g, assign, false, 48, round_seed);
    try_repartition_3opt_triples(ctx, assign, cur_cut, &triples, round_seed)
}

/// Dedicated Rule 3 mega-county whole-seat core re-optimizer.
///
/// Inside any single county holding `m >= 3` wholly contained districts, there are zero
/// county-split constraints. Re-tiling those `m` seats via fresh Kantorovich geodesic power
/// diagrams escapes global honeycomb topology traps that pairwise 2-opt cannot cross.
fn lns_pass_mega_county_reopt(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    cur_cut: &mut f64,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    if !ctx.ultra || g.seats < 3 || g.n_l1 == 0 {
        return false;
    }
    let mut d_l1: Vec<Option<usize>> = vec![None; g.seats];
    let mut d_pure = vec![true; g.seats];
    for (v, &d) in assign.iter().enumerate() {
        let c = g.l1[v];
        if c < 0 {
            continue;
        }
        let cu = c as usize;
        match d_l1[d] {
            None => d_l1[d] = Some(cu),
            Some(prev) if prev != cu => d_pure[d] = false,
            Some(_) => {}
        }
    }

    let mut county_whole_ds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for d in 0..g.seats {
        if d_pure[d]
            && let Some(c) = d_l1[d]
            && !g.pop_exempt_whole_l1[c]
        {
            county_whole_ds.entry(c).or_default().push(d);
        }
    }

    for (c, whole_ds) in county_whole_ds {
        if whole_ds.len() < 3 || ctx.timed_out() {
            continue;
        }
        let d_set: HashSet<usize> = whole_ds.iter().copied().collect();
        let sub_vtds: Vec<usize> = (0..g.n).filter(|&v| d_set.contains(&assign[v])).collect();
        if sub_vtds.len() < whole_ds.len() * 3 {
            continue;
        }
        let Ok((sub_g, map_v)) = g.extract_subgraph(&sub_vtds, whole_ds.len(), true) else {
            continue;
        };
        let n_pd = if whole_ds.len() >= 6 { 10usize } else { 8usize };
        for att in 0..n_pd {
            if ctx.timed_out() {
                break;
            }
            let pseed = round_seed
                ^ ((c as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ ((att as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95));
            let Some(sub_assign) = solve_geodesic_power_diagram(&sub_g, pseed) else {
                continue;
            };
            let mut cand = assign.clone();
            for (i, &ov) in map_v.iter().enumerate() {
                cand[ov] = whole_ds[sub_assign[i]];
            }
            if let Some(pool) = ctx.pool
                && g.is_feasible_plan(&cand)
            {
                pool.record_plan(g, &cand);
            }
            if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
        }
    }
    false
}

#[expect(
    clippy::too_many_lines,
    reason = "County-shift LNS pass tests intact absorption, intact transfer, and 2-way re-carve"
)]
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
        if county_dists[c_old].len() != 2
            || g.macro_is_water[c_old]
            || (c_old < g.n_l1 && g.pop_exempt_whole_l1[c_old])
        {
            continue;
        }
        let d1 = county_dists[c_old][0];
        let d2 = county_dists[c_old][1];

        let mut intact_1 = Vec::new();
        let mut intact_2 = Vec::new();
        for c in 0..g.n_macro {
            if county_dists[c].len() == 1
                && !g.macro_is_water[c]
                && !(c < g.n_l1 && g.pop_exempt_whole_l1[c])
            {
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
            if tpop1 >= g.lo_pop
                && tpop1 <= g.hi_pop
                && tpop2 >= g.lo_pop
                && tpop2 <= g.hi_pop
                && let Some(nc) = ctx.is_legal_improvement(&temp_assign, *cur_cut)
            {
                ctx.accept(assign, cur_cut, temp_assign, nc);
                return true;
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

                // First try shifting `c_new` 100% intact from `target_d` to `other_d`!
                let new_o = base_o + g.macro_pop[c_new];
                let new_t = target_tot - g.macro_pop[c_new];
                if new_o >= g.lo_pop && new_o <= g.hi_pop && new_t >= g.lo_pop && new_t <= g.hi_pop
                {
                    let mut cand_intact = temp_assign.clone();
                    for &v in &g.macro_vtds[c_new] {
                        cand_intact[v] = other_d;
                    }
                    if let Some(nc) = ctx.is_legal_improvement(&cand_intact, *cur_cut) {
                        ctx.accept(assign, cur_cut, cand_intact, nc);
                        return true;
                    }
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

/// Runs exact Dinic `s`-`t` min-cut over a zero-population water component between `(d1, d2)`.
fn dinic_water_component_cut(
    g: &StateGraph,
    assign: &[usize],
    comp: &[usize],
    d1: usize,
    d2: usize,
) -> Vec<usize> {
    let k = comp.len();
    let s_node = k;
    let t_node = k + 1;
    let mut local_id: HashMap<usize, usize> = HashMap::with_capacity(k);
    for (i, &v) in comp.iter().enumerate() {
        local_id.insert(v, i);
    }

    let scale = |w: f64| -> i64 { (w * 1000.0).round().clamp(0.0, 1e15) as i64 };
    let mut dinic = Dinic::new(k + 2);
    for (i, &u) in comp.iter().enumerate() {
        let mut cap_s = 0.0;
        let mut cap_t = 0.0;
        for e in &g.adj[u] {
            if let Some(&j) = local_id.get(&e.to) {
                if i < j {
                    dinic.add_undirected_edge(i, j, scale(e.w));
                }
            } else if assign[e.to] == d1 {
                cap_s += e.w;
            } else if assign[e.to] == d2 {
                cap_t += e.w;
            }
        }
        if cap_s > 0.0 {
            dinic.add_directed_edge(s_node, i, scale(cap_s));
        }
        if cap_t > 0.0 {
            dinic.add_directed_edge(i, t_node, scale(cap_t));
        }
    }
    let _ = dinic.max_flow(s_node, t_node);
    let reach = dinic.min_cut_source_side(s_node);

    let mut cand = assign.to_vec();
    for (i, &u) in comp.iter().enumerate() {
        cand[u] = if reach[i] { d1 } else { d2 };
    }
    cand
}

/// Pass C: Exact Dinic `s`-`t` min-cut zero-population water VTD assignment.
///
/// Optimally partitions offshore water components (`l1 < 0`) and Rule-4/5-safe in-county water
/// components (restricting in-county pairs to districts already sharing that county & L2).
fn lns_pass_water_units(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
) -> bool {
    let g = ctx.g;
    // Collect eligible zero-pop water VTDs grouped by `(l1, l2)` safety class so Dinic min-cut
    // never crosses county or MCD boundaries.
    let mut by_class: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for v in 0..g.n {
        if !g.is_water[v] || g.pop[v] != 0 {
            continue;
        }
        let c1 = g.l1[v];
        if c1 >= 0 {
            let cu = c1 as usize;
            if g.pop_exempt_whole_l1[cu] || county_dists[cu].len() < 2 {
                continue;
            }
        }
        by_class.entry((c1, g.l2[v])).or_default().push(v);
    }
    if by_class.is_empty() {
        return false;
    }

    let mut improved = false;
    for ((c1, c2), class_vtds) in by_class {
        if ctx.timed_out() {
            break;
        }
        // Allowed district set for this water class:
        // - Offshore (`c1 < 0`): any touching district.
        // - In-county (`c1 >= 0`): ONLY districts already present in `county_dists[c1]` (and `c2` if `c2 >= 0`).
        let allowed_ds: Option<HashSet<usize>> = if c1 < 0 {
            None
        } else if c2 >= 0 {
            let s2 = c2 as usize;
            let ds: HashSet<usize> = g.l2_vtds[s2].iter().map(|&v| assign[v]).collect();
            if ds.len() < 2 {
                continue;
            }
            Some(ds)
        } else {
            Some(county_dists[c1 as usize].iter().copied().collect())
        };

        for comp in connected_vtd_components(g, &class_vtds) {
            if ctx.timed_out() {
                break;
            }
            let comp_set: HashSet<usize> = comp.iter().copied().collect();
            let mut touch_ds: Vec<usize> = Vec::new();
            for &u in &comp {
                for e in &g.adj[u] {
                    if !comp_set.contains(&e.to) {
                        let d = assign[e.to];
                        if allowed_ds.as_ref().is_none_or(|al| al.contains(&d))
                            && !touch_ds.contains(&d)
                        {
                            touch_ds.push(d);
                        }
                    }
                }
            }
            touch_ds.sort_unstable();
            if touch_ds.is_empty() {
                continue;
            }

            // 1) Whole-component reassignment to any single touching district.
            for &d in &touch_ds {
                if comp.iter().all(|&u| assign[u] == d) {
                    continue;
                }
                let mut cand = assign.clone();
                for &u in &comp {
                    cand[u] = d;
                }
                if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                    ctx.accept(assign, cur_cut, cand, nc);
                    improved = true;
                }
            }

            // 2) Exact Dinic s-t min-cut across every touching pair `(d1, d2)`!
            if comp.len() >= 2 && touch_ds.len() >= 2 {
                for i in 0..touch_ds.len() {
                    for j in (i + 1)..touch_ds.len() {
                        let cand =
                            dinic_water_component_cut(g, assign, &comp, touch_ds[i], touch_ds[j]);
                        if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                            ctx.accept(assign, cur_cut, cand, nc);
                            improved = true;
                        }
                    }
                }
            }
        }
    }
    improved
}

/// Pass H: Acyclic block-bridging split-opening 2-opt `ReCom` (active in all modes!).
///
/// Computes exact Union-Find whole-county block IDs and ONLY considers opening a split in an
/// unsplit border county between districts `(d1, d2)` in DISTINCT blocks (`block_id[d1] != block_id[d2]`),
/// eliminating 100% of illegal intra-block Rule 4 cycle trials.
fn lns_pass_open_split_2opt(
    ctx: &LnsCtx<'_>,
    assign: &mut Vec<usize>,
    county_dists: &[Vec<usize>],
    cur_cut: &mut f64,
    db_h: usize,
    round_seed: u64,
) -> bool {
    let g = ctx.g;
    if g.rule4_block_audit(assign).num_blocks <= 1 {
        return false;
    }
    let block_id = g.district_blocks(assign);

    let mut seam_w: HashMap<(usize, usize, usize), f64> = HashMap::new();
    for &(u, v, w) in &g.edges {
        let du = assign[u];
        let dv = assign[v];
        if du == dv || block_id[du] == block_id[dv] {
            continue;
        }
        if g.district_is_pop_exempt(assign, du) || g.district_is_pop_exempt(assign, dv) {
            continue;
        }
        let pair = (du.min(dv), du.max(dv));
        for &node in &[u, v] {
            let c = g.macro_of_vtd[node];
            if c < g.n_l1
                && county_dists[c].len() == 1
                && !g.macro_is_water[c]
                && !g.pop_exempt_whole_l1[c]
                && g.macro_vtds[c].len() >= 2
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
    cands.truncate(if ctx.ultra { 36 } else { 14 });
    if cands.len() > 1 {
        let rot = (round_seed as usize) % cands.len().min(8);
        cands.rotate_left(rot);
    }

    for (ci, &(_, c_open, d1, d2)) in cands.iter().enumerate() {
        if ctx.timed_out() {
            break;
        }
        let cseed = round_seed ^ ((c_open as u64 + 1) * 1009 + (ci as u64) * 313);
        let has_l2 = g.n_l2 > 0 && c_open < g.n_l1 && !g.l1_l2s[c_open].is_empty();
        // Zero-L2 fast path: only run once when the county has no MCD sub-units!
        let modes: &[bool] = if has_l2 { &[true, false] } else { &[false] };
        for &collapse_l2 in modes {
            if ctx.timed_out() {
                break;
            }
            if let Some((vg, pinned_vec, m)) = build_2opt_recom_grouping(
                g,
                assign,
                county_dists,
                RecomPairSpec {
                    d1,
                    d2,
                    collapse_all_l2: collapse_l2,
                    extra_split_county: Some(c_open),
                    max_m: if ctx.ultra { 1800 } else { 450 },
                },
            ) && let Some(cand) = solve_2opt_recom_grouping(
                g,
                assign,
                &vg,
                pinned_vec,
                RecomSolveRun {
                    m,
                    d1,
                    d2,
                    dual_budget: db_h,
                    ultra: ctx.ultra,
                    seed: cseed ^ (u64::from(collapse_l2) * 0x5151),
                },
            ) && let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut)
            {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
        }
    }
    // Compound 3-district block-bridging fallback: when no 2-district border county split
    // improves cut directly, repartitioning a block-bridging triple can open a legal
    // block-merging split while rebalancing population across a 3rd neighboring district.
    // Guarded with `g.seats >= 4` so 3-seat subgraphs inside `repartition_3seat_subgraph`
    // can never mutually recurse.
    if g.seats >= 4 && !ctx.timed_out() {
        let triples = collect_ranked_3opt_triples(
            g,
            assign,
            true,
            if ctx.ultra { 16 } else { 6 },
            round_seed,
        );
        if try_repartition_3opt_triples(ctx, assign, cur_cut, &triples, round_seed) {
            return true;
        }
    }
    false
}

/// Applies deterministic `±15%` edge-weight jitter to `prob` so ILS kicks escape local optima.
fn jitter_subproblem_weights(prob: &mut SubProblem, seed: u64) {
    let mut rng = Rng::new(seed ^ 0xa076_1d64_78bd_642f);
    for u in 0..prob.m {
        for i in 0..prob.adj[u].len() {
            let (v, w) = prob.adj[u][i];
            if u < v {
                let scale = 0.85 + 0.30 * rng.next_f64();
                let nw = w * scale;
                prob.adj[u][i].1 = nw;
                if let Some(rev) = prob.adj[v].iter_mut().find(|(nb, _)| *nb == u) {
                    rev.1 = nw;
                }
            }
        }
    }
}

fn kick_pair_candidate(
    g: &StateGraph,
    assign: &[usize],
    county_dists: &[Vec<usize>],
    d1: usize,
    d2: usize,
    kseed: u64,
) -> Option<Vec<usize>> {
    // Check intra-mega-county kick FIRST when `(d1, d2)` share a multi-district county!
    if let Some(c) = (0..g.n_macro).find(|&c| {
        !(g.macro_is_water[c] || (c < g.n_l1 && g.pop_exempt_whole_l1[c]))
            && county_dists[c].len() >= 3
            && county_dists[c].contains(&d1)
            && county_dists[c].contains(&d2)
    }) && let Some(setup) = IntraCountyPairSetup::build(g, assign, c, d1, d2, 8)
        && let Some((vg, mut prob)) = setup.build_problem(g, assign, c, false)
    {
        jitter_subproblem_weights(&mut prob, kseed);
        if let Some(sol) = solve_primal_2way(&prob, 6, 10_000, kseed) {
            let mut cand = assign.to_vec();
            for &v in &setup.sub_vtds {
                cand[v] = if sol.side[vg[v] as usize] == 0 {
                    d1
                } else {
                    d2
                };
            }
            return Some(cand);
        }
    }

    let (vg, pinned_vec, m) = build_2opt_recom_grouping(
        g,
        assign,
        county_dists,
        RecomPairSpec {
            d1,
            d2,
            collapse_all_l2: false,
            extra_split_county: None,
            max_m: 1800,
        },
    )?;
    if pinned_vec.iter().filter(|&&p| p == -1).count() < 2 {
        return None;
    }
    let pair_pop: i64 = (0..g.n).filter(|&v| vg[v] >= 0).map(|v| g.pop[v]).sum();
    let lo_a = g.lo_pop.max(pair_pop - g.hi_pop);
    let hi_a = g.hi_pop.min(pair_pop - g.lo_pop);
    if lo_a > hi_a {
        return None;
    }
    let mut prob = build_subproblem_from_vtd_groups(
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
    jitter_subproblem_weights(&mut prob, kseed);
    solve_primal_2way(&prob, 6, 8_000, kseed).map(|sol| {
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
    })
}

fn collect_shuffled_adj_pairs(
    g: &StateGraph,
    assign: &[usize],
    rng: &mut Rng,
) -> Vec<(usize, usize)> {
    let mut adj_pairs: HashSet<(usize, usize)> = HashSet::new();
    for &(u, v, _) in &g.edges {
        let du = assign[u];
        let dv = assign[v];
        if du != dv
            && !g.district_is_pop_exempt(assign, du)
            && !g.district_is_pop_exempt(assign, dv)
        {
            adj_pairs.insert((du.min(dv), du.max(dv)));
        }
    }
    let mut pairs: Vec<(usize, usize)> = adj_pairs.into_iter().collect();
    pairs.sort_unstable();
    for i in (1..pairs.len()).rev() {
        let j = rng.next_usize(i + 1);
        pairs.swap(i, j);
    }
    pairs
}

/// Applies a controlled, fully FAQ-legal basin-escape perturbation ("kick") to `assign` for
/// multi-basin Iterated Local Search (ILS).
pub fn lns_kick_plan(
    g: &StateGraph,
    assign: &mut Vec<usize>,
    max_rel_slack: f64,
    seed: u64,
    pool: Option<&DistrictPool>,
) -> bool {
    if g.seats < 2 {
        return false;
    }
    let init_cut = g.cut_length(assign);
    // Anchor slack strictly to `init_cut` so sequential kicks never drift unboundedly.
    let max_allowed_cut = init_cut + (init_cut * max_rel_slack).min(80_000.0);

    let mut county_dists: Vec<Vec<usize>> = vec![Vec::new(); g.n_macro];
    let rebuild_cd = |a: &[usize], cd: &mut [Vec<usize>]| {
        for slot in cd.iter_mut() {
            slot.clear();
        }
        for (v, &d) in a.iter().enumerate() {
            let c = g.macro_of_vtd[v];
            if !cd[c].contains(&d) {
                cd[c].push(d);
            }
        }
    };
    rebuild_cd(assign, &mut county_dists);

    let mut rng = Rng::new(seed ^ 0x6c62_272e_07bb_0142);
    let target_kicks = if g.seats >= 12 { 2 } else { 1 };
    let mut applied = 0usize;

    for kick_round in 0..target_kicks {
        let pairs = collect_shuffled_adj_pairs(g, assign, &mut rng);
        for (pi, &(d1, d2)) in pairs.iter().take(16).enumerate() {
            let kseed = seed ^ (((kick_round * 31 + pi + 1) as u64) * 0x9e37_79b9);
            let Some(cand) = kick_pair_candidate(g, assign, &county_dists, d1, d2, kseed) else {
                continue;
            };
            let diff_cnt = cand
                .iter()
                .zip(assign.iter())
                .filter(|&(&a, &b)| a != b)
                .count();
            if diff_cnt < 6 {
                continue;
            }
            let nc = g.cut_length(&cand);
            if nc <= max_allowed_cut && g.is_feasible_plan(&cand) {
                if let Some(pl) = pool {
                    pl.record_plan(g, &cand);
                }
                *assign = cand;
                applied += 1;
                rebuild_cd(assign, &mut county_dists);
                break;
            }
        }
    }
    applied > 0
}

/// Configurable Large Neighborhood Search (LNS) polish enforcing all Dec 15 FAQ rules.
pub fn lns_polish_full_plan_with_opts(
    g: &StateGraph,
    assign: &mut Vec<usize>,
    opts: LnsOptions,
    cache: Option<&CarveCache>,
    pool: Option<&DistrictPool>,
) -> f64 {
    let mut cur_cut = g.cut_length(assign);
    let ctx = LnsCtx {
        g,
        ultra: opts.ultra,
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

        if lns_pass_water_units(&ctx, assign, &county_dists, &mut cur_cut) {
            continue;
        }

        if round % 3 == 0 {
            let r_seed_m = opts.seed ^ ((round as u64) * 27_449);
            if lns_pass_mega_county_reopt(&ctx, assign, &mut cur_cut, r_seed_m) {
                continue;
            }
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

struct CycleSearchCtx<'a> {
    adj: &'a [Vec<(usize, f64)>],
    start: usize,
    max_len: usize,
    min_edge_w: f64,
    out: Vec<(f64, Vec<(usize, usize)>)>,
    visits: usize,
}

fn dfs_negative_cycles(
    ctx: &mut CycleSearchCtx<'_>,
    cur: usize,
    cost: f64,
    path: &mut Vec<usize>,
    in_path: &mut [bool],
) {
    if ctx.out.len() >= 256 || ctx.visits >= 40_000 {
        return;
    }
    ctx.visits += 1;
    let len = path.len();
    for &(nb, w) in &ctx.adj[cur] {
        let nc = cost + w;
        if nb == ctx.start {
            if len >= 3 && nc < -1e-3 {
                let mut edges = Vec::with_capacity(len);
                for i in 0..len {
                    edges.push((path[i], path[(i + 1) % len]));
                }
                ctx.out.push((nc, edges));
            }
            continue;
        }
        if nb < ctx.start || in_path[nb] || len >= ctx.max_len {
            continue;
        }
        // Optimistic remaining-steps lower bound: prune branches that can never turn negative.
        let rem_edges = (ctx.max_len + 1 - len) as f64;
        if nc + rem_edges * ctx.min_edge_w >= -1e-3 {
            continue;
        }
        in_path[nb] = true;
        path.push(nb);
        dfs_negative_cycles(ctx, nb, nc, path, in_path);
        path.pop();
        in_path[nb] = false;
    }
}

/// Enumerates up to 256 simple negative cycles of length `3..=6` in `< 0.1 ms`, sorted by most-negative gain.
fn find_negative_cycles_dfs(k: usize, edges: &[(usize, usize, f64)]) -> Vec<Vec<(usize, usize)>> {
    if k < 3 || edges.is_empty() {
        return Vec::new();
    }
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
    let mut min_edge_w = 0.0f64;
    for &(u, v, w) in edges {
        if u < k && v < k && u != v {
            adj[u].push((v, w));
            if w < min_edge_w {
                min_edge_w = w;
            }
        }
    }
    if min_edge_w >= -1e-3 {
        return Vec::new();
    }
    for nbrs in &mut adj {
        nbrs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    }

    let mut all_cycles: Vec<(f64, Vec<(usize, usize)>)> = Vec::new();
    let mut path = Vec::with_capacity(6);
    let mut in_path = vec![false; k];

    for start in 0..k {
        if adj[start].is_empty() {
            continue;
        }
        path.clear();
        path.push(start);
        in_path[start] = true;
        let mut ctx = CycleSearchCtx {
            adj: &adj,
            start,
            max_len: 6,
            min_edge_w,
            out: Vec::new(),
            visits: 0,
        };
        dfs_negative_cycles(&mut ctx, start, 0.0, &mut path, &mut in_path);
        in_path[start] = false;
        all_cycles.extend(ctx.out);
        if all_cycles.len() >= 256 {
            break;
        }
    }
    all_cycles.sort_by(|a, b| a.0.total_cmp(&b.0));
    all_cycles.into_iter().map(|(_, c)| c).collect()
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
        if g.macro_is_water[c] || (c < g.n_l1 && g.pop_exempt_whole_l1[c]) {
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
            let (l2_ids, free_vtds) = county_l2_partition(g, c);
            if l2_ids.is_empty() {
                for &v in &g.macro_vtds[c] {
                    if (lo_q..=hi_q).contains(&g.pop[v]) {
                        evaluate_ejection_unit(g, scratch, &[v], assign[v], &mut best_edges);
                    }
                }
            } else {
                for &s2 in l2_ids {
                    let unit = &g.l2_vtds[s2];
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
                for v in free_vtds {
                    if (lo_q..=hi_q).contains(&g.pop[v]) {
                        evaluate_ejection_unit(g, scratch, &[v], assign[v], &mut best_edges);
                    }
                }
            }
        }
    }
    best_edges
}

/// Pass I: Bounded-DFS simple negative-cycle ejection chains (`L = 3..=6`), fully Cobb-exempt safe.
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
                && !(c < g.n_l1 && g.pop_exempt_whole_l1[c])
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
        let dir_edges: Vec<(usize, usize, f64)> = best_edges
            .iter()
            .map(|(&(u, v), e)| (u, v, e.delta_cut))
            .collect();
        for cycle in find_negative_cycles_dfs(g.seats, &dir_edges) {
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
            // Uses full `is_feasible_plan` (honors `pop_exempt_whole_l1`, Rule 4/5 forest, etc.)!
            if let Some(nc) = ctx.is_legal_improvement(&cand, *cur_cut) {
                ctx.accept(assign, cur_cut, cand, nc);
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Result;
    use crate::graph::{PrimalEdge, RawGraphData};

    #[test]
    fn carve_cache_is_budget_aware_and_exact() {
        let cache = CarveCache::new();
        let key = CarveKey {
            county: 0,
            eff_lo: 400,
            eff_hi: 600,
            border_sig: vec![(0, 1), (1, 2)],
        };
        assert!(cache.get(&key, 40_000).is_none());
        // Low-budget miss must NOT poison a higher-budget query!
        cache.insert(key.clone(), 40_000, None);
        assert!(cache.get(&key, 40_000).is_some());
        assert!(cache.get(&key, 200_000).is_none());

        cache.insert(
            key.clone(),
            200_000,
            Some(CountyCarveResult {
                vtd_side: vec![(0, 0), (1, 1)],
                pop_a: 500,
                cost: 42.5,
            }),
        );
        let hit = cache.get(&key, 120_000);
        assert!(matches!(hit, Some(Some(ref r)) if (r.cost - 42.5).abs() < 1e-9));
    }

    #[test]
    fn dfs_cycle_finder_detects_simple_negative_3cycle() {
        let edges = vec![(0, 1, 5.0), (1, 2, -10.0), (2, 0, 2.0), (0, 2, 10.0)];
        let cycs = find_negative_cycles_dfs(3, &edges);
        assert_eq!(cycs.len(), 1);
        assert_eq!(cycs[0].len(), 3);

        let pos_edges = vec![(0, 1, 5.0), (1, 2, 2.0), (2, 0, 1.0)];
        assert_eq!(find_negative_cycles_dfs(3, &pos_edges).len(), 0);
    }

    #[test]
    fn dinic_water_pass_and_cobb_exempt_are_strictly_respected() -> Result<()> {
        // 3 seats, ideal=1000, [999, 1001].
        // County 0 (VTD 0, pop 1003, +0.3%, pop_exempt) is District 0.
        // County 1 (VTD 1, pop 999) is District 1; County 2 (VTD 2, pop 999) is District 2.
        // Two offshore water VTDs (3, 4, l1=-1, pop=0):
        //   VTD 1 --(100)--> VTD 3 --(1)--> VTD 4 --(100)--> VTD 2, and VTD 0 --(1)--> VTD 1.
        // Initial assignment puts both water VTDs in D1 (cut = 1 + 100 = 101).
        // Dinic water cut splits {3 -> D1, 4 -> D2} (cut = 1 + 1 = 2)!
        let edges = vec![
            (0, 1, 1.0),
            (1, 3, 100.0),
            (3, 4, 1.0),
            (4, 2, 100.0),
            (1, 2, 5.0),
        ];
        let mut adj = vec![Vec::new(); 5];
        for &(u, v, w) in &edges {
            adj[u].push(PrimalEdge { to: v, w });
            adj[v].push(PrimalEdge { to: u, w });
        }
        let g = StateGraph::from_raw(RawGraphData {
            n: 5,
            n_l1: 3,
            n_l2: 0,
            seats: 3,
            lo_pop: 999,
            hi_pop: 1001,
            total_pop: 3001,
            pop: vec![1003, 999, 999, 0, 0],
            l1: vec![0, 1, 2, -1, -1],
            l2: vec![-1; 5],
            is_water: vec![false, false, false, true, true],
            cx: vec![0.0, 1.0, 2.0, 1.3, 1.7],
            cy: vec![0.0; 5],
            ext_w: vec![10.0; 5],
            state_ext_w: 50.0,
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

        let mut assign = vec![0, 1, 2, 1, 1];
        assert!(g.is_feasible_plan(&assign));
        let new_cut = lns_polish_full_plan_with_opts(
            &g,
            &mut assign,
            LnsOptions {
                max_rounds: 5,
                limit_s: 5.0,
                ultra: false,
                seed: 42,
            },
            None,
            None,
        );
        assert!(g.is_feasible_plan(&assign));
        assert_eq!(assign[0], 0); // Cobb exempt county untouched
        assert_eq!(assign[3], 1); // Dinic cut put water 3 with D1
        assert_eq!(assign[4], 2); // Dinic cut put water 4 with D2
        assert!((new_cut - 7.0).abs() < 1e-6); // 1(0-1) + 5(1-2) + 1(3-4) = 7.0
        Ok(())
    }

    #[test]
    fn ranked_3opt_triples_prioritize_block_bridging_and_skip_pop_exempt() -> Result<()> {
        // 4 districts across 3 counties:
        //   County 0 (VTD 0,1) split between D0 and D1 -> Block A = {D0, D1}
        //   County 1 (VTD 2) whole in D2               -> Block B = {D2}
        //   County 2 (VTD 3) whole in D3 (pop_exempt)  -> excluded from triples
        // Edges: D0-D1 (w=50), D1-D2 (w=10), D0-D2 (w=10), D2-D3 (w=100).
        // Only non-exempt triple is (0, 1, 2) and it bridges Block A <-> Block B.
        let edges = vec![(0, 1, 50.0), (1, 2, 10.0), (0, 2, 10.0), (2, 3, 100.0)];
        let mut adj = vec![Vec::new(); 4];
        for &(u, v, w) in &edges {
            adj[u].push(PrimalEdge { to: v, w });
            adj[v].push(PrimalEdge { to: u, w });
        }
        let g = StateGraph::from_raw(RawGraphData {
            n: 4,
            n_l1: 3,
            n_l2: 0,
            seats: 4,
            lo_pop: 999,
            hi_pop: 1001,
            total_pop: 4003,
            pop: vec![1000, 1000, 1000, 1003],
            l1: vec![0, 0, 1, 2],
            l2: vec![-1; 4],
            is_water: vec![false; 4],
            cx: vec![0.0, 1.0, 2.0, 3.0],
            cy: vec![0.0; 4],
            ext_w: vec![10.0; 4],
            state_ext_w: 40.0,
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![false, false, true],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s: vec![Vec::new(); 3],
        })?;
        let assign = vec![0, 1, 2, 3];
        let bridging = collect_ranked_3opt_triples(&g, &assign, true, 10, 0);
        assert_eq!(bridging, vec![(0, 1, 2)]);
        // D3 is pop_exempt so it must never appear in any candidate triple.
        let all = collect_ranked_3opt_triples(&g, &assign, false, 10, 0);
        assert_eq!(all, vec![(0, 1, 2)]);
        Ok(())
    }

    #[test]
    fn three_seat_multiblock_ultra_lns_never_recurses() -> Result<()> {
        // 3 seats across 3 whole counties (3 separate blocks, 0 splits) with 2 VTDs each:
        // Previously Pass H (g.seats >= 3) invoked `repartition_3seat_subgraph`, which re-entered
        // `lns_polish_full_plan_with_opts` on the same 3-seat graph until stack overflow.
        let edges = vec![
            (0, 1, 10.0),
            (1, 2, 10.0),
            (2, 3, 10.0),
            (3, 4, 10.0),
            (4, 5, 10.0),
        ];
        let mut adj = vec![Vec::new(); 6];
        for &(u, v, w) in &edges {
            adj[u].push(PrimalEdge { to: v, w });
            adj[v].push(PrimalEdge { to: u, w });
        }
        let g = StateGraph::from_raw(RawGraphData {
            n: 6,
            n_l1: 3,
            n_l2: 0,
            seats: 3,
            lo_pop: 999,
            hi_pop: 1001,
            total_pop: 3000,
            pop: vec![500; 6],
            l1: vec![0, 0, 1, 1, 2, 2],
            l2: vec![-1; 6],
            is_water: vec![false; 6],
            cx: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            cy: vec![0.0; 6],
            ext_w: vec![10.0; 6],
            state_ext_w: 60.0,
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![false; 3],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s: vec![Vec::new(); 3],
        })?;
        let mut assign = vec![0, 0, 1, 1, 2, 2];
        assert!(g.is_feasible_plan(&assign));
        let _cut = lns_polish_full_plan_with_opts(
            &g,
            &mut assign,
            LnsOptions {
                max_rounds: 4,
                limit_s: 2.0,
                ultra: true,
                seed: 7,
            },
            None,
            None,
        );
        assert!(g.is_feasible_plan(&assign));
        Ok(())
    }
}
