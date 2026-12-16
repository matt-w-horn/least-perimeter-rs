//! Rule 3 mega-county whole-district decomposition, recursive balanced bisection,
//! and deterministic [`DistrictPool`] harvesting.
//!
//! Automatically detects Level-1 counties whose population requires `m_c >= 1` whole
//! congressional districts under Rule 3, carves compact `m_c`-seat interior cores while
//! preserving connectivity of external components via boundary-hugging Steiner trees,
//! recursively bisects interiors and remaining inter-county regions, and polishes the
//! full map with Rule-3-safe 2-opt planar Dual-A* `ReCom` LNS.

use crate::config::METERS_PER_MILE;
use crate::dual_cut::{
    build_subproblem_from_vtd_groups, solve_dual_astar, solve_primal_2way, Rng, SubProblemSpec,
};
use crate::error::{Result, SolverError};
use crate::graph::StateGraph;
use crate::macro_solver::FullPlan;
use crate::micro_solver::{
    build_county_rule5_units, carve_county_2way, lns_polish_full_plan_with_opts, Carve2WayRequest,
    CarveCache, LnsOptions,
};
use crate::power_diagram::solve_geodesic_power_diagram;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering as AtomOrd};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// Options controlling Rule 3 mega-county decomposition.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug)]
pub struct Rule3SolveOptions {
    /// Optional explicit upper bound on Level-1 splits (`None` defaults to `K - 1`).
    pub max_splits_override: Option<usize>,
    /// Enforce strict Rule 5 sub-unit preservation.
    pub strict_rule5: bool,
    /// Enable deeper trial counts and LNS polishing rounds.
    pub deep: bool,
    /// Enable ultra high-compute multi-core search (uncapped trials, best-of-all core carvings,
    /// intra-mega-county `ReCom`, and 3-district ruin-and-recreate).
    pub ultra: bool,
    /// Optional explicit override for multi-start trial counts.
    pub trials_override: Option<usize>,
    /// Optional explicit per-plan LNS time limit in seconds.
    pub lns_seconds: Option<f64>,
    /// Worker thread count (`>= 1`).
    pub threads: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Emit progress logs to stdout.
    pub verbose: bool,
}

/// A single legal district harvested for downstream set-partitioning recombination.
#[derive(Clone, Debug)]
pub struct PooledDistrict {
    /// VTD indices belonging to this district.
    pub vtds: Vec<usize>,
    /// Total 2020 Census population.
    pub pop: i64,
    /// Exact district perimeter in meters (exterior boundary + incident cut edges).
    pub perim_m: f64,
    /// Sorted unique Level-1 unit indices intersected by this district.
    pub l1_touched: Vec<usize>,
    /// `Some(c)` iff this district lies 100% inside a single Level-1 unit `c` (Rule 3).
    pub whole_single_l1: Option<usize>,
}

/// Thread-safe, deterministically ordered pool of unique legal districts discovered during search.
#[derive(Debug)]
pub struct DistrictPool {
    map: Mutex<BTreeMap<u64, PooledDistrict>>,
}

impl Default for DistrictPool {
    fn default() -> Self {
        Self::new()
    }
}

impl DistrictPool {
    /// Creates an empty [`DistrictPool`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            map: Mutex::new(BTreeMap::new()),
        }
    }

    /// Records every population-balanced district from `assign` into the pool (up to 250,000).
    pub fn record_plan(&self, g: &StateGraph, assign: &[usize]) {
        if assign.len() != g.n {
            return;
        }
        let mut by_d: Vec<Vec<usize>> = vec![Vec::new(); g.seats];
        let mut d_pop = vec![0i64; g.seats];
        let mut d_perim = vec![0.0f64; g.seats];

        for (v, &d) in assign.iter().enumerate() {
            if d < g.seats {
                by_d[d].push(v);
                d_pop[d] += g.pop[v];
                d_perim[d] += g.ext_w[v];
            }
        }
        for &(u, v, _, w) in &g.edges {
            let du = assign[u];
            let dv = assign[v];
            if du != dv && du < g.seats && dv < g.seats {
                d_perim[du] += w;
                d_perim[dv] += w;
            }
        }

        let mut guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() > 250_000 {
            return;
        }
        for d in 0..g.seats {
            if d_pop[d] < g.lo_pop || d_pop[d] > g.hi_pop || by_d[d].is_empty() {
                continue;
            }
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &v in &by_d[d] {
                h ^= v as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            if guard.contains_key(&h) {
                continue;
            }
            let mut l1s: Vec<usize> = Vec::new();
            for &v in &by_d[d] {
                let c = g.l1[v];
                if c >= 0 {
                    let cu = c as usize;
                    if !l1s.contains(&cu) {
                        l1s.push(cu);
                    }
                }
            }
            l1s.sort_unstable();
            let whole_single_l1 = (l1s.len() == 1).then(|| l1s[0]);
            guard.insert(
                h,
                PooledDistrict {
                    vtds: by_d[d].clone(),
                    pop: d_pop[d],
                    perim_m: d_perim[d],
                    l1_touched: l1s,
                    whole_single_l1,
                },
            );
        }
    }

    /// Returns the number of unique districts stored in the pool.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Returns `true` if no districts have been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes the deduplicated district pool in deterministic JSONL format.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Io`] if creating parent directories or writing the file fails.
    pub fn write_jsonl(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let guard = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| SolverError::io(parent, e))?;
            }
        }
        let file = File::create(path).map_err(|e| SolverError::io(path, e))?;
        let mut w = BufWriter::new(file);
        for d in guard.values() {
            let whole_str = d
                .whole_single_l1
                .map_or_else(|| "null".to_string(), |c| c.to_string());
            write!(
                w,
                "{{\"pop\":{},\"perim_m\":{:.4},\"whole_l1\":{whole_str},\"l1\":[",
                d.pop, d.perim_m
            )
            .map_err(|e| SolverError::io(path, e))?;
            for (i, &c) in d.l1_touched.iter().enumerate() {
                if i > 0 {
                    write!(w, ",").map_err(|e| SolverError::io(path, e))?;
                }
                write!(w, "{c}").map_err(|e| SolverError::io(path, e))?;
            }
            write!(w, "],\"vtds\":[").map_err(|e| SolverError::io(path, e))?;
            for (i, &v) in d.vtds.iter().enumerate() {
                if i > 0 {
                    write!(w, ",").map_err(|e| SolverError::io(path, e))?;
                }
                write!(w, "{v}").map_err(|e| SolverError::io(path, e))?;
            }
            writeln!(w, "]}}").map_err(|e| SolverError::io(path, e))?;
        }
        w.flush().map_err(|e| SolverError::io(path, e))?;
        Ok(())
    }
}

fn try_zero_split_bisection(
    sub_g: &StateGraph,
    lo_a: i64,
    hi_a: i64,
    dual_budget: usize,
    seed: u64,
) -> Option<(f64, Vec<usize>, Vec<usize>)> {
    if sub_g.n_macro < 2 {
        return None;
    }
    let vg: Vec<i32> = (0..sub_g.n).map(|v| sub_g.macro_of_vtd[v] as i32).collect();
    let prob0 = build_subproblem_from_vtd_groups(
        sub_g,
        SubProblemSpec {
            vtd_group: &vg,
            m: sub_g.n_macro,
            lo_a,
            hi_a,
            pinned: vec![-1i8; sub_g.n_macro],
            require_touch_a: false,
            require_touch_b: false,
        },
    );
    let r0 = if sub_g.n_macro > 800 {
        4
    } else if sub_g.n_macro > 300 {
        7
    } else if sub_g.n_macro > 150 {
        12
    } else {
        20
    };
    let it0 = if sub_g.n_macro > 800 { 1600 } else { 2200 };
    let pr0 = solve_primal_2way(&prob0, r0, it0, seed ^ 0x101);
    let sol0 = if dual_budget > 0 && sub_g.n_macro <= 250 {
        solve_dual_astar(&prob0, pr0, dual_budget / 2)
    } else {
        pr0
    }?;

    let mut va = Vec::new();
    let mut vb = Vec::new();
    for v in 0..sub_g.n {
        if sol0.side[sub_g.macro_of_vtd[v]] == 0 {
            va.push(v);
        } else {
            vb.push(v);
        }
    }
    Some((sol0.cost, va, vb))
}

fn macro_complement_connected(sub_g: &StateGraph, in_a: &[bool]) -> bool {
    let rem_cnt = in_a.iter().filter(|&&x| !x).count();
    let Some(sb) = (0..sub_g.n_macro).find(|&x| !in_a[x]) else {
        return false;
    };
    let mut vis = vec![false; sub_g.n_macro];
    let mut stk = vec![sb];
    vis[sb] = true;
    let mut seen = 1usize;
    while let Some(cur) = stk.pop() {
        for &(nb, _) in &sub_g.macro_adj[cur] {
            if !in_a[nb] && !vis[nb] {
                vis[nb] = true;
                seen += 1;
                stk.push(nb);
            }
        }
    }
    seen == rem_cnt
}

fn two_way_vtds_contiguous(sub_g: &StateGraph, va: &[usize], vb: &[usize]) -> Option<f64> {
    if va.is_empty() || vb.is_empty() {
        return None;
    }
    let mut assign_tmp = vec![1usize; sub_g.n];
    for &v in va {
        assign_tmp[v] = 0;
    }
    for (side_val, nodes) in [(0usize, va), (1usize, vb)] {
        let mut vis = vec![false; sub_g.n];
        let mut stk = vec![nodes[0]];
        vis[nodes[0]] = true;
        let mut seen = 1usize;
        while let Some(u) = stk.pop() {
            for e in &sub_g.adj[u] {
                if assign_tmp[e.to] == side_val && !vis[e.to] {
                    vis[e.to] = true;
                    seen += 1;
                    stk.push(e.to);
                }
            }
        }
        if seen != nodes.len() {
            return None;
        }
    }
    Some(sub_g.cut_length(&assign_tmp))
}

struct SweepParams<'a> {
    sub_g: &'a StateGraph,
    lo_a: i64,
    hi_a: i64,
    strict_rule5: bool,
    dual_budget: usize,
    seed: u64,
    cache: Option<&'a CarveCache>,
}

enum SweepGrowthOutcome {
    ZeroSplitHit(f64, Vec<usize>, Vec<usize>),
    CrossingUnit { in_a: Vec<bool>, c_cross: usize },
    Failed,
}

fn grow_directional_macro_half(
    p: &SweepParams<'_>,
    dx: f64,
    dy: f64,
    start_m: usize,
    rng: &mut Rng,
) -> SweepGrowthOutcome {
    let sub_g = p.sub_g;
    let target_a = i64::midpoint(p.lo_a, p.hi_a);
    let mut in_a = vec![false; sub_g.n_macro];
    if sub_g.macro_pop[start_m] >= p.lo_a {
        return SweepGrowthOutcome::CrossingUnit {
            in_a,
            c_cross: start_m,
        };
    }

    let mut forbidden = vec![false; sub_g.n_macro];
    in_a[start_m] = true;
    let mut pop_a = sub_g.macro_pop[start_m];
    let mut c_cross = usize::MAX;

    loop {
        let mut best_nb = usize::MAX;
        let mut best_sc = f64::NEG_INFINITY;
        for u in 0..sub_g.n_macro {
            if in_a[u] || forbidden[u] {
                continue;
            }
            let mut touches_a = false;
            let mut w_a = 0.0;
            let mut w_b = 0.0;
            for &(nb, w) in &sub_g.macro_adj[u] {
                if in_a[nb] {
                    touches_a = true;
                    w_a += w;
                } else {
                    w_b += w;
                }
            }
            if !touches_a {
                continue;
            }
            let proj = (sub_g.macro_cx[u] * dx + sub_g.macro_cy[u] * dy) * 80_000.0;
            let sc = (w_a - 0.6 * w_b) + proj + (rng.next_f64() - 0.5) * 4000.0;
            if sc > best_sc {
                best_sc = sc;
                best_nb = u;
            }
        }
        if best_nb == usize::MAX {
            break;
        }
        if pop_a + sub_g.macro_pop[best_nb] > p.hi_a {
            c_cross = best_nb;
            break;
        }
        in_a[best_nb] = true;
        if !macro_complement_connected(sub_g, &in_a) {
            in_a[best_nb] = false;
            forbidden[best_nb] = true;
            if pop_a + sub_g.macro_pop[best_nb] >= p.lo_a && c_cross == usize::MAX {
                c_cross = best_nb;
            }
            continue;
        }
        pop_a += sub_g.macro_pop[best_nb];
        if pop_a >= p.lo_a {
            let mut va = Vec::new();
            let mut vb = Vec::new();
            let mut assign_tmp = vec![1usize; sub_g.n];
            for v in 0..sub_g.n {
                if in_a[sub_g.macro_of_vtd[v]] {
                    va.push(v);
                    assign_tmp[v] = 0;
                } else {
                    vb.push(v);
                }
            }
            return SweepGrowthOutcome::ZeroSplitHit(sub_g.cut_length(&assign_tmp), va, vb);
        }
        if pop_a >= target_a {
            break;
        }
    }

    if c_cross == usize::MAX || sub_g.macro_vtds[c_cross].len() < 2 {
        SweepGrowthOutcome::Failed
    } else {
        SweepGrowthOutcome::CrossingUnit { in_a, c_cross }
    }
}

fn run_one_directional_sweep(
    p: &SweepParams<'_>,
    sw: usize,
    n_sweeps: usize,
    rng: &mut Rng,
) -> Option<(f64, Vec<usize>, Vec<usize>)> {
    let sub_g = p.sub_g;
    let ang =
        (sw as f64) * std::f64::consts::TAU / (n_sweeps as f64) + (rng.next_f64() - 0.5) * 0.35;
    let (dx, dy) = (ang.cos(), ang.sin());

    let mut start_m = 0usize;
    let mut best_proj = f64::NEG_INFINITY;
    for m in 0..sub_g.n_macro {
        if sub_g.macro_is_water[m] {
            continue;
        }
        let proj = sub_g.macro_cx[m] * dx + sub_g.macro_cy[m] * dy;
        if proj > best_proj {
            best_proj = proj;
            start_m = m;
        }
    }

    let (in_a, c_cross) = match grow_directional_macro_half(p, dx, dy, start_m, rng) {
        SweepGrowthOutcome::ZeroSplitHit(cut, va, vb) => return Some((cut, va, vb)),
        SweepGrowthOutcome::CrossingUnit { in_a, c_cross } => (in_a, c_cross),
        SweepGrowthOutcome::Failed => return None,
    };

    let mut ext_a = HashSet::new();
    let mut ext_b = HashSet::new();
    let mut pop_a_ext = 0i64;
    let mut pop_b_ext = 0i64;
    for m in 0..sub_g.n_macro {
        if m == c_cross {
            continue;
        }
        if in_a[m] {
            pop_a_ext += sub_g.macro_pop[m];
            ext_a.extend(&sub_g.macro_vtds[m]);
        } else {
            pop_b_ext += sub_g.macro_pop[m];
            ext_b.extend(&sub_g.macro_vtds[m]);
        }
    }

    let c_pop = sub_g.macro_pop[c_cross];
    let c_lo = (p.lo_a - pop_a_ext)
        .max(c_pop - (sub_g.total_pop - p.lo_a - pop_b_ext))
        .max(0);
    let c_hi = (p.hi_a - pop_a_ext)
        .min(c_pop - (sub_g.total_pop - p.hi_a - pop_b_ext))
        .min(c_pop);
    if c_lo > c_hi {
        return None;
    }

    let req = Carve2WayRequest {
        county: c_cross,
        ext_a_vtds: &ext_a,
        ext_b_vtds: &ext_b,
        lo_a: c_lo,
        hi_a: c_hi,
        strict_rule5_min_splits: p.strict_rule5,
        dual_budget: p.dual_budget / 2,
        seed: p.seed ^ ((sw as u64 + 1) * 7919),
    };
    let res = carve_county_2way(sub_g, &req, p.cache)?;
    let mut va: Vec<usize> = ext_a.into_iter().collect();
    let mut vb: Vec<usize> = ext_b.into_iter().collect();
    for &(v, side) in &res.vtd_side {
        if side == 0 {
            va.push(v);
        } else {
            vb.push(v);
        }
    }
    let cut = two_way_vtds_contiguous(sub_g, &va, &vb)?;
    Some((cut, va, vb))
}

fn try_fallback_macro_expansion(
    sub_g: &StateGraph,
    lo_a: i64,
    hi_a: i64,
    seed: u64,
) -> Option<(f64, Vec<usize>, Vec<usize>)> {
    if sub_g.n_macro < 2 || sub_g.seats > 4 {
        return None;
    }
    let mut big_macros: Vec<(usize, i64)> = (0..sub_g.n_macro)
        .filter(|&mu| sub_g.macro_vtds[mu].len() >= 2 && !sub_g.macro_is_water[mu])
        .map(|mu| (mu, sub_g.macro_pop[mu]))
        .collect();
    big_macros.sort_by_key(|&(_, p)| Reverse(p));
    big_macros.truncate(2);

    for (bi, &(exp_m, _)) in big_macros.iter().enumerate() {
        let mut vg = vec![0i32; sub_g.n];
        let mut m = 0usize;
        for (mu, vtds) in sub_g.macro_vtds.iter().enumerate().take(sub_g.n_macro) {
            if mu == exp_m {
                for &v in vtds {
                    vg[v] = m as i32;
                    m += 1;
                }
            } else {
                for &v in vtds {
                    vg[v] = m as i32;
                }
                m += 1;
            }
        }
        if !(2..=420).contains(&m) {
            continue;
        }
        let prob_e = build_subproblem_from_vtd_groups(
            sub_g,
            SubProblemSpec {
                vtd_group: &vg,
                m,
                lo_a,
                hi_a,
                pinned: vec![-1i8; m],
                require_touch_a: false,
                require_touch_b: false,
            },
        );
        if let Some(s) = solve_primal_2way(&prob_e, 4, 3000, seed ^ ((bi as u64 + 1) * 0xd1b5_4a32))
        {
            let mut va = Vec::new();
            let mut vb = Vec::new();
            for v in 0..sub_g.n {
                if s.side[vg[v] as usize] == 0 {
                    va.push(v);
                } else {
                    vb.push(v);
                }
            }
            return Some((s.cost, va, vb));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn bisect_once_min_perim(
    sub_g: &StateGraph,
    k_a: usize,
    k_b: usize,
    strict_rule5: bool,
    dual_budget: usize,
    seed: u64,
    cache: Option<&CarveCache>,
    ultra: bool,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let lo_a = ((k_a as i64) * sub_g.lo_pop).max(sub_g.total_pop - (k_b as i64) * sub_g.hi_pop);
    let hi_a = ((k_a as i64) * sub_g.hi_pop).min(sub_g.total_pop - (k_b as i64) * sub_g.lo_pop);
    if lo_a > hi_a {
        return None;
    }

    let mut best = try_zero_split_bisection(sub_g, lo_a, hi_a, dual_budget, seed);
    if best.is_some() && sub_g.n_macro > 150 && !ultra {
        return best.map(|(_, a, b)| (a, b));
    }

    let mut rng = Rng::new(seed ^ 0x9e37_79b9);
    let n_sweeps = if sub_g.n_macro <= 1 {
        1
    } else if ultra {
        12
    } else if sub_g.n > 800 || sub_g.n_macro > 150 {
        6
    } else if sub_g.n_macro <= 60 {
        8
    } else {
        10
    };

    let sweep_params = SweepParams {
        sub_g,
        lo_a,
        hi_a,
        strict_rule5,
        dual_budget,
        seed,
        cache,
    };

    for sw in 0..n_sweeps {
        if let Some((cut, va, vb)) =
            run_one_directional_sweep(&sweep_params, sw, n_sweeps, &mut rng)
        {
            if best.as_ref().is_none_or(|b| cut + 1e-6 < b.0) {
                best = Some((cut, va, vb));
            }
            if !ultra && sub_g.n > 1200 {
                break;
            }
        }
    }

    if best.is_none() {
        best = try_fallback_macro_expansion(sub_g, lo_a, hi_a, seed);
    }

    best.map(|(_, va, vb)| (va, vb))
}

#[allow(clippy::too_many_arguments)]
fn recurse_bisect_once(
    cur_g: &StateGraph,
    strict_r5: bool,
    dual_b: usize,
    seed: u64,
    depth: usize,
    budget: &mut usize,
    ultra: bool,
    enforce_l1_cap: bool,
) -> Option<Vec<usize>> {
    if cur_g.seats == 1 {
        return Some(vec![0usize; cur_g.n]);
    }
    if *budget == 0 {
        return None;
    }
    *budget -= 1;

    let half = cur_g.seats / 2;
    let split_choices: Vec<(usize, usize)> = if cur_g.seats == 2 {
        vec![(1, 1)]
    } else if cur_g.seats >= 8 {
        if (seed + depth as u64).is_multiple_of(2) {
            vec![(half, cur_g.seats - half), (1, cur_g.seats - 1)]
        } else {
            vec![(1, cur_g.seats - 1), (half, cur_g.seats - half)]
        }
    } else if (seed + depth as u64).is_multiple_of(3) {
        vec![(half, cur_g.seats - half), (1, cur_g.seats - 1)]
    } else {
        vec![
            (half, cur_g.seats - half),
            (1, cur_g.seats - 1),
            (2.min(cur_g.seats - 1), cur_g.seats - 2.min(cur_g.seats - 1)),
        ]
    };

    for (ci, &(ka, kb)) in split_choices.iter().enumerate() {
        if ka == 0 || kb == 0 || *budget == 0 {
            continue;
        }
        let step_seed = seed ^ ((depth as u64 + 1) * 0x517c_c1b7 + (ci as u64) * 31_337);
        if let Some((va, vb)) =
            bisect_once_min_perim(cur_g, ka, kb, strict_r5, dual_b, step_seed, None, ultra)
        {
            let Ok((ga, map_a)) = cur_g.extract_subgraph(&va, ka, false) else {
                continue;
            };
            let Some(aa) = recurse_bisect_once(
                &ga,
                strict_r5,
                dual_b,
                seed ^ 0xaaaa_1111 ^ (depth as u64 * 17),
                depth + 1,
                budget,
                ultra,
                enforce_l1_cap,
            ) else {
                continue;
            };
            let Ok((gb, map_b)) = cur_g.extract_subgraph(&vb, kb, false) else {
                continue;
            };
            let Some(ab) = recurse_bisect_once(
                &gb,
                strict_r5,
                dual_b,
                seed ^ 0xbbbb_2222 ^ (depth as u64 * 31),
                depth + 1,
                budget,
                ultra,
                enforce_l1_cap,
            ) else {
                continue;
            };
            let mut out = vec![0usize; cur_g.n];
            for (i, &orig_v) in map_a.iter().enumerate() {
                out[orig_v] = aa[i];
            }
            for (i, &orig_v) in map_b.iter().enumerate() {
                out[orig_v] = ka + ab[i];
            }
            if cur_g.all_districts_contiguous(&out) {
                return Some(out);
            }
        }
    }
    if cur_g.seats <= 6 {
        let pseed = seed ^ (depth as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95);
        if let Some(assign) = solve_geodesic_power_diagram(cur_g, strict_r5, pseed) {
            if !enforce_l1_cap || cur_g.count_l1_splits(&assign) <= cur_g.seats {
                return Some(assign);
            }
        }
    }
    None
}

/// Re-partitions a 3-seat subgraph via multi-angle `(1+2)` bisection and fast local 2-opt polish.
///
/// Called by Pass F (`lns_pass_3opt_ruin_recreate`) to break triple-point / Y-junction local optima.
#[must_use]
pub(crate) fn repartition_3seat_subgraph(
    sub_g: &StateGraph,
    strict_rule5: bool,
    ultra: bool,
    seed: u64,
) -> Option<Vec<usize>> {
    if sub_g.seats != 3 || sub_g.n < 6 {
        return None;
    }
    let n_att = if ultra { 8usize } else { 4usize };
    let dual_b = if ultra { 60_000 } else { 20_000 };
    let mut best: Option<(f64, Vec<usize>)> = None;

    for att in 0..n_att {
        let s1 = seed ^ (att as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let Some((v1, v23)) =
            bisect_once_min_perim(sub_g, 1, 2, strict_rule5, dual_b, s1, None, false)
        else {
            continue;
        };
        let Ok((g23, map23)) = sub_g.extract_subgraph(&v23, 2, false) else {
            continue;
        };
        let Some((v2, v3)) = bisect_once_min_perim(
            &g23,
            1,
            1,
            strict_rule5,
            dual_b,
            s1 ^ 0xabcd_1234,
            None,
            false,
        ) else {
            continue;
        };
        let mut assign = vec![0usize; sub_g.n];
        for &v in &v1 {
            assign[v] = 0;
        }
        for &v in &v2 {
            assign[map23[v]] = 1;
        }
        for &v in &v3 {
            assign[map23[v]] = 2;
        }
        if !sub_g.all_districts_contiguous(&assign) {
            continue;
        }
        let c = sub_g.cut_length(&assign);
        if best.as_ref().is_none_or(|b| c + 1e-6 < b.0) {
            best = Some((c, assign));
        }
    }

    let n_pd = if ultra { 4usize } else { 2usize };
    for p_att in 0..n_pd {
        let pseed = seed ^ (p_att as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95);
        if let Some(assign) = solve_geodesic_power_diagram(sub_g, strict_rule5, pseed) {
            let c = sub_g.cut_length(&assign);
            if best.as_ref().is_none_or(|b| c + 1e-6 < b.0) {
                best = Some((c, assign));
            }
        }
    }

    let (_, mut winner) = best?;
    let _ = lns_polish_full_plan_with_opts(
        sub_g,
        &mut winner,
        LnsOptions {
            strict_rule5,
            max_splits: None,
            max_rounds: 6,
            limit_s: 3.0,
            ultra: false,
            seed: seed ^ 0x5555,
        },
        None,
        None,
    );
    Some(winner)
}

fn solve_bisection_fast_once(
    g: &StateGraph,
    strict_rule5: bool,
    dual_b: usize,
    seed: u64,
    ultra: bool,
    enforce_l1_cap: bool,
) -> Option<Vec<usize>> {
    if g.seats == 1 {
        return Some(vec![0usize; g.n]);
    }
    let retries = 3usize;
    let mut best: Option<(f64, Vec<usize>)> = None;
    let max_keep = if ultra && g.seats <= 16 { 3 } else { 1 };
    let mut kept = 0usize;
    for t in 0..retries {
        let mut budget = g.seats * 4 + 12;
        if let Some(assign) = recurse_bisect_once(
            g,
            strict_rule5,
            dual_b,
            seed ^ ((t as u64 + 1) * 1_000_003),
            0,
            &mut budget,
            ultra,
            enforce_l1_cap,
        ) {
            let cut = g.cut_length(&assign);
            if best.as_ref().is_none_or(|b| cut + 1e-6 < b.0) {
                best = Some((cut, assign));
            }
            kept += 1;
            if kept >= max_keep {
                break;
            }
        }
    }
    best.map(|(_, a)| a)
}

/// Multi-threaded recursive balanced bisection solver with full ultra/LNS options.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn solve_recursive_bisection_kway_ex(
    g: &StateGraph,
    strict_rule5: bool,
    deep: bool,
    ultra: bool,
    trials_override: Option<usize>,
    lns_seconds: Option<f64>,
    threads: usize,
    seed: u64,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    if g.seats == 1 {
        return Some(FullPlan {
            assign: vec![0usize; g.n],
            cut_m: 0.0,
            total_perim_m: g.state_ext_w,
            l1_splits: 0,
            proven_optimal: true,
            note: "Single district".to_string(),
        });
    }

    let n_trials = trials_override.unwrap_or(if ultra {
        48
    } else if deep {
        14
    } else {
        8
    });
    let dual_b = if ultra {
        140_000
    } else if deep {
        100_000
    } else {
        40_000
    };
    let cache = CarveCache::new();
    let n_threads = threads.max(1);

    let next_tr = AtomicUsize::new(0);
    let mut cand_slots: Vec<Vec<(usize, FullPlan)>> = vec![Vec::new(); n_threads];
    std::thread::scope(|s| {
        for slot in &mut cand_slots {
            let next_ref = &next_tr;
            s.spawn(move || loop {
                let tr = next_ref.fetch_add(1, AtomOrd::Relaxed);
                if tr >= n_trials {
                    break;
                }
                let mut budget = g.seats * 3 + 8;
                if let Some(assign) = recurse_bisect_once(
                    g,
                    strict_rule5,
                    dual_b,
                    seed ^ ((tr as u64 + 1) * 1_000_003),
                    0,
                    &mut budget,
                    ultra && g.seats <= 20,
                    true,
                ) {
                    let cut_m = g.cut_length(&assign);
                    let tot = g.total_perimeter(&assign);
                    let sp = g.count_l1_splits(&assign);
                    if let Some(p) = pool {
                        p.record_plan(g, &assign);
                    }
                    slot.push((
                        tr,
                        FullPlan {
                            assign,
                            cut_m,
                            total_perim_m: tot,
                            l1_splits: sp,
                            proven_optimal: false,
                            note: "Recursive bisection + 2-Opt ReCom".to_string(),
                        },
                    ));
                }
            });
        }
    });

    let mut indexed_cands: Vec<(usize, FullPlan)> = cand_slots.into_iter().flatten().collect();
    if indexed_cands.is_empty() {
        return None;
    }
    indexed_cands.sort_by(|a, b| a.1.cut_m.total_cmp(&b.1.cut_m).then_with(|| a.0.cmp(&b.0)));
    let cands: Vec<FullPlan> = indexed_cands.into_iter().map(|(_, p)| p).collect();

    let limit_s = lns_seconds.unwrap_or(if ultra {
        120.0
    } else if g.seats >= 25 {
        30.0
    } else if g.seats >= 13 {
        22.0
    } else {
        60.0
    });
    if limit_s == 0.0 {
        return cands.into_iter().next();
    }

    let n_polish = cands.len().min(if ultra {
        n_threads.clamp(8, 24)
    } else if deep {
        8
    } else {
        4
    });
    let lns_rounds = if ultra {
        45
    } else if deep {
        16
    } else {
        10
    };
    let next_pol = AtomicUsize::new(0);
    let mut pol_slots: Vec<Vec<(usize, FullPlan)>> = vec![Vec::new(); n_threads];
    std::thread::scope(|s| {
        for slot in &mut pol_slots {
            let cands_ref = &cands;
            let cache_ref = &cache;
            let next_ref = &next_pol;
            s.spawn(move || loop {
                let j = next_ref.fetch_add(1, AtomOrd::Relaxed);
                if j >= n_polish {
                    break;
                }
                let mut p = cands_ref[j].clone();
                let nc = lns_polish_full_plan_with_opts(
                    g,
                    &mut p.assign,
                    LnsOptions {
                        strict_rule5,
                        max_splits: None,
                        max_rounds: if ultra { 500 } else { lns_rounds },
                        limit_s,
                        ultra,
                        seed: seed ^ (j as u64 * 999_983),
                    },
                    Some(cache_ref),
                    pool,
                );
                p.cut_m = nc;
                p.total_perim_m = g.total_perimeter(&p.assign);
                p.l1_splits = g.count_l1_splits(&p.assign);
                if let Some(pl) = pool {
                    pl.record_plan(g, &p.assign);
                }
                slot.push((j, p));
            });
        }
    });

    let mut pol: Vec<(usize, FullPlan)> = pol_slots.into_iter().flatten().collect();
    pol.sort_by(|a, b| a.1.cut_m.total_cmp(&b.1.cut_m).then_with(|| a.0.cmp(&b.0)));
    pol.into_iter().next().map(|(_, p)| p)
}

/// Multi-threaded recursive balanced bisection solver for arbitrary `K >= 2`, keeping
/// `<= K - 1` Level-1 splits and polishing the top candidates with 2-opt Dual-A* `ReCom` LNS.
#[must_use]
pub fn solve_recursive_bisection_kway(
    g: &StateGraph,
    strict_rule5: bool,
    deep: bool,
    threads: usize,
    seed: u64,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    solve_recursive_bisection_kway_ex(
        g,
        strict_rule5,
        deep,
        false,
        None,
        None,
        threads,
        seed,
        pool,
    )
}

fn solve_rule3_exact_fit(
    g: &StateGraph,
    mega_m: &[(usize, usize)],
    opts: &Rule3SolveOptions,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    let mut full_assign = vec![usize::MAX; g.n];
    let mut next_d = 0usize;
    for &(c, m) in mega_m {
        let (sub_g, map_v) = g.extract_subgraph(&g.macro_vtds[c], m, true).ok()?;
        let sub_p = solve_recursive_bisection_kway_ex(
            &sub_g,
            opts.strict_rule5,
            opts.deep,
            opts.ultra,
            opts.trials_override,
            opts.lns_seconds,
            opts.threads,
            opts.seed ^ (c as u64 * 997),
            None,
        )?;
        for (i, &ov) in map_v.iter().enumerate() {
            full_assign[ov] = next_d + sub_p.assign[i];
        }
        next_d += m;
    }
    if full_assign.contains(&usize::MAX) || !g.all_districts_contiguous(&full_assign) {
        return None;
    }
    let cut_m = g.cut_length(&full_assign);
    let tot = g.total_perimeter(&full_assign);
    let sp = g.count_l1_splits(&full_assign);
    if let Some(pl) = pool {
        pl.record_plan(g, &full_assign);
    }
    Some(FullPlan {
        assign: full_assign,
        cut_m,
        total_perim_m: tot,
        l1_splits: sp,
        proven_optimal: false,
        note: "Rule 3 exact mega-county decomposition".to_string(),
    })
}

fn solve_rule3_single_external_seat(
    g: &StateGraph,
    mega_target: (usize, usize),
    allow_waiver: bool,
    opts: &Rule3SolveOptions,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
    t0: Instant,
) -> Option<FullPlan> {
    let (mc, m_seats) = mega_target;
    let mut ext_vtds = HashSet::new();
    let mut ext_pop = 0i64;
    for v in 0..g.n {
        if g.macro_of_vtd[v] != mc {
            ext_vtds.insert(v);
            ext_pop += g.pop[v];
        }
    }
    let c_pop = g.macro_pop[mc];
    let lo_spill = (g.lo_pop - ext_pop)
        .max(c_pop - (m_seats as i64) * g.hi_pop)
        .max(0);
    let hi_spill = (g.hi_pop - ext_pop)
        .min(c_pop - (m_seats as i64) * g.lo_pop)
        .min(c_pop);
    if lo_spill > hi_spill {
        return None;
    }

    let empty_b = HashSet::new();
    let req = Carve2WayRequest {
        county: mc,
        ext_a_vtds: &ext_vtds,
        ext_b_vtds: &empty_b,
        lo_a: lo_spill,
        hi_a: hi_spill,
        strict_rule5_min_splits: opts.strict_rule5,
        dual_budget: if opts.ultra {
            1_000_000
        } else if opts.deep {
            600_000
        } else {
            200_000
        },
        seed: opts.seed ^ 0x4141,
    };
    let res = carve_county_2way(g, &req, Some(cache))?;
    let mut int_vtds = Vec::new();
    let mut full_assign = vec![0usize; g.n];
    for &(v, side) in &res.vtd_side {
        if side == 0 {
            full_assign[v] = 0;
        } else {
            int_vtds.push(v);
        }
    }
    let (sub_g, map_v) = g.extract_subgraph(&int_vtds, m_seats, true).ok()?;
    let sub_p = solve_recursive_bisection_kway_ex(
        &sub_g,
        opts.strict_rule5,
        opts.deep,
        opts.ultra,
        opts.trials_override,
        opts.lns_seconds,
        opts.threads,
        opts.seed ^ 0x5252,
        None,
    )?;
    for (i, &ov) in map_v.iter().enumerate() {
        full_assign[ov] = 1 + sub_p.assign[i];
    }
    if !g.all_districts_contiguous(&full_assign) || !g.satisfies_rule3(&full_assign, !allow_waiver)
    {
        return None;
    }
    let limit_s = opts
        .lns_seconds
        .unwrap_or(if opts.ultra { 120.0 } else { 60.0 });
    let nc = lns_polish_full_plan_with_opts(
        g,
        &mut full_assign,
        LnsOptions {
            strict_rule5: opts.strict_rule5,
            max_splits: opts.max_splits_override,
            max_rounds: if opts.ultra {
                1000
            } else if opts.deep {
                18
            } else {
                10
            },
            limit_s,
            ultra: opts.ultra,
            seed: opts.seed ^ 0x6363,
        },
        Some(cache),
        pool,
    );
    let tot = g.total_perimeter(&full_assign);
    let sp = g.count_l1_splits(&full_assign);
    if let Some(pl) = pool {
        pl.record_plan(g, &full_assign);
    }
    if opts.verbose {
        println!(
            "[Rule 3 k_rem=1] Solved in {:.2}s | total={:.4} mi | cut={:.4} mi | splits={sp}",
            t0.elapsed().as_secs_f64(),
            tot / METERS_PER_MILE,
            nc / METERS_PER_MILE,
        );
    }
    Some(FullPlan {
        assign: full_assign,
        cut_m: nc,
        total_perim_m: tot,
        l1_splits: sp,
        proven_optimal: false,
        note: "Rule 3 exact mega-county spillover + interior solve".to_string(),
    })
}

/// Exact Rule 3 mega-county decomposition solver.
///
/// Tries strict Rule 3 (zero sole-link waivers) first and falls back to waiving sole-link
/// counties only if strict containment is infeasible.
#[must_use]
pub fn solve_with_rule3_decomposition(
    g: &StateGraph,
    opts: &Rule3SolveOptions,
    pool: Option<&DistrictPool>,
) -> Option<FullPlan> {
    let t0 = Instant::now();

    for &allow_waiver in &[false, true] {
        let mut mega_m: Vec<(usize, usize)> = Vec::new();
        let mut m_tot = 0usize;
        for c in 0..g.n_l1 {
            let m = g.req_whole_seats[c];
            if m >= 1 && (!allow_waiver || !g.sole_link_waiver[c]) {
                mega_m.push((c, m));
                m_tot += m;
            }
        }
        if m_tot == 0 {
            return None;
        }
        if allow_waiver && !g.sole_link_waiver.iter().any(|&w| w) {
            break;
        }

        let k_rem = g.seats - m_tot;
        if opts.verbose {
            println!(
                "[Rule 3] Active mega-counties={} (allow_waiver={allow_waiver}): locking {m_tot} internal whole seats, {k_rem} inter-county seats remain",
                mega_m.len(),
            );
        }

        let cache = CarveCache::new();
        if k_rem == 0 {
            if let Some(plan) = solve_rule3_exact_fit(g, &mega_m, opts, pool) {
                return Some(plan);
            }
            continue;
        }
        if k_rem == 1 && mega_m.len() == 1 {
            if let Some(plan) =
                solve_rule3_single_external_seat(g, mega_m[0], allow_waiver, opts, &cache, pool, t0)
            {
                return Some(plan);
            }
            continue;
        }

        if let Some(plan) =
            solve_rule3_general(g, &mega_m, k_rem, allow_waiver, opts, &cache, pool, t0)
        {
            return Some(plan);
        }
    }

    None
}

fn polish_rule3_candidates(
    g: &StateGraph,
    realized: &[FullPlan],
    opts: &Rule3SolveOptions,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
    t0: Instant,
) -> Option<FullPlan> {
    let n_threads = opts.threads.max(1);
    let n_pol = realized.len().min(if opts.ultra {
        n_threads.clamp(8, 24)
    } else if opts.deep {
        6
    } else if g.seats >= 20 {
        2
    } else {
        3
    });
    let rounds = if opts.ultra {
        1000
    } else if opts.deep {
        14
    } else if g.seats >= 20 {
        5
    } else {
        8
    };
    let limit_s = opts.lns_seconds.unwrap_or(if opts.ultra {
        150.0
    } else if g.seats >= 25 {
        30.0
    } else if g.seats >= 13 {
        22.0
    } else {
        60.0
    });

    let next_pol = AtomicUsize::new(0);
    let mut pol_slots: Vec<Vec<(usize, FullPlan)>> = vec![Vec::new(); n_threads];
    std::thread::scope(|s| {
        for slot in &mut pol_slots {
            let next_ref = &next_pol;
            s.spawn(move || loop {
                let j = next_ref.fetch_add(1, AtomOrd::Relaxed);
                if j >= n_pol {
                    break;
                }
                let mut p = realized[j].clone();
                let nc = lns_polish_full_plan_with_opts(
                    g,
                    &mut p.assign,
                    LnsOptions {
                        strict_rule5: opts.strict_rule5,
                        max_splits: opts.max_splits_override,
                        max_rounds: rounds,
                        limit_s,
                        ultra: opts.ultra,
                        seed: opts.seed ^ (j as u64 * 123_457),
                    },
                    Some(cache),
                    pool,
                );
                p.cut_m = nc;
                p.total_perim_m = g.total_perimeter(&p.assign);
                p.l1_splits = g.count_l1_splits(&p.assign);
                if let Some(pl) = pool {
                    pl.record_plan(g, &p.assign);
                }
                slot.push((j, p));
            });
        }
    });

    let mut pol: Vec<(usize, FullPlan)> = pol_slots.into_iter().flatten().collect();
    pol.sort_by(|a, b| a.1.cut_m.total_cmp(&b.1.cut_m).then_with(|| a.0.cmp(&b.0)));
    let winner = pol.into_iter().next().map(|(_, p)| p)?;
    if opts.verbose {
        println!(
            "[Rule 3] WINNER in {:.2}s | total={:.4} mi | cut={:.4} mi | splits={}",
            t0.elapsed().as_secs_f64(),
            winner.total_perim_m / METERS_PER_MILE,
            winner.cut_m / METERS_PER_MILE,
            winner.l1_splits
        );
    }
    Some(winner)
}

#[allow(clippy::too_many_arguments)]
fn solve_rule3_general(
    g: &StateGraph,
    mega_m: &[(usize, usize)],
    k_rem: usize,
    allow_waiver: bool,
    opts: &Rule3SolveOptions,
    cache: &CarveCache,
    pool: Option<&DistrictPool>,
    t0: Instant,
) -> Option<FullPlan> {
    let target_i = g.total_pop / (g.seats as i64);
    let n_starts = opts.trials_override.unwrap_or(if opts.ultra {
        96
    } else if opts.deep {
        14
    } else {
        8
    });
    let max_splits_cap = opts.max_splits_override.unwrap_or(g.seats - 1);
    let n_threads = opts.threads.max(1);
    let allow_early_exit = !opts.ultra && opts.trials_override.is_none();

    let next_tr = AtomicUsize::new(0);
    let mut trial_slots: Vec<Vec<(usize, FullPlan)>> = vec![Vec::new(); n_threads];
    let cnt_route_ok = AtomicUsize::new(0);
    let cnt_core_ok = AtomicUsize::new(0);
    let cnt_step2_ok = AtomicUsize::new(0);
    let cnt_split_ok = AtomicUsize::new(0);
    let cnt_contig_ok = AtomicUsize::new(0);
    let cnt_r5_ok = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for slot in &mut trial_slots {
            let next_ref = &next_tr;
            let r_ok = &cnt_route_ok;
            let c_ok = &cnt_core_ok;
            let s2_ok = &cnt_step2_ok;
            let sp_ok = &cnt_split_ok;
            let cg_ok = &cnt_contig_ok;
            let r5_ok = &cnt_r5_ok;
            s.spawn(move || loop {
                let tr = next_ref.fetch_add(1, AtomOrd::Relaxed);
                if tr >= n_starts {
                    break;
                }
                let done_r5 = r5_ok.load(AtomOrd::Relaxed);
                if allow_early_exit
                    && g.seats >= 20
                    && ((done_r5 >= 2 && t0.elapsed().as_secs_f64() > 60.0)
                        || (done_r5 >= 1 && t0.elapsed().as_secs_f64() > 140.0))
                {
                    break;
                }
                let tseed = opts.seed ^ (tr as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let trial_ctx = Rule3TrialCtx {
                    g,
                    mega_m,
                    k_rem,
                    target_i,
                    strict_rule5: opts.strict_rule5,
                    ultra: opts.ultra,
                    cnt_route_ok: r_ok,
                    cnt_core_ok: c_ok,
                    cnt_step2_ok: s2_ok,
                };
                let Some(assign) = run_one_rule3_trial(&trial_ctx, tseed) else {
                    continue;
                };
                let sp = g.count_l1_splits(&assign);
                if sp > max_splits_cap {
                    continue;
                }
                sp_ok.fetch_add(1, AtomOrd::Relaxed);
                if !g.all_districts_contiguous(&assign) {
                    continue;
                }
                cg_ok.fetch_add(1, AtomOrd::Relaxed);
                if g.satisfies_rule3(&assign, !allow_waiver)
                    && (!opts.strict_rule5 || g.satisfies_rule5(&assign))
                {
                    r5_ok.fetch_add(1, AtomOrd::Relaxed);
                    let cut_m = g.cut_length(&assign);
                    let tot = g.total_perimeter(&assign);
                    if let Some(pl) = pool {
                        pl.record_plan(g, &assign);
                    }
                    slot.push((
                        tr,
                        FullPlan {
                            assign,
                            cut_m,
                            total_perim_m: tot,
                            l1_splits: sp,
                            proven_optimal: false,
                            note: "Rule 3 mega-county decomposition + 2-Opt ReCom".to_string(),
                        },
                    ));
                }
            });
        }
    });

    let mut indexed_realized: Vec<(usize, FullPlan)> = trial_slots.into_iter().flatten().collect();
    indexed_realized.sort_by(|a, b| a.1.cut_m.total_cmp(&b.1.cut_m).then_with(|| a.0.cmp(&b.0)));
    let realized: Vec<FullPlan> = indexed_realized.into_iter().map(|(_, p)| p).collect();
    if opts.verbose {
        let best_pre = realized
            .iter()
            .map(|p| p.total_perim_m)
            .fold(f64::INFINITY, f64::min)
            / METERS_PER_MILE;
        println!(
            "[Rule 3] Realized {}/{n_starts} full Rule-3+5 valid plans in {:.2}s (route={}, cores={}, step2={}, sp={}, contig={}, r5={}, best pre-LNS={best_pre:.2} mi)",
            realized.len(),
            t0.elapsed().as_secs_f64(),
            cnt_route_ok.load(AtomOrd::Relaxed),
            cnt_core_ok.load(AtomOrd::Relaxed),
            cnt_step2_ok.load(AtomOrd::Relaxed),
            cnt_split_ok.load(AtomOrd::Relaxed),
            cnt_contig_ok.load(AtomOrd::Relaxed),
            cnt_r5_ok.load(AtomOrd::Relaxed),
        );
    }

    if realized.is_empty() {
        return None;
    }
    polish_rule3_candidates(g, &realized, opts, cache, pool, t0)
}

struct MainAndExclaves {
    main_vtds: Vec<usize>,
    main_set: HashSet<usize>,
    exclave_vtds: Vec<usize>,
    exclave_pop: i64,
    main_pop: i64,
}

fn decompose_main_and_exclaves(g: &StateGraph, c_vtds: &[usize]) -> Option<MainAndExclaves> {
    if c_vtds.is_empty() {
        return None;
    }
    let mc_set: HashSet<usize> = c_vtds.iter().copied().collect();
    let mut int_vis: HashSet<usize> = HashSet::with_capacity(c_vtds.len());
    let mut int_comps: Vec<Vec<usize>> = Vec::new();
    for &s in c_vtds {
        if !int_vis.insert(s) {
            continue;
        }
        let mut comp = Vec::new();
        let mut stk = vec![s];
        while let Some(u) = stk.pop() {
            comp.push(u);
            for e in &g.adj[u] {
                if mc_set.contains(&e.to) && int_vis.insert(e.to) {
                    stk.push(e.to);
                }
            }
        }
        int_comps.push(comp);
    }
    let main_ci = (0..int_comps.len())
        .max_by_key(|&ci| int_comps[ci].iter().map(|&v| g.pop[v]).sum::<i64>())?;
    let mut main_vtds = Vec::new();
    let mut exclave_vtds = Vec::new();
    let mut exclave_pop = 0i64;
    for (ci, comp) in int_comps.into_iter().enumerate() {
        if ci == main_ci {
            main_vtds = comp;
        } else {
            for v in comp {
                exclave_pop += g.pop[v];
                exclave_vtds.push(v);
            }
        }
    }
    let main_pop = main_vtds.iter().map(|&v| g.pop[v]).sum();
    let main_set = main_vtds.iter().copied().collect();
    Some(MainAndExclaves {
        main_vtds,
        main_set,
        exclave_vtds,
        exclave_pop,
        main_pop,
    })
}

fn collect_external_components(
    g: &StateGraph,
    rem_set: &HashSet<usize>,
    main_set: &HashSet<usize>,
) -> Vec<HashSet<usize>> {
    let mut rem_sorted: Vec<usize> = rem_set.iter().copied().collect();
    rem_sorted.sort_unstable();
    let mut ext_vis: HashSet<usize> = HashSet::with_capacity(rem_set.len());
    let mut ext_comps: Vec<HashSet<usize>> = Vec::new();
    for s in rem_sorted {
        if main_set.contains(&s) || !ext_vis.insert(s) {
            continue;
        }
        let mut comp = HashSet::new();
        let mut stk = vec![s];
        comp.insert(s);
        while let Some(u) = stk.pop() {
            for e in &g.adj[u] {
                if rem_set.contains(&e.to) && !main_set.contains(&e.to) && ext_vis.insert(e.to) {
                    comp.insert(e.to);
                    stk.push(e.to);
                }
            }
        }
        ext_comps.push(comp);
    }
    ext_comps
}

fn build_mega_rule5_groupings(
    g: &StateGraph,
    mc: usize,
    main: &MainAndExclaves,
    strict_rule5: bool,
    rng: &mut Rng,
) -> (Vec<(Vec<i32>, usize)>, usize) {
    let raw = build_county_rule5_units(g, mc);
    let mut atomic_units: Vec<Vec<usize>> = Vec::new();
    let mut atomic_indiv: Vec<bool> = Vec::new();
    let mut free_vtds: Vec<usize> = Vec::new();
    for (ui, unit) in raw.atomic_units.into_iter().enumerate() {
        let kept: Vec<usize> = unit
            .into_iter()
            .filter(|v| main.main_set.contains(v))
            .collect();
        if !kept.is_empty() {
            atomic_units.push(kept);
            atomic_indiv.push(raw.atomic_indiv[ui]);
        }
    }
    for v in raw.free_vtds {
        if main.main_set.contains(&v) {
            free_vtds.push(v);
        }
    }
    let has_sub = !atomic_units.is_empty()
        && (atomic_units.len() > 1 || !free_vtds.is_empty() || atomic_indiv.iter().any(|&x| x));

    let mut groupings: Vec<(Vec<i32>, usize)> = Vec::new();
    if has_sub {
        let mut vg0 = vec![-1i32; g.n];
        let mut m0 = 0usize;
        for unit in &atomic_units {
            for &v in unit {
                vg0[v] = m0 as i32;
            }
            m0 += 1;
        }
        for &v in &free_vtds {
            vg0[v] = m0 as i32;
            m0 += 1;
        }
        if m0 >= 2 {
            groupings.push((vg0, m0));
        }

        let mut cand_l2s: Vec<(usize, i64)> = atomic_units
            .iter()
            .enumerate()
            .filter_map(|(ui, unit)| {
                if atomic_indiv[ui] || unit.len() < 2 {
                    return None;
                }
                Some((ui, unit.iter().map(|&v| g.pop[v]).sum::<i64>()))
            })
            .collect();
        cand_l2s.sort_by_key(|&(_, p)| Reverse(p));
        cand_l2s.truncate(if strict_rule5 { 8 } else { 6 });
        if cand_l2s.len() > 1 {
            let rot = rng.next_usize(cand_l2s.len());
            cand_l2s.rotate_left(rot);
        }
        for &(split_ui, _) in cand_l2s.iter().take(8) {
            let mut vg1 = vec![-1i32; g.n];
            let mut m1 = 0usize;
            for (uj, u2) in atomic_units.iter().enumerate() {
                if uj == split_ui {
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
            for &v in &free_vtds {
                vg1[v] = m1 as i32;
                m1 += 1;
            }
            if m1 >= 2 {
                groupings.push((vg1, m1));
            }
        }
    }

    let fallback_idx = groupings.len();
    let mut vg_v = vec![-1i32; g.n];
    let mut mv = 0usize;
    for (ui, unit) in atomic_units.iter().enumerate() {
        if atomic_indiv[ui] {
            for &v in unit {
                vg_v[v] = mv as i32;
            }
            mv += 1;
        }
    }
    for &v in &main.main_vtds {
        if vg_v[v] == -1 {
            vg_v[v] = mv as i32;
            mv += 1;
        }
    }
    if mv >= 2 {
        groupings.push((vg_v, mv));
    }

    (groupings, fallback_idx)
}

struct GroupTopology {
    m: usize,
    pop: Vec<i64>,
    cx: Vec<f64>,
    cy: Vec<f64>,
    adj: Vec<Vec<usize>>,
    touch_ext: Vec<Vec<usize>>,
    is_bnd: Vec<bool>,
}

fn build_group_topology(
    g: &StateGraph,
    main_vtds: &[usize],
    vg: &[i32],
    m: usize,
    ext_comps: &[HashSet<usize>],
) -> Option<GroupTopology> {
    let mut pop = vec![0i64; m];
    let mut cx = vec![0.0f64; m];
    let mut cy = vec![0.0f64; m];
    let mut cnt = vec![0usize; m];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut touch_ext: Vec<Vec<usize>> = vec![Vec::new(); ext_comps.len()];
    let mut touch_seen: Vec<HashSet<usize>> = vec![HashSet::new(); ext_comps.len()];
    let mut is_bnd = vec![false; m];

    for &v in main_vtds {
        let gu = vg[v] as usize;
        pop[gu] += g.pop[v];
        cx[gu] += g.cx[v];
        cy[gu] += g.cy[v];
        cnt[gu] += 1;
        if g.ext_w[v] > 0.0 {
            is_bnd[gu] = true;
        }
        for e in &g.adj[v] {
            let gv = vg[e.to];
            if gv >= 0 {
                let gvu = gv as usize;
                if gvu != gu && !adj[gu].contains(&gvu) {
                    adj[gu].push(gvu);
                }
            } else {
                is_bnd[gu] = true;
                for (eci, ecomp) in ext_comps.iter().enumerate() {
                    if ecomp.contains(&e.to) && touch_seen[eci].insert(gu) {
                        touch_ext[eci].push(gu);
                    }
                }
            }
        }
    }
    for u in 0..m {
        let c = cnt[u].max(1) as f64;
        cx[u] /= c;
        cy[u] /= c;
    }
    if touch_ext.iter().any(Vec::is_empty) {
        return None;
    }
    Some(GroupTopology {
        m,
        pop,
        cx,
        cy,
        adj,
        touch_ext,
        is_bnd,
    })
}

fn finalize_core_pins(
    topo: &GroupTopology,
    pinned_vec: &mut [i8],
    min_core_needed: i64,
    main_spill_hi: i64,
) -> Option<i64> {
    let mut vis = vec![false; topo.m];
    let mut comps: Vec<(i64, Vec<usize>)> = Vec::new();
    for s in 0..topo.m {
        if pinned_vec[s] == 0 || vis[s] {
            continue;
        }
        let mut cp = 0i64;
        let mut comp = Vec::new();
        let mut stk = vec![s];
        vis[s] = true;
        while let Some(u) = stk.pop() {
            cp += topo.pop[u];
            comp.push(u);
            for &nb in &topo.adj[u] {
                if pinned_vec[nb] != 0 && !vis[nb] {
                    vis[nb] = true;
                    stk.push(nb);
                }
            }
        }
        comps.push((cp, comp));
    }
    let best_ci = (0..comps.len()).max_by_key(|&i| comps[i].0)?;
    if comps[best_ci].0 < min_core_needed {
        return None;
    }
    for (ci, (_, comp)) in comps.iter().enumerate() {
        if ci != best_ci {
            for &u in comp {
                pinned_vec[u] = 0;
            }
        }
    }
    let tot_pin: i64 = (0..topo.m)
        .filter(|&u| pinned_vec[u] == 0)
        .map(|u| topo.pop[u])
        .sum();
    (tot_pin <= main_spill_hi).then_some(tot_pin)
}

fn build_spillover_pin_candidates(
    topo: &GroupTopology,
    min_core_needed: i64,
    main_spill_hi: i64,
    ang: f64,
    rng: &mut Rng,
) -> Vec<(Vec<i8>, i64)> {
    let mut pin_candidates: Vec<(Vec<i8>, i64)> = Vec::new();
    let n_ext = topo.touch_ext.len();

    if n_ext == 1 {
        let t0 = &topo.touch_ext[0];
        for att in 0..3 {
            let a2 = ang + f64::from(att) * 2.094_395_1;
            let (dx2, dy2) = (a2.cos(), a2.sin());
            if let Some(&anchor) = t0.iter().max_by(|&&a, &&b| {
                let pa = topo.cx[a] * dx2 + topo.cy[a] * dy2;
                let pb = topo.cx[b] * dx2 + topo.cy[b] * dy2;
                pa.total_cmp(&pb)
            }) {
                if topo.pop[anchor] <= main_spill_hi {
                    let mut pvec = vec![-1i8; topo.m];
                    pvec[anchor] = 0;
                    if let Some(pp) =
                        finalize_core_pins(topo, &mut pvec, min_core_needed, main_spill_hi)
                    {
                        pin_candidates.push((pvec, pp));
                    }
                }
            }
        }
        return pin_candidates;
    }

    if n_ext < 2 {
        return pin_candidates;
    }

    let root_list = &topo.touch_ext[0];
    let mut roots_to_try: Vec<usize> = Vec::new();
    for &(edx, edy) in &[(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        if let Some(&r) = root_list.iter().max_by(|&&a, &&b| {
            (topo.cx[a] * edx + topo.cy[a] * edy).total_cmp(&(topo.cx[b] * edx + topo.cy[b] * edy))
        }) {
            if !roots_to_try.contains(&r) {
                roots_to_try.push(r);
            }
        }
    }
    for _ in 0..3 {
        let r = root_list[rng.next_usize(root_list.len())];
        if !roots_to_try.contains(&r) {
            roots_to_try.push(r);
        }
    }

    for &int_mult in &[15i64, 4i64, 1i64] {
        for &r_pick in &roots_to_try {
            let mut tree_nodes: HashSet<usize> = HashSet::new();
            tree_nodes.insert(r_pick);

            for eci in 1..n_ext {
                let target_set: HashSet<usize> = topo.touch_ext[eci].iter().copied().collect();
                if tree_nodes.iter().any(|u| target_set.contains(u)) {
                    continue;
                }
                let mut dist = vec![i64::MAX; topo.m];
                let mut prev = vec![usize::MAX; topo.m];
                let mut pq: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
                for &tn in &tree_nodes {
                    dist[tn] = 0;
                    pq.push(Reverse((0, tn)));
                }
                let mut hit = usize::MAX;
                while let Some(Reverse((d, u))) = pq.pop() {
                    if d > dist[u] {
                        continue;
                    }
                    if target_set.contains(&u) {
                        hit = u;
                        break;
                    }
                    for &nb in &topo.adj[u] {
                        let base_w = topo.pop[nb].max(1);
                        let step = if topo.is_bnd[nb] {
                            base_w
                        } else {
                            base_w.saturating_mul(int_mult)
                        };
                        let nd = d.saturating_add(step);
                        if nd < dist[nb] {
                            dist[nb] = nd;
                            prev[nb] = u;
                            pq.push(Reverse((nd, nb)));
                        }
                    }
                }
                if hit == usize::MAX {
                    tree_nodes.clear();
                    break;
                }
                let mut cur = hit;
                while cur != usize::MAX {
                    tree_nodes.insert(cur);
                    cur = prev[cur];
                }
            }
            if !tree_nodes.is_empty() {
                let mut pvec = vec![-1i8; topo.m];
                for &u in &tree_nodes {
                    pvec[u] = 0;
                }
                if let Some(pp) =
                    finalize_core_pins(topo, &mut pvec, min_core_needed, main_spill_hi)
                {
                    pin_candidates.push((pvec, pp));
                }
            }
        }
        if !pin_candidates.is_empty() {
            break;
        }
    }
    pin_candidates.sort_by_key(|&(_, pp)| pp);
    pin_candidates.truncate(3);
    pin_candidates
}

#[allow(clippy::too_many_arguments)]
fn carve_mega_county_core(
    g: &StateGraph,
    mc: usize,
    m_seats: usize,
    rem_set: &HashSet<usize>,
    spill_lo: i64,
    spill_hi: i64,
    strict_rule5: bool,
    ultra: bool,
    rng: &mut Rng,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let main = decompose_main_and_exclaves(g, &g.macro_vtds[mc])?;
    let main_spill_lo = (spill_lo - main.exclave_pop).max(0);
    let main_spill_hi = (spill_hi - main.exclave_pop).min(main.main_pop);
    if main_spill_lo > main_spill_hi {
        return None;
    }

    let ext_comps = collect_external_components(g, rem_set, &main.main_set);
    if main_spill_lo == 0
        && ext_comps.len() <= 1
        && main.main_pop >= (m_seats as i64) * g.lo_pop
        && main.main_pop <= (m_seats as i64) * g.hi_pop
    {
        return Some((main.main_vtds, main.exclave_vtds));
    }
    if main_spill_hi == 0 {
        return None;
    }

    let (groupings, fallback_idx) = build_mega_rule5_groupings(g, mc, &main, strict_rule5, rng);
    let ang = rng.next_f64() * std::f64::consts::TAU;
    let min_core_needed = (m_seats as i64) * g.lo_pop;
    let mut best_core: Option<(f64, Vec<usize>, Vec<usize>)> = None;
    let mut eval_groupings = 0usize;

    for (gi, (vg, m)) in groupings.into_iter().enumerate() {
        let Some(topo) = build_group_topology(g, &main.main_vtds, &vg, m, &ext_comps) else {
            continue;
        };
        let pin_candidates =
            build_spillover_pin_candidates(&topo, min_core_needed, main_spill_hi, ang, rng);
        if pin_candidates.is_empty() {
            continue;
        }

        let restarts = if m > 800 {
            if ultra {
                6
            } else {
                4
            }
        } else if m > 350 {
            if ultra {
                10
            } else {
                8
            }
        } else if m > 180 {
            14
        } else {
            18
        };
        let iters = if m > 800 {
            4500
        } else if m > 350 {
            5000
        } else {
            (m * 14).clamp(3500, 5500)
        };

        for (pinned, _) in pin_candidates {
            let prob = build_subproblem_from_vtd_groups(
                g,
                SubProblemSpec {
                    vtd_group: &vg,
                    m,
                    lo_a: main_spill_lo,
                    hi_a: main_spill_hi,
                    pinned,
                    require_touch_a: false,
                    require_touch_b: false,
                },
            );
            if let Some(sol) = solve_primal_2way(&prob, restarts, iters, rng.next_u64()) {
                let mut core_vtds = Vec::new();
                let mut spill_vtds = main.exclave_vtds.clone();
                for &v in &main.main_vtds {
                    if sol.side[vg[v] as usize] == 1 {
                        core_vtds.push(v);
                    } else {
                        spill_vtds.push(v);
                    }
                }
                let core_pop: i64 = core_vtds.iter().map(|&v| g.pop[v]).sum();
                if core_pop < (m_seats as i64) * g.lo_pop || core_pop > (m_seats as i64) * g.hi_pop
                {
                    continue;
                }
                if strict_rule5 && gi == fallback_idx && g.n_l2 > 0 {
                    let mut l2_side: HashMap<usize, u8> = HashMap::new();
                    for &v in &main.main_vtds {
                        let s2 = g.l2[v];
                        if s2 >= 0 && g.l2_is_contig[s2 as usize] {
                            let bit = if sol.side[vg[v] as usize] == 1 { 2 } else { 1 };
                            *l2_side.entry(s2 as usize).or_insert(0) |= bit;
                        }
                    }
                    let n_sp = l2_side.values().filter(|&&b| b == 3).count();
                    if n_sp > m_seats.min(2) {
                        continue;
                    }
                }
                if !ultra {
                    return Some((core_vtds, spill_vtds));
                }
                if best_core.as_ref().is_none_or(|b| sol.cost + 1e-6 < b.0) {
                    best_core = Some((sol.cost, core_vtds, spill_vtds));
                }
            }
        }
        if best_core.is_some() {
            eval_groupings += 1;
            if eval_groupings >= 3 {
                break;
            }
        }
    }

    best_core.map(|(_, c, s)| (c, s))
}

struct Rule3TrialCtx<'a> {
    g: &'a StateGraph,
    mega_m: &'a [(usize, usize)],
    k_rem: usize,
    target_i: i64,
    strict_rule5: bool,
    ultra: bool,
    cnt_route_ok: &'a AtomicUsize,
    cnt_core_ok: &'a AtomicUsize,
    cnt_step2_ok: &'a AtomicUsize,
}

fn is_vtd_subset_connected(g: &StateGraph, subset: &HashSet<usize>) -> bool {
    let Some(&s0) = subset.iter().next() else {
        return true;
    };
    let mut vis: HashSet<usize> = HashSet::with_capacity(subset.len());
    let mut stk = vec![s0];
    vis.insert(s0);
    while let Some(u) = stk.pop() {
        for e in &g.adj[u] {
            if subset.contains(&e.to) && vis.insert(e.to) {
                stk.push(e.to);
            }
        }
    }
    vis.len() == subset.len()
}

fn solve_subgraph_kway(
    sub_g: &StateGraph,
    strict_rule5: bool,
    dual_b: usize,
    seed: u64,
    ultra: bool,
    intra_county: bool,
) -> Option<Vec<usize>> {
    let mut best =
        solve_bisection_fast_once(sub_g, strict_rule5, dual_b, seed, ultra, !intra_county)
            .map(|assign| (sub_g.cut_length(&assign), assign));

    // Geodesic power diagrams naturally form non-guillotine honeycomb packings and reliably
    // partition large mega-county interiors (e.g. 13-seat Los Angeles) where bisection fails.
    let n_pd = if intra_county {
        if ultra {
            3usize
        } else {
            2usize
        }
    } else if best.is_none() || ultra {
        2usize
    } else {
        0usize
    };
    let max_sp = sub_g.seats;
    for att in 0..n_pd {
        let pseed = seed ^ (att as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95);
        if let Some(assign) = solve_geodesic_power_diagram(sub_g, strict_rule5, pseed) {
            if !intra_county && sub_g.count_l1_splits(&assign) > max_sp {
                continue;
            }
            let c = sub_g.cut_length(&assign);
            if best.as_ref().is_none_or(|b| c + 1e-6 < b.0) {
                best = Some((c, assign));
            }
        }
    }
    best.map(|(_, a)| a)
}

#[allow(clippy::too_many_lines)]
fn run_one_rule3_trial(ctx: &Rule3TrialCtx<'_>, seed: u64) -> Option<Vec<usize>> {
    let g = ctx.g;
    let mut rng = Rng::new(seed);
    let mut rem_set: HashSet<usize> = (0..g.n).collect();
    let mut rem_pop = g.total_pop;
    let mut locked_cores: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(ctx.mega_m.len());

    let mut order: Vec<(usize, usize)> = ctx.mega_m.to_vec();
    if ctx.ultra {
        match seed % 4 {
            0 => order.sort_by_key(|&(c, ms)| (g.macro_pop[c] - (ms as i64) * ctx.target_i).max(0)),
            1 => order.sort_by_key(|&(c, _)| Reverse(g.macro_pop[c])),
            2 => order.sort_by_key(|&(c, ms)| {
                Reverse((g.macro_pop[c] - (ms as i64) * ctx.target_i).max(0))
            }),
            _ => {
                for i in (1..order.len()).rev() {
                    let j = rng.next_usize(i + 1);
                    order.swap(i, j);
                }
            }
        }
    } else {
        match seed % 3 {
            0 | 1 => {
                order.sort_by_key(|&(c, ms)| (g.macro_pop[c] - (ms as i64) * ctx.target_i).max(0));
            }
            _ => order.sort_by_key(|&(c, _)| Reverse(g.macro_pop[c])),
        }
    }

    let mut rem_seats_total = g.seats;
    for &(mc, m_seats) in &order {
        let c_pop = g.macro_pop[mc];
        let seats_after = rem_seats_total - m_seats;
        let raw_lo = ((m_seats as i64) * g.lo_pop).max(rem_pop - (seats_after as i64) * g.hi_pop);
        let raw_hi = ((m_seats as i64) * g.hi_pop).min(rem_pop - (seats_after as i64) * g.lo_pop);
        if raw_lo > raw_hi {
            return None;
        }
        let (core_lo, core_hi) = if m_seats >= 2 && (!ctx.ultra || (seed & 1) == 0) {
            let ideal_c = (m_seats as i64) * ctx.target_i;
            let half_w = ((g.hi_pop - g.lo_pop) / 3).max(350);
            let c_lo = raw_lo.max(ideal_c - half_w);
            let c_hi = raw_hi.min(ideal_c + half_w);
            if c_lo <= c_hi {
                (c_lo, c_hi)
            } else {
                (raw_lo, raw_hi)
            }
        } else {
            (raw_lo, raw_hi)
        };
        let spill_lo = (c_pop - core_hi).max(0);
        let spill_hi = (c_pop - core_lo).min(c_pop);
        let (core_vtds, _) = carve_mega_county_core(
            g,
            mc,
            m_seats,
            &rem_set,
            spill_lo,
            spill_hi,
            ctx.strict_rule5,
            ctx.ultra,
            &mut rng,
        )?;
        let cp: i64 = core_vtds.iter().map(|&v| g.pop[v]).sum();
        for &v in &core_vtds {
            rem_set.remove(&v);
        }
        rem_pop -= cp;
        rem_seats_total -= m_seats;

        if !is_vtd_subset_connected(g, &rem_set) {
            return None;
        }
        locked_cores.push((mc, m_seats, core_vtds));
    }

    ctx.cnt_route_ok.fetch_add(1, AtomOrd::Relaxed);

    let mut assign = vec![usize::MAX; g.n];
    let mut next_d = 0usize;
    let sub_dual_b = if ctx.ultra { 60_000 } else { 25_000 };
    for (mc, m_seats, core_vtds) in locked_cores {
        if m_seats == 1 {
            for v in core_vtds {
                assign[v] = next_d;
            }
            next_d += 1;
        } else {
            let (sub_g, map_v) = g.extract_subgraph(&core_vtds, m_seats, true).ok()?;
            let sub_assign = solve_subgraph_kway(
                &sub_g,
                ctx.strict_rule5,
                sub_dual_b,
                rng.next_u64() ^ (mc as u64 * 777),
                ctx.ultra,
                true,
            )?;
            for (i, &ov) in map_v.iter().enumerate() {
                assign[ov] = next_d + sub_assign[i];
            }
            next_d += m_seats;
        }
    }
    ctx.cnt_core_ok.fetch_add(1, AtomOrd::Relaxed);

    let mut rem_vtds: Vec<usize> = rem_set.into_iter().collect();
    rem_vtds.sort_unstable();
    if ctx.k_rem == 1 {
        for v in rem_vtds {
            assign[v] = next_d;
        }
        next_d += 1;
    } else {
        let (rem_g, map_v) = g.extract_subgraph(&rem_vtds, ctx.k_rem, false).ok()?;
        let rem_assign = solve_subgraph_kway(
            &rem_g,
            ctx.strict_rule5,
            sub_dual_b,
            rng.next_u64() ^ 0x517c_c1b7,
            ctx.ultra,
            false,
        )?;
        for (i, &ov) in map_v.iter().enumerate() {
            assign[ov] = next_d + rem_assign[i];
        }
        next_d += ctx.k_rem;
    }

    if next_d != g.seats || assign.contains(&usize::MAX) {
        return None;
    }
    let mut dp = vec![0i64; g.seats];
    for v in 0..g.n {
        dp[assign[v]] += g.pop[v];
    }
    if dp.iter().any(|&p| p < g.lo_pop || p > g.hi_pop) {
        return None;
    }
    ctx.cnt_step2_ok.fetch_add(1, AtomOrd::Relaxed);
    Some(assign)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn district_pool_starts_empty() {
        let pool = DistrictPool::new();
        assert!(pool.is_empty());
        assert_eq!(pool.len(), 0);
    }
}
