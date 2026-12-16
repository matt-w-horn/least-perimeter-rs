//! Graph-geodesic balanced power diagrams (additively weighted Voronoi partitions) for K-way
//! least-perimeter seeding.
//!
//! Uses multi-source Dijkstra on the DRA primal graph (`dist[s_j] = -w_j`) coupled with
//! perimeter-normalized damped Kantorovich dual ascent, staggered empty-cell respawning,
//! Lloyd centroid recentering, and 1-ring-accelerated contiguous population balancing.

use crate::dual_cut::Rng;
use crate::graph::StateGraph;
use crate::heap::MinHeapEntry;
use std::collections::{BTreeMap, BinaryHeap, HashSet, VecDeque};

const METERS_PER_DEG_LAT: f64 = 111_320.0;

struct UnitGraph {
    nu: usize,
    units: Vec<Vec<usize>>,
    pop: Vec<i64>,
    /// Projected metric X coordinate (meters).
    cx: Vec<f64>,
    /// Projected metric Y coordinate (meters).
    cy: Vec<f64>,
    /// `(neighbor_unit, shared_border_m, centroid_distance_m)`.
    adj: Vec<Vec<(usize, f64, f64)>>,
}

impl UnitGraph {
    fn projection_scales(g: &StateGraph) -> (f64, f64) {
        let is_geo_deg = g.n > 0
            && g.cx.iter().all(|&x| x.is_finite() && x.abs() <= 360.0)
            && g.cy.iter().all(|&y| y.is_finite() && y.abs() <= 90.0);
        if !is_geo_deg {
            return (1.0, 1.0);
        }
        let mean_lat_rad = (g.cy.iter().sum::<f64>() / (g.n as f64)).to_radians();
        let scale_x = METERS_PER_DEG_LAT * mean_lat_rad.cos().abs().max(0.1);
        (scale_x, METERS_PER_DEG_LAT)
    }

    fn build(g: &StateGraph) -> Self {
        let (scale_x, scale_y) = Self::projection_scales(g);

        // Zero-L2 fast path (30 non-MCD states + CT/MA/RI + NYC): operate directly on VTDs in O(V+E).
        if g.n_l2 == 0 {
            let nu = g.n;
            let units: Vec<Vec<usize>> = (0..nu).map(|v| vec![v]).collect();
            let cx: Vec<f64> = g.cx.iter().map(|&x| x * scale_x).collect();
            let cy: Vec<f64> = g.cy.iter().map(|&y| y * scale_y).collect();
            let mut adj = vec![Vec::new(); nu];
            for &(u, v, w) in &g.edges {
                if u != v {
                    let d = (cx[u] - cx[v]).hypot(cy[u] - cy[v]).max(1.0);
                    adj[u].push((v, w, d));
                    adj[v].push((u, w, d));
                }
            }
            return Self {
                nu,
                units,
                pop: g.pop.clone(),
                cx,
                cy,
                adj,
            };
        }

        // Precompute MCD populations once in O(V) (avoids O(M^2) inner-loop rescan).
        let mut l2_pop = vec![0i64; g.n_l2];
        for (su, vtds) in g.l2_vtds.iter().enumerate() {
            l2_pop[su] = vtds.iter().map(|&mv| g.pop[mv]).sum();
        }
        let keep_cap = g.lo_pop / 3;

        let mut units: Vec<Vec<usize>> = Vec::new();
        let mut vtd_to_u = vec![usize::MAX; g.n];
        let mut l2_seen = vec![false; g.n_l2];

        for v in 0..g.n {
            if vtd_to_u[v] != usize::MAX {
                continue;
            }
            if g.l2[v] >= 0 {
                let su = g.l2[v] as usize;
                if !l2_seen[su] && l2_pop[su] <= keep_cap {
                    l2_seen[su] = true;
                    let uid = units.len();
                    let mut mems = Vec::with_capacity(g.l2_vtds[su].len());
                    for &mv in &g.l2_vtds[su] {
                        if vtd_to_u[mv] == usize::MAX {
                            vtd_to_u[mv] = uid;
                            mems.push(mv);
                        }
                    }
                    if !mems.is_empty() {
                        units.push(mems);
                        continue;
                    }
                }
            }
            let uid = units.len();
            vtd_to_u[v] = uid;
            units.push(vec![v]);
        }

        let nu = units.len();
        let mut pop = vec![0i64; nu];
        let mut cx = vec![0.0f64; nu];
        let mut cy = vec![0.0f64; nu];
        for (ui, mems) in units.iter().enumerate() {
            let mut p_sum = 0i64;
            let (mut wx, mut wy, mut sx, mut sy) = (0.0, 0.0, 0.0, 0.0);
            for &v in mems {
                let pv = g.pop[v];
                let xv = g.cx[v] * scale_x;
                let yv = g.cy[v] * scale_y;
                p_sum += pv;
                wx += xv * (pv as f64);
                wy += yv * (pv as f64);
                sx += xv;
                sy += yv;
            }
            pop[ui] = p_sum;
            if p_sum > 0 {
                cx[ui] = wx / (p_sum as f64);
                cy[ui] = wy / (p_sum as f64);
            } else {
                let inv = 1.0 / (mems.len().max(1) as f64);
                cx[ui] = sx * inv;
                cy[ui] = sy * inv;
            }
        }

        let mut pair_w: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for &(u, v, w) in &g.edges {
            let uu = vtd_to_u[u];
            let uv = vtd_to_u[v];
            if uu != uv {
                let key = (uu.min(uv), uu.max(uv));
                *pair_w.entry(key).or_insert(0.0) += w;
            }
        }

        let mut adj = vec![Vec::new(); nu];
        for ((a, b), w) in pair_w {
            let d = (cx[a] - cx[b]).hypot(cy[a] - cy[b]).max(1.0);
            adj[a].push((b, w, d));
            adj[b].push((a, w, d));
        }

        Self {
            nu,
            units,
            pop,
            cx,
            cy,
            adj,
        }
    }

    /// Fast 1-ring non-articulation check before falling back to full BFS contiguity.
    fn stays_contiguous_without(
        &self,
        assign_u: &[usize],
        target_d: usize,
        removed_u: usize,
    ) -> bool {
        let mut same_nbs = [0usize; 16];
        let mut n_same = 0usize;
        let mut overflow = false;
        for &(nb, _, _) in &self.adj[removed_u] {
            if assign_u[nb] == target_d {
                if n_same < same_nbs.len() {
                    same_nbs[n_same] = nb;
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
                // Degree-1 leaf of `target_d` can only break contiguity if it was the sole node.
                return true;
            }
            // Check whether all same-district neighbors of `removed_u` are mutually reachable within
            // the 1-ring `same_nbs[0..n_same]` (sufficient condition for non-articulation!).
            let mut reached = 1u16;
            let mut stk = [0usize; 16];
            stk[0] = 0;
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let cur = same_nbs[stk[sp]];
                for &(nb, _, _) in &self.adj[cur] {
                    if nb == removed_u {
                        continue;
                    }
                    for (idx, &cand) in same_nbs.iter().enumerate().take(n_same) {
                        if cand == nb && (reached & (1u16 << idx)) == 0 {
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
        self.is_district_contiguous_excluding(assign_u, target_d, removed_u)
    }

    fn is_district_contiguous_excluding(
        &self,
        assign_u: &[usize],
        target_d: usize,
        excluded_u: usize,
    ) -> bool {
        let mut total = 0usize;
        let mut start = usize::MAX;
        for (u, &d) in assign_u.iter().enumerate() {
            if u != excluded_u && d == target_d {
                total += 1;
                if start == usize::MAX {
                    start = u;
                }
            }
        }
        if total <= 1 {
            return total == 1;
        }
        let mut seen = vec![false; self.nu];
        let mut q = VecDeque::with_capacity(total);
        seen[start] = true;
        q.push_back(start);
        let mut vis = 0usize;
        while let Some(u) = q.pop_front() {
            vis += 1;
            for &(v, _, _) in &self.adj[u] {
                if v != excluded_u && assign_u[v] == target_d && !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        vis == total
    }
}

struct VoronoiScratch {
    best_dist: Vec<f64>,
    pq: BinaryHeap<MinHeapEntry<(usize, usize)>>,
}

impl VoronoiScratch {
    fn new(nu: usize) -> Self {
        Self {
            best_dist: vec![f64::INFINITY; nu],
            pq: BinaryHeap::with_capacity(nu.saturating_mul(2)),
        }
    }
}

fn pick_initial_sites(ug: &UnitGraph, k: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
    let mut sites = Vec::with_capacity(k);
    let mut chosen = vec![false; ug.nu];
    let first = rng.next_usize(ug.nu);
    sites.push(first);
    chosen[first] = true;

    let mut min_d2 = vec![f64::INFINITY; ug.nu];
    for _ in 1..k {
        let last = sites[sites.len() - 1];
        let (lx, ly) = (ug.cx[last], ug.cy[last]);
        let mut best_u = usize::MAX;
        let mut best_score = -1.0f64;
        for u in 0..ug.nu {
            if chosen[u] {
                continue;
            }
            let d2 = (ug.cx[u] - lx).powi(2) + (ug.cy[u] - ly).powi(2);
            if d2 < min_d2[u] {
                min_d2[u] = d2;
            }
            let jitter = 0.85 + 0.30 * rng.next_f64();
            let weight = (ug.pop[u].max(1) as f64).powf(0.35);
            let score = min_d2[u] * weight * jitter;
            if score > best_score {
                best_score = score;
                best_u = u;
            }
        }
        if best_u == usize::MAX {
            break;
        }
        chosen[best_u] = true;
        sites.push(best_u);
    }
    sites
}

fn run_geodesic_voronoi(
    ug: &UnitGraph,
    sites: &[usize],
    weights: &[f64],
    assign_u: &mut [usize],
    cell_pop: &mut [i64],
    scratch: &mut VoronoiScratch,
) {
    assign_u.fill(usize::MAX);
    cell_pop.fill(0);
    scratch.best_dist.fill(f64::INFINITY);
    scratch.pq.clear();

    for (j, &s) in sites.iter().enumerate() {
        let d0 = -weights[j];
        if d0 < scratch.best_dist[s] {
            scratch.best_dist[s] = d0;
            scratch
                .pq
                .push(MinHeapEntry::with_tie_breaker(d0, j * ug.nu + s, (j, s)));
        }
    }

    while let Some(entry) = scratch.pq.pop() {
        let (j, u) = entry.payload;
        if assign_u[u] != usize::MAX {
            continue;
        }
        assign_u[u] = j;
        cell_pop[j] += ug.pop[u];
        let du = entry.priority;
        for &(v, _, len) in &ug.adj[u] {
            if assign_u[v] == usize::MAX {
                let nd = du + len;
                if nd < scratch.best_dist[v] {
                    scratch.best_dist[v] = nd;
                    scratch
                        .pq
                        .push(MinHeapEntry::with_tie_breaker(nd, j * ug.nu + v, (j, v)));
                }
            }
        }
    }

    // Assign any disconnected micro-islands to nearest site by projected distance.
    for (u, slot) in assign_u.iter_mut().enumerate() {
        if *slot == usize::MAX {
            let best_j = sites
                .iter()
                .enumerate()
                .min_by(|&(ja, &sa), &(jb, &sb)| {
                    let da = (ug.cx[u] - ug.cx[sa]).hypot(ug.cy[u] - ug.cy[sa]) - weights[ja];
                    let db = (ug.cx[u] - ug.cx[sb]).hypot(ug.cy[u] - ug.cy[sb]) - weights[jb];
                    da.total_cmp(&db).then_with(|| ja.cmp(&jb))
                })
                .map_or(0, |(j, _)| j);
            *slot = best_j;
            cell_pop[best_j] += ug.pop[u];
        }
    }
}

fn recenter_sites_lloyd(ug: &UnitGraph, assign_u: &[usize], sites: &mut [usize]) {
    let k = sites.len();
    let mut sum_x = vec![0.0; k];
    let mut sum_y = vec![0.0; k];
    let mut sum_p = vec![0.0; k];
    for (u, &d) in assign_u.iter().enumerate() {
        let w = ug.pop[u].max(1) as f64;
        sum_x[d] += ug.cx[u] * w;
        sum_y[d] += ug.cy[u] * w;
        sum_p[d] += w;
    }
    let mut best_d2 = vec![f64::INFINITY; k];
    for (u, &d) in assign_u.iter().enumerate() {
        if sum_p[d] <= 0.0 {
            continue;
        }
        let mx = sum_x[d] / sum_p[d];
        let my = sum_y[d] / sum_p[d];
        let d2 = (ug.cx[u] - mx).powi(2) + (ug.cy[u] - my).powi(2);
        if d2 < best_d2[d] {
            best_d2[d] = d2;
            sites[d] = u;
        }
    }
}

/// Computes each district's shared internal boundary perimeter for Kantorovich Hessian scaling.
fn compute_cell_perimeters(ug: &UnitGraph, assign_u: &[usize], k: usize) -> Vec<f64> {
    let mut perim = vec![0.0f64; k];
    for u in 0..ug.nu {
        let du = assign_u[u];
        for &(v, w, _) in &ug.adj[u] {
            if u < v && assign_u[v] != du {
                let dv = assign_u[v];
                perim[du] += w;
                perim[dv] += w;
            }
        }
    }
    perim
}

/// Respawns empty cells onto distinct farthest units distributed across descending-pop districts.
fn respawn_empty_cells(
    ug: &UnitGraph,
    assign_u: &[usize],
    cell_pop: &[i64],
    sites: &mut [usize],
    weights: &mut [f64],
    cell_scale: f64,
) {
    let k = sites.len();
    let max_w = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut used_sites: HashSet<usize> = HashSet::with_capacity(k);
    let mut donors: Vec<usize> = Vec::new();
    for j in 0..k {
        if cell_pop[j] > 0 {
            used_sites.insert(sites[j]);
            donors.push(j);
        }
    }
    if donors.is_empty() {
        return;
    }
    donors.sort_by(|&a, &b| cell_pop[b].cmp(&cell_pop[a]).then_with(|| a.cmp(&b)));

    let mut donor_cursor = 0usize;
    for j in 0..k {
        if cell_pop[j] > 0 {
            continue;
        }
        let mut spawned = false;
        for _ in 0..donors.len() {
            let donor = donors[donor_cursor % donors.len()];
            donor_cursor += 1;
            if let Some(far_u) = (0..ug.nu)
                .filter(|&u| assign_u[u] == donor && !used_sites.contains(&u))
                .max_by(|&a, &b| {
                    let da = (ug.cx[a] - ug.cx[sites[donor]]).hypot(ug.cy[a] - ug.cy[sites[donor]]);
                    let db = (ug.cx[b] - ug.cx[sites[donor]]).hypot(ug.cy[b] - ug.cy[sites[donor]]);
                    da.total_cmp(&db).then_with(|| a.cmp(&b))
                })
            {
                sites[j] = far_u;
                used_sites.insert(far_u);
                weights[j] = max_w + 0.05 * cell_scale;
                spawned = true;
                break;
            }
        }
        if !spawned && let Some(any_u) = (0..ug.nu).find(|u| !used_sites.contains(u)) {
            sites[j] = any_u;
            used_sites.insert(any_u);
            weights[j] = max_w + 0.05 * cell_scale;
        }
    }
}

const fn pop_excess(pop: i64, lo: i64, hi: i64) -> i64 {
    if pop < lo {
        lo - pop
    } else if pop > hi {
        pop - hi
    } else {
        0
    }
}

#[derive(Clone, Copy)]
struct TransferSpec {
    from_d: usize,
    to_d: usize,
    max_pop: i64,
    want_pop: i64,
    allow_zero_pop: bool,
}

fn find_contiguous_boundary_transfer(
    ug: &UnitGraph,
    assign_u: &[usize],
    spec: TransferSpec,
    cooldown: &[usize],
    step: usize,
) -> Option<usize> {
    let mut cands: Vec<(bool, i64, f64, usize)> = Vec::new();
    let fine_tune = spec.want_pop <= 25_000;
    for u in 0..ug.nu {
        if assign_u[u] != spec.from_d || ug.pop[u] > spec.max_pop {
            continue;
        }
        if !spec.allow_zero_pop && ug.pop[u] <= 0 {
            continue;
        }
        if spec.allow_zero_pop && ug.pop[u] != 0 {
            continue;
        }
        let mut w_same = 0.0;
        let mut w_to = 0.0;
        let mut touches_to = false;
        for &(v, w, _) in &ug.adj[u] {
            if assign_u[v] == spec.from_d {
                w_same += w;
            } else if assign_u[v] == spec.to_d {
                w_to += w;
                touches_to = true;
            }
        }
        if touches_to {
            let pop_err = if fine_tune && !spec.allow_zero_pop {
                (ug.pop[u] - spec.want_pop).abs()
            } else {
                0
            };
            cands.push((cooldown[u] > step, pop_err, w_same - w_to, u));
        }
    }
    cands.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    cands
        .into_iter()
        .map(|(_, _, _, u)| u)
        .find(|&u| ug.stays_contiguous_without(assign_u, spec.from_d, u))
}

fn find_rebalance_chain(
    ug: &UnitGraph,
    assign_u: &[usize],
    cell_pop: &[i64],
    lo_pop: i64,
    hi_pop: i64,
) -> Option<Vec<(usize, usize)>> {
    let k = cell_pop.len();
    let mut d_adj = vec![vec![false; k]; k];
    for u in 0..ug.nu {
        let du = assign_u[u];
        for &(v, _, _) in &ug.adj[u] {
            let dv = assign_u[v];
            if du != dv {
                d_adj[du][dv] = true;
            }
        }
    }

    let has_over = cell_pop.iter().any(|&p| p > hi_pop);
    let has_under = cell_pop.iter().any(|&p| p < lo_pop);
    let mut parent = vec![usize::MAX; k];
    let mut q = VecDeque::new();
    for (d, &p) in cell_pop.iter().enumerate() {
        let is_src = if has_over { p > hi_pop } else { p > lo_pop };
        if is_src {
            parent[d] = d;
            q.push_back(d);
        }
    }
    let mut sink = usize::MAX;
    while let Some(d) = q.pop_front() {
        let is_sink = if has_under {
            cell_pop[d] < lo_pop
        } else {
            cell_pop[d] < hi_pop
        };
        if is_sink && parent[d] != d {
            sink = d;
            break;
        }
        for (nb, &is_adj) in d_adj[d].iter().enumerate() {
            if is_adj && parent[nb] == usize::MAX {
                parent[nb] = d;
                q.push_back(nb);
            }
        }
    }
    if sink == usize::MAX {
        return None;
    }
    let mut chain = Vec::new();
    let mut cur = sink;
    while parent[cur] != cur {
        chain.push((parent[cur], cur));
        cur = parent[cur];
    }
    chain.reverse();
    Some(chain)
}

struct BalanceBounds {
    lo_pop: i64,
    hi_pop: i64,
    target: i64,
}

fn try_direct_balance_step(
    ug: &UnitGraph,
    assign_u: &mut [usize],
    cell_pop: &mut [i64],
    bounds: &BalanceBounds,
    cooldown: &mut [usize],
    step: usize,
) -> bool {
    let mut direct: Vec<(bool, i64, i64, f64, usize, usize)> = Vec::new();
    for u in 0..ug.nu {
        let d1 = assign_u[u];
        let pu = ug.pop[u];
        if pu == 0 {
            continue;
        }
        let mut w_same = 0.0;
        let mut nbs: BTreeMap<usize, f64> = BTreeMap::new();
        for &(v, w, _) in &ug.adj[u] {
            let dv = assign_u[v];
            if dv == d1 {
                w_same += w;
            } else {
                *nbs.entry(dv).or_insert(0.0) += w;
            }
        }
        for (d2, w_to) in nbs {
            let before_v = pop_excess(cell_pop[d1], bounds.lo_pop, bounds.hi_pop)
                + pop_excess(cell_pop[d2], bounds.lo_pop, bounds.hi_pop);
            let after_v = pop_excess(cell_pop[d1] - pu, bounds.lo_pop, bounds.hi_pop)
                + pop_excess(cell_pop[d2] + pu, bounds.lo_pop, bounds.hi_pop);
            let gain_v = before_v - after_v;
            let before_t =
                (cell_pop[d1] - bounds.target).abs() + (cell_pop[d2] - bounds.target).abs();
            let after_t = (cell_pop[d1] - pu - bounds.target).abs()
                + (cell_pop[d2] + pu - bounds.target).abs();
            let gain_t = before_t - after_t;
            if gain_v > 0 || (gain_v == 0 && before_v > 0 && gain_t > 0) {
                direct.push((cooldown[u] > step, gain_v, gain_t, w_same - w_to, u, d2));
            }
        }
    }
    direct.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.total_cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
            .then_with(|| a.5.cmp(&b.5))
    });

    for &(_, _, _, _, u, d2) in direct.iter().take(48) {
        let d1 = assign_u[u];
        if ug.stays_contiguous_without(assign_u, d1, u) {
            assign_u[u] = d2;
            cell_pop[d1] -= ug.pop[u];
            cell_pop[d2] += ug.pop[u];
            cooldown[u] = step + 8;
            return true;
        }
    }
    false
}

fn try_balance_population(
    ug: &UnitGraph,
    assign_u: &mut [usize],
    cell_pop: &mut [i64],
    lo_pop: i64,
    hi_pop: i64,
) -> bool {
    let bounds = BalanceBounds {
        lo_pop,
        hi_pop,
        target: i64::midpoint(lo_pop, hi_pop),
    };
    let max_iters = (cell_pop.len() * 600).max(2500);
    let mut cooldown = vec![0usize; ug.nu];
    for step in 0..max_iters {
        let total_viol: i64 = cell_pop
            .iter()
            .map(|&p| pop_excess(p, lo_pop, hi_pop))
            .sum();
        if total_viol == 0 {
            return true;
        }

        if try_direct_balance_step(ug, assign_u, cell_pop, &bounds, &mut cooldown, step) {
            continue;
        }

        let Some(chain) = find_rebalance_chain(ug, assign_u, cell_pop, lo_pop, hi_pop) else {
            break;
        };
        let src_d = chain[0].0;
        let snk_d = chain[chain.len() - 1].1;
        let want_pop = (cell_pop[src_d] - bounds.target)
            .max(bounds.target - cell_pop[snk_d])
            .max(1);
        let dyn_max_step = want_pop.max((hi_pop - lo_pop) * 16).max(200_000);

        let mut moved_any = false;
        for &(from_d, to_d) in &chain {
            let picked = find_contiguous_boundary_transfer(
                ug,
                assign_u,
                TransferSpec {
                    from_d,
                    to_d,
                    max_pop: dyn_max_step,
                    want_pop,
                    allow_zero_pop: false,
                },
                &cooldown,
                step,
            )
            .or_else(|| {
                find_contiguous_boundary_transfer(
                    ug,
                    assign_u,
                    TransferSpec {
                        from_d,
                        to_d,
                        max_pop: i64::MAX,
                        want_pop,
                        allow_zero_pop: false,
                    },
                    &cooldown,
                    step,
                )
            });
            if let Some(u) = picked {
                assign_u[u] = to_d;
                cell_pop[from_d] -= ug.pop[u];
                cell_pop[to_d] += ug.pop[u];
                cooldown[u] = step + 8;
                moved_any = true;
            }
        }
        // Fallback: bridge across 0-population water/park barriers so positive-pop VTDs become adjacent.
        if !moved_any {
            for &(from_d, to_d) in &chain {
                if let Some(u) = find_contiguous_boundary_transfer(
                    ug,
                    assign_u,
                    TransferSpec {
                        from_d,
                        to_d,
                        max_pop: 0,
                        want_pop: 0,
                        allow_zero_pop: true,
                    },
                    &cooldown,
                    step,
                ) {
                    assign_u[u] = to_d;
                    cooldown[u] = step + 16;
                    moved_any = true;
                    break;
                }
            }
        }
        if !moved_any {
            break;
        }
    }
    cell_pop.iter().all(|&p| p >= lo_pop && p <= hi_pop)
}

/// Generates a contiguous, population-balanced K-way partition via a graph-geodesic balanced
/// power diagram (additively weighted Voronoi + perimeter-normalized semi-discrete OT + snap).
#[must_use]
pub fn solve_geodesic_power_diagram(g: &StateGraph, seed: u64) -> Option<Vec<usize>> {
    let k = g.seats;
    if k < 2 || g.n < k || g.total_pop <= 0 {
        return None;
    }
    let ug = UnitGraph::build(g);
    if ug.nu < k {
        return None;
    }

    let mut sites = pick_initial_sites(&ug, k, seed);
    if sites.len() != k {
        return None;
    }
    let mut diam = 1.0f64;
    for i in 0..k {
        for j in (i + 1)..k {
            let d = (ug.cx[sites[i]] - ug.cx[sites[j]]).hypot(ug.cy[sites[i]] - ug.cy[sites[j]]);
            if d > diam {
                diam = d;
            }
        }
    }
    let cell_scale = (diam / (k as f64).sqrt()).max(1.0);
    let n_iters = if k >= 6 { 85usize } else { 45usize };

    let target = (g.total_pop as f64) / (k as f64);
    let mut weights = vec![0.0f64; k];
    let mut assign_u = vec![0usize; ug.nu];
    let mut cell_pop = vec![0i64; k];
    let mut scratch = VoronoiScratch::new(ug.nu);

    let mut best_viol = i64::MAX;
    let mut best_assign_u = vec![0usize; ug.nu];
    let mut best_cell_pop = vec![0i64; k];

    for iter in 0..n_iters {
        run_geodesic_voronoi(
            &ug,
            &sites,
            &weights,
            &mut assign_u,
            &mut cell_pop,
            &mut scratch,
        );
        let cur_viol: i64 = cell_pop
            .iter()
            .map(|&p| pop_excess(p, g.lo_pop, g.hi_pop))
            .sum();
        if cur_viol < best_viol && cell_pop.iter().all(|&p| p > 0) {
            best_viol = cur_viol;
            best_assign_u.clone_from(&assign_u);
            best_cell_pop.clone_from(&cell_pop);
        }
        if cur_viol == 0 {
            break;
        }

        if cell_pop.contains(&0) {
            respawn_empty_cells(
                &ug,
                &assign_u,
                &cell_pop,
                &mut sites,
                &mut weights,
                cell_scale,
            );
        }

        let perims = compute_cell_perimeters(&ug, &assign_u, k);
        let mean_perim = (perims.iter().sum::<f64>() / (k as f64)).max(1.0);
        let base_step = 0.30 * cell_scale / (1.0 + 0.05 * (iter as f64));
        for j in 0..k {
            if cell_pop[j] > 0 {
                // Damped inverse-perimeter Kantorovich diagonal Hessian (`dArea/dw ~ Perim`).
                let hess_scale = (mean_perim / perims[j].max(1.0)).clamp(0.35, 2.5);
                let rel_err = ((target - (cell_pop[j] as f64)) / target).clamp(-1.0, 1.0);
                weights[j] += base_step * hess_scale * rel_err;
            }
        }
        let mean_w = weights.iter().sum::<f64>() / (k as f64);
        for w in &mut weights {
            *w -= mean_w;
        }
        if iter > 0 && iter % 8 == 0 && iter < n_iters / 2 {
            recenter_sites_lloyd(&ug, &assign_u, &mut sites);
        }
    }

    // Final Voronoi evaluation after the last dual weight update, then pick lowest-violation iterate.
    run_geodesic_voronoi(
        &ug,
        &sites,
        &weights,
        &mut assign_u,
        &mut cell_pop,
        &mut scratch,
    );
    let final_viol: i64 = cell_pop
        .iter()
        .map(|&p| pop_excess(p, g.lo_pop, g.hi_pop))
        .sum();
    if best_viol < final_viol && best_viol < i64::MAX {
        assign_u = best_assign_u;
        cell_pop = best_cell_pop;
    }

    if !try_balance_population(&ug, &mut assign_u, &mut cell_pop, g.lo_pop, g.hi_pop) {
        return None;
    }

    let mut assign = vec![0usize; g.n];
    for (ui, mems) in ug.units.iter().enumerate() {
        for &v in mems {
            assign[v] = assign_u[ui];
        }
    }
    if !g.all_districts_contiguous(&assign) {
        return None;
    }
    Some(assign)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Result;
    use crate::graph::{PrimalEdge, RawGraphData};

    fn build_geo_grid(pops: &[i64], seats: usize, lo_pop: i64, hi_pop: i64) -> Result<StateGraph> {
        let n = pops.len();
        let cols = 3usize;
        let rows = n / cols;
        let mut adj = vec![Vec::new(); n];
        let mut edges = Vec::new();
        let mut cx = Vec::new();
        let mut cy = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let u = r * cols + c;
                cx.push(-118.25 + (c as f64) * 0.02);
                cy.push(34.05 + (r as f64) * 0.02);
                if c + 1 < cols {
                    let v = u + 1;
                    edges.push((u, v, 1800.0));
                    adj[u].push(PrimalEdge { to: v, w: 1800.0 });
                    adj[v].push(PrimalEdge { to: u, w: 1800.0 });
                }
                if r + 1 < rows {
                    let v = u + cols;
                    edges.push((u, v, 2200.0));
                    adj[u].push(PrimalEdge { to: v, w: 2200.0 });
                    adj[v].push(PrimalEdge { to: u, w: 2200.0 });
                }
            }
        }
        let total_pop: i64 = pops.iter().sum();
        StateGraph::from_raw(RawGraphData {
            n,
            n_l1: 1,
            n_l2: 0,
            seats,
            lo_pop,
            hi_pop,
            total_pop,
            pop: pops.to_vec(),
            l1: vec![0; n],
            l2: vec![-1; n],
            is_water: pops.iter().map(|&p| p == 0).collect(),
            cx,
            cy,
            ext_w: vec![2000.0; n],
            state_ext_w: 2000.0 * (n as f64),
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![false],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s: vec![Vec::new()],
        })
    }

    #[test]
    fn geodesic_power_diagram_balances_3seat_geo_degree_grid() -> Result<()> {
        let g = build_geo_grid(&[100; 9], 3, 299, 301)?;

        // Verify degree-to-meter projection did NOT clamp edges to 1.0
        let ug = UnitGraph::build(&g);
        assert!(ug.adj[0][0].2 > 1000.0);

        let assign = solve_geodesic_power_diagram(&g, 42);
        assert!(assign.is_some());
        if let Some(assign) = assign {
            assert!(g.all_districts_contiguous(&assign));
            let mut pops = [0i64; 3];
            for (v, &d) in assign.iter().enumerate() {
                pops[d] += g.pop[v];
            }
            assert_eq!(pops, [300, 300, 300]);
        }
        Ok(())
    }

    #[test]
    fn empty_cell_respawn_zero_pop_guard_and_zero_pop_bridge() -> Result<()> {
        // 1) Zero total population returns None without NaN/panic.
        let g_zero = build_geo_grid(&[0; 9], 3, 0, 0)?;
        assert!(solve_geodesic_power_diagram(&g_zero, 7).is_none());

        // 2) Zero-pop buffer row between surplus (row 0) and deficit (row 2) crosses cleanly.
        let g_buf = build_geo_grid(&[200, 200, 200, 0, 0, 0, 100, 100, 100], 3, 300, 300)?;
        let ug = UnitGraph::build(&g_buf);
        let mut assign_u = vec![0, 0, 0, 0, 0, 0, 1, 2, 2];
        let mut cell_pop = vec![600, 100, 200];
        assert!(try_balance_population(
            &ug,
            &mut assign_u,
            &mut cell_pop,
            300,
            300
        ));
        assert_eq!(cell_pop, vec![300, 300, 300]);

        // 3) Multiple empty cells respawn onto distinct sites.
        let mut sites = vec![0, 0, 0];
        let mut weights = vec![0.0, -1e6, -1e6];
        let assign_all0 = vec![0; 9];
        let pop_all0 = vec![900, 0, 0];
        respawn_empty_cells(
            &ug,
            &assign_all0,
            &pop_all0,
            &mut sites,
            &mut weights,
            1000.0,
        );
        assert_ne!(sites[0], sites[1]);
        assert_ne!(sites[0], sites[2]);
        assert_ne!(sites[1], sites[2]);
        Ok(())
    }
}
