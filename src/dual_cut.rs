//! Planar dual-graph constrained shortest-path A*, primal 2-way SA, and multilevel refinement.
//!
//! This module implements:
//! - [`SubProblem`]: a self-contained 2-way DRA geodesic graph partitioning problem supporting
//!   multi-component external bridge requirements, contracted planar dual graphs, and
//!   component-wise Dinic zero-population polishing (Dinic, 1970).
//! - [`solve_primal_2way`]: multi-start directional BFS growth + simulated annealing
//!   (Kirkpatrick, Gelatt & Vecchi, 1983) + deterministic 1-flip/2-swap local search.
//! - [`solve_dual_astar`]: complete donut-hole-aware planar dual-graph A* search
//!   (Hart, Nilsson & Raphael, 1968) with Maximum-Weight Spanning Tree Discrete Green's flux,
//!   1-edge/2-edge/3+-edge & outer-tangent cycle search, and sound walk-dominance certification.

use crate::bitset::BitSet512;
use crate::graph::StateGraph;
use crate::heap::MinHeapEntry;
use crate::maxflow::Dinic;
use std::collections::{BinaryHeap, VecDeque};

/// Specification for constructing a [`SubProblem`] from a [`StateGraph`] VTD grouping.
#[derive(Clone, Debug)]
pub struct SubProblemSpec<'a> {
    /// Maps each VTD `v` in `0..g.n` to a supernode `0..m`, `-1` (other exterior),
    /// `-2` (external Side A), or `-3` (external Side B).
    pub vtd_group: &'a [i32],
    /// Number of internal supernodes (`m`).
    pub m: usize,
    /// Minimum allowed population for Side A.
    pub lo_a: i64,
    /// Maximum allowed population for Side A.
    pub hi_a: i64,
    /// Hard pins per supernode: `-1` = free, `0` = Side A, `1` = Side B.
    pub pinned: Vec<i8>,
    /// Require Side A to stay DRA-connected to external Side A (`-2`).
    pub require_touch_a: bool,
    /// Require Side B to stay DRA-connected to external Side B (`-3`).
    pub require_touch_b: bool,
}

/// Self-contained 2-way partitioning problem on `m` supernodes (`0..m`) with optional
/// contracted planar dual graph for exact constrained shortest-path & donut-hole cuts.
#[derive(Clone, Debug)]
pub struct SubProblem {
    /// Number of supernodes.
    pub m: usize,
    /// Population of each supernode.
    pub pop: Vec<i64>,
    /// Total population across all supernodes.
    pub total_pop: i64,
    /// Minimum allowed population on Side A.
    pub lo_a: i64,
    /// Maximum allowed population on Side A.
    pub hi_a: i64,
    /// Primal DRA-contiguity adjacency lists `(neighbor, shared_length_m)`.
    pub adj: Vec<Vec<(usize, f64)>>,
    /// Border length shared with external Side A (incurred when node is assigned to Side B).
    pub ext_w_a: Vec<f64>,
    /// Border length shared with external Side B (incurred when node is assigned to Side A).
    pub ext_w_b: Vec<f64>,
    /// Whether each supernode is DRA-adjacent to external District A.
    pub touches_a: Vec<bool>,
    /// Whether each supernode is DRA-adjacent to external District B.
    pub touches_b: Vec<bool>,
    /// Bitmask of external Side A components (`<= 64`) touched by each supernode (0 if single/none).
    pub ext_a_mask: Vec<u64>,
    /// Bitmask of external Side B components (`<= 64`) touched by each supernode (0 if single/none).
    pub ext_b_mask: Vec<u64>,
    /// Required bitmask of external Side A components that Side A must connect together.
    pub req_ext_a_mask: u64,
    /// Required bitmask of external Side B components that Side B must connect together.
    pub req_ext_b_mask: u64,
    /// Whether Side A must connect to external District A.
    pub require_touch_a: bool,
    /// Whether Side B must connect to external District B.
    pub require_touch_b: bool,
    /// Hard pins: `-1` = free, `0` = must be Side A, `1` = must be Side B.
    pub pinned: Vec<i8>,
    /// Mean X centroids for geometric sweep seeds.
    pub cx: Vec<f64>,
    /// Mean Y centroids for geometric sweep seeds.
    pub cy: Vec<f64>,
    /// Number of contracted planar dual vertices (`0` if unavailable).
    pub n_dv: usize,
    /// Contracted planar dual edges `(dv1, dv2, lf, rf, w)` where `lf`/`rf` are in `0..m`
    /// or `-1` (outer exterior), `-2` (external A), `-3` (external B), `< -3` (interior holes).
    pub dual_edges: Vec<(usize, usize, i32, i32, f64)>,
    /// Whether the underlying planar dual has strictly interior holes (multiply connected).
    pub has_interior_holes: bool,
}

/// Solution to a 2-way [`SubProblem`].
#[derive(Clone, Debug)]
pub struct CutSolution {
    /// Partition assignment per supernode (`0` = Side A, `1` = Side B).
    pub side: Vec<u8>,
    /// Population assigned to Side A.
    pub pop_a: i64,
    /// Exact cut cost in meters.
    pub cost: f64,
    /// `true` if certified globally optimal by exhaustive sound Dual-A*.
    pub proven_optimal: bool,
}

/// Complete return value of [`solve_dual_astar`], explicitly distinguishing an empty infeasible
/// search from an incomplete or unsupported search so callers never silently swallow failures.
#[derive(Clone, Debug)]
pub struct DualAstarOutcome {
    /// Best feasible solution found (or improved incumbent), if any.
    pub best: Option<CutSolution>,
    /// `true` iff Dual-A* exhaustively certified optimality across all outer paths AND donut cycles.
    pub proven_exhaustive: bool,
    /// Diagnostic reason when `proven_exhaustive` is `false` in certification mode.
    pub unproven_reason: Option<&'static str>,
}

impl SubProblem {
    /// Computes the exact cut cost in meters of an assignment `side` (`0` = A, `1` = B).
    #[must_use]
    pub fn eval_cost(&self, side: &[u8]) -> f64 {
        let mut cost = 0.0;
        for u in 0..self.m {
            if side[u] == 0 {
                cost += self.ext_w_b[u];
            } else {
                cost += self.ext_w_a[u];
            }
            for &(v, w) in &self.adj[u] {
                if u < v && side[u] != side[v] {
                    cost += w;
                }
            }
        }
        cost
    }

    /// Evaluates the cost delta of flipping node `u` from `side[u]` to `1 - side[u]`.
    #[inline]
    #[must_use]
    fn flip_cost_delta(&self, side: &[u8], u: usize) -> f64 {
        let old_s = side[u];
        let mut delta = if old_s == 0 {
            self.ext_w_a[u] - self.ext_w_b[u]
        } else {
            self.ext_w_b[u] - self.ext_w_a[u]
        };
        for &(v, w) in &self.adj[u] {
            if side[v] == old_s {
                delta += w;
            } else {
                delta -= w;
            }
        }
        delta
    }

    /// Strict primal feasibility check: pins, population bounds, DRA contiguity of both
    /// sides, and full external-component connectivity to Side A / Side B when required.
    ///
    /// Returns `Some(pop_a)` if feasible, or `None` otherwise.
    #[must_use]
    pub fn is_feasible(&self, side: &[u8]) -> Option<i64> {
        if side.len() != self.m {
            return None;
        }
        let mut pop_a = 0i64;
        let mut cnt_a = 0usize;
        let mut cnt_b = 0usize;
        let mut start_a = usize::MAX;
        let mut start_b = usize::MAX;
        let mut has_ta = false;
        let mut has_tb = false;

        for u in 0..self.m {
            if self.pinned[u] >= 0 && side[u] != self.pinned[u] as u8 {
                return None;
            }
            if side[u] == 0 {
                pop_a += self.pop[u];
                cnt_a += 1;
                if start_a == usize::MAX {
                    start_a = u;
                }
                if self.touches_a[u] {
                    has_ta = true;
                }
            } else {
                cnt_b += 1;
                if start_b == usize::MAX {
                    start_b = u;
                }
                if self.touches_b[u] {
                    has_tb = true;
                }
            }
        }

        if pop_a < self.lo_a || pop_a > self.hi_a || cnt_a == 0 || cnt_b == 0 {
            return None;
        }
        if (self.require_touch_a && !has_ta) || (self.require_touch_b && !has_tb) {
            return None;
        }
        if !self.is_side_connected(side, 0, start_a, cnt_a)
            || !self.is_side_connected(side, 1, start_b, cnt_b)
        {
            return None;
        }
        Some(pop_a)
    }

    /// Checks whether all `expected` nodes on `target` side (`0` or `1`) form a valid connected
    /// district together with any external components (`ext_a_mask` / `ext_b_mask`).
    #[must_use]
    pub fn is_side_connected(
        &self,
        side: &[u8],
        target: u8,
        start: usize,
        expected: usize,
    ) -> bool {
        if expected == 0 {
            return false;
        }
        let (req_touch, touches, ext_mask, req_ext_mask) = if target == 0 {
            (
                self.require_touch_a,
                &self.touches_a,
                &self.ext_a_mask,
                self.req_ext_a_mask,
            )
        } else {
            (
                self.require_touch_b,
                &self.touches_b,
                &self.ext_b_mask,
                self.req_ext_b_mask,
            )
        };

        // Multi-component external bridge check: internal target nodes + external components
        // must induce ONE single connected component covering all required external components.
        if req_touch && req_ext_mask.count_ones() >= 2 && ext_mask.len() == self.m {
            return self.is_side_connected_multicomp(
                side,
                target,
                expected,
                ext_mask,
                req_ext_mask,
            );
        }

        if expected == 1 {
            return !req_touch || (start < self.m && touches[start]);
        }

        let mut vis = vec![false; self.m];
        let mut stack = Vec::with_capacity(expected);
        let mut seen = 0usize;

        if req_touch {
            for u in 0..self.m {
                if side[u] == target && touches[u] {
                    vis[u] = true;
                    seen += 1;
                    stack.push(u);
                }
            }
            if seen == 0 {
                return false;
            }
        } else {
            vis[start] = true;
            stack.push(start);
            seen = 1;
        }

        while let Some(u) = stack.pop() {
            for &(v, _) in &self.adj[u] {
                if side[v] == target && !vis[v] {
                    vis[v] = true;
                    seen += 1;
                    stack.push(v);
                }
            }
        }
        seen == expected
    }

    fn is_side_connected_multicomp(
        &self,
        side: &[u8],
        target: u8,
        expected: usize,
        ext_mask: &[u64],
        req_ext_mask: u64,
    ) -> bool {
        let mut vis = vec![false; self.m];
        let mut stack = Vec::with_capacity(expected);
        let seed_bit = req_ext_mask & req_ext_mask.wrapping_neg();
        let mut reached_ext = seed_bit;
        let mut expanded_ext = 0u64;
        let mut seen = 0usize;

        loop {
            let pending = reached_ext & !expanded_ext;
            if pending != 0 {
                expanded_ext |= pending;
                for u in 0..self.m {
                    if side[u] == target && !vis[u] && (ext_mask[u] & pending) != 0 {
                        vis[u] = true;
                        seen += 1;
                        stack.push(u);
                    }
                }
            }
            let Some(u) = stack.pop() else {
                break;
            };
            reached_ext |= ext_mask[u] & req_ext_mask;
            for &(v, _) in &self.adj[u] {
                if side[v] == target && !vis[v] {
                    vis[v] = true;
                    seen += 1;
                    stack.push(v);
                }
            }
        }
        seen == expected && reached_ext == req_ext_mask
    }

    /// Checks whether `target` side remains non-empty, externally attached (if required),
    /// and connected under the current `side` slice.
    fn check_side_valid(&self, side: &[u8], target: u8, expected_cnt: usize) -> bool {
        if expected_cnt == 0 {
            return false;
        }
        let req_touch = if target == 0 {
            self.require_touch_a
        } else {
            self.require_touch_b
        };
        let touches = if target == 0 {
            &self.touches_a
        } else {
            &self.touches_b
        };
        let mut start = usize::MAX;
        let mut has_touch = false;
        for x in 0..self.m {
            if side[x] == target {
                if start == usize::MAX {
                    start = x;
                }
                if touches[x] {
                    has_touch = true;
                }
            }
        }
        start != usize::MAX
            && (!req_touch || has_touch)
            && self.is_side_connected(side, target, start, expected_cnt)
    }

    /// Exact component-wise polynomial-time Dinic `s`-`t` min-cut polish over unpinned
    /// zero-population nodes.
    ///
    /// Solving each connected zero-population component independently ensures a single
    /// bridge water VTD never discards valid geodesic perimeter savings on other components.
    /// Returns `Some((pop_a, new_cost))` when cost strictly improves.
    pub fn polish_zero_pop(&self, side: &mut [u8]) -> Option<(i64, f64)> {
        const SCALE: f64 = 1000.0; // millimeter resolution
        let mut is_zero_free = vec![false; self.m];
        let mut any_zero = false;
        for u in 0..self.m {
            if self.pop[u] == 0 && self.pinned[u] < 0 {
                is_zero_free[u] = true;
                any_zero = true;
            }
        }
        if !any_zero {
            return None;
        }

        let mut vis = vec![false; self.m];
        let mut cur_cost = self.eval_cost(side);
        let mut cur_pa = None;
        let mut improved_any = false;
        let mut z_idx = vec![usize::MAX; self.m];

        for start in 0..self.m {
            if !is_zero_free[start] || vis[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            vis[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                z_idx[u] = comp.len();
                comp.push(u);
                for &(v, _) in &self.adj[u] {
                    if is_zero_free[v] && !vis[v] {
                        vis[v] = true;
                        q.push_back(v);
                    }
                }
            }

            let nz = comp.len();
            let src = nz;
            let snk = nz + 1;
            let mut dinic = Dinic::new(nz + 2);
            for (zi, &u) in comp.iter().enumerate() {
                let mut cap_a = self.ext_w_a[u];
                let mut cap_b = self.ext_w_b[u];
                for &(v, w) in &self.adj[u] {
                    if z_idx[v] == usize::MAX {
                        if side[v] == 0 {
                            cap_a += w;
                        } else {
                            cap_b += w;
                        }
                    } else if u < v {
                        let wi = if w > 0.0 {
                            ((w * SCALE).round() as i64).max(1)
                        } else {
                            0
                        };
                        if wi > 0 {
                            dinic.add_undirected_edge(zi, z_idx[v], wi);
                        }
                    }
                }
                let ca = if cap_a > 0.0 {
                    ((cap_a * SCALE).round() as i64).max(1)
                } else {
                    0
                };
                let cb = if cap_b > 0.0 {
                    ((cap_b * SCALE).round() as i64).max(1)
                } else {
                    0
                };
                if ca > 0 {
                    dinic.add_directed_edge(src, zi, ca);
                }
                if cb > 0 {
                    dinic.add_directed_edge(zi, snk, cb);
                }
            }

            dinic.max_flow(src, snk);
            let in_a = dinic.min_cut_source_side(src);

            let mut changed = false;
            let mut backup = Vec::with_capacity(nz);
            for (zi, &u) in comp.iter().enumerate() {
                let ns = u8::from(!in_a[zi]);
                backup.push(side[u]);
                if side[u] != ns {
                    side[u] = ns;
                    changed = true;
                }
            }
            if changed {
                if let Some(pa) = self.is_feasible(side) {
                    let nc = self.eval_cost(side);
                    if nc + 1e-6 < cur_cost {
                        cur_cost = nc;
                        cur_pa = Some(pa);
                        improved_any = true;
                    } else {
                        for (&u, old_s) in comp.iter().zip(backup) {
                            side[u] = old_s;
                        }
                    }
                } else {
                    for (&u, old_s) in comp.iter().zip(backup) {
                        side[u] = old_s;
                    }
                }
            }
            for &u in &comp {
                z_idx[u] = usize::MAX;
            }
        }

        if improved_any {
            cur_pa.map(|pa| (pa, cur_cost))
        } else {
            None
        }
    }

    #[inline]
    const fn pop_excess(&self, pop_a: i64) -> i64 {
        if pop_a < self.lo_a {
            self.lo_a - pop_a
        } else if pop_a > self.hi_a {
            pop_a - self.hi_a
        } else {
            0
        }
    }
}

#[inline]
fn count_side(side: &[u8], target: u8) -> usize {
    let mut count = 0usize;
    for &s in side {
        count += usize::from(s == target);
    }
    count
}

/// Fast deterministic `xorshift64` PRNG (Marsaglia, 2003), requiring zero external dependencies.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    /// Creates a new generator from a 64-bit seed (`0` is clamped to `1`).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    /// Generates the next pseudo-random `u64`.
    #[inline]
    pub const fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Generates a uniform-ish index in `0..bound`.
    ///
    /// # Panics
    ///
    /// Panics if `bound == 0`.
    #[inline]
    pub const fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    /// Generates a floating-point value in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

fn collect_primal_seed_starts(prob: &SubProblem) -> Vec<usize> {
    let mut seed_starts: Vec<usize> = Vec::new();
    let mut ta_nodes: Vec<usize> = (0..prob.m)
        .filter(|&u| prob.touches_a[u] && prob.pinned[u] != 1)
        .collect();
    ta_nodes.sort_by(|&a, &b| prob.ext_w_a[b].total_cmp(&prob.ext_w_a[a]));
    seed_starts.extend(ta_nodes.into_iter().take(12));

    let cos_lat = mean_cos_lat(&prob.cy);
    for k in 0..16 {
        let ang = f64::from(k) * std::f64::consts::PI / 8.0;
        let (dx, dy) = (ang.cos(), ang.sin());
        let mut best_u = usize::MAX;
        let mut best_proj = f64::NEG_INFINITY;
        for u in 0..prob.m {
            if prob.pinned[u] == 1 || (prob.require_touch_a && !prob.touches_a[u]) {
                continue;
            }
            let p = prob.cx[u] * cos_lat * dx + prob.cy[u] * dy;
            if p > best_proj {
                best_proj = p;
                best_u = u;
            }
        }
        if best_u != usize::MAX && !seed_starts.contains(&best_u) {
            seed_starts.push(best_u);
        }
    }

    if seed_starts.is_empty() {
        for u in 0..prob.m {
            if prob.pinned[u] != 1 && (!prob.require_touch_a || prob.touches_a[u]) {
                seed_starts.push(u);
            }
        }
    }
    seed_starts
}

fn mean_cos_lat(cy: &[f64]) -> f64 {
    if cy.is_empty() {
        return 1.0;
    }
    let mean_y: f64 = cy.iter().copied().sum::<f64>() / (cy.len() as f64);
    if mean_y.abs() <= 90.0 {
        mean_y.to_radians().cos().abs().max(0.2)
    } else {
        1.0
    }
}

fn grow_initial_side_a(
    prob: &SubProblem,
    start: usize,
    use_dir: bool,
    target_mid: i64,
    rng: &mut Rng,
) -> (Vec<u8>, i64) {
    let m = prob.m;
    let ang = rng.next_f64() * std::f64::consts::TAU;
    let (dir_x, dir_y) = (ang.cos(), ang.sin());
    let cos_lat = mean_cos_lat(&prob.cy);
    let avg_e = average_edge_weight(prob);
    let span = {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for u in 0..m {
            let x = prob.cx[u] * cos_lat;
            let y = prob.cy[u];
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        (max_x - min_x).hypot(max_y - min_y).max(1e-6)
    };

    let mut side = vec![1u8; m];
    let mut pop_a = 0i64;
    let mut in_frontier = vec![false; m];
    let mut frontier: Vec<usize> = Vec::new();
    let mut any_pinned_a = false;

    let push_neighbors =
        |u: usize, side: &[u8], in_frontier: &mut [bool], frontier: &mut Vec<usize>| {
            for &(v, _) in &prob.adj[u] {
                if side[v] == 1 && !in_frontier[v] && prob.pinned[v] != 1 {
                    in_frontier[v] = true;
                    frontier.push(v);
                }
            }
        };

    for u in 0..m {
        if prob.pinned[u] == 0 {
            any_pinned_a = true;
            side[u] = 0;
            pop_a += prob.pop[u];
            push_neighbors(u, &side, &mut in_frontier, &mut frontier);
        }
    }
    if !any_pinned_a && side[start] == 1 {
        side[start] = 0;
        pop_a += prob.pop[start];
        push_neighbors(start, &side, &mut in_frontier, &mut frontier);
    }

    let mut cnt_b = count_side(&side, 1);
    let mut skipped: Vec<usize> = Vec::new();
    while pop_a < target_mid && !frontier.is_empty() {
        let mut best_fi = usize::MAX;
        let mut best_score = f64::NEG_INFINITY;
        for (fi, &u) in frontier.iter().enumerate() {
            if side[u] == 0 || prob.pinned[u] == 1 {
                continue;
            }
            let mut gain = prob.ext_w_a[u] - prob.ext_w_b[u];
            for &(v, w) in &prob.adj[u] {
                gain += if side[v] == 0 { w } else { -w };
            }
            let noise = (rng.next_f64() - 0.5) * avg_e * 2.0;
            let dir_bonus = if use_dir {
                ((prob.cx[u] * cos_lat * dir_x + prob.cy[u] * dir_y) / span) * avg_e * 6.0
            } else {
                0.0
            };
            let sc = gain + dir_bonus + noise;
            if sc > best_score {
                best_score = sc;
                best_fi = fi;
            }
        }
        if best_fi == usize::MAX {
            break;
        }
        let u = frontier.swap_remove(best_fi);
        in_frontier[u] = false;
        side[u] = 0;
        if cnt_b <= 1 || !prob.check_side_valid(&side, 1, cnt_b - 1) {
            side[u] = 1;
            skipped.push(u);
            continue;
        }
        cnt_b -= 1;
        pop_a += prob.pop[u];
        // Re-admit previously blocked articulation candidates once the frontier advances.
        while let Some(su) = skipped.pop() {
            if side[su] == 1 && !in_frontier[su] && prob.pinned[su] != 1 {
                in_frontier[su] = true;
                frontier.push(su);
            }
        }
        push_neighbors(u, &side, &mut in_frontier, &mut frontier);
    }

    (side, pop_a)
}

fn average_edge_weight(prob: &SubProblem) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for nbrs in &prob.adj {
        for &(_, w) in nbrs {
            sum += w;
            count += 1;
        }
    }
    if count > 0 {
        (sum / count as f64).max(100.0)
    } else {
        1000.0
    }
}

fn update_best_if_feasible(prob: &SubProblem, side: &[u8], best: &mut Option<CutSolution>) {
    if let Some(pa) = prob.is_feasible(side) {
        let exact_c = prob.eval_cost(side);
        if best.as_ref().is_none_or(|b| exact_c + 1e-6 < b.cost) {
            *best = Some(CutSolution {
                side: side.to_vec(),
                pop_a: pa,
                cost: exact_c,
                proven_optimal: false,
            });
        }
    }
}

#[inline]
fn is_boundary_node(prob: &SubProblem, side: &[u8], u: usize) -> bool {
    if prob.pinned[u] >= 0 {
        return false;
    }
    let su = side[u];
    prob.adj[u].iter().any(|&(v, _)| side[v] != su)
        || (su == 1 && prob.require_touch_a && prob.touches_a[u])
        || (su == 0 && prob.require_touch_b && prob.touches_b[u])
}

#[inline]
fn sync_boundary_node(
    prob: &SubProblem,
    side: &[u8],
    u: usize,
    bnd: &mut Vec<usize>,
    bnd_pos: &mut [usize],
) {
    let want = is_boundary_node(prob, side, u);
    let pos = bnd_pos[u];
    if want && pos == usize::MAX {
        bnd_pos[u] = bnd.len();
        bnd.push(u);
    } else if !want && pos != usize::MAX {
        bnd.swap_remove(pos);
        if pos < bnd.len() {
            bnd_pos[bnd[pos]] = pos;
        }
        bnd_pos[u] = usize::MAX;
    }
}

#[inline]
fn local_removal_keeps_connected(prob: &SubProblem, side: &[u8], u: usize, old_s: u8) -> bool {
    if (old_s == 0 && prob.require_touch_a && prob.touches_a[u])
        || (old_s == 1 && prob.require_touch_b && prob.touches_b[u])
    {
        return false;
    }
    let mut nbrs = [0usize; 32];
    let mut k = 0usize;
    for &(v, _) in &prob.adj[u] {
        if side[v] == old_s {
            if k >= 32 {
                return false;
            }
            nbrs[k] = v;
            k += 1;
        }
    }
    if k == 0 {
        return false;
    }
    if k == 1 {
        return true;
    }
    let mut vis = 1u32;
    let mut stack = 1u32;
    while stack != 0 {
        let i = stack.trailing_zeros() as usize;
        stack &= stack - 1;
        let vi = nbrs[i];
        for (j, &vj) in nbrs.iter().enumerate().take(k) {
            let bit = 1u32 << j;
            if (vis & bit) == 0 && prob.adj[vi].iter().any(|&(w, _)| w == vj) {
                vis |= bit;
                stack |= bit;
            }
        }
    }
    let full = if k == 32 { u32::MAX } else { (1u32 << k) - 1 };
    vis == full
}

fn run_primal_sa_pass(
    prob: &SubProblem,
    side: &mut [u8],
    pop_a: &mut i64,
    iters: usize,
    temp_scale: f64,
    rng: &mut Rng,
    best: &mut Option<CutSolution>,
) {
    let m = prob.m;
    let mut cur_cost = prob.eval_cost(side);
    let mut cur_viol = prob.pop_excess(*pop_a);

    let avg_edge = average_edge_weight(prob);
    let pen_per_person = (avg_edge / 200.0).max(5.0);
    let t_start = avg_edge * 2.5 * temp_scale;
    let t_end = avg_edge * 0.002;
    let alpha = (t_end / t_start).powf(1.0 / (iters.max(1) as f64));
    let mut temp = t_start;

    let mut bnd = Vec::with_capacity(m);
    let mut bnd_pos = vec![usize::MAX; m];
    for (u, slot) in bnd_pos.iter_mut().enumerate().take(m) {
        if is_boundary_node(prob, side, u) {
            *slot = bnd.len();
            bnd.push(u);
        }
    }
    let mut cnt_a = count_side(side, 0);
    let mut cnt_b = m - cnt_a;
    let inv_iters = 1.0 / (iters.max(1) as f64);

    for iter in 0..iters {
        if bnd.is_empty() {
            break;
        }
        let frac = (iter as f64) * inv_iters;
        let pen = pen_per_person * (0.2 + 8.0 * frac * frac);

        let u = bnd[rng.next_usize(bnd.len())];
        let old_s = side[u];
        let new_s = 1 - old_s;
        if (old_s == 0 && cnt_a <= 1) || (old_s == 1 && cnt_b <= 1) {
            temp *= alpha;
            continue;
        }

        let d_cost = prob.flip_cost_delta(side, u);
        let new_pop_a = if new_s == 0 {
            *pop_a + prob.pop[u]
        } else {
            *pop_a - prob.pop[u]
        };
        let new_viol = prob.pop_excess(new_pop_a);
        let d_obj = d_cost + pen * ((new_viol - cur_viol) as f64);

        if d_obj > 0.0 && rng.next_f64() >= (-d_obj / temp).exp() {
            temp *= alpha;
            continue;
        }

        let fast_ok = local_removal_keeps_connected(prob, side, u, old_s);
        let touches_new_side = prob.adj[u].iter().any(|&(v, _)| side[v] == new_s);
        side[u] = new_s;
        let new_cnt_old = if old_s == 0 { cnt_a - 1 } else { cnt_b - 1 };
        let new_cnt_new = if new_s == 0 { cnt_a + 1 } else { cnt_b + 1 };
        let ok_old = fast_ok || prob.check_side_valid(side, old_s, new_cnt_old);
        let ok_new = ok_old
            && ((touches_new_side
                && ((new_s == 0 && prob.req_ext_a_mask.count_ones() <= 1)
                    || (new_s == 1 && prob.req_ext_b_mask.count_ones() <= 1)))
                || prob.check_side_valid(side, new_s, new_cnt_new));
        if !ok_new {
            side[u] = old_s;
            temp *= alpha;
            continue;
        }

        *pop_a = new_pop_a;
        cur_cost += d_cost;
        cur_viol = new_viol;
        if new_s == 0 {
            cnt_a += 1;
            cnt_b -= 1;
        } else {
            cnt_a -= 1;
            cnt_b += 1;
        }

        sync_boundary_node(prob, side, u, &mut bnd, &mut bnd_pos);
        for &(v, _) in &prob.adj[u] {
            sync_boundary_node(prob, side, v, &mut bnd, &mut bnd_pos);
        }

        if iter & 1023 == 1023 {
            cur_cost = prob.eval_cost(side);
        }
        if cur_viol == 0 && best.as_ref().is_none_or(|b| cur_cost + 1e-4 < b.cost) {
            update_best_if_feasible(prob, side, best);
        }
        temp *= alpha;
    }
}

fn repair_primal_feasibility(
    prob: &SubProblem,
    side: &mut [u8],
    pop_a: &mut i64,
    best: &mut Option<CutSolution>,
) {
    let m = prob.m;
    let mut cur_viol = prob.pop_excess(*pop_a);
    if cur_viol == 0 {
        return;
    }

    let mut cnt_a = count_side(side, 0);
    let mut cnt_b = m - cnt_a;

    for _ in 0..40 {
        if cur_viol == 0 {
            break;
        }
        let mut best_flip: Option<(i64, f64, usize)> = None;
        for u in 0..m {
            if !is_boundary_node(prob, side, u) {
                continue;
            }
            let su = side[u];
            let new_pa = if su == 0 {
                *pop_a - prob.pop[u]
            } else {
                *pop_a + prob.pop[u]
            };
            let nv = prob.pop_excess(new_pa);
            if nv >= cur_viol {
                continue;
            }
            let dc = prob.flip_cost_delta(side, u);
            if best_flip.is_none_or(|bf| nv < bf.0 || (nv == bf.0 && dc < bf.1)) {
                let new_cnt_old = if su == 0 { cnt_a - 1 } else { cnt_b - 1 };
                let new_cnt_new = if su == 0 { cnt_b + 1 } else { cnt_a + 1 };
                side[u] = 1 - su;
                let ok = prob.check_side_valid(side, su, new_cnt_old)
                    && prob.check_side_valid(side, 1 - su, new_cnt_new);
                side[u] = su;
                if ok {
                    best_flip = Some((nv, dc, u));
                }
            }
        }
        if let Some((nv, _, u)) = best_flip {
            let su = side[u];
            side[u] = 1 - su;
            *pop_a = if su == 0 {
                *pop_a - prob.pop[u]
            } else {
                *pop_a + prob.pop[u]
            };
            if su == 0 {
                cnt_a -= 1;
                cnt_b += 1;
            } else {
                cnt_a += 1;
                cnt_b -= 1;
            }
            cur_viol = nv;
        } else {
            break;
        }
    }

    if cur_viol > 0 {
        let mut ba = Vec::new();
        let mut bb = Vec::new();
        for u in 0..m {
            if is_boundary_node(prob, side, u) {
                if side[u] == 0 {
                    ba.push(u);
                } else {
                    bb.push(u);
                }
            }
        }
        'rep2: for &u in ba.iter().take(80) {
            for &v in bb.iter().take(80) {
                let new_pa = *pop_a - prob.pop[u] + prob.pop[v];
                if new_pa >= prob.lo_a && new_pa <= prob.hi_a {
                    side[u] = 1;
                    side[v] = 0;
                    if prob.is_feasible(side).is_some() {
                        *pop_a = new_pa;
                        cur_viol = 0;
                        break 'rep2;
                    }
                    side[u] = 0;
                    side[v] = 1;
                }
            }
        }
    }

    if cur_viol == 0 {
        update_best_if_feasible(prob, side, best);
    }
}

/// Multi-start primal 2-way solver with optional warm-start seam annealing.
#[must_use]
pub fn solve_primal_2way_with_init(
    prob: &SubProblem,
    init_side: Option<&[u8]>,
    restarts: usize,
    iters_per_restart: usize,
    seed: u64,
) -> Option<CutSolution> {
    if prob.m < 2 {
        return None;
    }

    let mut rng = Rng::new(seed);
    let mut best: Option<CutSolution> = None;
    let seed_starts = collect_primal_seed_starts(prob);
    let target_mid = i64::midpoint(prob.lo_a, prob.hi_a);
    let total_restarts = restarts.max(1);

    let warm_restarts = init_side.map_or(0, |init| {
        if init.len() == prob.m {
            update_best_if_feasible(prob, init, &mut best);
            (total_restarts / 3).max(2).min(total_restarts)
        } else {
            0
        }
    });

    if let Some(init) = init_side {
        for wr in 0..warm_restarts {
            let mut side = init.to_vec();
            let mut pop_a: i64 = (0..prob.m)
                .filter(|&u| side[u] == 0)
                .map(|u| prob.pop[u])
                .sum();
            let t_scale = if wr % 2 == 0 { 0.6 } else { 1.35 };
            run_primal_sa_pass(
                prob,
                &mut side,
                &mut pop_a,
                iters_per_restart,
                t_scale,
                &mut rng,
                &mut best,
            );
            repair_primal_feasibility(prob, &mut side, &mut pop_a, &mut best);
        }
    }

    if !seed_starts.is_empty() {
        for r in 0..(total_restarts.saturating_sub(warm_restarts)) {
            let start = if r < seed_starts.len() {
                seed_starts[r]
            } else {
                seed_starts[rng.next_usize(seed_starts.len())]
            };
            let (mut side, mut pop_a) =
                grow_initial_side_a(prob, start, r % 2 == 1, target_mid, &mut rng);
            run_primal_sa_pass(
                prob,
                &mut side,
                &mut pop_a,
                iters_per_restart,
                1.0,
                &mut rng,
                &mut best,
            );
            repair_primal_feasibility(prob, &mut side, &mut pop_a, &mut best);
        }
    }

    if let Some(ref mut sol) = best {
        greedy_polish_2way(prob, sol);
    }
    best
}

/// Multi-start primal 2-way solver from scratch.
#[must_use]
pub fn solve_primal_2way(
    prob: &SubProblem,
    restarts: usize,
    iters_per_restart: usize,
    seed: u64,
) -> Option<CutSolution> {
    solve_primal_2way_with_init(prob, None, restarts, iters_per_restart, seed)
}

fn try_greedy_1flips(prob: &SubProblem, sol: &mut CutSolution, bnd: &[usize]) -> bool {
    for &u in bnd {
        let old_s = sol.side[u];
        let new_s = 1 - old_s;
        let new_pa = if new_s == 0 {
            sol.pop_a + prob.pop[u]
        } else {
            sol.pop_a - prob.pop[u]
        };
        if new_pa < prob.lo_a || new_pa > prob.hi_a {
            continue;
        }
        if prob.flip_cost_delta(&sol.side, u) < -1e-6 {
            sol.side[u] = new_s;
            if let Some(pa) = prob.is_feasible(&sol.side) {
                sol.pop_a = pa;
                sol.cost = prob.eval_cost(&sol.side);
                return true;
            }
            sol.side[u] = old_s;
        }
    }
    false
}

fn try_greedy_2swaps(prob: &SubProblem, sol: &mut CutSolution, bnd: &[usize]) -> bool {
    let mut bnd_a_d: Vec<(f64, usize)> = Vec::new();
    let mut bnd_b_d: Vec<(f64, usize)> = Vec::new();
    for &u in bnd {
        let delta = prob.flip_cost_delta(&sol.side, u);
        if sol.side[u] == 0 {
            bnd_a_d.push((delta, u));
        } else {
            bnd_b_d.push((delta, u));
        }
    }
    bnd_a_d.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    bnd_b_d.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let Some(&(min_dv, _)) = bnd_b_d.first() else {
        return false;
    };

    for &(du, u) in &bnd_a_d {
        if du + min_dv >= -1e-6 {
            break;
        }
        for &(dv, v) in &bnd_b_d {
            if du + dv >= -1e-6 {
                break;
            }
            let new_pa = sol.pop_a - prob.pop[u] + prob.pop[v];
            if new_pa < prob.lo_a || new_pa > prob.hi_a {
                continue;
            }
            let w_uv: f64 = prob.adj[u]
                .iter()
                .filter_map(|&(nb, w)| (nb == v).then_some(w))
                .sum();
            if du + dv + 2.0 * w_uv < -1e-6 {
                sol.side[u] = 1;
                sol.side[v] = 0;
                if let Some(pa) = prob.is_feasible(&sol.side) {
                    sol.pop_a = pa;
                    sol.cost = prob.eval_cost(&sol.side);
                    return true;
                }
                sol.side[u] = 0;
                sol.side[v] = 1;
            }
        }
    }
    false
}

/// Deterministic 1-flip, 2-swap, and component-wise Dinic zero-population polish.
pub fn greedy_polish_2way(prob: &SubProblem, sol: &mut CutSolution) {
    loop {
        if let Some((pa, nc)) = prob.polish_zero_pop(&mut sol.side) {
            sol.pop_a = pa;
            sol.cost = nc;
            continue;
        }
        let bnd: Vec<usize> = (0..prob.m)
            .filter(|&u| is_boundary_node(prob, &sol.side, u))
            .collect();
        if try_greedy_1flips(prob, sol, &bnd) || try_greedy_2swaps(prob, sol, &bnd) {
            continue;
        }
        break;
    }
}

#[derive(Clone, Copy)]
struct DualAdjEdge {
    to: u32,
    w: f64,
    flux: i64,
    eid: u32,
}

#[derive(Clone, Copy)]
struct AStarPayload {
    g_score: f64,
    dv: u32,
    flux_sum: i64,
    path_idx: u32,
    last_eid: u32,
}

/// Compact 12-byte arena node (down from 88 bytes in v1.1.0), preventing multi-GB OOM on deep proofs.
#[derive(Clone, Copy)]
struct ArenaNode {
    parent: u32,
    dv: u32,
    eid: u32,
}

/// Specialized compact visited-vertex bitmask store (12B/node when unused, up to 76B for `<= 512`).
enum VisStore {
    None,
    U64(Vec<u64>),
    U128(Vec<u128>),
    B256(Vec<[u64; 4]>),
    B512(Vec<BitSet512>),
}

impl VisStore {
    fn for_n_dv(n_dv: usize, track_simple: bool) -> Self {
        if !track_simple || n_dv > BitSet512::CAPACITY {
            Self::None
        } else if n_dv <= 64 {
            Self::U64(Vec::with_capacity(65_536))
        } else if n_dv <= 128 {
            Self::U128(Vec::with_capacity(65_536))
        } else if n_dv <= 256 {
            Self::B256(Vec::with_capacity(65_536))
        } else {
            Self::B512(Vec::with_capacity(65_536))
        }
    }

    fn clear(&mut self) {
        match self {
            Self::None => {}
            Self::U64(v) => v.clear(),
            Self::U128(v) => v.clear(),
            Self::B256(v) => v.clear(),
            Self::B512(v) => v.clear(),
        }
    }

    fn push_root(&mut self, root_dv: usize) {
        match self {
            Self::None => {}
            Self::U64(v) => v.push(1u64 << root_dv),
            Self::U128(v) => v.push(1u128 << root_dv),
            Self::B256(v) => {
                let mut m = [0u64; 4];
                m[root_dv >> 6] |= 1u64 << (root_dv & 63);
                v.push(m);
            }
            Self::B512(v) => {
                let mut m = BitSet512::empty();
                m.set(root_dv);
                v.push(m);
            }
        }
    }

    #[inline]
    fn contains(&self, idx: usize, dv: usize) -> bool {
        match self {
            Self::None => false,
            Self::U64(v) => ((v[idx] >> dv) & 1) != 0,
            Self::U128(v) => ((v[idx] >> dv) & 1) != 0,
            Self::B256(v) => ((v[idx][dv >> 6] >> (dv & 63)) & 1) != 0,
            Self::B512(v) => v[idx].get(dv),
        }
    }

    #[inline]
    fn push_with(&mut self, parent_idx: usize, new_dv: usize) {
        match self {
            Self::None => {}
            Self::U64(v) => {
                let m = v[parent_idx] | (1u64 << new_dv);
                v.push(m);
            }
            Self::U128(v) => {
                let m = v[parent_idx] | (1u128 << new_dv);
                v.push(m);
            }
            Self::B256(v) => {
                let mut m = v[parent_idx];
                m[new_dv >> 6] |= 1u64 << (new_dv & 63);
                v.push(m);
            }
            Self::B512(v) => {
                let mut m = v[parent_idx];
                m.set(new_dv);
                v.push(m);
            }
        }
    }

    /// Returns `true` iff visited-vertex set `sub_idx` is a subset of `sup_idx`
    /// (returns `false` conservatively when `Self::None`).
    #[inline]
    fn is_subset_of(&self, sub_idx: usize, sup_idx: usize) -> bool {
        match self {
            Self::None => false,
            Self::U64(v) => (v[sub_idx] & !v[sup_idx]) == 0,
            Self::U128(v) => (v[sub_idx] & !v[sup_idx]) == 0,
            Self::B256(v) => {
                let a = &v[sub_idx];
                let b = &v[sup_idx];
                ((a[0] & !b[0]) | (a[1] & !b[1]) | (a[2] & !b[2]) | (a[3] & !b[3])) == 0
            }
            Self::B512(v) => {
                let a = &v[sub_idx].0;
                let b = &v[sup_idx].0;
                ((a[0] & !b[0])
                    | (a[1] & !b[1])
                    | (a[2] & !b[2])
                    | (a[3] & !b[3])
                    | (a[4] & !b[4])
                    | (a[5] & !b[5])
                    | (a[6] & !b[6])
                    | (a[7] & !b[7]))
                    == 0
            }
        }
    }

    /// Returns `true` iff visited-vertex set `sub_idx` is a subset of `sup_idx ∪ {extra_dv}`.
    #[inline]
    fn is_subset_of_with_bit(&self, sub_idx: usize, sup_idx: usize, extra_dv: usize) -> bool {
        match self {
            Self::None => false,
            Self::U64(v) => (v[sub_idx] & !(v[sup_idx] | (1u64 << extra_dv))) == 0,
            Self::U128(v) => (v[sub_idx] & !(v[sup_idx] | (1u128 << extra_dv))) == 0,
            Self::B256(v) => {
                let a = &v[sub_idx];
                let mut b = v[sup_idx];
                b[extra_dv >> 6] |= 1u64 << (extra_dv & 63);
                ((a[0] & !b[0]) | (a[1] & !b[1]) | (a[2] & !b[2]) | (a[3] & !b[3])) == 0
            }
            Self::B512(v) => {
                let a = &v[sub_idx].0;
                let mut b = v[sup_idx].0;
                b[extra_dv >> 6] |= 1u64 << (extra_dv & 63);
                ((a[0] & !b[0])
                    | (a[1] & !b[1])
                    | (a[2] & !b[2])
                    | (a[3] & !b[3])
                    | (a[4] & !b[4])
                    | (a[5] & !b[5])
                    | (a[6] & !b[6])
                    | (a[7] & !b[7]))
                    == 0
            }
        }
    }
}

/// Generation-stamped open-addressed hash table mapping `(dv, flux_sum) -> best_g` (heuristic mode).
struct FastFluxTable {
    keys_dv: Vec<u32>,
    keys_flux: Vec<i64>,
    vals: Vec<f64>,
    gens: Vec<u32>,
    mask: usize,
    cur_gen: u32,
    len: usize,
}

impl FastFluxTable {
    fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.next_power_of_two().max(1024);
        Self {
            keys_dv: vec![0; cap],
            keys_flux: vec![0; cap],
            vals: vec![0.0; cap],
            gens: vec![0; cap],
            mask: cap - 1,
            cur_gen: 1,
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.gens.fill(0);
            self.cur_gen = 1;
        }
        self.len = 0;
    }

    #[inline]
    const fn hash(dv: u32, flux: i64) -> usize {
        let mut h = (dv as u64).wrapping_mul(0x517c_c1b7_2722_0a95) ^ (flux as u64);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (h ^ (h >> 31)) as usize
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut n_dv = vec![0u32; new_cap];
        let mut n_fl = vec![0i64; new_cap];
        let mut n_val = vec![0.0f64; new_cap];
        let mut n_gen = vec![0u32; new_cap];
        let g = self.cur_gen;
        for i in 0..=self.mask {
            if self.gens[i] == g {
                let mut slot = Self::hash(self.keys_dv[i], self.keys_flux[i]) & new_mask;
                while n_gen[slot] == g {
                    slot = (slot + 1) & new_mask;
                }
                n_dv[slot] = self.keys_dv[i];
                n_fl[slot] = self.keys_flux[i];
                n_val[slot] = self.vals[i];
                n_gen[slot] = g;
            }
        }
        self.keys_dv = n_dv;
        self.keys_flux = n_fl;
        self.vals = n_val;
        self.gens = n_gen;
        self.mask = new_mask;
    }

    #[inline]
    fn check_and_insert(&mut self, dv: usize, flux: i64, g_score: f64) -> bool {
        if self.len * 10 >= (self.mask + 1) * 6 {
            self.grow();
        }
        let dv32 = dv as u32;
        let mut slot = Self::hash(dv32, flux) & self.mask;
        let cg = self.cur_gen;
        while self.gens[slot] == cg {
            if self.keys_dv[slot] == dv32 && self.keys_flux[slot] == flux {
                if g_score >= self.vals[slot] - 1e-9 {
                    return false;
                }
                self.vals[slot] = g_score;
                return true;
            }
            slot = (slot + 1) & self.mask;
        }
        self.keys_dv[slot] = dv32;
        self.keys_flux[slot] = flux;
        self.vals[slot] = g_score;
        self.gens[slot] = cg;
        self.len += 1;
        true
    }
}

#[derive(Clone, Copy)]
struct ExactDomEntry {
    g: f64,
    arena_idx: u32,
    next: u32,
}

/// Sound simple-path Pareto-subset dominance table mapping `(dv, flux_sum)` to a flat linked list
/// of popped `(g_score, arena_idx)` labels. A new simple path `(g, V)` is pruned iff some popped
/// entry `(g_prev, V_prev)` satisfies `g_prev <= g + 1e-9` AND `V_prev ⊆ V`.
struct ExactSimpleDomTable {
    keys_dv: Vec<u32>,
    keys_flux: Vec<i64>,
    heads: Vec<u32>,
    gens: Vec<u32>,
    entries: Vec<ExactDomEntry>,
    mask: usize,
    cur_gen: u32,
    len: usize,
}

impl ExactSimpleDomTable {
    fn new(cap_pow2: usize) -> Self {
        let cap = cap_pow2.next_power_of_two().max(1024);
        Self {
            keys_dv: vec![0; cap],
            keys_flux: vec![0; cap],
            heads: vec![u32::MAX; cap],
            gens: vec![0; cap],
            entries: Vec::with_capacity(cap),
            mask: cap - 1,
            cur_gen: 1,
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.gens.fill(0);
            self.cur_gen = 1;
        }
        self.entries.clear();
        self.len = 0;
    }

    fn grow(&mut self) {
        let new_cap = (self.mask + 1) * 2;
        let new_mask = new_cap - 1;
        let mut n_dv = vec![0u32; new_cap];
        let mut n_fl = vec![0i64; new_cap];
        let mut n_head = vec![u32::MAX; new_cap];
        let mut n_gen = vec![0u32; new_cap];
        let g = self.cur_gen;
        for i in 0..=self.mask {
            if self.gens[i] == g {
                let mut slot = FastFluxTable::hash(self.keys_dv[i], self.keys_flux[i]) & new_mask;
                while n_gen[slot] == g {
                    slot = (slot + 1) & new_mask;
                }
                n_dv[slot] = self.keys_dv[i];
                n_fl[slot] = self.keys_flux[i];
                n_head[slot] = self.heads[i];
                n_gen[slot] = g;
            }
        }
        self.keys_dv = n_dv;
        self.keys_flux = n_fl;
        self.heads = n_head;
        self.gens = n_gen;
        self.mask = new_mask;
    }

    #[inline]
    fn is_dominated_child(
        &self,
        dv: usize,
        flux: i64,
        g_score: f64,
        parent_idx: usize,
        vis: &VisStore,
    ) -> bool {
        let dv32 = dv as u32;
        let mut slot = FastFluxTable::hash(dv32, flux) & self.mask;
        let cg = self.cur_gen;
        while self.gens[slot] == cg {
            if self.keys_dv[slot] == dv32 && self.keys_flux[slot] == flux {
                let mut cur = self.heads[slot];
                while cur != u32::MAX {
                    let ent = self.entries[cur as usize];
                    if ent.g <= g_score + 1e-9
                        && vis.is_subset_of_with_bit(ent.arena_idx as usize, parent_idx, dv)
                    {
                        return true;
                    }
                    cur = ent.next;
                }
                return false;
            }
            slot = (slot + 1) & self.mask;
        }
        false
    }

    #[inline]
    fn check_and_insert(
        &mut self,
        dv: usize,
        flux: i64,
        g_score: f64,
        arena_idx: u32,
        vis: &VisStore,
    ) -> bool {
        if self.len * 10 >= (self.mask + 1) * 6 {
            self.grow();
        }
        let dv32 = dv as u32;
        let mut slot = FastFluxTable::hash(dv32, flux) & self.mask;
        let cg = self.cur_gen;
        while self.gens[slot] == cg {
            if self.keys_dv[slot] == dv32 && self.keys_flux[slot] == flux {
                let mut cur = self.heads[slot];
                let mut count = 0usize;
                while cur != u32::MAX {
                    let ent = self.entries[cur as usize];
                    if ent.g <= g_score + 1e-9
                        && vis.is_subset_of(ent.arena_idx as usize, arena_idx as usize)
                    {
                        return false;
                    }
                    cur = ent.next;
                    count += 1;
                }
                if count < 16 && self.entries.len() < u32::MAX as usize {
                    let idx = self.entries.len() as u32;
                    let old_head = self.heads[slot];
                    self.entries.push(ExactDomEntry {
                        g: g_score,
                        arena_idx,
                        next: old_head,
                    });
                    self.heads[slot] = idx;
                }
                return true;
            }
            slot = (slot + 1) & self.mask;
        }
        if self.entries.len() < u32::MAX as usize {
            let idx = self.entries.len() as u32;
            self.entries.push(ExactDomEntry {
                g: g_score,
                arena_idx,
                next: u32::MAX,
            });
            self.keys_dv[slot] = dv32;
            self.keys_flux[slot] = flux;
            self.heads[slot] = idx;
            self.gens[slot] = cg;
            self.len += 1;
        }
        true
    }
}

struct DualFluxGraph {
    tree_adj: Vec<Vec<(usize, usize)>>,
    dadj: Vec<Vec<DualAdjEdge>>,
    de_flux: Vec<i64>,
    is_outer_dv: Vec<bool>,
    is_outer_face: Vec<bool>,
    outer_dvs: Vec<usize>,
    outer_edges_per_dv: Vec<Vec<(usize, i32)>>,
    forced_eids: Vec<usize>,
    has_ext_a_arc: bool,
    has_ext_b_arc: bool,
    has_non_dual_bridge: bool,
}

/// Builds a Maximum-Weight Spanning Tree on the primal face graph for Discrete Green's flux:
/// putting heavy shared borders into `T` keeps cheap dual edges that A* explores at `flux == 0`.
#[expect(
    clippy::too_many_lines,
    reason = "Single-pass Prim MWST + Green's flux + outer-arc and pin-edge construction shares local buffers"
)]
fn build_dual_flux_graph(prob: &SubProblem, root: usize) -> Option<DualFluxGraph> {
    let m = prob.m;
    let mut tree_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
    let mut is_outer_dv = vec![false; prob.n_dv];
    let mut is_outer_face = vec![false; m];
    let mut outer_edges_per_dv: Vec<Vec<(usize, i32)>> = vec![Vec::new(); prob.n_dv];
    let mut has_ext_a_arc = false;
    let mut has_ext_b_arc = false;

    for (eid, &(dv1, dv2, lf, rf, _w)) in prob.dual_edges.iter().enumerate() {
        if lf >= 0 && rf >= 0 {
            let u = lf as usize;
            let v = rf as usize;
            if u != v {
                tree_adj[u].push((v, eid));
                tree_adj[v].push((u, eid));
            }
        } else if (lf >= 0) ^ (rf >= 0) {
            let ext_face = if lf < 0 { lf } else { rf };
            let in_face = if lf >= 0 { lf as usize } else { rf as usize };
            is_outer_dv[dv1] = true;
            is_outer_dv[dv2] = true;
            is_outer_face[in_face] = true;
            outer_edges_per_dv[dv1].push((dv2, ext_face));
            outer_edges_per_dv[dv2].push((dv1, ext_face));
            if ext_face == -2 {
                has_ext_a_arc = true;
            }
            if ext_face == -3 {
                has_ext_b_arc = true;
            }
        }
    }

    // Check if any primal DRA edge lacks a dual edge (e.g., ferry/water bridge or point-touch).
    let mut has_non_dual_bridge = false;
    'bridge: for u in 0..m {
        for &(v, _) in &prob.adj[u] {
            if u < v && !tree_adj[u].iter().any(|&(nb, _)| nb == v) {
                has_non_dual_bridge = true;
                break 'bridge;
            }
        }
    }

    // Prim Maximum-Weight Spanning Tree rooted at `root` over primal faces.
    let mut in_tree = vec![false; m];
    let mut parent = vec![usize::MAX; m];
    let mut parent_de = vec![usize::MAX; m];
    let mut order = Vec::with_capacity(m);
    let mut pq: BinaryHeap<MinHeapEntry<(usize, usize, usize)>> = BinaryHeap::new();
    in_tree[root] = true;
    parent[root] = root;
    order.push(root);
    for &(v, eid) in &tree_adj[root] {
        pq.push(MinHeapEntry::with_tie_breaker(
            -prob.dual_edges[eid].4,
            eid,
            (root, v, eid),
        ));
    }
    while let Some(MinHeapEntry {
        payload: (u, v, eid),
        ..
    }) = pq.pop()
    {
        if in_tree[v] {
            continue;
        }
        in_tree[v] = true;
        parent[v] = u;
        parent_de[v] = eid;
        order.push(v);
        for &(nb, neid) in &tree_adj[v] {
            if !in_tree[nb] {
                pq.push(MinHeapEntry::with_tie_breaker(
                    -prob.dual_edges[neid].4,
                    neid,
                    (v, nb, neid),
                ));
            }
        }
    }
    if order.len() != m {
        return None;
    }

    let mut sub_pop = prob.pop.clone();
    for &u in order.iter().rev() {
        if u != root {
            sub_pop[parent[u]] += sub_pop[u];
        }
    }

    let mut de_flux = vec![0i64; prob.dual_edges.len()];
    for u in 0..m {
        if u == root {
            continue;
        }
        let eid = parent_de[u];
        let (_, _, lf, rf, _) = prob.dual_edges[eid];
        if lf as usize == u && rf as usize == parent[u] {
            de_flux[eid] = sub_pop[u];
        } else if rf as usize == u && lf as usize == parent[u] {
            de_flux[eid] = -sub_pop[u];
        }
    }

    let mut dadj: Vec<Vec<DualAdjEdge>> = vec![Vec::new(); prob.n_dv];
    let mut forced_eids: Vec<usize> = Vec::new();
    for (eid, &(dv1, dv2, lf, rf, w)) in prob.dual_edges.iter().enumerate() {
        if lf >= 0 && rf >= 0 && lf != rf {
            let pl = prob.pinned[lf as usize];
            let pr = prob.pinned[rf as usize];
            // A dual edge separating two identically pinned faces can never lie on a feasible cut.
            if pl >= 0 && pl == pr {
                continue;
            }
            if pl >= 0 && pr >= 0 && pl != pr {
                forced_eids.push(eid);
            }
            let fl = de_flux[eid];
            let eid32 = eid as u32;
            dadj[dv1].push(DualAdjEdge {
                to: dv2 as u32,
                w,
                flux: fl,
                eid: eid32,
            });
            if dv1 != dv2 {
                dadj[dv2].push(DualAdjEdge {
                    to: dv1 as u32,
                    w,
                    flux: -fl,
                    eid: eid32,
                });
            }
        }
    }

    let outer_dvs: Vec<usize> = (0..prob.n_dv)
        .filter(|&dv| is_outer_dv[dv] && !dadj[dv].is_empty())
        .collect();

    Some(DualFluxGraph {
        tree_adj,
        dadj,
        de_flux,
        is_outer_dv,
        is_outer_face,
        outer_dvs,
        outer_edges_per_dv,
        forced_eids,
        has_ext_a_arc,
        has_ext_b_arc,
        has_non_dual_bridge,
    })
}

fn compute_multi_source_dijkstra(
    n_dv: usize,
    dadj: &[Vec<DualAdjEdge>],
    sources: &[usize],
    forbidden: Option<&[bool]>,
    excluded_eid: u32,
    cap: f64,
) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; n_dv];
    let mut pq: BinaryHeap<MinHeapEntry<usize>> = BinaryHeap::new();
    for &src in sources {
        if forbidden.is_some_and(|f| f[src]) {
            continue;
        }
        dist[src] = 0.0;
        pq.push(MinHeapEntry::with_tie_breaker(0.0, src, src));
    }
    while let Some(MinHeapEntry {
        priority: d,
        payload: u,
        ..
    }) = pq.pop()
    {
        if d > dist[u] + 1e-9 || d > cap {
            continue;
        }
        for e in &dadj[u] {
            if e.eid == excluded_eid {
                continue;
            }
            let to = e.to as usize;
            if forbidden.is_some_and(|f| f[to]) {
                continue;
            }
            let nd = d + e.w;
            if nd < dist[to] && nd <= cap {
                dist[to] = nd;
                pq.push(MinHeapEntry::with_tie_breaker(nd, to, to));
            }
        }
    }
    dist
}

#[inline]
const fn flux_matches_bounds(prob: &SubProblem, fl: i64) -> bool {
    let tot = prob.total_pop;
    let c1 = fl;
    let c2 = fl + tot;
    let c3 = -fl;
    let c4 = tot - fl;
    (c1 >= prob.lo_a && c1 <= prob.hi_a)
        || (c2 >= prob.lo_a && c2 <= prob.hi_a)
        || (c3 >= prob.lo_a && c3 <= prob.hi_a)
        || (c4 >= prob.lo_a && c4 <= prob.hi_a)
}

fn partition_from_cut_edges(
    m: usize,
    tree_adj: &[Vec<(usize, usize)>],
    cut_eids: &[usize],
    blocked: &mut [bool],
) -> Option<Vec<u8>> {
    for &eid in cut_eids {
        blocked[eid] = true;
    }
    let mut comp = vec![u8::MAX; m];
    let mut q = VecDeque::new();
    comp[0] = 0;
    q.push_back(0);
    let mut seen0 = 1usize;
    while let Some(u) = q.pop_front() {
        for &(v, eid) in &tree_adj[u] {
            if !blocked[eid] && comp[v] == u8::MAX {
                comp[v] = 0;
                seen0 += 1;
                q.push_back(v);
            }
        }
    }
    for &eid in cut_eids {
        blocked[eid] = false;
    }
    if seen0 == m || seen0 == 0 {
        return None;
    }
    for c in &mut comp {
        if *c == u8::MAX {
            *c = 1;
        }
    }
    Some(comp)
}

fn order_start_dual_vertices(dg: &DualFluxGraph, n_dv: usize) -> (Vec<usize>, Vec<bool>) {
    let mut start_dvs = Vec::with_capacity(dg.outer_dvs.len());
    let mut is_target_dv = vec![false; n_dv];
    if dg.has_ext_a_arc && dg.has_ext_b_arc {
        let mut trans_dvs = Vec::new();
        let mut other_dvs = Vec::new();
        for &dv in &dg.outer_dvs {
            let mut has_a = false;
            let mut has_b = false;
            let mut has_o = false;
            for &(_, rf) in &dg.outer_edges_per_dv[dv] {
                match rf {
                    -2 => has_a = true,
                    -3 => has_b = true,
                    _ => has_o = true,
                }
            }
            let kinds = u8::from(has_a) + u8::from(has_b) + u8::from(has_o);
            is_target_dv[dv] = true;
            if kinds >= 2 {
                trans_dvs.push(dv);
            } else {
                other_dvs.push(dv);
            }
        }
        start_dvs.extend(trans_dvs);
        start_dvs.extend(other_dvs);
    } else {
        for &dv in &dg.outer_dvs {
            start_dvs.push(dv);
            is_target_dv[dv] = true;
        }
    }
    (start_dvs, is_target_dv)
}

fn collect_arena_eids(arena: &[ArenaNode], start_idx: u32, out: &mut Vec<usize>) {
    out.clear();
    let mut cur = start_idx;
    while cur != u32::MAX && arena[cur as usize].parent != u32::MAX {
        out.push(arena[cur as usize].eid as usize);
        cur = arena[cur as usize].parent;
    }
}

fn collect_arena_dvs(arena: &[ArenaNode], start_idx: u32, out: &mut Vec<u32>) {
    out.clear();
    let mut cur = start_idx;
    while cur != u32::MAX {
        out.push(arena[cur as usize].dv);
        cur = arena[cur as usize].parent;
    }
}

fn evaluate_cut_candidate(
    prob: &SubProblem,
    tree_adj: &[Vec<(usize, usize)>],
    cut_eids: &[usize],
    blocked: &mut [bool],
    best_cost_cur: f64,
) -> Option<CutSolution> {
    let comp = partition_from_cut_edges(prob.m, tree_adj, cut_eids, blocked)?;
    for flip in 0..2 {
        let side: Vec<u8> = if flip == 0 {
            comp.clone()
        } else {
            comp.iter().map(|&c| 1 - c).collect()
        };
        if let Some(pa) = prob.is_feasible(&side) {
            let cost = prob.eval_cost(&side);
            if cost + 1e-6 < best_cost_cur {
                return Some(CutSolution {
                    side,
                    pop_a: pa,
                    cost,
                    proven_optimal: false,
                });
            }
        }
    }
    None
}

struct DualSearchState {
    arena: Vec<ArenaNode>,
    vis: VisStore,
    pq: BinaryHeap<MinHeapEntry<AStarPayload>>,
    path_eids: Vec<usize>,
    path_dvs: Vec<u32>,
}

impl DualSearchState {
    fn new(n_dv: usize, track_simple: bool) -> Self {
        Self {
            arena: Vec::with_capacity(65_536),
            vis: VisStore::for_n_dv(n_dv, track_simple),
            pq: BinaryHeap::new(),
            path_eids: Vec::new(),
            path_dvs: Vec::new(),
        }
    }

    fn reset(&mut self, root_dv: usize) {
        self.arena.clear();
        self.vis.clear();
        self.pq.clear();
        self.arena.push(ArenaNode {
            parent: u32::MAX,
            dv: root_dv as u32,
            eid: u32::MAX,
        });
        self.vis.push_root(root_dv);
    }

    #[inline]
    fn push_edge(&mut self, parent: u32, e: &DualAdjEdge, ng: f64, nf: f64, nflux: i64) {
        let idx = self.arena.len();
        if idx >= u32::MAX as usize {
            return;
        }
        self.arena.push(ArenaNode {
            parent,
            dv: e.to,
            eid: e.eid,
        });
        self.vis.push_with(parent as usize, e.to as usize);
        self.pq.push(MinHeapEntry::with_tie_breaker(
            nf,
            idx,
            AStarPayload {
                g_score: ng,
                dv: e.to,
                flux_sum: nflux,
                path_idx: idx as u32,
                last_eid: e.eid,
            },
        ));
    }

    #[inline]
    fn path_contains_dv(&mut self, path_idx: u32, dv: u32) -> bool {
        if matches!(self.vis, VisStore::None) {
            collect_arena_dvs(&self.arena, path_idx, &mut self.path_dvs);
            self.path_dvs.contains(&dv)
        } else {
            self.vis.contains(path_idx as usize, dv as usize)
        }
    }
}

/// O(|E|) pre-pass evaluating 1-edge self-loop enclaves and 2-edge parallel digons.
fn check_short_donut_cycles(
    prob: &SubProblem,
    dg: &DualFluxGraph,
    blocked: &mut [bool],
    best: &mut Option<CutSolution>,
    best_cost: &mut f64,
) {
    let mut pair_edges: Vec<((usize, usize), usize, f64, i64)> = Vec::new();
    for (eid, &(dv1, dv2, lf, rf, w)) in prob.dual_edges.iter().enumerate() {
        if lf < 0 || rf < 0 || lf == rf {
            continue;
        }
        if dv1 == dv2 {
            // 1-edge self-loop enclave!
            if w + 1e-6 < *best_cost
                && flux_matches_bounds(prob, dg.de_flux[eid])
                && let Some(sol) =
                    evaluate_cut_candidate(prob, &dg.tree_adj, &[eid], blocked, *best_cost)
            {
                *best_cost = sol.cost;
                *best = Some(sol);
            }
        } else {
            let (a, b, fl) = if dv1 < dv2 {
                (dv1, dv2, dg.de_flux[eid])
            } else {
                (dv2, dv1, -dg.de_flux[eid])
            };
            pair_edges.push(((a, b), eid, w, fl));
        }
    }
    pair_edges.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
    let mut i = 0;
    while i < pair_edges.len() {
        let mut j = i + 1;
        while j < pair_edges.len() && pair_edges[j].0 == pair_edges[i].0 {
            j += 1;
        }
        if j - i >= 2 {
            for p in i..j {
                for q in (p + 1)..j {
                    let (_, e1, w1, fl1) = pair_edges[p];
                    let (_, e2, w2, fl2) = pair_edges[q];
                    if w1 + w2 + 1e-6 < *best_cost
                        && flux_matches_bounds(prob, fl1 - fl2)
                        && let Some(sol) = evaluate_cut_candidate(
                            prob,
                            &dg.tree_adj,
                            &[e1, e2],
                            blocked,
                            *best_cost,
                        )
                    {
                        *best_cost = sol.cost;
                        *best = Some(sol);
                    }
                }
            }
        }
        i = j;
    }
}

enum DomTable {
    Fast(FastFluxTable),
    Exact(ExactSimpleDomTable),
}

impl DomTable {
    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Fast(t) => t.clear(),
            Self::Exact(t) => t.clear(),
        }
    }

    #[inline]
    fn accept_on_pop(
        &mut self,
        dv: usize,
        flux: i64,
        g_score: f64,
        arena_idx: u32,
        vis: &VisStore,
    ) -> bool {
        match self {
            Self::Fast(_) => true,
            Self::Exact(t) => t.check_and_insert(dv, flux, g_score, arena_idx, vis),
        }
    }

    #[inline]
    fn accept_on_push(
        &mut self,
        to: usize,
        is_target: bool,
        flux: i64,
        g_score: f64,
        parent_idx: usize,
        vis: &VisStore,
    ) -> bool {
        match self {
            Self::Fast(t) => is_target || t.check_and_insert(to, flux, g_score),
            Self::Exact(t) => {
                is_target || !t.is_dominated_child(to, flux, g_score, parent_idx, vis)
            }
        }
    }
}

struct AstarRunCtx<'a> {
    prob: &'a SubProblem,
    dg: &'a DualFluxGraph,
    blocked: &'a mut [bool],
    best: &'a mut Option<CutSolution>,
    best_cost: &'a mut f64,
    pops: &'a mut usize,
    max_pops: usize,
    hit_budget: &'a mut bool,
}

/// Computes a sound upper bound on the population that can be enclosed strictly inside any
/// closed cycle composed exclusively of dual edges where `edge_allowed(eid)` is `true`.
///
/// Any primal face connected to an outer-boundary face (`is_outer_face`) via primal edges NOT
/// in the allowed barrier cannot lie strictly inside such a cycle. Returns `true` iff the
/// remaining (potentially trappable) population is `>= min_side_pop`.
fn primal_trapped_pop_reaches(
    prob: &SubProblem,
    dg: &DualFluxGraph,
    min_side_pop: i64,
    edge_allowed: impl Fn(usize) -> bool,
) -> bool {
    if min_side_pop <= 0 {
        return true;
    }
    let m = prob.m;
    let mut reached = vec![false; m];
    let mut q = VecDeque::with_capacity(m);
    for u in 0..m {
        if dg.is_outer_face[u] {
            reached[u] = true;
            q.push_back(u);
        }
    }
    if q.is_empty() {
        return true;
    }
    let mut outer_pop = 0i64;
    while let Some(u) = q.pop_front() {
        outer_pop += prob.pop[u];
        for &(v, eid) in &dg.tree_adj[u] {
            if !reached[v] && !edge_allowed(eid) {
                reached[v] = true;
                q.push_back(v);
            }
        }
    }
    prob.total_pop - outer_pop >= min_side_pop
}

struct ForcedEdgePlan {
    forced_total_w: f64,
    outer_impossible: bool,
    outer_start: Option<(usize, Option<u32>, Vec<usize>)>,
    cycle_impossible: bool,
    cycle_seed_eid: Option<usize>,
}

impl ForcedEdgePlan {
    fn analyze(prob: &SubProblem, dg: &DualFluxGraph, simple_topology: bool) -> Self {
        let mut forced_total_w = 0.0;
        for &eid in &dg.forced_eids {
            forced_total_w += prob.dual_edges[eid].4;
        }
        if !simple_topology || dg.forced_eids.is_empty() {
            return Self {
                forced_total_w,
                outer_impossible: false,
                outer_start: None,
                cycle_impossible: false,
                cycle_seed_eid: None,
            };
        }

        // Check degree-1 forced endpoints (cannot belong to any simple closed cycle) and
        // collect distinct outer dual endpoints of forced edges.
        let mut has_deg1_forced = false;
        let mut outer_inc: Vec<(usize, u32)> = Vec::new();
        for &eid in &dg.forced_eids {
            let (dv1, dv2, _, _, _) = prob.dual_edges[eid];
            if dg.dadj[dv1].len() <= 1 || dg.dadj[dv2].len() <= 1 {
                has_deg1_forced = true;
            }
            if dg.is_outer_dv[dv1] {
                outer_inc.push((dv1, eid as u32));
            }
            if dv2 != dv1 && dg.is_outer_dv[dv2] {
                outer_inc.push((dv2, eid as u32));
            }
        }

        outer_inc.sort_unstable();
        let mut distinct_outer: Vec<(usize, u32, usize)> = Vec::new();
        for (v, eid) in outer_inc {
            if let Some(last) = distinct_outer.last_mut()
                && last.0 == v
            {
                last.2 += 1;
                continue;
            }
            distinct_outer.push((v, eid, 1));
        }

        // Any outer endpoint incident to >= 2 forced edges, or >= 3 distinct outer forced
        // endpoints, cannot lie on a single simple outer-to-outer cut path.
        let outer_impossible =
            distinct_outer.len() > 2 || distinct_outer.iter().any(|&(_, _, cnt)| cnt >= 2);
        let outer_start = if outer_impossible {
            None
        } else if distinct_outer.len() == 2 {
            let (v1, e1, _) = distinct_outer[0];
            let (v2, _, _) = distinct_outer[1];
            Some((v1, Some(e1), vec![v2]))
        } else if distinct_outer.len() == 1 {
            let (v1, e1, _) = distinct_outer[0];
            let targets: Vec<usize> = dg
                .outer_dvs
                .iter()
                .copied()
                .filter(|&dv| dv != v1)
                .collect();
            Some((v1, Some(e1), targets))
        } else {
            None
        };

        Self {
            forced_total_w,
            outer_impossible,
            outer_start,
            cycle_impossible: has_deg1_forced,
            cycle_seed_eid: (!has_deg1_forced).then_some(dg.forced_eids[0]),
        }
    }
}

struct OuterPhaseSpec<'a> {
    start_dvs: &'a [usize],
    target_dvs: &'a [usize],
    is_target_dv: &'a [bool],
    forced_first_eid: Option<u32>,
}

fn run_outer_paths_phase(
    ctx: &mut AstarRunCtx<'_>,
    ws: &mut DualSearchState,
    dom: &mut DomTable,
    spec: &OuterPhaseSpec<'_>,
) {
    if spec.start_dvs.is_empty() || spec.target_dvs.is_empty() {
        return;
    }
    let mut forbidden_outer = vec![false; ctx.prob.n_dv];
    let mut h_to_outer = compute_multi_source_dijkstra(
        ctx.prob.n_dv,
        &ctx.dg.dadj,
        spec.target_dvs,
        None,
        u32::MAX,
        *ctx.best_cost,
    );

    for (si, &s_dv) in spec.start_dvs.iter().enumerate() {
        if *ctx.pops >= ctx.max_pops {
            *ctx.hit_budget = true;
            break;
        }
        if si > 0 && si % 12 == 0 {
            h_to_outer = compute_multi_source_dijkstra(
                ctx.prob.n_dv,
                &ctx.dg.dadj,
                spec.target_dvs,
                Some(&forbidden_outer),
                u32::MAX,
                *ctx.best_cost,
            );
        }
        dom.clear();
        ws.reset(s_dv);
        for e in &ctx.dg.dadj[s_dv] {
            if spec.forced_first_eid.is_some_and(|fe| e.eid != fe) {
                continue;
            }
            let to = e.to as usize;
            if to == s_dv || forbidden_outer[to] {
                continue;
            }
            let nf = e.w + h_to_outer[to];
            if nf < *ctx.best_cost - 1e-6 {
                ws.push_edge(0, e, e.w, nf, e.flux);
            }
        }

        while let Some(entry) = ws.pq.pop() {
            if entry.priority >= *ctx.best_cost - 1e-6 {
                break;
            }
            *ctx.pops += 1;
            if *ctx.pops >= ctx.max_pops {
                *ctx.hit_budget = true;
                break;
            }
            let st = entry.payload;
            let dv = st.dv as usize;

            if spec.is_target_dv[dv] && dv != s_dv {
                if flux_matches_bounds(ctx.prob, st.flux_sum) {
                    collect_arena_eids(&ws.arena, st.path_idx, &mut ws.path_eids);
                    if let Some(sol) = evaluate_cut_candidate(
                        ctx.prob,
                        &ctx.dg.tree_adj,
                        &ws.path_eids,
                        ctx.blocked,
                        *ctx.best_cost,
                    ) {
                        *ctx.best_cost = sol.cost;
                        *ctx.best = Some(sol);
                    }
                }
                continue;
            }

            if !dom.accept_on_pop(dv, st.flux_sum, st.g_score, st.path_idx, &ws.vis) {
                continue;
            }

            for e in &ctx.dg.dadj[dv] {
                let to = e.to as usize;
                if to == s_dv || forbidden_outer[to] || e.eid == st.last_eid {
                    continue;
                }
                if ws.path_contains_dv(st.path_idx, e.to) {
                    continue;
                }
                let ng = st.g_score + e.w;
                let nf = ng + h_to_outer[to];
                if nf >= *ctx.best_cost - 1e-6 {
                    continue;
                }
                let nflux = st.flux_sum + e.flux;
                if !dom.accept_on_push(
                    to,
                    spec.is_target_dv[to],
                    nflux,
                    ng,
                    st.path_idx as usize,
                    &ws.vis,
                ) {
                    continue;
                }
                ws.push_edge(st.path_idx, e, ng, nf, nflux);
            }
        }
        // Unconditionally forbid `s_dv` (outer-to-outer cuts are symmetric under reversal).
        forbidden_outer[s_dv] = true;
    }
}

fn search_cycles_from_start_edge(
    ctx: &mut AstarRunCtx<'_>,
    ws: &mut DualSearchState,
    dom: &mut DomTable,
    s_dv: usize,
    e_start: DualAdjEdge,
    cycle_forbidden: &[bool],
    require_closing_gt_start: bool,
) {
    let first_to = e_start.to as usize;
    if first_to == s_dv || cycle_forbidden[first_to] {
        return;
    }
    let min_return = ctx.dg.dadj[s_dv]
        .iter()
        .filter(|e| {
            let ok_id = if require_closing_gt_start {
                e.eid > e_start.eid
            } else {
                e.eid != e_start.eid
            };
            ok_id && (e.to as usize) != s_dv && !cycle_forbidden[e.to as usize]
        })
        .map(|e| e.w)
        .fold(f64::INFINITY, f64::min);
    if e_start.w + min_return >= *ctx.best_cost - 1e-6 {
        return;
    }
    let cap_rem = *ctx.best_cost - e_start.w;
    let h_back = compute_multi_source_dijkstra(
        ctx.prob.n_dv,
        &ctx.dg.dadj,
        &[s_dv],
        Some(cycle_forbidden),
        e_start.eid,
        cap_rem,
    );
    let f0 = e_start.w + h_back[first_to];
    if f0 >= *ctx.best_cost - 1e-6 {
        return;
    }

    dom.clear();
    ws.reset(s_dv);
    ws.push_edge(0, &e_start, e_start.w, f0, e_start.flux);

    while let Some(entry) = ws.pq.pop() {
        if entry.priority >= *ctx.best_cost - 1e-6 {
            break;
        }
        *ctx.pops += 1;
        if *ctx.pops >= ctx.max_pops {
            *ctx.hit_budget = true;
            break;
        }
        let st = entry.payload;
        let dv = st.dv as usize;

        if !dom.accept_on_pop(dv, st.flux_sum, st.g_score, st.path_idx, &ws.vis) {
            continue;
        }

        for e in &ctx.dg.dadj[dv] {
            if e.eid == st.last_eid {
                continue;
            }
            let to = e.to as usize;
            if to == s_dv {
                let ok_close = if require_closing_gt_start {
                    e.eid > e_start.eid
                } else {
                    e.eid != e_start.eid
                };
                if ok_close {
                    let ng = st.g_score + e.w;
                    let nflux = st.flux_sum + e.flux;
                    if ng < *ctx.best_cost - 1e-6 && flux_matches_bounds(ctx.prob, nflux) {
                        collect_arena_eids(&ws.arena, st.path_idx, &mut ws.path_eids);
                        ws.path_eids.push(e.eid as usize);
                        if let Some(sol) = evaluate_cut_candidate(
                            ctx.prob,
                            &ctx.dg.tree_adj,
                            &ws.path_eids,
                            ctx.blocked,
                            *ctx.best_cost,
                        ) {
                            *ctx.best_cost = sol.cost;
                            *ctx.best = Some(sol);
                        }
                    }
                }
                continue;
            }
            if cycle_forbidden[to] || ws.path_contains_dv(st.path_idx, e.to) {
                continue;
            }
            let ng = st.g_score + e.w;
            let nf = ng + h_back[to];
            if nf >= *ctx.best_cost - 1e-6 {
                continue;
            }
            let nflux = st.flux_sum + e.flux;
            if !dom.accept_on_push(to, false, nflux, ng, st.path_idx as usize, &ws.vis) {
                continue;
            }
            ws.push_edge(st.path_idx, e, ng, nf, nflux);
        }
    }
}

fn run_donut_cycles_phase(
    ctx: &mut AstarRunCtx<'_>,
    ws: &mut DualSearchState,
    dom: &mut DomTable,
    forced_seed_eid: Option<usize>,
) {
    let n_dv = ctx.prob.n_dv;
    if let Some(feid) = forced_seed_eid {
        let (dv1, dv2, _, _, w) = ctx.prob.dual_edges[feid];
        let e_start = DualAdjEdge {
            to: dv2 as u32,
            w,
            flux: ctx.dg.de_flux[feid],
            eid: feid as u32,
        };
        let empty_forb = vec![false; n_dv];
        search_cycles_from_start_edge(ctx, ws, dom, dv1, e_start, &empty_forb, false);
        return;
    }

    // Order outer vertices first, then coarser inter-unit vertices (larger incident edge weight)
    // before fine urban interior vertices so the Primal-Barrier cutoff terminates early.
    let mut order: Vec<usize> = (0..n_dv).filter(|&dv| ctx.dg.dadj[dv].len() >= 2).collect();
    let max_inc_w: Vec<f64> = (0..n_dv)
        .map(|dv| ctx.dg.dadj[dv].iter().map(|e| e.w).fold(0.0, f64::max))
        .collect();
    order.sort_by(|&a, &b| {
        ctx.dg.is_outer_dv[b]
            .cmp(&ctx.dg.is_outer_dv[a])
            .then_with(|| max_inc_w[b].total_cmp(&max_inc_w[a]))
            .then_with(|| a.cmp(&b))
    });

    let min_side_pop = ctx.prob.lo_a.min(ctx.prob.total_pop - ctx.prob.hi_a);
    let mut cycle_forbidden = vec![false; n_dv];

    for (oi, &s_dv) in order.iter().enumerate() {
        if *ctx.pops >= ctx.max_pops {
            *ctx.hit_budget = true;
            break;
        }
        // Sound global remaining-graph barrier check: once remaining active dual edges cannot
        // trap >= min_side_pop away from the outer boundary, no remaining cycle can be feasible!
        if oi > 0
            && (oi <= 16 || oi % 4 == 0)
            && !primal_trapped_pop_reaches(ctx.prob, ctx.dg, min_side_pop, |eid| {
                let (u, v, lf, rf, _) = ctx.prob.dual_edges[eid];
                lf >= 0 && rf >= 0 && lf != rf && !cycle_forbidden[u] && !cycle_forbidden[v]
            })
        {
            break;
        }

        // Cheap O(deg) lower bound: any simple cycle through `s_dv` needs two distinct active edges.
        let mut min_w1 = f64::INFINITY;
        let mut min_w2 = f64::INFINITY;
        for e in &ctx.dg.dadj[s_dv] {
            let to = e.to as usize;
            if to != s_dv && !cycle_forbidden[to] {
                if e.w < min_w1 {
                    min_w2 = min_w1;
                    min_w1 = e.w;
                } else if e.w < min_w2 {
                    min_w2 = e.w;
                }
            }
        }
        if min_w1 + min_w2 >= *ctx.best_cost - 1e-6 {
            cycle_forbidden[s_dv] = true;
            continue;
        }

        // Sound per-vertex ball barrier check: any edge (u, v, w) on a cycle through `s_dv` of
        // length < best_cost satisfies dist(s_dv, u) + w + dist(s_dv, v) < best_cost.
        if ctx.best_cost.is_finite() {
            let d_from_s = compute_multi_source_dijkstra(
                n_dv,
                &ctx.dg.dadj,
                &[s_dv],
                Some(&cycle_forbidden),
                u32::MAX,
                *ctx.best_cost,
            );
            let lim = *ctx.best_cost - 1e-6;
            if !primal_trapped_pop_reaches(ctx.prob, ctx.dg, min_side_pop, |eid| {
                let (u, v, lf, rf, w) = ctx.prob.dual_edges[eid];
                lf >= 0
                    && rf >= 0
                    && lf != rf
                    && !cycle_forbidden[u]
                    && !cycle_forbidden[v]
                    && d_from_s[u] + w + d_from_s[v] < lim
            }) {
                cycle_forbidden[s_dv] = true;
                continue;
            }
        }

        // 2x symmetry breaking: explore each incident edge `e_start` once, closing only on `eid > e_start.eid`.
        for &e_start in &ctx.dg.dadj[s_dv] {
            if *ctx.pops >= ctx.max_pops {
                *ctx.hit_budget = true;
                break;
            }
            search_cycles_from_start_edge(ctx, ws, dom, s_dv, e_start, &cycle_forbidden, true);
        }
        cycle_forbidden[s_dv] = true;
    }
}

/// Runs complete planar dual-graph constrained shortest-path + donut-hole A* search on `prob`.
///
/// - When `exact_prove == false` (heuristic mode): uses fast push-time dominance over simple paths
///   and finishes with `greedy_polish_2way`.
/// - When `exact_prove == true` (certification mode): uses sound simple-path Pareto-subset
///   dominance (`g_prev <= g && V_prev ⊆ V`), forced opposite-pin edge reduction, and primal-barrier
///   trapped-population cycle pruning; certifies `proven_exhaustive = true` iff the search exhausts
///   both outer paths and all 1/2/3+/tangent donut cycles on a simply-connected exterior-free
///   planar graph without hitting `max_pops`.
#[must_use]
pub fn solve_dual_astar_ex(
    prob: &SubProblem,
    init_best: Option<CutSolution>,
    max_pops: usize,
    exact_prove: bool,
) -> DualAstarOutcome {
    if prob.n_dv == 0 || prob.dual_edges.is_empty() || prob.m < 2 {
        return DualAstarOutcome {
            best: init_best,
            proven_exhaustive: false,
            unproven_reason: Some("empty_dual_graph"),
        };
    }

    let root = (0..prob.m)
        .find(|&u| prob.pinned[u] == 1)
        .or_else(|| (0..prob.m).find(|&u| prob.touches_b[u]))
        .unwrap_or(0);
    let Some(dg) = build_dual_flux_graph(prob, root) else {
        return DualAstarOutcome {
            best: init_best,
            proven_exhaustive: false,
            unproven_reason: Some("disconnected_dual_faces"),
        };
    };

    let mut best = init_best;
    let mut best_cost = best.as_ref().map_or(f64::INFINITY, |b| b.cost);
    let mut blocked = vec![false; prob.dual_edges.len()];

    let ext_free = !dg.has_ext_a_arc && !dg.has_ext_b_arc;
    let simple_topology = ext_free && !prob.has_interior_holes && !dg.has_non_dual_bridge;
    let forced = ForcedEdgePlan::analyze(prob, &dg, simple_topology);

    // Every feasible cut must include all opposite-pin dual edges; prune immediately if >= best_cost.
    if forced.forced_total_w >= best_cost - 1e-6 {
        let can_certify = exact_prove && simple_topology;
        if let Some(ref mut sol) = best
            && can_certify
        {
            sol.proven_optimal = true;
        }
        return DualAstarOutcome {
            best,
            proven_exhaustive: can_certify,
            unproven_reason: (!can_certify).then_some("forced_lower_bound_pruned_noncert"),
        };
    }

    // Pre-pass: exact O(|E|) check for 1-edge self-loop enclaves & 2-edge parallel digons.
    check_short_donut_cycles(prob, &dg, &mut blocked, &mut best, &mut best_cost);

    let (default_starts, default_is_target) = order_start_dual_vertices(&dg, prob.n_dv);

    let mut pops = 0usize;
    let mut hit_budget = false;
    let mut ws = DualSearchState::new(prob.n_dv, true);
    let mut dom = if exact_prove {
        DomTable::Exact(ExactSimpleDomTable::new(16_384))
    } else {
        DomTable::Fast(FastFluxTable::new(16_384))
    };

    let mut ctx = AstarRunCtx {
        prob,
        dg: &dg,
        blocked: &mut blocked,
        best: &mut best,
        best_cost: &mut best_cost,
        pops: &mut pops,
        max_pops,
        hit_budget: &mut hit_budget,
    };

    let hit_budget_outer = if dg.outer_dvs.len() >= 2 && !forced.outer_impossible {
        if let Some((v1, fe1, ref targets)) = forced.outer_start {
            let mut is_tgt = vec![false; prob.n_dv];
            for &t in targets {
                is_tgt[t] = true;
            }
            let starts = [v1];
            let spec = OuterPhaseSpec {
                start_dvs: &starts,
                target_dvs: targets,
                is_target_dv: &is_tgt,
                forced_first_eid: fe1,
            };
            run_outer_paths_phase(&mut ctx, &mut ws, &mut dom, &spec);
        } else {
            let spec = OuterPhaseSpec {
                start_dvs: &default_starts,
                target_dvs: &dg.outer_dvs,
                is_target_dv: &default_is_target,
                forced_first_eid: None,
            };
            run_outer_paths_phase(&mut ctx, &mut ws, &mut dom, &spec);
        }
        *ctx.hit_budget
    } else {
        false
    };

    // Phase 2: bounded interior + outer-tangent donut-hole cycle search.
    let run_donut =
        !hit_budget_outer && !forced.cycle_impossible && (!dg.has_ext_a_arc || !dg.has_ext_b_arc);
    let hit_budget_donut = if run_donut {
        run_donut_cycles_phase(&mut ctx, &mut ws, &mut dom, forced.cycle_seed_eid);
        *ctx.hit_budget
    } else {
        false
    };

    let unproven_reason = if !exact_prove {
        Some("heuristic_mode")
    } else if hit_budget_outer {
        Some("hit_budget_outer")
    } else if hit_budget_donut {
        Some("hit_budget_donut")
    } else if !ext_free {
        Some("has_external_arcs")
    } else if prob.has_interior_holes {
        Some("has_interior_holes")
    } else if dg.has_non_dual_bridge {
        Some("has_non_dual_bridge")
    } else {
        None
    };
    let can_certify = unproven_reason.is_none();

    if let Some(ref mut sol) = best {
        if can_certify {
            sol.proven_optimal = true;
        } else if prob.is_feasible(&sol.side).is_some() {
            greedy_polish_2way(prob, sol);
        }
    }

    DualAstarOutcome {
        best,
        proven_exhaustive: can_certify,
        unproven_reason,
    }
}

/// Heuristic / fast entry point for planar dual-graph A* (with push-time dominance & polish).
#[must_use]
pub fn solve_dual_astar(
    prob: &SubProblem,
    init_best: Option<CutSolution>,
    max_pops: usize,
) -> DualAstarOutcome {
    solve_dual_astar_ex(prob, init_best, max_pops, false)
}

/// Builds a [`SubProblem`] from a [`StateGraph`] VTD grouping, inducing deterministic
/// primal adjacency, multi-component external bridge masks, and the contracted planar dual graph.
#[must_use]
pub fn build_subproblem_from_vtd_groups(g: &StateGraph, spec: SubProblemSpec<'_>) -> SubProblem {
    let m = spec.m;
    let vtd_group = spec.vtd_group;
    let mut pop = vec![0i64; m];
    let mut cx = vec![0.0f64; m];
    let mut cy = vec![0.0f64; m];
    let mut cnt = vec![0usize; m];
    let mut ext_w_a = vec![0.0f64; m];
    let mut ext_w_b = vec![0.0f64; m];
    let mut touches_a = vec![false; m];
    let mut touches_b = vec![false; m];

    for v in 0..g.n {
        let gv = vtd_group[v];
        if gv >= 0 {
            let u = gv as usize;
            pop[u] += g.pop[v];
            cx[u] += g.cx[v];
            cy[u] += g.cy[v];
            cnt[u] += 1;
        }
    }
    for u in 0..m {
        if cnt[u] > 0 {
            cx[u] /= cnt[u] as f64;
            cy[u] /= cnt[u] as f64;
        }
    }
    let total_pop: i64 = pop.iter().sum();

    let mut raw_pairs: Vec<((usize, usize), f64)> = Vec::new();
    for &(u, v, w) in &g.edges {
        let gu = vtd_group[u];
        let gv = vtd_group[v];
        if gu == gv {
            continue;
        }
        if gu >= 0 && gv >= 0 {
            let a = gu as usize;
            let b = gv as usize;
            let key = if a < b { (a, b) } else { (b, a) };
            raw_pairs.push((key, w));
        } else if gu >= 0 {
            let a = gu as usize;
            if gv == -2 {
                ext_w_a[a] += w;
                touches_a[a] = true;
            } else if gv == -3 {
                ext_w_b[a] += w;
                touches_b[a] = true;
            }
        } else if gv >= 0 {
            let b = gv as usize;
            if gu == -2 {
                ext_w_a[b] += w;
                touches_a[b] = true;
            } else if gu == -3 {
                ext_w_b[b] += w;
                touches_b[b] = true;
            }
        }
    }

    raw_pairs.sort_unstable_by_key(|&(pair, _)| pair);
    let mut adj = vec![Vec::new(); m];
    let mut i = 0;
    while i < raw_pairs.len() {
        let (a, b) = raw_pairs[i].0;
        let mut w_sum = raw_pairs[i].1;
        let mut j = i + 1;
        while j < raw_pairs.len() && raw_pairs[j].0 == (a, b) {
            w_sum += raw_pairs[j].1;
            j += 1;
        }
        adj[a].push((b, w_sum));
        adj[b].push((a, w_sum));
        i = j;
    }

    // Track multi-component external A (-2) and external B (-3) attachments accurately.
    let (ext_a_mask, req_ext_a_mask) = if spec.require_touch_a {
        compute_ext_component_masks(g, vtd_group, m, -2)
    } else {
        (Vec::new(), 0)
    };
    let (ext_b_mask, req_ext_b_mask) = if spec.require_touch_b {
        compute_ext_component_masks(g, vtd_group, m, -3)
    } else {
        (Vec::new(), 0)
    };

    let (n_dv, dual_edges, sub_holes) = induce_contracted_dual(g, vtd_group);

    SubProblem {
        m,
        pop,
        total_pop,
        lo_a: spec.lo_a,
        hi_a: spec.hi_a,
        adj,
        ext_w_a,
        ext_w_b,
        touches_a,
        touches_b,
        ext_a_mask,
        ext_b_mask,
        req_ext_a_mask,
        req_ext_b_mask,
        require_touch_a: spec.require_touch_a,
        require_touch_b: spec.require_touch_b,
        pinned: spec.pinned,
        cx,
        cy,
        n_dv,
        dual_edges,
        has_interior_holes: g.has_interior_holes || sub_holes,
    }
}

fn compute_ext_component_masks(
    g: &StateGraph,
    vtd_group: &[i32],
    m: usize,
    marker: i32,
) -> (Vec<u64>, u64) {
    let mut comp_id = vec![usize::MAX; g.n];
    let mut n_comp = 0usize;
    let mut q = VecDeque::new();
    for v in 0..g.n {
        if vtd_group[v] == marker && comp_id[v] == usize::MAX {
            let cid = n_comp;
            n_comp += 1;
            comp_id[v] = cid;
            q.push_back(v);
            while let Some(u) = q.pop_front() {
                for e in &g.adj[u] {
                    if vtd_group[e.to] == marker && comp_id[e.to] == usize::MAX {
                        comp_id[e.to] = cid;
                        q.push_back(e.to);
                    }
                }
            }
        }
    }
    if n_comp <= 1 || n_comp > 64 {
        return (Vec::new(), 0);
    }
    let mut masks = vec![0u64; m];
    for &(u, v, _) in &g.edges {
        if vtd_group[u] >= 0 && vtd_group[v] == marker {
            masks[vtd_group[u] as usize] |= 1u64 << comp_id[v];
        } else if vtd_group[v] >= 0 && vtd_group[u] == marker {
            masks[vtd_group[v] as usize] |= 1u64 << comp_id[u];
        }
    }
    let req_mask = if n_comp == 64 {
        u64::MAX
    } else {
        (1u64 << n_comp) - 1
    };
    (masks, req_mask)
}

type DualEdgeTuple = (usize, usize, i32, i32, f64);

fn induce_contracted_dual(g: &StateGraph, vtd_group: &[i32]) -> (usize, Vec<DualEdgeTuple>, bool) {
    let mut raw_de: Vec<DualEdgeTuple> = Vec::new();
    let mut dv_map = vec![usize::MAX; g.n_dv];
    let mut next_dv = 0usize;
    let mut has_holes = false;

    for de in &g.dual_edges {
        let gl = if de.lf >= 0 {
            vtd_group[de.lf as usize]
        } else {
            if de.lf < -1 {
                has_holes = true;
            }
            de.lf
        };
        let gr = if de.rf >= 0 {
            vtd_group[de.rf as usize]
        } else {
            if de.rf < -1 {
                has_holes = true;
            }
            de.rf
        };
        if gl == gr || (gl < 0 && gr < 0) {
            continue;
        }
        let d1 = if dv_map[de.dv1] == usize::MAX {
            let id = next_dv;
            dv_map[de.dv1] = id;
            next_dv += 1;
            id
        } else {
            dv_map[de.dv1]
        };
        let d2 = if dv_map[de.dv2] == usize::MAX {
            let id = next_dv;
            dv_map[de.dv2] = id;
            next_dv += 1;
            id
        } else {
            dv_map[de.dv2]
        };
        raw_de.push((d1, d2, gl, gr, de.w));
    }

    let (n_dv, contracted) = contract_dual_chains(next_dv, &raw_de);
    (n_dv, contracted, has_holes)
}

fn contract_dual_chains(n_dv: usize, raw_de: &[DualEdgeTuple]) -> (usize, Vec<DualEdgeTuple>) {
    if n_dv == 0 || raw_de.is_empty() {
        return (0, Vec::new());
    }
    let mut inc: Vec<Vec<(usize, usize, bool)>> = vec![Vec::new(); n_dv];
    for (eid, &(d1, d2, _, _, _)) in raw_de.iter().enumerate() {
        inc[d1].push((eid, d2, true));
        inc[d2].push((eid, d1, false));
    }

    let mut is_junc = vec![false; n_dv];
    for v in 0..n_dv {
        if inc[v].len() == 2 {
            let (e0, _, f0) = inc[v][0];
            let (e1, _, f1) = inc[v][1];
            if e0 == e1 {
                is_junc[v] = true;
            } else {
                let (_, _, l0, r0, _) = raw_de[e0];
                let (_, _, l1, r1, _) = raw_de[e1];
                let (la, ra) = if f0 { (r0, l0) } else { (l0, r0) };
                let (lb, rb) = if f1 { (l1, r1) } else { (r1, l1) };
                if (la, ra) != (lb, rb) {
                    is_junc[v] = true;
                }
            }
        } else {
            is_junc[v] = true;
        }
    }

    let mut vis = vec![false; raw_de.len()];
    let mut new_id = vec![usize::MAX; n_dv];
    let mut cnt_dv = 0usize;
    let mut out = Vec::new();

    let mut get_id = |v: usize| -> usize {
        if new_id[v] == usize::MAX {
            new_id[v] = cnt_dv;
            cnt_dv += 1;
        }
        new_id[v]
    };

    let trace = |start_v: usize,
                 first_e: usize,
                 first_nxt: usize,
                 first_fwd: bool,
                 is_junc_ref: &[bool],
                 vis: &mut [bool],
                 get_id: &mut dyn FnMut(usize) -> usize,
                 out: &mut Vec<DualEdgeTuple>| {
        vis[first_e] = true;
        let (_, _, l0, r0, w0) = raw_de[first_e];
        let (lf, rf) = if first_fwd { (l0, r0) } else { (r0, l0) };
        let mut tot_w = w0;
        let mut cur = first_nxt;
        while !is_junc_ref[cur] {
            let mut moved = false;
            for &(e2, nxt2, _) in &inc[cur] {
                if !vis[e2] {
                    vis[e2] = true;
                    tot_w += raw_de[e2].4;
                    cur = nxt2;
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }
        let a = get_id(start_v);
        let b = get_id(cur);
        out.push((a, b, lf, rf, tot_w));
    };

    for v in 0..n_dv {
        if is_junc[v] {
            for &(eid, nxt, fwd) in &inc[v] {
                if !vis[eid] {
                    trace(v, eid, nxt, fwd, &is_junc, &mut vis, &mut get_id, &mut out);
                }
            }
        }
    }
    for (eid, &(d1, d2, _, _, _)) in raw_de.iter().enumerate() {
        if !vis[eid] {
            is_junc[d1] = true;
            trace(d1, eid, d2, true, &is_junc, &mut vis, &mut get_id, &mut out);
        }
    }

    (cnt_dv, out)
}

#[expect(
    clippy::too_many_lines,
    reason = "Single-pass multilevel contraction aggregates node attributes, masks, and flat adjacency"
)]
fn contract_subproblem(prob: &SubProblem, map: &[usize], coarse_m: usize) -> SubProblem {
    let mut pop = vec![0i64; coarse_m];
    let mut ext_w_a = vec![0.0f64; coarse_m];
    let mut ext_w_b = vec![0.0f64; coarse_m];
    let mut touches_a = vec![false; coarse_m];
    let mut touches_b = vec![false; coarse_m];
    let mut ext_a_mask = if prob.ext_a_mask.len() == prob.m {
        vec![0u64; coarse_m]
    } else {
        Vec::new()
    };
    let mut ext_b_mask = if prob.ext_b_mask.len() == prob.m {
        vec![0u64; coarse_m]
    } else {
        Vec::new()
    };
    let mut pinned = vec![-1i8; coarse_m];
    let mut wx = vec![0.0f64; coarse_m];
    let mut wy = vec![0.0f64; coarse_m];
    let mut sx = vec![0.0f64; coarse_m];
    let mut sy = vec![0.0f64; coarse_m];
    let mut cnt = vec![0usize; coarse_m];

    for u in 0..prob.m {
        let cu = map[u];
        let p = prob.pop[u];
        pop[cu] += p;
        ext_w_a[cu] += prob.ext_w_a[u];
        ext_w_b[cu] += prob.ext_w_b[u];
        touches_a[cu] |= prob.touches_a[u];
        touches_b[cu] |= prob.touches_b[u];
        if !ext_a_mask.is_empty() {
            ext_a_mask[cu] |= prob.ext_a_mask[u];
        }
        if !ext_b_mask.is_empty() {
            ext_b_mask[cu] |= prob.ext_b_mask[u];
        }
        if prob.pinned[u] >= 0 {
            pinned[cu] = prob.pinned[u];
        }
        wx[cu] += prob.cx[u] * (p as f64);
        wy[cu] += prob.cy[u] * (p as f64);
        sx[cu] += prob.cx[u];
        sy[cu] += prob.cy[u];
        cnt[cu] += 1;
    }

    let mut cx = vec![0.0f64; coarse_m];
    let mut cy = vec![0.0f64; coarse_m];
    for cu in 0..coarse_m {
        if pop[cu] > 0 {
            cx[cu] = wx[cu] / (pop[cu] as f64);
            cy[cu] = wy[cu] / (pop[cu] as f64);
        } else if cnt[cu] > 0 {
            cx[cu] = sx[cu] / (cnt[cu] as f64);
            cy[cu] = sy[cu] / (cnt[cu] as f64);
        }
    }

    let mut raw_pairs: Vec<((usize, usize), f64)> = Vec::new();
    for u in 0..prob.m {
        let cu = map[u];
        for &(v, w) in &prob.adj[u] {
            if u < v {
                let cv = map[v];
                if cu != cv {
                    raw_pairs.push(((cu.min(cv), cu.max(cv)), w));
                }
            }
        }
    }
    raw_pairs.sort_unstable_by_key(|&(pair, _)| pair);
    let mut adj = vec![Vec::new(); coarse_m];
    let mut i = 0;
    while i < raw_pairs.len() {
        let (a, b) = raw_pairs[i].0;
        let mut w_sum = raw_pairs[i].1;
        let mut j = i + 1;
        while j < raw_pairs.len() && raw_pairs[j].0 == (a, b) {
            w_sum += raw_pairs[j].1;
            j += 1;
        }
        adj[a].push((b, w_sum));
        adj[b].push((a, w_sum));
        i = j;
    }

    let mut dv_map = vec![usize::MAX; prob.n_dv];
    let mut next_dv = 0usize;
    let mut raw_de: Vec<DualEdgeTuple> = Vec::new();
    for &(d1, d2, lf, rf, w) in &prob.dual_edges {
        let nlf = if lf >= 0 { map[lf as usize] as i32 } else { lf };
        let nrf = if rf >= 0 { map[rf as usize] as i32 } else { rf };
        if nlf == nrf || (nlf < 0 && nrf < 0) {
            continue;
        }
        if dv_map[d1] == usize::MAX {
            dv_map[d1] = next_dv;
            next_dv += 1;
        }
        if dv_map[d2] == usize::MAX {
            dv_map[d2] = next_dv;
            next_dv += 1;
        }
        raw_de.push((dv_map[d1], dv_map[d2], nlf, nrf, w));
    }
    let (n_dv, dual_edges) = contract_dual_chains(next_dv, &raw_de);

    SubProblem {
        m: coarse_m,
        pop,
        total_pop: prob.total_pop,
        lo_a: prob.lo_a,
        hi_a: prob.hi_a,
        adj,
        ext_w_a,
        ext_w_b,
        touches_a,
        touches_b,
        ext_a_mask,
        ext_b_mask,
        req_ext_a_mask: prob.req_ext_a_mask,
        req_ext_b_mask: prob.req_ext_b_mask,
        require_touch_a: prob.require_touch_a,
        require_touch_b: prob.require_touch_b,
        pinned,
        cx,
        cy,
        n_dv,
        dual_edges,
        has_interior_holes: prob.has_interior_holes,
    }
}

fn build_corridor_map(
    prob: &SubProblem,
    side: &[u8],
    max_free: usize,
) -> Option<(Vec<usize>, Vec<i8>, usize)> {
    let mut dist = vec![usize::MAX; prob.m];
    let mut q = VecDeque::new();
    for u in 0..prob.m {
        let su = side[u];
        let on_seam = prob.adj[u].iter().any(|&(v, _)| side[v] != su)
            || (su == 0 && prob.ext_w_b[u] > 0.0)
            || (su == 1 && prob.ext_w_a[u] > 0.0);
        if on_seam {
            dist[u] = 0;
            q.push_back(u);
        }
    }
    if q.is_empty() {
        return None;
    }
    while let Some(u) = q.pop_front() {
        let nd = dist[u] + 1;
        if nd > 10 {
            continue;
        }
        for &(v, _) in &prob.adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = nd;
                q.push_back(v);
            }
        }
    }

    let mut chosen_r: Option<usize> = None;
    for r in 0..=10 {
        let cnt = dist.iter().filter(|&&d| d <= r).count();
        if cnt <= max_free {
            chosen_r = Some(r);
        } else {
            break;
        }
    }

    let mut map = vec![usize::MAX; prob.m];
    let mut extra_pin: Vec<i8> = Vec::new();
    let mut next_id = 0usize;
    if let Some(r) = chosen_r {
        for u in 0..prob.m {
            if dist[u] <= r {
                map[u] = next_id;
                extra_pin.push(-1);
                next_id += 1;
            }
        }
    } else {
        for u in 0..prob.m {
            if dist[u] == 0 && next_id < max_free {
                map[u] = next_id;
                extra_pin.push(-1);
                next_id += 1;
            }
        }
    }
    if next_id == 0 || next_id >= prob.m {
        return None;
    }

    let mut comp_q = VecDeque::new();
    for start in 0..prob.m {
        if map[start] != usize::MAX {
            continue;
        }
        let s = side[start];
        let cid = next_id;
        next_id += 1;
        extra_pin.push(s as i8);
        map[start] = cid;
        comp_q.push_back(start);
        while let Some(u) = comp_q.pop_front() {
            for &(v, _) in &prob.adj[u] {
                if map[v] == usize::MAX && side[v] == s {
                    map[v] = cid;
                    comp_q.push_back(v);
                }
            }
        }
    }

    if next_id >= prob.m || next_id > 360 {
        return None;
    }
    Some((map, extra_pin, next_id))
}

/// Discrete geodesic active-contour polish for large 2-way subproblems (`m > 180`).
#[must_use]
pub fn polish_seam_corridor_dual_astar(
    prob: &SubProblem,
    init: &CutSolution,
    da_budget: usize,
) -> CutSolution {
    let mut cur = init.clone();
    if prob.m <= 180 || prob.dual_edges.is_empty() || da_budget == 0 {
        return cur;
    }

    for _pass in 0..3 {
        let max_free = 300.min(prob.m.saturating_sub(4));
        let Some((map, extra_pin, coarse_m)) = build_corridor_map(prob, &cur.side, max_free) else {
            break;
        };
        let mut cprob = contract_subproblem(prob, &map, coarse_m);
        for (cid, &ep) in extra_pin.iter().enumerate() {
            if ep >= 0 {
                cprob.pinned[cid] = ep;
            }
        }
        let mut c_side = vec![0u8; coarse_m];
        for u in 0..prob.m {
            c_side[map[u]] = cur.side[u];
        }
        let Some(c_pa) = cprob.is_feasible(&c_side) else {
            break;
        };
        let c_init = CutSolution {
            cost: cprob.eval_cost(&c_side),
            side: c_side,
            pop_a: c_pa,
            proven_optimal: false,
        };
        let Some(csol) = solve_dual_astar(&cprob, Some(c_init), da_budget).best else {
            break;
        };

        let mut lifted = vec![0u8; prob.m];
        for u in 0..prob.m {
            lifted[u] = csol.side[map[u]];
        }
        let Some(pa) = prob.is_feasible(&lifted) else {
            break;
        };
        let mut cand = CutSolution {
            cost: prob.eval_cost(&lifted),
            side: lifted,
            pop_a: pa,
            proven_optimal: false,
        };
        greedy_polish_2way(prob, &mut cand);
        if cand.cost + 1e-6 < cur.cost {
            cur = cand;
        } else {
            break;
        }
    }
    cur
}

fn heavy_edge_coarsen_once(prob: &SubProblem) -> Option<(SubProblem, Vec<usize>)> {
    let max_pair_pop = (prob.total_pop / 24).max(1);
    let mut edges: Vec<(f64, usize, usize)> = Vec::new();
    for u in 0..prob.m {
        for &(v, w) in &prob.adj[u] {
            if u < v
                && (prob.pinned[u] < 0 || prob.pinned[v] < 0 || prob.pinned[u] == prob.pinned[v])
                && prob.pop[u] + prob.pop[v] <= max_pair_pop
            {
                let denom = ((prob.pop[u].max(1) as f64) * (prob.pop[v].max(1) as f64)).sqrt();
                edges.push((w / denom, u, v));
            }
        }
    }
    edges.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut matched = vec![false; prob.m];
    let mut map = vec![usize::MAX; prob.m];
    let mut next_id = 0usize;
    let mut merged = 0usize;
    for &(_, u, v) in &edges {
        if !matched[u] && !matched[v] {
            matched[u] = true;
            matched[v] = true;
            map[u] = next_id;
            map[v] = next_id;
            next_id += 1;
            merged += 1;
        }
    }
    if merged == 0 {
        return None;
    }
    for slot in &mut map {
        if *slot == usize::MAX {
            *slot = next_id;
            next_id += 1;
        }
    }
    Some((contract_subproblem(prob, &map, next_id), map))
}

/// Multi-level 2-way cut solver combining heavy-edge coarsening, warm-started primal SA,
/// exact planar [`solve_dual_astar`], and [`polish_seam_corridor_dual_astar`].
#[must_use]
pub fn solve_multilevel_2way(
    prob: &SubProblem,
    init_side: Option<&[u8]>,
    restarts: usize,
    iters: usize,
    da_budget: usize,
    da_cap: usize,
    seed: u64,
) -> Option<CutSolution> {
    let mut best = solve_primal_2way_with_init(prob, init_side, restarts, iters, seed);

    if prob.m <= da_cap && da_budget > 0 {
        let out = solve_dual_astar(prob, best.clone(), da_budget);
        if let Some(da_sol) = out.best
            && best.as_ref().is_none_or(|b| {
                da_sol.cost + 1e-6 < b.cost
                    || ((da_sol.cost - b.cost).abs() <= 1e-6 && da_sol.proven_optimal)
            })
        {
            best = Some(da_sol);
        }
        return best;
    }

    if prob.m > da_cap && da_budget > 0 && prob.total_pop >= 2 {
        let coarsen_target = da_cap.min(260);
        let mut levels: Vec<(SubProblem, Vec<usize>)> = Vec::new();
        let mut cur_p = prob.clone();
        while cur_p.m > coarsen_target && levels.len() < 8 {
            let Some((next_p, map)) = heavy_edge_coarsen_once(&cur_p) else {
                break;
            };
            levels.push((cur_p, map));
            cur_p = next_p;
        }
        if !levels.is_empty() && cur_p.m <= 360 {
            let max_c_pop = cur_p.pop.iter().copied().max().unwrap_or(0);
            let mut coarse_p = cur_p;
            coarse_p.lo_a = (prob.lo_a - max_c_pop).max(1);
            coarse_p.hi_a = (prob.hi_a + max_c_pop).min(prob.total_pop - 1);
            if coarse_p.lo_a <= coarse_p.hi_a {
                let c_init = solve_primal_2way(&coarse_p, 8, 6_000, seed ^ 0x4c0a_5e11);
                let c_sol = solve_dual_astar(&coarse_p, c_init.clone(), da_budget / 2)
                    .best
                    .or(c_init);
                if let Some(mut sol) = c_sol {
                    let mut cur_side = sol.side;
                    for (fine_p, map) in levels.into_iter().rev() {
                        let mut proj = vec![0u8; fine_p.m];
                        for u in 0..fine_p.m {
                            proj[u] = cur_side[map[u]];
                        }
                        cur_side = proj;
                    }
                    if let Some(refined) = solve_primal_2way_with_init(
                        prob,
                        Some(&cur_side),
                        4,
                        iters.min(8_000),
                        seed ^ 0x71f0_1234,
                    ) {
                        sol = refined;
                        if best.as_ref().is_none_or(|b| sol.cost + 1e-6 < b.cost) {
                            best = Some(sol);
                        }
                    }
                }
            }
        }
        if let Some(b) = best {
            best = Some(polish_seam_corridor_dual_astar(prob, &b, da_budget));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_prob(m: usize, pop: Vec<i64>, lo_a: i64, hi_a: i64) -> SubProblem {
        let total_pop = pop.iter().sum();
        SubProblem {
            m,
            pop,
            total_pop,
            lo_a,
            hi_a,
            adj: vec![Vec::new(); m],
            ext_w_a: vec![0.0; m],
            ext_w_b: vec![0.0; m],
            touches_a: vec![false; m],
            touches_b: vec![false; m],
            ext_a_mask: Vec::new(),
            ext_b_mask: Vec::new(),
            req_ext_a_mask: 0,
            req_ext_b_mask: 0,
            require_touch_a: false,
            require_touch_b: false,
            pinned: vec![-1; m],
            cx: vec![0.0; m],
            cy: vec![0.0; m],
            n_dv: 0,
            dual_edges: Vec::new(),
            has_interior_holes: false,
        }
    }

    #[test]
    fn primal_2way_and_zero_pop_polish_find_exact_cut() {
        let mut prob = base_prob(3, vec![100, 0, 100], 95, 105);
        prob.adj = vec![vec![(1, 10.0)], vec![(0, 10.0), (2, 1.0)], vec![(1, 1.0)]];
        prob.cx = vec![0.0, 1.0, 2.0];

        let mut side = vec![0u8, 1, 1];
        assert!(prob.polish_zero_pop(&mut side).is_some());
        assert_eq!(side, vec![0, 0, 1]);
        assert!((prob.eval_cost(&side) - 1.0).abs() < 1e-9);

        let sol = solve_primal_2way(&prob, 8, 500, 42);
        assert!(sol.is_some());
        if let Some(s) = sol {
            assert!((s.cost - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn solve_dual_astar_finds_1edge_2edge_3edge_and_tangent_donuts() {
        // 1) 1-edge self-loop enclave: face 0 (inner city, pop 100) completely surrounded by
        //    face 1 (outer ring, pop 100), separated by a single dual self-loop of length 10.0.
        let mut p1 = base_prob(2, vec![100, 100], 95, 105);
        p1.adj = vec![vec![(1, 10.0)], vec![(0, 10.0)]];
        p1.n_dv = 2;
        p1.dual_edges = vec![(0, 0, 0, 1, 10.0), (1, 1, 1, -1, 100.0)];
        let out1 = solve_dual_astar_ex(&p1, None, 10_000, true);
        assert!(out1.proven_exhaustive);
        assert!(out1.best.is_some_and(|s| (s.cost - 10.0).abs() < 1e-6));

        // 2) 2-edge parallel digon donut: face 0 (center, pop 100) bordered by faces 1 & 2 (50 each).
        //    Outer-to-outer cut between 1 and 2 costs 40+40=80; interior digon around 0 costs 5+5=10!
        let mut p2 = base_prob(3, vec![100, 50, 50], 95, 105);
        p2.adj = vec![
            vec![(1, 5.0), (2, 5.0)],
            vec![(0, 5.0), (2, 80.0)],
            vec![(0, 5.0), (1, 80.0)],
        ];
        // Dual vertices: 0,1 = inner junctions around face 0; 2,3 = outer boundary junctions.
        p2.n_dv = 4;
        p2.dual_edges = vec![
            (0, 1, 0, 1, 5.0),
            (1, 0, 0, 2, 5.0),
            (0, 2, 2, 1, 40.0),
            (1, 3, 1, 2, 40.0),
            (2, 3, 1, -1, 100.0),
            (3, 2, 2, -1, 100.0),
        ];
        let out2 = solve_dual_astar_ex(&p2, None, 10_000, true);
        assert!(out2.proven_exhaustive);
        let sol2 = out2.best.as_ref();
        assert!(sol2.is_some_and(|s| (s.cost - 10.0).abs() < 1e-6 && s.proven_optimal));

        // 3) 4-edge interior donut loop: 3x3 grid where center cell 4 (pop 100) is surrounded by
        //    8 outer ring cells (pop 12 or 13 summing to 100). Cut around center costs 4*2 = 8,
        //    whereas any outer-to-outer cut crosses >= 3 heavy outer spokes (cost >= 60)!
        let mut p3 = base_prob(9, vec![13, 12, 13, 12, 100, 12, 13, 12, 13], 98, 102);
        // 3x3 grid faces 0..9 in Cartesian (x=c, y=r), dual vertices 0..16 on (0..4)x(0..4) lattice
        p3.n_dv = 16;
        let dv = |r: usize, c: usize| r * 4 + c;
        let mut add_grid_edge =
            |u: usize, v: usize, d1: usize, d2: usize, lf: usize, rf: usize, w: f64| {
                p3.adj[u].push((v, w));
                p3.adj[v].push((u, w));
                p3.dual_edges.push((d1, d2, lf as i32, rf as i32, w));
            };
        for r in 0..3 {
            for c in 0..3 {
                let u = r * 3 + c;
                if c + 1 < 3 {
                    let v = r * 3 + (c + 1);
                    let w = if u == 4 || v == 4 { 2.0 } else { 30.0 };
                    // Vertical dual edge going UP (r -> r+1): left=u, right=v.
                    add_grid_edge(u, v, dv(r, c + 1), dv(r + 1, c + 1), u, v, w);
                }
                if r + 1 < 3 {
                    let v = (r + 1) * 3 + c;
                    let w = if u == 4 || v == 4 { 2.0 } else { 30.0 };
                    // Horizontal dual edge going RIGHT (c -> c+1): left=v, right=u.
                    add_grid_edge(u, v, dv(r + 1, c), dv(r + 1, c + 1), v, u, w);
                }
            }
        }
        // Exterior boundary dual edges (left = inside or outside consistently)
        for c in 0..3 {
            p3.dual_edges
                .push((dv(0, c), dv(0, c + 1), c as i32, -1, 50.0));
            p3.dual_edges
                .push((dv(3, c), dv(3, c + 1), -1, (6 + c) as i32, 50.0));
        }
        for r in 0..3 {
            p3.dual_edges
                .push((dv(r, 0), dv(r + 1, 0), -1, (r * 3) as i32, 50.0));
            p3.dual_edges
                .push((dv(r, 3), dv(r + 1, 3), (r * 3 + 2) as i32, -1, 50.0));
        }
        let out3 = solve_dual_astar_ex(&p3, None, 50_000, true);
        assert!(out3.proven_exhaustive);
        assert!(
            out3.best
                .is_some_and(|s| (s.cost - 8.0).abs() < 1e-6 && s.proven_optimal)
        );

        // 4) Boundary-tangent 3-edge donut cycle: face 0 (pop 100) touches the outer boundary ONLY
        //    at dual vertex 0 (outer), surrounded by faces 1, 2, 3 (pop 33, 34, 33) which form a
        //    ring around face 0 with heavy spokes (cost 50 each), while face 0's 3 inner edges cost 3 each.
        let mut p4 = base_prob(4, vec![100, 33, 34, 33], 98, 102);
        p4.adj = vec![
            vec![(1, 3.0), (2, 3.0), (3, 3.0)],
            vec![(0, 3.0), (2, 50.0), (3, 50.0)],
            vec![(0, 3.0), (1, 50.0), (3, 50.0)],
            vec![(0, 3.0), (1, 50.0), (2, 50.0)],
        ];
        // Dual vertices: 0 = outer boundary tangent vertex, 1,2 = inner vertices of triangle around face 0,
        // 3,4 = other outer vertices.
        p4.n_dv = 5;
        p4.dual_edges = vec![
            // Triangle around face 0 (cost 3+3+3 = 9), tangent to outer boundary at dv 0:
            (0, 1, 1, 0, 3.0),
            (1, 2, 2, 0, 3.0),
            (2, 0, 3, 0, 3.0),
            // Heavy outer spokes connecting inner ring faces 1, 2, 3:
            (0, 3, 3, 1, 50.0),
            (1, 3, 1, 2, 50.0),
            (2, 4, 2, 3, 50.0),
            // Exterior boundary edges around outer vertices 0, 3, 4:
            (0, 3, 1, -1, 100.0),
            (3, 4, 2, -1, 100.0),
            (4, 0, 3, -1, 100.0),
        ];
        let out4 = solve_dual_astar_ex(&p4, None, 20_000, true);
        assert!(out4.proven_exhaustive);
        assert!(
            out4.best
                .is_some_and(|s| (s.cost - 9.0).abs() < 1e-6 && s.proven_optimal)
        );
    }

    #[test]
    fn fast_flux_table_tracks_dominance_and_clears_in_o1() {
        let mut table = FastFluxTable::new(1024);
        assert!(table.check_and_insert(3, 500, 10.0));
        assert!(!table.check_and_insert(3, 500, 10.0));
        assert!(!table.check_and_insert(3, 500, 12.0));
        assert!(table.check_and_insert(3, 500, 8.0));
        table.clear();
        assert!(table.check_and_insert(3, 500, 10.0));

        // ExactSimpleDomTable: prunes only when g_prev <= g AND V_prev ⊆ V.
        let mut vis = VisStore::for_n_dv(16, true);
        vis.push_root(0); // idx 0: {0}
        vis.push_with(0, 1); // idx 1: {0, 1}
        vis.push_with(1, 2); // idx 2: {0, 1, 2} (superset of idx 1)
        vis.push_with(0, 3); // idx 3: {0, 3} (incomparable with idx 1)
        let mut exact = ExactSimpleDomTable::new(1024);
        assert!(exact.check_and_insert(1, 500, 10.0, 1, &vis));
        // Superset {0,1,2} at higher cost 12.0 is soundly dominated by {0,1} at 10.0.
        assert!(!exact.check_and_insert(1, 500, 12.0, 2, &vis));
        // Incomparable {0,3} at higher cost 12.0 is NOT dominated!
        assert!(exact.check_and_insert(1, 500, 12.0, 3, &vis));
        exact.clear();
        assert!(exact.check_and_insert(1, 500, 12.0, 2, &vis));
    }

    #[test]
    fn contract_subproblem_preserves_cut_cost_and_feasibility() {
        let mut prob = base_prob(4, vec![50, 50, 50, 50], 95, 105);
        prob.adj = vec![
            vec![(1, 8.0)],
            vec![(0, 8.0), (2, 2.0)],
            vec![(1, 2.0), (3, 9.0)],
            vec![(2, 9.0)],
        ];
        prob.pinned = vec![0, -1, -1, 1];
        prob.cx = vec![0.0, 1.0, 2.0, 3.0];

        let coarse = contract_subproblem(&prob, &[0, 0, 1, 1], 2);
        assert_eq!(coarse.m, 2);
        assert_eq!(coarse.pop, vec![100, 100]);
        assert_eq!(coarse.pinned, vec![0, 1]);
        assert_eq!(coarse.is_feasible(&[0, 1]), Some(100));
        assert!((coarse.eval_cost(&[0, 1]) - 2.0).abs() < 1e-9);
    }
}
