//! Planar dual-graph constrained shortest-path A*, primal 2-way SA, and cut enumeration.
//!
//! This module implements:
//! - [`SubProblem`]: a self-contained 2-way graph partitioning problem with optional
//!   contracted planar dual graph and Dinic zero-population polishing (Dinic, 1970).
//! - [`solve_primal_2way`]: multi-start directional BFS growth + simulated annealing
//!   (Kirkpatrick, Gelatt & Vecchi, 1983) + deterministic 1-flip/2-swap local search.
//! - [`solve_dual_astar`]: exact planar dual-graph constrained shortest-path A* search
//!   (Hart, Nilsson & Raphael, 1968) using Discrete Green's Theorem spanning-tree flux.
//! - [`enumerate_dual_cuts`]: zero-false-pruning enumeration of all balanced connected
//!   cuts (both outer-to-outer paths and interior cycles) within a cut-length budget.

use crate::bitset::BitSet512;
use crate::graph::StateGraph;
use crate::heap::MinHeapEntry;
use crate::maxflow::Dinic;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};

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
    /// Require Side A to remain DRA-adjacent to external Side A when any border exists.
    pub require_touch_a: bool,
    /// Require Side B to remain DRA-adjacent to external Side B when any border exists.
    pub require_touch_b: bool,
}

/// Self-contained 2-way partitioning problem on `m` supernodes (`0..m`) with optional
/// contracted planar dual graph for exact constrained shortest-path cuts.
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
    /// Whether Side A must include at least one `touches_a` node.
    pub require_touch_a: bool,
    /// Whether Side B must include at least one `touches_b` node.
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
    /// or `-1` (other exterior), `-2` (external A), `-3` (external B).
    pub dual_edges: Vec<(usize, usize, i32, i32, f64)>,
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
    /// `true` if certified globally optimal by exhaustive Dual-A*.
    pub proven_optimal: bool,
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
    /// sides, and external attachment to Side A / Side B when required.
    ///
    /// Returns `Some(pop_a)` if feasible, or `None` otherwise.
    #[must_use]
    pub fn is_feasible(&self, side: &[u8]) -> Option<i64> {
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

    /// Checks whether all `expected` nodes on `target` side (`0` or `1`) are connected
    /// (and connected to external attachments when required).
    #[inline]
    #[must_use]
    pub fn is_side_connected(
        &self,
        side: &[u8],
        target: u8,
        start: usize,
        expected: usize,
    ) -> bool {
        if expected <= 1 {
            return true;
        }
        let mut vis = vec![false; self.m];
        let mut stack = Vec::with_capacity(expected);
        let mut seen = 0usize;

        if target == 0 && self.require_touch_a {
            for u in 0..self.m {
                if side[u] == 0 && self.touches_a[u] {
                    vis[u] = true;
                    seen += 1;
                    stack.push(u);
                }
            }
            if seen == 0 {
                return false;
            }
        } else if target == 1 && self.require_touch_b {
            for u in 0..self.m {
                if side[u] == 1 && self.touches_b[u] {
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

    /// Exact polynomial-time Dinic `s`-`t` min-cut polish over all unpinned zero-population nodes.
    ///
    /// Keeps all positive-population and pinned nodes fixed, then verifies full contiguity
    /// before accepting the cut improvement.
    pub fn polish_zero_pop(&self, side: &mut Vec<u8>) -> bool {
        const SCALE: f64 = 1000.0; // millimeter resolution
        let mut zero_free = Vec::new();
        let mut z_idx = vec![usize::MAX; self.m];
        for u in 0..self.m {
            if self.pop[u] == 0 && self.pinned[u] < 0 {
                z_idx[u] = zero_free.len();
                zero_free.push(u);
            }
        }
        if zero_free.is_empty() {
            return false;
        }

        let nz = zero_free.len();
        let src = nz;
        let snk = nz + 1;
        let mut dinic = Dinic::new(nz + 2);

        for (zi, &u) in zero_free.iter().enumerate() {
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
                    let wi = (w * SCALE).round() as i64;
                    if wi > 0 {
                        dinic.add_undirected_edge(zi, z_idx[v], wi);
                    }
                }
            }
            let ca = (cap_a * SCALE).round() as i64;
            let cb = (cap_b * SCALE).round() as i64;
            if ca > 0 {
                dinic.add_directed_edge(src, zi, ca);
            }
            if cb > 0 {
                dinic.add_directed_edge(zi, snk, cb);
            }
        }

        dinic.max_flow(src, snk);
        let in_a = dinic.min_cut_source_side(src);

        let old_cost = self.eval_cost(side);
        let mut cand = side.clone();
        for (zi, &u) in zero_free.iter().enumerate() {
            cand[u] = u8::from(!in_a[zi]);
        }
        if self.is_feasible(&cand).is_some() {
            let new_cost = self.eval_cost(&cand);
            if new_cost + 1e-6 < old_cost {
                *side = cand;
                return true;
            }
        }
        false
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

    for k in 0..16 {
        let ang = f64::from(k) * std::f64::consts::PI / 8.0;
        let (dx, dy) = (ang.cos(), ang.sin());
        let mut best_u = usize::MAX;
        let mut best_proj = f64::NEG_INFINITY;
        for u in 0..prob.m {
            if prob.pinned[u] == 1 || (prob.require_touch_a && !prob.touches_a[u]) {
                continue;
            }
            let p = prob.cx[u] * dx + prob.cy[u] * dy;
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
            let noise = (rng.next_f64() - 0.5) * 4000.0;
            let dir_bonus = if use_dir {
                (prob.cx[u] * dir_x + prob.cy[u] * dir_y) * 50_000.0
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
        side[u] = 0;
        if cnt_b <= 1 || !prob.check_side_valid(&side, 1, cnt_b - 1) {
            side[u] = 1;
            continue;
        }
        cnt_b -= 1;
        pop_a += prob.pop[u];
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

fn run_primal_sa_pass(
    prob: &SubProblem,
    side: &mut [u8],
    pop_a: &mut i64,
    iters: usize,
    rng: &mut Rng,
    best: &mut Option<CutSolution>,
) {
    let m = prob.m;
    let mut cur_cost = prob.eval_cost(side);
    let mut cur_viol = prob.pop_excess(*pop_a);

    let avg_edge = average_edge_weight(prob);
    let pen_per_person = (avg_edge / 200.0).max(5.0);
    let t_start = avg_edge * 2.5;
    let t_end = avg_edge * 0.002;

    let mut bnd = Vec::with_capacity(m);
    let mut cnt_a = count_side(side, 0);
    let mut cnt_b = m - cnt_a;

    for iter in 0..iters {
        let frac = (iter as f64) / (iters.max(1) as f64);
        let temp = t_start * (t_end / t_start).powf(frac);
        let pen = pen_per_person * (0.2 + 8.0 * frac * frac);

        bnd.clear();
        for u in 0..m {
            if prob.pinned[u] < 0 && prob.adj[u].iter().any(|&(v, _)| side[v] != side[u]) {
                bnd.push(u);
            }
        }
        if bnd.is_empty() {
            break;
        }

        let u = bnd[rng.next_usize(bnd.len())];
        let old_s = side[u];
        let new_s = 1 - old_s;
        if (old_s == 0 && cnt_a <= 1) || (old_s == 1 && cnt_b <= 1) {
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
            continue;
        }

        side[u] = new_s;
        let new_cnt_old = if old_s == 0 { cnt_a - 1 } else { cnt_b - 1 };
        if !prob.check_side_valid(side, old_s, new_cnt_old) {
            side[u] = old_s;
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

        if cur_viol == 0 && best.as_ref().is_none_or(|b| cur_cost + 1e-6 < b.cost) {
            update_best_if_feasible(prob, side, best);
        }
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
            if prob.pinned[u] >= 0 {
                continue;
            }
            let su = side[u];
            if !prob.adj[u].iter().any(|&(v, _)| side[v] != su) {
                continue;
            }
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
                side[u] = 1 - su;
                let ok = prob.check_side_valid(side, su, new_cnt_old);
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
            if prob.pinned[u] < 0 && prob.adj[u].iter().any(|&(v, _)| side[v] != side[u]) {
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

/// Multi-start primal 2-way solver:
/// 1. Directional geometric sweep and BFS-growth seeds from external borders.
/// 2. Boundary-flip simulated annealing with exact contiguity checks and feasibility repair.
/// 3. Deterministic 1-flip, 2-swap, and Dinic zero-population min-cut polish.
#[must_use]
pub fn solve_primal_2way(
    prob: &SubProblem,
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
    if seed_starts.is_empty() {
        return None;
    }

    let target_mid = i64::midpoint(prob.lo_a, prob.hi_a);
    let total_restarts = restarts.max(1);

    for r in 0..total_restarts {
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
            &mut rng,
            &mut best,
        );
        repair_primal_feasibility(prob, &mut side, &mut pop_a, &mut best);
    }

    if let Some(ref mut sol) = best {
        greedy_polish_2way(prob, sol);
    }
    best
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

/// Deterministic 1-flip, 2-swap, and Dinic zero-population min-cut polish on a feasible 2-way cut.
pub fn greedy_polish_2way(prob: &SubProblem, sol: &mut CutSolution) {
    loop {
        if prob.polish_zero_pop(&mut sol.side) {
            if let Some(pa) = prob.is_feasible(&sol.side) {
                sol.pop_a = pa;
                sol.cost = prob.eval_cost(&sol.side);
                continue;
            }
        }

        let bnd: Vec<usize> = (0..prob.m)
            .filter(|&u| {
                prob.pinned[u] < 0 && prob.adj[u].iter().any(|&(v, _)| sol.side[v] != sol.side[u])
            })
            .collect();

        if try_greedy_1flips(prob, sol, &bnd) || try_greedy_2swaps(prob, sol, &bnd) {
            continue;
        }
        break;
    }
}

#[derive(Clone, Copy)]
struct DualAdjEdge {
    to: usize,
    w: f64,
    flux: i64,
    eid: usize,
}

#[derive(Clone, Copy)]
struct AStarPayload {
    g_score: f64,
    dv: usize,
    flux_sum: i64,
    path_idx: usize,
}

struct ArenaNode {
    parent: usize,
    dv: usize,
    eid: usize,
    vis_mask: BitSet512,
}

/// Generation-stamped open-addressed hash table mapping `(dv, flux_sum) -> best_g`.
///
/// Uses `SplitMix64` mixing constants (Steele, Lea & Flood, 2014) and O(1) generation-bump
/// clearing to avoid per-source `memset` overhead during multi-source Dual-A*.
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
    fn is_dominated(&self, dv: usize, flux: i64, g_score: f64) -> bool {
        let dv32 = dv as u32;
        let mut slot = Self::hash(dv32, flux) & self.mask;
        let cg = self.cur_gen;
        while self.gens[slot] == cg {
            if self.keys_dv[slot] == dv32 && self.keys_flux[slot] == flux {
                return g_score >= self.vals[slot] - 1e-9;
            }
            slot = (slot + 1) & self.mask;
        }
        false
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

struct DualFluxGraph {
    tree_adj: Vec<Vec<(usize, usize)>>,
    dadj: Vec<Vec<DualAdjEdge>>,
    is_outer_dv: Vec<bool>,
    outer_dvs: Vec<usize>,
    outer_edges_per_dv: Vec<Vec<(usize, usize, i32, f64)>>,
    has_ext_a_arc: bool,
    has_ext_b_arc: bool,
}

fn build_dual_flux_graph(prob: &SubProblem, root: usize) -> Option<DualFluxGraph> {
    let m = prob.m;
    let mut tree_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
    let mut is_outer_dv = vec![false; prob.n_dv];
    let mut outer_edges_per_dv: Vec<Vec<(usize, usize, i32, f64)>> = vec![Vec::new(); prob.n_dv];
    let mut has_ext_a_arc = false;
    let mut has_ext_b_arc = false;

    for (eid, &(dv1, dv2, lf, rf, w)) in prob.dual_edges.iter().enumerate() {
        if lf >= 0 && rf >= 0 {
            let u = lf as usize;
            let v = rf as usize;
            if u != v {
                tree_adj[u].push((v, eid));
                tree_adj[v].push((u, eid));
            }
        } else if (lf >= 0) ^ (rf >= 0) {
            let ext_face = if lf < 0 { lf } else { rf };
            is_outer_dv[dv1] = true;
            is_outer_dv[dv2] = true;
            outer_edges_per_dv[dv1].push((dv2, eid, ext_face, w));
            outer_edges_per_dv[dv2].push((dv1, eid, ext_face, w));
            if ext_face == -2 {
                has_ext_a_arc = true;
            }
            if ext_face == -3 {
                has_ext_b_arc = true;
            }
        }
    }

    let mut parent = vec![usize::MAX; m];
    let mut parent_de = vec![usize::MAX; m];
    let mut order = Vec::with_capacity(m);
    let mut q = VecDeque::new();
    parent[root] = root;
    q.push_back(root);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &(v, eid) in &tree_adj[u] {
            if parent[v] == usize::MAX {
                parent[v] = u;
                parent_de[v] = eid;
                q.push_back(v);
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
    for (eid, &(dv1, dv2, lf, rf, w)) in prob.dual_edges.iter().enumerate() {
        if lf >= 0 && rf >= 0 && lf != rf {
            let fl = de_flux[eid];
            dadj[dv1].push(DualAdjEdge {
                to: dv2,
                w,
                flux: fl,
                eid,
            });
            dadj[dv2].push(DualAdjEdge {
                to: dv1,
                w,
                flux: -fl,
                eid,
            });
        }
    }

    let outer_dvs: Vec<usize> = (0..prob.n_dv)
        .filter(|&dv| is_outer_dv[dv] && !dadj[dv].is_empty())
        .collect();
    if outer_dvs.len() < 2 {
        return None;
    }

    Some(DualFluxGraph {
        tree_adj,
        dadj,
        is_outer_dv,
        outer_dvs,
        outer_edges_per_dv,
        has_ext_a_arc,
        has_ext_b_arc,
    })
}

fn compute_multi_source_dijkstra(
    n_dv: usize,
    dadj: &[Vec<DualAdjEdge>],
    sources: &[usize],
    forbidden: Option<&[bool]>,
    cap: f64,
) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; n_dv];
    let mut pq: BinaryHeap<MinHeapEntry<usize>> = BinaryHeap::new();
    for &src in sources {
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
            if forbidden.is_some_and(|f| f[e.to]) {
                continue;
            }
            let nd = d + e.w;
            if nd < dist[e.to] && nd <= cap {
                dist[e.to] = nd;
                pq.push(MinHeapEntry::with_tie_breaker(nd, e.to, e.to));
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
            for &(_, _, rf, _) in &dg.outer_edges_per_dv[dv] {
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

fn collect_arena_eids(arena: &[ArenaNode], start_idx: usize, out: &mut Vec<usize>) {
    out.clear();
    let mut cur = start_idx;
    while arena[cur].parent != usize::MAX {
        out.push(arena[cur].eid);
        cur = arena[cur].parent;
    }
}

fn collect_arena_dvs(arena: &[ArenaNode], start_idx: usize, out: &mut Vec<usize>) {
    out.clear();
    let mut cur = start_idx;
    while cur != usize::MAX {
        out.push(arena[cur].dv);
        cur = arena[cur].parent;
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

struct DualSeedCtx<'a> {
    dadj: &'a [Vec<DualAdjEdge>],
    h_dist: &'a [f64],
    forbidden: Option<&'a [bool]>,
    limit: f64,
    strict_lt: bool,
}

struct DualSearchState {
    use_bitset: bool,
    arena: Vec<ArenaNode>,
    pq: BinaryHeap<MinHeapEntry<AStarPayload>>,
    path_eids: Vec<usize>,
    path_dvs: Vec<usize>,
}

impl DualSearchState {
    fn new(use_bitset: bool) -> Self {
        Self {
            use_bitset,
            arena: Vec::with_capacity(65_536),
            pq: BinaryHeap::new(),
            path_eids: Vec::new(),
            path_dvs: Vec::new(),
        }
    }

    fn push_edge(
        &mut self,
        parent: usize,
        cur_vis: BitSet512,
        e: &DualAdjEdge,
        ng: f64,
        nf: f64,
        nflux: i64,
    ) {
        let mut nvis = cur_vis;
        if self.use_bitset {
            nvis.set(e.to);
        }
        let idx = self.arena.len();
        self.arena.push(ArenaNode {
            parent,
            dv: e.to,
            eid: e.eid,
            vis_mask: nvis,
        });
        self.pq.push(MinHeapEntry::with_tie_breaker(
            nf,
            idx,
            AStarPayload {
                g_score: ng,
                dv: e.to,
                flux_sum: nflux,
                path_idx: idx,
            },
        ));
    }

    fn seed(&mut self, s_dv: usize, ctx: &DualSeedCtx<'_>) {
        self.arena.clear();
        self.pq.clear();
        let mut root_vis = BitSet512::empty();
        if self.use_bitset {
            root_vis.set(s_dv);
        }
        self.arena.push(ArenaNode {
            parent: usize::MAX,
            dv: s_dv,
            eid: usize::MAX,
            vis_mask: root_vis,
        });

        for e in &ctx.dadj[s_dv] {
            if ctx.forbidden.is_some_and(|f| f[e.to]) {
                continue;
            }
            let f = e.w + ctx.h_dist[e.to];
            let pruned = if ctx.strict_lt {
                f >= ctx.limit - 1e-6
            } else {
                f > ctx.limit + 1e-6
            };
            if !pruned {
                self.push_edge(0, root_vis, e, e.w, f, e.flux);
            }
        }
    }
}

/// Runs exact planar dual-graph constrained shortest-path A* search on `prob`.
///
/// Warm-starts pruning with `init_best` if provided. Caps priority-queue expansions at
/// `max_pops`. When `max_pops` is not exceeded on an exterior-free planar graph, marks
/// the returned [`CutSolution`] with `proven_optimal = true`.
#[must_use]
pub fn solve_dual_astar(
    prob: &SubProblem,
    init_best: Option<CutSolution>,
    max_pops: usize,
) -> Option<CutSolution> {
    if prob.n_dv == 0 || prob.dual_edges.is_empty() || prob.m < 2 {
        return init_best;
    }

    let root = (0..prob.m)
        .find(|&u| prob.pinned[u] == 1)
        .or_else(|| (0..prob.m).find(|&u| prob.touches_b[u]))
        .unwrap_or(0);
    let Some(dg) = build_dual_flux_graph(prob, root) else {
        return init_best;
    };

    let mut best = init_best;
    let mut best_cost = best.as_ref().map_or(f64::INFINITY, |b| b.cost);
    let (start_dvs, is_target_dv) = order_start_dual_vertices(&dg, prob.n_dv);
    let h_to_outer =
        compute_multi_source_dijkstra(prob.n_dv, &dg.dadj, &dg.outer_dvs, None, f64::INFINITY);

    let ext_free = !dg.has_ext_a_arc && !dg.has_ext_b_arc;
    let use_bitset = prob.n_dv <= BitSet512::CAPACITY;
    let mut pops = 0usize;
    let mut hit_budget = false;

    let mut ws = DualSearchState::new(use_bitset);
    let mut seen_best = FastFluxTable::new(16_384);
    let mut forbidden_outer = vec![false; prob.n_dv];
    let mut blocked = vec![false; prob.dual_edges.len()];

    for &s_dv in &start_dvs {
        if pops >= max_pops {
            hit_budget = true;
            break;
        }
        seen_best.clear();
        ws.seed(
            s_dv,
            &DualSeedCtx {
                dadj: &dg.dadj,
                h_dist: &h_to_outer,
                forbidden: ext_free.then_some(forbidden_outer.as_slice()),
                limit: best_cost,
                strict_lt: true,
            },
        );

        while let Some(entry) = ws.pq.pop() {
            if entry.priority >= best_cost - 1e-6 {
                break;
            }
            pops += 1;
            if pops >= max_pops {
                hit_budget = true;
                break;
            }
            let st = entry.payload;

            if is_target_dv[st.dv] && st.dv != s_dv {
                if flux_matches_bounds(prob, st.flux_sum) {
                    collect_arena_eids(&ws.arena, st.path_idx, &mut ws.path_eids);
                    if let Some(sol) = evaluate_cut_candidate(
                        prob,
                        &dg.tree_adj,
                        &ws.path_eids,
                        &mut blocked,
                        best_cost,
                    ) {
                        best_cost = sol.cost;
                        best = Some(sol);
                    }
                }
                continue;
            }

            if !seen_best.check_and_insert(st.dv, st.flux_sum, st.g_score) {
                continue;
            }

            let cur_vis = ws.arena[st.path_idx].vis_mask;
            if !use_bitset {
                collect_arena_dvs(&ws.arena, st.path_idx, &mut ws.path_dvs);
            }

            for e in &dg.dadj[st.dv] {
                if e.to == s_dv || (ext_free && forbidden_outer[e.to]) {
                    continue;
                }
                if (use_bitset && cur_vis.get(e.to)) || (!use_bitset && ws.path_dvs.contains(&e.to))
                {
                    continue;
                }
                let ng = st.g_score + e.w;
                let nf = ng + h_to_outer[e.to];
                let nflux = st.flux_sum + e.flux;
                if nf < best_cost - 1e-6 && !seen_best.is_dominated(e.to, nflux, ng) {
                    ws.push_edge(st.path_idx, cur_vis, e, ng, nf, nflux);
                }
            }
        }

        if ext_free {
            forbidden_outer[s_dv] = true;
        }
    }

    if let Some(ref mut sol) = best {
        if prob.is_feasible(&sol.side).is_some() {
            greedy_polish_2way(prob, sol);
        }
        if !hit_budget && ext_free {
            sol.proven_optimal = true;
        }
    }
    best
}

struct EnumRecorder<'a> {
    prob: &'a SubProblem,
    tree_adj: &'a [Vec<(usize, usize)>],
    max_cut: f64,
    blocked: Vec<bool>,
    seen_masks: HashSet<Vec<u8>>,
    out_sols: Vec<CutSolution>,
}

impl EnumRecorder<'_> {
    fn try_record(&mut self, cut_eids: &[usize]) {
        let Some(comp) =
            partition_from_cut_edges(self.prob.m, self.tree_adj, cut_eids, &mut self.blocked)
        else {
            return;
        };
        for flip in 0..2 {
            let side: Vec<u8> = if flip == 0 {
                comp.clone()
            } else {
                comp.iter().map(|&c| 1 - c).collect()
            };
            let mut pop_a = 0i64;
            let mut cnt_a = 0usize;
            let mut start_a = usize::MAX;
            for u in 0..self.prob.m {
                if side[u] == 0 {
                    pop_a += self.prob.pop[u];
                    cnt_a += 1;
                    if start_a == usize::MAX {
                        start_a = u;
                    }
                }
            }
            if pop_a >= self.prob.lo_a
                && pop_a <= self.prob.hi_a
                && cnt_a > 0
                && cnt_a < self.prob.m
                && self.prob.is_side_connected(&side, 0, start_a, cnt_a)
            {
                let cost = self.prob.eval_cost(&side);
                if cost <= self.max_cut + 1e-6 && self.seen_masks.insert(side.clone()) {
                    self.out_sols.push(CutSolution {
                        side,
                        pop_a,
                        cost,
                        proven_optimal: false,
                    });
                }
            }
        }
    }
}

fn enumerate_outer_paths(
    dg: &DualFluxGraph,
    rec: &mut EnumRecorder<'_>,
    forbidden: &mut [bool],
    max_pops: usize,
    pops: &mut usize,
) -> bool {
    let prob = rec.prob;
    let h_to_outer =
        compute_multi_source_dijkstra(prob.n_dv, &dg.dadj, &dg.outer_dvs, None, f64::INFINITY);
    let use_bitset = prob.n_dv <= BitSet512::CAPACITY;
    let mut ws = DualSearchState::new(use_bitset);

    for &s_dv in &dg.outer_dvs {
        if *pops >= max_pops {
            return true;
        }
        ws.seed(
            s_dv,
            &DualSeedCtx {
                dadj: &dg.dadj,
                h_dist: &h_to_outer,
                forbidden: Some(forbidden),
                limit: rec.max_cut,
                strict_lt: false,
            },
        );

        while let Some(entry) = ws.pq.pop() {
            if entry.priority > rec.max_cut + 1e-6 {
                break;
            }
            *pops += 1;
            if *pops >= max_pops {
                return true;
            }
            let st = entry.payload;
            if dg.is_outer_dv[st.dv] && st.dv != s_dv {
                if flux_matches_bounds(prob, st.flux_sum) {
                    collect_arena_eids(&ws.arena, st.path_idx, &mut ws.path_eids);
                    rec.try_record(&ws.path_eids);
                }
                continue;
            }
            let cur_vis = ws.arena[st.path_idx].vis_mask;
            if !use_bitset {
                collect_arena_dvs(&ws.arena, st.path_idx, &mut ws.path_dvs);
            }
            for e in &dg.dadj[st.dv] {
                if e.to == s_dv || forbidden[e.to] {
                    continue;
                }
                if (use_bitset && cur_vis.get(e.to)) || (!use_bitset && ws.path_dvs.contains(&e.to))
                {
                    continue;
                }
                let ng = st.g_score + e.w;
                let nf = ng + h_to_outer[e.to];
                if nf <= rec.max_cut + 1e-6 {
                    ws.push_edge(st.path_idx, cur_vis, e, ng, nf, st.flux_sum + e.flux);
                }
            }
        }
        forbidden[s_dv] = true;
    }
    false
}

fn enumerate_interior_cycles(
    dg: &DualFluxGraph,
    rec: &mut EnumRecorder<'_>,
    forbidden: &mut [bool],
    max_pops: usize,
    pops: &mut usize,
) -> bool {
    let prob = rec.prob;
    let use_bitset = prob.n_dv <= BitSet512::CAPACITY;
    let inner_dvs: Vec<usize> = (0..prob.n_dv)
        .filter(|&dv| !dg.is_outer_dv[dv] && !dg.dadj[dv].is_empty())
        .collect();
    let mut ws = DualSearchState::new(use_bitset);

    for &s_dv in &inner_dvs {
        if *pops >= max_pops {
            return true;
        }
        let h_back = compute_multi_source_dijkstra(
            prob.n_dv,
            &dg.dadj,
            &[s_dv],
            Some(forbidden),
            rec.max_cut,
        );
        ws.seed(
            s_dv,
            &DualSeedCtx {
                dadj: &dg.dadj,
                h_dist: &h_back,
                forbidden: Some(forbidden),
                limit: rec.max_cut,
                strict_lt: false,
            },
        );

        while let Some(entry) = ws.pq.pop() {
            if entry.priority > rec.max_cut + 1e-6 {
                break;
            }
            *pops += 1;
            if *pops >= max_pops {
                return true;
            }
            let st = entry.payload;
            let cur_vis = ws.arena[st.path_idx].vis_mask;
            if !use_bitset {
                collect_arena_dvs(&ws.arena, st.path_idx, &mut ws.path_dvs);
            }
            let prev_eid = ws.arena[st.path_idx].eid;

            for e in &dg.dadj[st.dv] {
                if e.eid == prev_eid {
                    continue;
                }
                if e.to == s_dv {
                    let ng = st.g_score + e.w;
                    if ng <= rec.max_cut + 1e-6 && flux_matches_bounds(prob, st.flux_sum + e.flux) {
                        ws.path_eids.clear();
                        ws.path_eids.push(e.eid);
                        let mut cur = st.path_idx;
                        while ws.arena[cur].parent != usize::MAX {
                            ws.path_eids.push(ws.arena[cur].eid);
                            cur = ws.arena[cur].parent;
                        }
                        if ws.path_eids.len() >= 3 {
                            rec.try_record(&ws.path_eids);
                        }
                    }
                    continue;
                }
                if forbidden[e.to]
                    || (use_bitset && cur_vis.get(e.to))
                    || (!use_bitset && ws.path_dvs.contains(&e.to))
                {
                    continue;
                }
                let ng = st.g_score + e.w;
                let nf = ng + h_back[e.to];
                if nf <= rec.max_cut + 1e-6 {
                    ws.push_edge(st.path_idx, cur_vis, e, ng, nf, st.flux_sum + e.flux);
                }
            }
        }
        forbidden[s_dv] = true;
    }
    false
}

/// Exact zero-false-pruning enumeration of all balanced connected 2-way cuts (Side A
/// population in `[lo_a, hi_a]`) with cut length `<= max_cut` on a planar [`SubProblem`].
///
/// Includes outer-to-outer simple paths and (when `include_interior_cycles == true`)
/// interior simple cycles for embedded/donut districts. Does not prune by `(dv, flux)`
/// dominance so every distinct geographic shape within budget is enumerated.
///
/// Returns `(unique_solutions_sorted_by_cost, proven_exhausted)`.
#[must_use]
pub fn enumerate_dual_cuts(
    prob: &SubProblem,
    max_cut: f64,
    include_interior_cycles: bool,
    max_pops: usize,
) -> (Vec<CutSolution>, bool) {
    if prob.n_dv == 0 || prob.dual_edges.is_empty() || prob.m < 2 {
        return (Vec::new(), false);
    }
    let Some(dg) = build_dual_flux_graph(prob, 0) else {
        return (Vec::new(), false);
    };

    let mut rec = EnumRecorder {
        prob,
        tree_adj: &dg.tree_adj,
        max_cut,
        blocked: vec![false; prob.dual_edges.len()],
        seen_masks: HashSet::new(),
        out_sols: Vec::new(),
    };
    let mut forbidden = vec![false; prob.n_dv];
    let mut pops = 0usize;

    let mut hit_budget = enumerate_outer_paths(&dg, &mut rec, &mut forbidden, max_pops, &mut pops);
    if include_interior_cycles && !hit_budget {
        hit_budget = enumerate_interior_cycles(&dg, &mut rec, &mut forbidden, max_pops, &mut pops);
    }

    rec.out_sols.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    (rec.out_sols, !hit_budget)
}

/// Builds a [`SubProblem`] from a [`StateGraph`] VTD grouping, inducing both deterministic
/// primal adjacency and the exact contracted planar dual graph.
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

    // BTreeMap keeps primal neighbor lists in deterministic sorted order across runs.
    let mut pair_w: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut pair_dra: BTreeMap<(usize, usize), bool> = BTreeMap::new();

    for &(u, v, in_dra, w) in &g.edges {
        let gu = vtd_group[u];
        let gv = vtd_group[v];
        if gu == gv {
            continue;
        }
        if gu >= 0 && gv >= 0 {
            let a = gu as usize;
            let b = gv as usize;
            let key = if a < b { (a, b) } else { (b, a) };
            *pair_w.entry(key).or_insert(0.0) += w;
            if in_dra {
                pair_dra.insert(key, true);
            }
        } else if gu >= 0 {
            let a = gu as usize;
            if gv == -2 {
                ext_w_a[a] += w;
                if in_dra {
                    touches_a[a] = true;
                }
            } else if gv == -3 {
                ext_w_b[a] += w;
                if in_dra {
                    touches_b[a] = true;
                }
            }
        } else if gv >= 0 {
            let b = gv as usize;
            if gu == -2 {
                ext_w_a[b] += w;
                if in_dra {
                    touches_a[b] = true;
                }
            } else if gu == -3 {
                ext_w_b[b] += w;
                if in_dra {
                    touches_b[b] = true;
                }
            }
        }
    }

    let mut adj = vec![Vec::new(); m];
    for (&(a, b), &w) in &pair_w {
        if pair_dra.get(&(a, b)).copied().unwrap_or(false) {
            adj[a].push((b, w));
            adj[b].push((a, w));
        }
    }

    let (n_dv, dual_edges) = induce_contracted_dual(g, vtd_group);
    let req_a = spec.require_touch_a && touches_a.iter().any(|&x| x);
    let req_b = spec.require_touch_b && touches_b.iter().any(|&x| x);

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
        require_touch_a: req_a,
        require_touch_b: req_b,
        pinned: spec.pinned,
        cx,
        cy,
        n_dv,
        dual_edges,
    }
}

type DualEdgeTuple = (usize, usize, i32, i32, f64);

fn induce_contracted_dual(g: &StateGraph, vtd_group: &[i32]) -> (usize, Vec<DualEdgeTuple>) {
    let mut raw_de: Vec<DualEdgeTuple> = Vec::new();
    let mut dv_map: HashMap<usize, usize> = HashMap::new();
    let mut next_dv = 0usize;

    for de in &g.dual_edges {
        let gl = if de.lf >= 0 {
            vtd_group[de.lf as usize]
        } else {
            -1
        };
        let gr = if de.rf >= 0 {
            vtd_group[de.rf as usize]
        } else {
            -1
        };
        if gl == gr || (gl < 0 && gr < 0) {
            continue;
        }
        let d1 = *dv_map.entry(de.dv1).or_insert_with(|| {
            let id = next_dv;
            next_dv += 1;
            id
        });
        let d2 = *dv_map.entry(de.dv2).or_insert_with(|| {
            let id = next_dv;
            next_dv += 1;
            id
        });
        raw_de.push((d1, d2, gl, gr, de.w));
    }

    contract_dual_chains(next_dv, &raw_de)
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
                 out: &mut Vec<(usize, usize, i32, i32, f64)>| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primal_2way_and_zero_pop_polish_find_exact_cut() {
        // Chain 0(pop 100) --10-- 1(pop 0) --1-- 2(pop 100)
        // Optimal cut separates {0,1} from {2} with cost 1.0.
        let prob = SubProblem {
            m: 3,
            pop: vec![100, 0, 100],
            total_pop: 200,
            lo_a: 95,
            hi_a: 105,
            adj: vec![vec![(1, 10.0)], vec![(0, 10.0), (2, 1.0)], vec![(1, 1.0)]],
            ext_w_a: vec![0.0; 3],
            ext_w_b: vec![0.0; 3],
            touches_a: vec![false; 3],
            touches_b: vec![false; 3],
            require_touch_a: false,
            require_touch_b: false,
            pinned: vec![-1; 3],
            cx: vec![0.0, 1.0, 2.0],
            cy: vec![0.0; 3],
            n_dv: 0,
            dual_edges: Vec::new(),
        };

        let mut side = vec![0u8, 1, 1];
        assert!(prob.polish_zero_pop(&mut side));
        assert_eq!(side, vec![0, 0, 1]);
        assert!((prob.eval_cost(&side) - 1.0).abs() < 1e-9);

        let sol = solve_primal_2way(&prob, 8, 500, 42);
        assert!(sol.is_some());
        if let Some(s) = sol {
            assert!((s.cost - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn fast_flux_table_tracks_dominance_and_clears_in_o1() {
        let mut table = FastFluxTable::new(1024);
        assert!(table.check_and_insert(3, 500, 10.0));
        assert!(table.is_dominated(3, 500, 10.0));
        assert!(!table.check_and_insert(3, 500, 12.0));
        assert!(table.check_and_insert(3, 500, 8.0));
        table.clear();
        assert!(!table.is_dominated(3, 500, 10.0));
    }
}
