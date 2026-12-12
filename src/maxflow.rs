//! Exact Dinic max-flow / `s`-`t` min-cut solver.
//!
//! Used during boundary polishing to optimally assign zero-population water and
//! unpopulated precincts between adjacent districts in polynomial time.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
struct Edge {
    to: usize,
    rev: usize,
    cap: i64,
}

/// Residual network for Dinic's blocking-flow max-flow algorithm.
#[derive(Clone, Debug)]
pub struct Dinic {
    adj: Vec<Vec<Edge>>,
    level: Vec<i32>,
    iter: Vec<usize>,
}

impl Dinic {
    /// Creates an empty flow network with `n` vertices (`0..n`).
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            adj: vec![Vec::new(); n],
            level: vec![0; n],
            iter: vec![0; n],
        }
    }

    /// Adds a directed edge `from -> to` with capacity `cap`.
    ///
    /// Self-loops (`from == to`) and non-positive capacities are ignored.
    pub fn add_directed_edge(&mut self, from: usize, to: usize, cap: i64) {
        if cap <= 0 || from == to {
            return;
        }
        let fwd_rev = self.adj[to].len();
        let bwd_rev = self.adj[from].len();
        self.adj[from].push(Edge {
            to,
            rev: fwd_rev,
            cap,
        });
        self.adj[to].push(Edge {
            to: from,
            rev: bwd_rev,
            cap: 0,
        });
    }

    /// Adds an undirected edge `u <-> v` with symmetric capacity `cap`.
    ///
    /// Self-loops (`u == v`) and non-positive capacities are ignored.
    pub fn add_undirected_edge(&mut self, u: usize, v: usize, cap: i64) {
        if cap <= 0 || u == v {
            return;
        }
        let u_rev = self.adj[v].len();
        let v_rev = self.adj[u].len();
        self.adj[u].push(Edge {
            to: v,
            rev: u_rev,
            cap,
        });
        self.adj[v].push(Edge {
            to: u,
            rev: v_rev,
            cap,
        });
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.fill(-1);
        let mut q = VecDeque::new();
        self.level[s] = 0;
        q.push_back(s);
        while let Some(v) = q.pop_front() {
            for e in &self.adj[v] {
                if e.cap > 0 && self.level[e.to] < 0 {
                    self.level[e.to] = self.level[v] + 1;
                    q.push_back(e.to);
                }
            }
        }
        self.level[t] >= 0
    }

    fn dfs(&mut self, v: usize, t: usize, pushed: i64) -> i64 {
        if v == t {
            return pushed;
        }
        while self.iter[v] < self.adj[v].len() {
            let i = self.iter[v];
            let e = self.adj[v][i];
            if e.cap > 0 && self.level[v] < self.level[e.to] {
                let d = self.dfs(e.to, t, pushed.min(e.cap));
                if d > 0 {
                    self.adj[v][i].cap -= d;
                    let rev = self.adj[v][i].rev;
                    self.adj[e.to][rev].cap += d;
                    return d;
                }
            }
            self.iter[v] += 1;
        }
        0
    }

    /// Computes the maximum `s`-`t` flow in the residual network.
    ///
    /// Returns `0` immediately when `s == t` instead of entering an infinite loop.
    pub fn max_flow(&mut self, s: usize, t: usize) -> i64 {
        const INF: i64 = 1i64 << 60;
        if s == t {
            return 0;
        }
        let mut flow = 0i64;
        while self.bfs(s, t) {
            self.iter.fill(0);
            loop {
                let f = self.dfs(s, t, INF);
                if f == 0 {
                    break;
                }
                flow = flow.saturating_add(f);
            }
        }
        flow
    }

    /// Returns a boolean mask where `side[v]` is `true` iff `v` is reachable from `s`
    /// in the post-max-flow residual network (i.e., the source side of a minimum `s`-`t` cut).
    #[must_use]
    pub fn min_cut_source_side(&self, s: usize) -> Vec<bool> {
        let n = self.adj.len();
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        vis[s] = true;
        q.push_back(s);
        while let Some(v) = q.pop_front() {
            for e in &self.adj[v] {
                if e.cap > 0 && !vis[e.to] {
                    vis[e.to] = true;
                    q.push_back(e.to);
                }
            }
        }
        vis
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classic_directed_max_flow_and_min_cut() {
        // S=0, A=1, B=2, T=3
        let mut g = Dinic::new(4);
        g.add_directed_edge(0, 1, 10);
        g.add_directed_edge(0, 2, 5);
        g.add_directed_edge(1, 2, 15);
        g.add_directed_edge(1, 3, 5);
        g.add_directed_edge(2, 3, 10);

        assert_eq!(g.max_flow(0, 3), 15);
        let side = g.min_cut_source_side(0);
        assert!(side[0]);
        assert!(!side[3]);
    }

    #[test]
    fn undirected_min_cut_isolates_bottleneck() {
        // Two triangles {0,1,2} and {3,4,5} joined by a single weak bridge 2-3 of cap 3.
        let mut g = Dinic::new(6);
        for &(u, v) in &[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)] {
            g.add_undirected_edge(u, v, 100);
        }
        g.add_undirected_edge(2, 3, 3);

        assert_eq!(g.max_flow(0, 5), 3);
        assert_eq!(
            g.min_cut_source_side(0),
            vec![true, true, true, false, false, false]
        );
    }

    #[test]
    fn degenerate_same_source_sink_and_self_loops_are_safe() {
        let mut g = Dinic::new(3);
        g.add_directed_edge(0, 0, 50);
        g.add_undirected_edge(1, 1, 50);
        g.add_directed_edge(0, 2, -5);
        g.add_directed_edge(0, 2, 7);

        assert_eq!(g.max_flow(0, 0), 0);
        assert_eq!(g.max_flow(0, 2), 7);
    }
}
