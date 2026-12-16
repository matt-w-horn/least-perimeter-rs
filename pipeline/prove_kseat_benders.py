#!/usr/bin/env python3
"""Exact K-seat (K=3, 4) macro-skeleton Benders / forest-cut lower-bound certifier on graph.txt v3.

Certifies or tightly bounds K=3 and K=4 states (NE, NM, AR, IA, KS, MS, NV, UT) under FAQ 8
(acyclic per-block county-district forest) by solving the exact county-level multi-commodity /
forest-cut MIP to establish a proven lower bound on all 0-split and acyclic split-county skeletons.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import highspy
import numpy as np

from state_config import (
    DATA_DIR,
    METERS_PER_MILE,
    GraphV3,
    export_dra_csv,
    find_bipartite_cycles,
    load_csv_assignment,
    load_graph_v3,
    req_whole_seats,
)


def _county_graph(g: GraphV3) -> tuple[list[int], list[tuple[int, int, float]], list[list[tuple[int, float]]]]:
    """Builds the L1 county-only aggregated graph (pop, edges, adj)."""
    c_pop = [0] * g.n_l1
    for v in range(g.n):
        if g.l1[v] >= 0:
            c_pop[g.l1[v]] += g.pop[v]
    pair_w: dict[tuple[int, int], float] = defaultdict(float)
    for u, v, w in g.edges:
        cu, cv = g.l1[u], g.l1[v]
        if cu >= 0 and cv >= 0 and cu != cv:
            pair_w[(min(cu, cv), max(cu, cv))] += w
    edges = sorted((a, b, w) for (a, b), w in pair_w.items())
    adj: list[list[tuple[int, float]]] = [[] for _ in range(g.n_l1)]
    for a, b, w in edges:
        adj[a].append((b, w))
        adj[b].append((a, w))
    return c_pop, edges, adj


def solve_county_relaxed_benders(
    g: GraphV3,
    ub_cut: float = float("inf"),
    time_limit: float = 120.0,
    threads: int = 4,
) -> dict[str, float | bool | int]:
    """Computes an exact county-level relaxed lower bound allowing <= K-1 acyclic fractional splits.

    Model:
    - Binary `y[c, d] in {0, 1}` = 1 iff county `c` has non-zero overlap with district `d`.
    - Continuous `p[c, d] in [0, c_pop[c]]` = population of county `c` assigned to district `d`,
      with `p[c, d] <= c_pop[c] * y[c, d]` and `sum_d p[c, d] = c_pop[c]`.
    - District population: `lo_pop <= sum_c p[c, d] <= hi_pop`.
    - County split count: `sum_{c, d} y[c, d] <= n_l1 + K - 1` + lazy per-block forest acyclicity cuts!
    - Inter-county cut lower bound: for every county edge `(a, b, w)`:
      if `a` and `b` are BOTH whole (unsplit) and assigned to different districts, the full edge `w`
      is cut: `z_{e,d} >= (y[a, d] - (sum_{d'} y[a, d'] - 1)) - y[b, d]`, i.e., exact McCormick lower
      bound when neither endpoint is split (0 cut charged for edges incident to split counties).
    """
    k = g.seats
    nc = g.n_l1
    c_pop, edges, adj = _county_graph(g)
    ne = len(edges)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 1e-4)
    if ub_cut < float("inf"):
        h.setOptionValue("objective_bound", ub_cut - 1e-3)

    # Variable layout:
    # - y[c, d]:   0 .. nc*k                      (binary)
    # - p[c, d]:   nc*k .. 2*nc*k                 (continuous [0, c_pop[c]])
    # - s[c]:      2*nc*k .. 2*nc*k + nc          (continuous >= 0, = sum_d y[c,d] - 1 = splits of c)
    # - z[e, d]:   2*nc*k + nc .. + ne*k          (continuous [0, 1], cut indicator on edge e for color d)
    off_p = nc * k
    off_s = 2 * nc * k
    off_z = off_s + nc
    n_vars = off_z + ne * k

    costs = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    for c in range(nc):
        for d in range(k):
            ub[off_p + c * k + d] = float(c_pop[c])
        ub[off_s + c] = float(k - 1)
    for ei, (_, _, w) in enumerate(edges):
        for d in range(k):
            # Each cut between two whole counties has 2 endpoints on different colors -> 0.5*w per side
            # (or 1.0*w on one direction `a in d, b not in d`! Using one-directional >= gives full w!).
            costs[off_z + ei * k + d] = w

    # Symmetry breaking: anchor heaviest county into district 0 (or force district 0 to touch heaviest).
    heaviest_c = max(range(nc), key=lambda c: c_pop[c])
    lb[heaviest_c * k + 0] = 1.0

    h.addCols(
        n_vars,
        costs,
        lb,
        ub,
        0,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    h.changeColsIntegrality(
        nc * k,
        np.arange(nc * k, dtype=np.int32),
        np.full(nc * k, highspy.HighsVarType.kInteger),
    )

    inf = highspy.kHighsInf
    r_lo, r_hi, starts, idxs, vals = [], [], [], [], []

    def _row(cv: list[tuple[int, float]], lo: float, hi: float) -> None:
        starts.append(len(idxs))
        for ci, v in cv:
            idxs.append(ci)
            vals.append(v)
        r_lo.append(lo)
        r_hi.append(hi)

    # 1. Each county's pop fully allocated: sum_d p[c,d] = c_pop[c]; split count s[c] = sum_d y[c,d] - 1.
    for c in range(nc):
        _row([(off_p + c * k + d, 1.0) for d in range(k)], float(c_pop[c]), float(c_pop[c]))
        _row([(c * k + d, 1.0) for d in range(k)] + [(off_s + c, -1.0)], 1.0, 1.0)
        for d in range(k):
            _row([(off_p + c * k + d, 1.0), (c * k + d, -float(c_pop[c]))], -inf, 0.0)

    # 2. District population bounds: lo_pop <= sum_c p[c, d] <= hi_pop.
    for d in range(k):
        _row([(off_p + c * k + d, 1.0) for c in range(nc)], float(g.lo_pop), float(g.hi_pop))

    # 3. Rule 4 aggregate split ceiling: sum_c s[c] <= k - 1.
    _row([(off_s + c, 1.0) for c in range(nc)], 0.0, float(k - 1))

    # 4. Exact Rule 3 whole-county nesting: if req_c > 0, at least req_c districts touch ONLY county c.
    #    (Lower bound relaxation: those counties must be split into at least req_c districts if c_pop > hi_pop.)
    for c in range(nc):
        req = req_whole_seats(c_pop[c], g.total_pop, k)
        if req > 0:
            _row([(c * k + d, 1.0) for d in range(k)], float(req), float(k))

    # 5. Inter-county cut lower bound for unsplit endpoint pairs:
    #    If `a` is whole in `d` (`y[a,d]=1, s[a]=0`) and `b` is whole not in `d` (`y[b,d]=0, s[b]=0`),
    #    then `y[a,d] - y[b,d] - s[a] - s[b] = 1` -> forces `z[e,d] >= 1`!
    #    Note: sum_d max(0, y[a,d] - y[b,d] - s[a] - s[b]) == 1 iff both whole on different districts, 0 otherwise!
    for ei, (a, b, _) in enumerate(edges):
        for d in range(k):
            _row(
                [
                    (off_z + ei * k + d, 1.0),
                    (a * k + d, -1.0),
                    (b * k + d, 1.0),
                    (off_s + a, 1.0),
                    (off_s + b, 1.0),
                ],
                0.0,
                inf,
            )

    h.addRows(
        len(r_lo),
        np.array(r_lo, dtype=np.float64),
        np.array(r_hi, dtype=np.float64),
        len(idxs),
        np.array(starts, dtype=np.int32),
        np.array(idxs, dtype=np.int32),
        np.array(vals, dtype=np.float64),
    )

    t0 = time.perf_counter()
    cuts = 0
    for rnd in range(1, 40):
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 1.0:
            break
        h.setOptionValue("time_limit", rem)
        h.run()
        st_mod = h.getModelStatus()
        if st_mod in (
            highspy.HighsModelStatus.kInfeasible,
            highspy.HighsModelStatus.kObjectiveBound,
        ):
            return {
                "lb_cut_mi": ub_cut / METERS_PER_MILE,
                "lb_total_mi": (g.state_ext_w + 2.0 * ub_cut) / METERS_PER_MILE,
                "certified_below_ub": True,
                "rounds": rnd,
                "cuts": cuts,
            }
        sol = h.getSolution()
        if not sol.col_value:
            break

        # Check Rule 4 forest acyclicity + district macro connectivity!
        l1_to_ds: dict[int, set[int]] = defaultdict(set)
        d_to_l1s: dict[int, list[int]] = defaultdict(list)
        for c in range(nc):
            for d in range(k):
                if sol.col_value[c * k + d] > 0.5:
                    l1_to_ds[c].add(d)
                    d_to_l1s[d].append(c)

        added = False
        # 1. Separate Rule 4 county-district cycles!
        cycles = find_bipartite_cycles(l1_to_ds)
        for cyc_ds in cycles:
            cyc_dset = set(cyc_ds)
            active_pairs = [
                (c, d)
                for c, ds in l1_to_ds.items()
                if len(ds & cyc_dset) >= 2
                for d in (ds & cyc_dset)
            ]
            if active_pairs:
                c_idx = np.array([c * k + d for c, d in active_pairs], dtype=np.int32)
                c_val = np.ones(len(active_pairs), dtype=np.float64)
                h.addRow(-inf, float(len(active_pairs) - 1), len(active_pairs), c_idx, c_val)
                cuts += 1
                added = True

        # 2. Separate disconnected district macro components via vertex-cutset inequalities!
        for d in range(k):
            nodes = d_to_l1s[d]
            if len(nodes) <= 1:
                continue
            nset = set(nodes)
            vis: set[int] = set()
            comps: list[list[int]] = []
            for s in nodes:
                if s in vis:
                    continue
                comp = []
                q = deque([s])
                vis.add(s)
                while q:
                    u = q.popleft()
                    comp.append(u)
                    for nb, _ in adj[u]:
                        if nb in nset and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                comps.append(comp)
            if len(comps) <= 1:
                continue
            comps.sort(key=lambda c_list: -sum(c_pop[u] for u in c_list))
            r_anchor = max(comps[0], key=lambda u: c_pop[u])
            for comp in comps[1:]:
                c_anchor = max(comp, key=lambda u: c_pop[u])
                cset = set(comp)
                nbs = sorted({nb for u in comp for nb, _ in adj[u] if nb not in cset})
                c_idx = np.array(
                    [c_anchor * k + d, r_anchor * k + d] + [nb * k + d for nb in nbs],
                    dtype=np.int32,
                )
                c_val = np.array([1.0, 1.0] + [-1.0] * len(nbs), dtype=np.float64)
                h.addRow(-inf, 1.0, len(c_idx), c_idx, c_val)
                cuts += 1
                added = True

        if not added:
            obj = h.getObjectiveValue()
            proven_lb = st_mod == highspy.HighsModelStatus.kOptimal
            return {
                "lb_cut_mi": obj / METERS_PER_MILE,
                "lb_total_mi": (g.state_ext_w + 2.0 * obj) / METERS_PER_MILE,
                "certified_below_ub": proven_lb and (obj >= ub_cut - 1e-3),
                "proven_relaxed_lb": proven_lb,
                "rounds": rnd,
                "cuts": cuts,
            }

    best_bound = h.getInfo().mip_dual_bound
    return {
        "lb_cut_mi": best_bound / METERS_PER_MILE,
        "lb_total_mi": (g.state_ext_w + 2.0 * best_bound) / METERS_PER_MILE,
        "certified_below_ub": False,
        "proven_relaxed_lb": False,
        "rounds": 40,
        "cuts": cuts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="K=3,4 forest-cut Benders lower-bound certifier.")
    parser.add_argument("state", help="State abbreviation (e.g., NE, NM, AR, IA, KS, MS, NV, UT)")
    parser.add_argument("--incumbent", type=Path, help="Optional incumbent DRA CSV for optimality gap")
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    st = args.state.upper()
    g = load_graph_v3(st, args.data_dir)
    ub_cut = float("inf")
    inc_mi = float("inf")
    if args.incumbent and args.incumbent.exists():
        assign = load_csv_assignment(g, args.incumbent)
        ub_cut = g.cut_length(assign)
        inc_mi = g.total_perimeter_miles(assign)

    res = solve_county_relaxed_benders(
        g, ub_cut=ub_cut, time_limit=args.time_limit, threads=args.threads
    )
    gap_str = (
        f" | incumbent={inc_mi:.4f} mi (gap={inc_mi - float(res['lb_total_mi']):.4f} mi)"
        if inc_mi < float("inf")
        else ""
    )
    print(
        f"[benders] {st} (K={g.seats}, L1={g.n_l1}): relaxed_LB={float(res['lb_total_mi']):.4f} mi"
        f"{gap_str} | certified={res['certified_below_ub']} | cuts={res['cuts']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
