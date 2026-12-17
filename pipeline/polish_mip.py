#!/usr/bin/env python3
"""Unified MIP seam/chain polisher and FAQ 4 Tier 2 exact water-block Dinic s-t min-cut polisher.

Modes (`--mode`):
- `seams`: Pairwise adjacent-district boundary MIP (up to 2,800 units, exact SCF contiguity,
  exact per-block Rule 4/5 forest acyclicity lazy cuts, and FAQ 7 `POP_EXEMPT` locking).
- `chain`: 3- to 4-district junction chain MIP (up to 700 boundary VTDs, simultaneous multi-seam
  rebalancing with exact forest acyclicity & contiguity).
- `water`: FAQ 4 Tier 2 exact seam 0-pop water-precinct splitter — expands ONLY 0-pop water VTDs
  bordering >= 2 districts whose county FIPS is ALREADY split between those exact districts into
  2020 Census `tabblock20` blocks with exact WGS84 geodesic weights, runs exact Dinic s-t min-cut,
  verifies contiguity, and emits 15-digit block GEOID20 rows ONLY when perimeter strictly drops.
- `all`: Runs `seams` -> `chain` -> `water` sequentially.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing as mp
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import geopandas as gpd
import highspy
import networkx as nx
import numpy as np
from pyproj import Geod
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

from download_state import ensure_state_blocks, ensure_state_core
from ingest import _clean_geom, _iter_polys, _load_dra_geojson_and_graph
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

GEOD = Geod(ellps="WGS84")
COORD_DECIMALS = 7

# Copy-on-write shared state for fork-based parallel HiGHS sub-MIP workers.
_WORKER_GRAPH: GraphV3 | None = None
_WORKER_ASSIGN: list[int] | None = None
_WORKER_L2_VTDS: dict[int, list[int]] | None = None


def _build_l2_all_vtds(g: GraphV3) -> dict[int, list[int]]:
    l2_all: dict[int, list[int]] = defaultdict(list)
    if g.n_l2 > 0:
        for v, s2 in enumerate(g.l2):
            if s2 >= 0:
                l2_all[s2].append(v)
    return dict(l2_all)


def _greedy_disjoint_batches(
    items: list[tuple[int, ...]],
    max_batch: int,
) -> list[list[tuple[int, ...]]]:
    """Packs district tuples into pairwise vertex-disjoint parallel batches."""
    if max_batch <= 1 or len(items) <= 1:
        return [[it] for it in items]
    remaining = list(items)
    batches: list[list[tuple[int, ...]]] = []
    while remaining:
        batch: list[tuple[int, ...]] = []
        used: set[int] = set()
        nxt: list[tuple[int, ...]] = []
        for it in remaining:
            if len(batch) < max_batch and not used.intersection(it):
                batch.append(it)
                used.update(it)
            else:
                nxt.append(it)
        batches.append(batch)
        remaining = nxt
    return batches


def _set_highs_warm_start(h: highspy.Highs, col_values: list[float]) -> None:
    """Passes a complete feasible primal solution as a HiGHS MIP warm start."""
    init_sol = highspy.HighsSolution()
    init_sol.col_value = col_values
    h.setSolution(init_sol)


def _is_fully_feasible(g: GraphV3, assign: list[int]) -> bool:
    """Fast complete feasibility check on `GraphV3` (balance, exempt, contiguity, R3, R4, R5)."""
    if len(assign) != g.n or any(not (0 <= d < g.seats) for d in assign):
        return False

    # Build L1/district incidences and populations.
    d_pop = [0] * g.seats
    l1_to_ds: dict[int, set[int]] = defaultdict(set)
    d_to_l1s: dict[int, set[int]] = defaultdict(set)
    l1_pops = [0] * g.n_l1
    for v, d in enumerate(assign):
        d_pop[d] += g.pop[v]
        c = g.l1[v]
        if c >= 0:
            l1_to_ds[c].add(d)
            d_to_l1s[d].add(c)
            l1_pops[c] += g.pop[v]

    # Exempt whole-county locking (FAQ 7).
    exempt_ds: set[int] = set()
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            ds = l1_to_ds.get(c, set())
            if len(ds) != 1:
                return False
            ed = next(iter(ds))
            if d_to_l1s[ed] != {c}:
                return False
            exempt_ds.add(ed)

    # Population bounds.
    for d in range(g.seats):
        if d not in exempt_ds and not (g.lo_pop <= d_pop[d] <= g.hi_pop):
            return False

    # Rule 3 exact whole seats.
    for c in range(g.n_l1):
        req = req_whole_seats(l1_pops[c], g.total_pop, g.seats)
        if req > 0:
            whole = sum(1 for d in range(g.seats) if d_to_l1s[d] == {c})
            if whole < req:
                return False

    # Rule 4 per-block forest acyclicity.
    if find_bipartite_cycles(l1_to_ds):
        return False

    # Rule 5 per-block MCD forest acyclicity inside split counties.
    if g.n_l2 > 0:
        for c, ds in l1_to_ds.items():
            if len(ds) < 2:
                continue
            l2_ds: dict[int, set[int]] = defaultdict(set)
            for v, d in enumerate(assign):
                if g.l1[v] == c and g.l2[v] >= 0:
                    l2_ds[g.l2[v]].add(d)
            if l2_ds and find_bipartite_cycles(l2_ds):
                return False

    return g.all_contiguous(assign)


def _adjacent_district_pairs(g: GraphV3, assign: list[int]) -> list[tuple[int, int, float]]:
    """Returns `(d1, d2, shared_border_m)` sorted by descending shared border."""
    pair_w: dict[tuple[int, int], float] = defaultdict(float)
    for u, v, w in g.edges:
        du, dv = assign[u], assign[v]
        if du != dv:
            pair_w[(min(du, dv), max(du, dv))] += w
    return sorted(((a, b, w) for (a, b), w in pair_w.items()), key=lambda x: -x[2])


def _solve_2dist_seam_mip(
    g: GraphV3,
    assign: list[int],
    d1: int,
    d2: int,
    max_units: int,
    time_limit: float,
    threads: int,
    l2_all_vtds: dict[int, list[int]] | None = None,
) -> list[int] | None:
    """Optimizes the boundary between districts `(d1, d2)` via exact SCF HiGHS MIP.

    Preserves all locked `pop_exempt_whole_l1` counties, never introduces a new county split
    that would create a Rule 4 cycle, contracts intact MCDs into single super-units, and
    warm-starts HiGHS with the current feasible boundary assignment.
    """
    # Never modify a pop_exempt district (e.g., Cobb GA).
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            ds = {assign[v] for v in range(g.n) if g.l1[v] == c}
            if d1 in ds or d2 in ds:
                return None

    # Determine which counties are already split between (d1, d2).
    l1_to_ds: dict[int, set[int]] = defaultdict(set)
    for v, d in enumerate(assign):
        if g.l1[v] >= 0:
            l1_to_ds[g.l1[v]].add(d)

    split_between = {c for c, ds in l1_to_ds.items() if d1 in ds and d2 in ds}
    if not split_between:
        return None

    cand_vtds = [
        v for v in range(g.n) if assign[v] in (d1, d2) and g.l1[v] in split_between
    ]
    if len(cand_vtds) < 2:
        return None

    # If `cand_vtds` is large (> max_units), take a seam-centered BFS band of up to `max_units`.
    if len(cand_vtds) > max_units:
        seam_seeds = [
            v
            for v in cand_vtds
            if any(assign[nb] in (d1, d2) and assign[nb] != assign[v] for nb, _ in g.adj[v])
        ]
        dist_hop = {v: 0 for v in seam_seeds}
        q = deque(seam_seeds)
        cand_set = set(cand_vtds)
        while q and len(dist_hop) < max_units:
            u = q.popleft()
            for nb, _ in g.adj[u]:
                if nb in cand_set and nb not in dist_hop:
                    dist_hop[nb] = dist_hop[u] + 1
                    q.append(nb)
                    if len(dist_hop) >= max_units:
                        break
        mobile_set = set(dist_hop.keys())
    else:
        mobile_set = set(cand_vtds)

    # Respect Rule 5 MCDs: keep any intact MCD as one atomic super-unit!
    unit_vtds: list[list[int]] = []
    v_to_unit: dict[int, int] = {}
    if g.n_l2 > 0:
        if l2_all_vtds is None:
            l2_all_vtds = _build_l2_all_vtds(g)
        l2_to_ds: dict[int, set[int]] = defaultdict(set)
        for v, d in enumerate(assign):
            if g.l2[v] >= 0:
                l2_to_ds[g.l2[v]].add(d)
        by_intact_l2: dict[int, list[int]] = defaultdict(list)
        for v in sorted(mobile_set):
            s2 = g.l2[v]
            if s2 >= 0 and len(l2_to_ds[s2]) == 1:
                by_intact_l2[s2].append(v)
            else:
                uid = len(unit_vtds)
                unit_vtds.append([v])
                v_to_unit[v] = uid
        for s2, vs in sorted(by_intact_l2.items()):
            all_s2 = l2_all_vtds.get(s2, ())
            if all_s2 and all(assign[u] in (d1, d2) and g.l1[u] in split_between for u in all_s2):
                uid = len(unit_vtds)
                unit_vtds.append(list(all_s2))
                for u in all_s2:
                    mobile_set.add(u)
                    v_to_unit[u] = uid
            else:
                for v in vs:
                    mobile_set.discard(v)
    else:
        for v in sorted(mobile_set):
            uid = len(unit_vtds)
            unit_vtds.append([v])
            v_to_unit[v] = uid

    m = len(unit_vtds)
    if m < 2:
        return None

    # Fixed populations and border weights to fixed d1 / fixed d2.
    fixed_pop_1 = sum(g.pop[v] for v in range(g.n) if assign[v] == d1 and v not in mobile_set)
    fixed_pop_2 = sum(g.pop[v] for v in range(g.n) if assign[v] == d2 and v not in mobile_set)
    u_pop = [sum(g.pop[v] for v in vs) for vs in unit_vtds]
    tot_mobile = sum(u_pop)
    lo1 = max(0, g.lo_pop - fixed_pop_1, tot_mobile - (g.hi_pop - fixed_pop_2))
    hi1 = min(tot_mobile, g.hi_pop - fixed_pop_1, tot_mobile - (g.lo_pop - fixed_pop_2))
    if lo1 > hi1:
        return None

    u_pair_w: dict[tuple[int, int], float] = defaultdict(float)
    ext1 = [0.0] * m
    ext2 = [0.0] * m
    touches_fixed1 = [False] * m
    touches_fixed2 = [False] * m
    for u, v, w in g.edges:
        iu = v_to_unit.get(u, -1)
        iv = v_to_unit.get(v, -1)
        if iu >= 0 and iv >= 0:
            if iu != iv:
                u_pair_w[(min(iu, iv), max(iu, iv))] += w
        elif iu >= 0:
            if assign[v] == d1:
                ext1[iu] += w
                touches_fixed1[iu] = True
            elif assign[v] == d2:
                ext2[iu] += w
                touches_fixed2[iu] = True
        elif iv >= 0:
            if assign[u] == d1:
                ext1[iv] += w
                touches_fixed1[iv] = True
            elif assign[u] == d2:
                ext2[iv] += w
                touches_fixed2[iv] = True

    u_edges = sorted((a, b, w) for (a, b), w in u_pair_w.items())
    n_e = len(u_edges)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 1e-5)

    n_vars = m + n_e
    costs = np.zeros(n_vars, dtype=np.float64)
    for i in range(m):
        costs[i] = ext2[i] - ext1[i]
    for ei, (_, _, w) in enumerate(u_edges):
        costs[m + ei] = w

    h.addCols(
        n_vars,
        costs,
        np.zeros(n_vars, dtype=np.float64),
        np.ones(n_vars, dtype=np.float64),
        0,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    h.changeColsIntegrality(
        m,
        np.arange(m, dtype=np.int32),
        np.full(m, highspy.HighsVarType.kInteger),
    )

    r_lo, r_hi, starts, idxs, vals = [], [], [], [], []
    starts.append(0)
    for i in range(m):
        idxs.append(i)
        vals.append(float(u_pop[i]))
    r_lo.append(float(lo1))
    r_hi.append(float(hi1))

    inf = highspy.kHighsInf
    for ei, (a, b, _) in enumerate(u_edges):
        z = m + ei
        starts.append(len(idxs))
        idxs.extend([z, a, b])
        vals.extend([1.0, -1.0, 1.0])
        r_lo.append(0.0)
        r_hi.append(inf)

        starts.append(len(idxs))
        idxs.extend([z, b, a])
        vals.extend([1.0, -1.0, 1.0])
        r_lo.append(0.0)
        r_hi.append(inf)

    h.addRows(
        len(r_lo),
        np.array(r_lo, dtype=np.float64),
        np.array(r_hi, dtype=np.float64),
        len(idxs),
        np.array(starts, dtype=np.int32),
        np.array(idxs, dtype=np.int32),
        np.array(vals, dtype=np.float64),
    )

    # Complete feasible warm-start vector `(x_0..x_{m-1}, z_0..z_{n_e-1})`.
    cur_x = [1.0 if assign[unit_vtds[i][0]] == d1 else 0.0 for i in range(m)]
    cur_z = [1.0 if cur_x[a] != cur_x[b] else 0.0 for a, b, _ in u_edges]
    warm_vals = cur_x + cur_z
    cur_cut = g.cut_length(assign)

    u_adj: list[list[int]] = [[] for _ in range(m)]
    for a, b, _ in u_edges:
        u_adj[a].append(b)
        u_adj[b].append(a)

    t0 = time.perf_counter()
    for _ in range(25):
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0.5:
            break
        h.setOptionValue("time_limit", rem)
        _set_highs_warm_start(h, warm_vals)
        h.run()
        sol = h.getSolution()
        if not sol.col_value:
            break
        x_bin = [1 if sol.col_value[i] > 0.5 else 0 for i in range(m)]
        cand = list(assign)
        for i, val in enumerate(x_bin):
            nd = d1 if val == 1 else d2
            for v in unit_vtds[i]:
                cand[v] = nd

        new_cut = g.cut_length(cand)
        if new_cut + 1e-3 >= cur_cut:
            return None

        if _is_fully_feasible(g, cand):
            return cand

        added_sep = False
        for side_val, touches_fixed in ((1, touches_fixed1), (0, touches_fixed2)):
            s_nodes = [i for i in range(m) if x_bin[i] == side_val]
            if not s_nodes:
                continue
            s_set = set(s_nodes)
            vis: set[int] = set()
            comps: list[list[int]] = []
            for s in s_nodes:
                if s in vis:
                    continue
                comp = []
                q = deque([s])
                vis.add(s)
                while q:
                    u = q.popleft()
                    comp.append(u)
                    for nb in u_adj[u]:
                        if nb in s_set and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                comps.append(comp)
            has_fixed = (fixed_pop_1 > 0) if side_val == 1 else (fixed_pop_2 > 0)
            bad_comps = [c for c in comps if has_fixed and not any(touches_fixed[u] for u in c)]
            if not bad_comps and len(comps) > 1:
                comps.sort(key=len)
                bad_comps = comps[:-1]
            for comp in bad_comps:
                c_set = set(comp)
                nbs = sorted({nb for u in comp for nb in u_adj[u] if nb not in c_set})
                if not nbs:
                    continue
                c_idx = np.array(comp + nbs, dtype=np.int32)
                if side_val == 1:
                    c_val = np.array([1.0] * len(comp) + [-1.0] * len(nbs), dtype=np.float64)
                    h.addRow(-inf, float(len(comp) - 1), len(c_idx), c_idx, c_val)
                else:
                    c_val = np.array([-1.0] * len(comp) + [1.0] * len(nbs), dtype=np.float64)
                    h.addRow(-inf, float(len(nbs) - 1), len(c_idx), c_idx, c_val)
                added_sep = True

        if not added_sep:
            c_idx = np.arange(m, dtype=np.int32)
            c_val = np.array([1.0 if b == 1 else -1.0 for b in x_bin], dtype=np.float64)
            rhs = float(sum(x_bin) - 1)
            h.addRow(-inf, rhs, m, c_idx, c_val)

    return None


def _seam_worker_task(args: tuple[int, int, int, float, int]) -> tuple[int, int, list[tuple[int, int]] | None]:
    d1, d2, max_units, per_pair_time, sub_threads = args
    assert _WORKER_GRAPH is not None and _WORKER_ASSIGN is not None
    cand = _solve_2dist_seam_mip(
        _WORKER_GRAPH,
        _WORKER_ASSIGN,
        d1,
        d2,
        max_units,
        per_pair_time,
        sub_threads,
        l2_all_vtds=_WORKER_L2_VTDS,
    )
    if cand is None:
        return d1, d2, None
    delta = [(v, cand[v]) for v in range(_WORKER_GRAPH.n) if cand[v] != _WORKER_ASSIGN[v]]
    return d1, d2, delta if delta else None


def polish_seams(
    g: GraphV3,
    assign: list[int],
    max_units: int = 2800,
    per_pair_time: float = 15.0,
    threads: int = 8,
    max_rounds: int = 4,
    workers: int | None = None,
) -> list[int]:
    """Iteratively polishes adjacent district pairs via parallel disjoint-batch seam MIP."""
    global _WORKER_GRAPH, _WORKER_ASSIGN, _WORKER_L2_VTDS
    cur = list(assign)
    l2_all_vtds = _build_l2_all_vtds(g)
    n_workers = max(1, workers if workers is not None else min(threads, 8))
    dirty: set[int] = set(range(g.seats))

    for rnd in range(1, max_rounds + 1):
        pairs = _adjacent_district_pairs(g, cur)
        d_nbs: dict[int, set[int]] = defaultdict(set)
        for d1, d2, _ in pairs:
            d_nbs[d1].add(d2)
            d_nbs[d2].add(d1)
        active = [(d1, d2) for d1, d2, _ in pairs if d1 in dirty or d2 in dirty]
        if not active:
            break

        next_dirty: set[int] = set()
        batches = _greedy_disjoint_batches(active, n_workers)
        for batch in batches:
            if len(batch) == 1 or n_workers == 1:
                results = []
                for d1, d2 in batch:
                    cand = _solve_2dist_seam_mip(
                        g, cur, d1, d2, max_units, per_pair_time, threads, l2_all_vtds=l2_all_vtds
                    )
                    delta = [(v, cand[v]) for v in range(g.n) if cand[v] != cur[v]] if cand else None
                    results.append((d1, d2, delta))
            else:
                sub_threads = max(1, threads // len(batch))
                _WORKER_GRAPH = g
                _WORKER_ASSIGN = cur
                _WORKER_L2_VTDS = l2_all_vtds
                ctx = mp.get_context("fork")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=len(batch), mp_context=ctx
                ) as ex:
                    tasks = [(d1, d2, max_units, per_pair_time, sub_threads) for d1, d2 in batch]
                    results = list(ex.map(_seam_worker_task, tasks))

            # Merge improvements sequentially with exact full-state feasibility + perimeter guard.
            for d1, d2, delta in results:
                if not delta:
                    continue
                trial = list(cur)
                for v, nd in delta:
                    trial[v] = nd
                old_mi = g.total_perimeter_miles(cur)
                new_mi = g.total_perimeter_miles(trial)
                if new_mi + 1e-5 < old_mi and _is_fully_feasible(g, trial):
                    print(
                        f"  [seam r{rnd}] ({d1+1},{d2+1}): {old_mi:.4f} -> {new_mi:.4f} mi "
                        f"(saved {old_mi - new_mi:.4f} mi)",
                        flush=True,
                    )
                    cur = trial
                    next_dirty.add(d1)
                    next_dirty.add(d2)
                    next_dirty.update(d_nbs[d1])
                    next_dirty.update(d_nbs[d2])

        if not next_dirty:
            break
        dirty = next_dirty
    return cur


def _solve_3dist_chain_mip(
    g: GraphV3,
    assign: list[int],
    d_a: int,
    d_b: int,
    d_c: int,
    max_units: int,
    time_limit: float,
    threads: int,
    l2_all_vtds: dict[int, list[int]] | None = None,
) -> list[int] | None:
    """Optimizes a 3-district junction chain via warm-started 3-color HiGHS MIP.

    Contracts intact MCDs inside split counties into atomic super-units (matching
    `_solve_2dist_seam_mip`), applies exact separator cutset cuts for disconnected
    components on all 3 districts, and enforces full Dec 15 FAQ feasibility.
    """
    dlist = [d_a, d_b, d_c]
    dset = set(dlist)

    l1_to_ds: dict[int, set[int]] = defaultdict(set)
    for v, d in enumerate(assign):
        if g.l1[v] >= 0:
            l1_to_ds[g.l1[v]].add(d)
    split_in = {c for c, ds in l1_to_ds.items() if len(ds & dset) >= 2}
    if not split_in:
        return None

    seeds = [
        v
        for v in range(g.n)
        if assign[v] in dset
        and g.l1[v] in split_in
        and any(assign[nb] in dset and assign[nb] != assign[v] for nb, _ in g.adj[v])
    ]
    if not seeds:
        return None

    # Allow a slightly wider VTD BFS budget when MCD contraction will shrink unit count.
    bfs_cap = max_units * 3 if g.n_l2 > 0 else max_units
    band = set(seeds)
    q = deque(seeds)
    while q and len(band) < bfs_cap:
        u = q.popleft()
        for nb, _ in g.adj[u]:
            if nb not in band and assign[nb] in dset and g.l1[nb] in split_in:
                band.add(nb)
                q.append(nb)
                if len(band) >= bfs_cap:
                    break

    # Contract intact MCDs into single atomic super-units instead of freezing them!
    mobile_set = set(band)
    unit_vtds: list[list[int]] = []
    v_to_unit: dict[int, int] = {}
    if g.n_l2 > 0:
        if l2_all_vtds is None:
            l2_all_vtds = _build_l2_all_vtds(g)
        l2_to_ds: dict[int, set[int]] = defaultdict(set)
        for v, d in enumerate(assign):
            if g.l2[v] >= 0:
                l2_to_ds[g.l2[v]].add(d)
        by_intact_l2: dict[int, list[int]] = defaultdict(list)
        for v in sorted(mobile_set):
            s2 = g.l2[v]
            if s2 >= 0 and len(l2_to_ds[s2]) == 1:
                by_intact_l2[s2].append(v)
            else:
                uid = len(unit_vtds)
                unit_vtds.append([v])
                v_to_unit[v] = uid
        for s2, vs in sorted(by_intact_l2.items()):
            all_s2 = l2_all_vtds.get(s2, ())
            if all_s2 and all(assign[u] in dset and g.l1[u] in split_in for u in all_s2):
                uid = len(unit_vtds)
                unit_vtds.append(list(all_s2))
                for u in all_s2:
                    mobile_set.add(u)
                    v_to_unit[u] = uid
            else:
                for v in vs:
                    mobile_set.discard(v)
    else:
        for v in sorted(mobile_set):
            uid = len(unit_vtds)
            unit_vtds.append([v])
            v_to_unit[v] = uid

    m = len(unit_vtds)
    if m < 3 or m > max_units:
        return None

    fixed_pop = [sum(g.pop[v] for v in range(g.n) if assign[v] == d and v not in mobile_set) for d in dlist]
    u_pop = [sum(g.pop[v] for v in vs) for vs in unit_vtds]

    u_pair_w: dict[tuple[int, int], float] = defaultdict(float)
    ext_w = [[0.0, 0.0, 0.0] for _ in range(m)]
    touches_fixed = [[False] * m for _ in range(3)]
    for u, v, w in g.edges:
        iu = v_to_unit.get(u, -1)
        iv = v_to_unit.get(v, -1)
        if iu >= 0 and iv >= 0:
            if iu != iv:
                u_pair_w[(min(iu, iv), max(iu, iv))] += w
        elif iu >= 0:
            dv = assign[v]
            for k, dk in enumerate(dlist):
                if dv == dk:
                    touches_fixed[k][iu] = True
                else:
                    ext_w[iu][k] += w
        elif iv >= 0:
            du = assign[u]
            for k, dk in enumerate(dlist):
                if du == dk:
                    touches_fixed[k][iv] = True
                else:
                    ext_w[iv][k] += w

    in_edges = sorted((a, b, w) for (a, b), w in u_pair_w.items())
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 1e-5)

    n_x = 3 * m
    n_y = 3 * len(in_edges)
    n_vars = n_x + n_y
    costs = np.zeros(n_vars, dtype=np.float64)
    for i in range(m):
        for k in range(3):
            costs[3 * i + k] = ext_w[i][k]
    for ei, (_, _, w) in enumerate(in_edges):
        for k in range(3):
            costs[n_x + 3 * ei + k] = w

    h.addCols(
        n_vars,
        costs,
        np.zeros(n_vars, dtype=np.float64),
        np.ones(n_vars, dtype=np.float64),
        0,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    h.changeColsIntegrality(
        n_x,
        np.arange(n_x, dtype=np.int32),
        np.full(n_x, highspy.HighsVarType.kInteger),
    )

    r_lo, r_hi, starts, idxs, vals = [], [], [], [], []
    inf = highspy.kHighsInf
    for i in range(m):
        starts.append(len(idxs))
        idxs.extend([3 * i, 3 * i + 1, 3 * i + 2])
        vals.extend([1.0, 1.0, 1.0])
        r_lo.append(1.0)
        r_hi.append(1.0)
    for k in range(3):
        starts.append(len(idxs))
        for i in range(m):
            idxs.append(3 * i + k)
            vals.append(float(u_pop[i]))
        r_lo.append(float(max(0, g.lo_pop - fixed_pop[k])))
        r_hi.append(float(max(0, g.hi_pop - fixed_pop[k])))
    for ei, (a, b, _) in enumerate(in_edges):
        for k in range(3):
            y = n_x + 3 * ei + k
            starts.append(len(idxs))
            idxs.extend([y, 3 * a + k, 3 * b + k])
            vals.extend([1.0, -1.0, 1.0])
            r_lo.append(0.0)
            r_hi.append(inf)

    h.addRows(
        len(r_lo),
        np.array(r_lo, dtype=np.float64),
        np.array(r_hi, dtype=np.float64),
        len(idxs),
        np.array(starts, dtype=np.int32),
        np.array(idxs, dtype=np.int32),
        np.array(vals, dtype=np.float64),
    )

    # Exact feasible warm-start for `(x_{i,k}, y_{e,k})`.
    d_to_k = {dk: k for k, dk in enumerate(dlist)}
    cur_k = [d_to_k[assign[unit_vtds[i][0]]] for i in range(m)]
    warm_vals = [0.0] * n_vars
    for i, ck in enumerate(cur_k):
        warm_vals[3 * i + ck] = 1.0
    for ei, (a, b, _) in enumerate(in_edges):
        if cur_k[a] != cur_k[b]:
            warm_vals[n_x + 3 * ei + cur_k[a]] = 1.0

    u_adj: list[list[int]] = [[] for _ in range(m)]
    for a, b, _ in in_edges:
        u_adj[a].append(b)
        u_adj[b].append(a)

    cur_cut = g.cut_length(assign)
    t0 = time.perf_counter()
    for _ in range(18):
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0.5:
            break
        h.setOptionValue("time_limit", rem)
        _set_highs_warm_start(h, warm_vals)
        h.run()
        sol = h.getSolution()
        if not sol.col_value:
            break
        cand = list(assign)
        chosen_k = [0] * m
        chosen_idx = []
        for i, vs in enumerate(unit_vtds):
            best_k = max(range(3), key=lambda k: sol.col_value[3 * i + k])
            chosen_k[i] = best_k
            nd = dlist[best_k]
            for v in vs:
                cand[v] = nd
            chosen_idx.append(3 * i + best_k)
        new_cut = g.cut_length(cand)
        if new_cut + 1e-3 >= cur_cut:
            return None
        if _is_fully_feasible(g, cand):
            return cand

        # Separate disconnected components on each of the 3 colors via minimal cutset cuts!
        added_sep = False
        for k in range(3):
            s_nodes = [i for i in range(m) if chosen_k[i] == k]
            if not s_nodes:
                continue
            s_set = set(s_nodes)
            vis: set[int] = set()
            comps: list[list[int]] = []
            for s in s_nodes:
                if s in vis:
                    continue
                comp = []
                qq = deque([s])
                vis.add(s)
                while qq:
                    u = qq.popleft()
                    comp.append(u)
                    for nb in u_adj[u]:
                        if nb in s_set and nb not in vis:
                            vis.add(nb)
                            qq.append(nb)
                comps.append(comp)
            has_fixed = fixed_pop[k] > 0
            bad_comps = [c for c in comps if has_fixed and not any(touches_fixed[k][u] for u in c)]
            if not bad_comps and len(comps) > 1:
                comps.sort(key=len)
                bad_comps = comps[:-1]
            for comp in bad_comps:
                c_set = set(comp)
                nbs = sorted({nb for u in comp for nb in u_adj[u] if nb not in c_set})
                if not nbs:
                    continue
                c_idx = np.array([3 * u + k for u in comp] + [3 * v + k for v in nbs], dtype=np.int32)
                c_val = np.array([1.0] * len(comp) + [-1.0] * len(nbs), dtype=np.float64)
                h.addRow(-inf, float(len(comp) - 1), len(c_idx), c_idx, c_val)
                added_sep = True

        if not added_sep:
            c_idx = np.array(chosen_idx, dtype=np.int32)
            c_val = np.ones(len(chosen_idx), dtype=np.float64)
            h.addRow(-inf, float(len(chosen_idx) - 1), len(chosen_idx), c_idx, c_val)

    return None


def _chain_worker_task(
    args: tuple[int, int, int, int, float, int],
) -> tuple[int, int, int, list[tuple[int, int]] | None]:
    d_a, d_b, d_c, max_units, per_chain_time, sub_threads = args
    assert _WORKER_GRAPH is not None and _WORKER_ASSIGN is not None
    cand = _solve_3dist_chain_mip(
        _WORKER_GRAPH,
        _WORKER_ASSIGN,
        d_a,
        d_b,
        d_c,
        max_units,
        per_chain_time,
        sub_threads,
        l2_all_vtds=_WORKER_L2_VTDS,
    )
    if cand is None:
        return d_a, d_b, d_c, None
    delta = [(v, cand[v]) for v in range(_WORKER_GRAPH.n) if cand[v] != _WORKER_ASSIGN[v]]
    return d_a, d_b, d_c, delta if delta else None


def polish_chains(
    g: GraphV3,
    assign: list[int],
    max_vtds: int = 700,
    per_chain_time: float = 20.0,
    threads: int = 8,
    max_rounds: int = 2,
    max_triples: int = 60,
    total_time_limit: float = 180.0,
    workers: int | None = None,
) -> list[int]:
    """Optimizes 3-district junction chains via parallel disjoint-batch 3-color MIP."""
    global _WORKER_GRAPH, _WORKER_ASSIGN, _WORKER_L2_VTDS
    if g.seats < 3:
        return assign
    cur = list(assign)
    l2_all_vtds = _build_l2_all_vtds(g)
    n_workers = max(1, workers if workers is not None else min(threads, 8))

    exempt_ds: set[int] = set()
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            exempt_ds.update(cur[v] for v in range(g.n) if g.l1[v] == c)

    dirty: set[int] = set(range(g.seats)) - exempt_ds
    t_start = time.perf_counter()

    for rnd in range(1, max_rounds + 1):
        if time.perf_counter() - t_start >= total_time_limit:
            break
        pair_w: dict[tuple[int, int], float] = {}
        d_adj: dict[int, set[int]] = defaultdict(set)
        for d1, d2, w in _adjacent_district_pairs(g, cur):
            if d1 not in exempt_ds and d2 not in exempt_ds:
                d_adj[d1].add(d2)
                d_adj[d2].add(d1)
                pair_w[(d1, d2)] = w

        triples: list[tuple[float, tuple[int, int, int]]] = []
        seen_t: set[tuple[int, int, int]] = set()
        for d_mid in sorted(d_adj):
            nbs = sorted(d_adj[d_mid])
            for i in range(len(nbs)):
                for j in range(i + 1, len(nbs)):
                    t = tuple(sorted((d_mid, nbs[i], nbs[j])))
                    if t in seen_t:
                        continue
                    seen_t.add(t)
                    if not (dirty.intersection(t)):
                        continue
                    w_sum = (
                        pair_w.get((t[0], t[1]), 0.0)
                        + pair_w.get((t[1], t[2]), 0.0)
                        + pair_w.get((t[0], t[2]), 0.0)
                    )
                    triples.append((w_sum, t))

        triples.sort(key=lambda x: (-x[0], x[1]))
        active = [t for _, t in triples[:max_triples]]
        if not active:
            break

        next_dirty: set[int] = set()
        for batch in _greedy_disjoint_batches(active, n_workers):
            rem_total = total_time_limit - (time.perf_counter() - t_start)
            if rem_total <= 1.0:
                break
            step_t = min(per_chain_time, rem_total)
            if len(batch) == 1 or n_workers == 1:
                results = []
                for d_a, d_b, d_c in batch:
                    cand = _solve_3dist_chain_mip(
                        g, cur, d_a, d_b, d_c, max_vtds, step_t, threads, l2_all_vtds=l2_all_vtds
                    )
                    delta = [(v, cand[v]) for v in range(g.n) if cand[v] != cur[v]] if cand else None
                    results.append((d_a, d_b, d_c, delta))
            else:
                sub_threads = max(1, threads // len(batch))
                _WORKER_GRAPH = g
                _WORKER_ASSIGN = cur
                _WORKER_L2_VTDS = l2_all_vtds
                ctx = mp.get_context("fork")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=len(batch), mp_context=ctx
                ) as ex:
                    tasks = [(a, b, c, max_vtds, step_t, sub_threads) for a, b, c in batch]
                    results = list(ex.map(_chain_worker_task, tasks))

            for d_a, d_b, d_c, delta in results:
                if not delta:
                    continue
                trial = list(cur)
                for v, nd in delta:
                    trial[v] = nd
                old_mi = g.total_perimeter_miles(cur)
                new_mi = g.total_perimeter_miles(trial)
                if new_mi + 1e-5 < old_mi and _is_fully_feasible(g, trial):
                    print(
                        f"  [chain r{rnd}] ({d_a+1},{d_b+1},{d_c+1}): {old_mi:.4f} -> {new_mi:.4f} mi "
                        f"(saved {old_mi - new_mi:.4f} mi)",
                        flush=True,
                    )
                    cur = trial
                    for dk in (d_a, d_b, d_c):
                        next_dirty.add(dk)
                        next_dirty.update(d_adj[dk])

        if not next_dirty:
            break
        dirty = next_dirty - exempt_ds
    return cur


def _district_components_excluding(
    g: GraphV3,
    assign: list[int],
    d: int,
    excluded: set[int],
) -> tuple[dict[int, int], int]:
    """Maps every VTD in district `d` outside `excluded` to its connected component ID."""
    vtd_comp: dict[int, int] = {}
    cid = 0
    for v in range(g.n):
        if assign[v] != d or v in excluded or v in vtd_comp:
            continue
        q = deque([v])
        vtd_comp[v] = cid
        while q:
            u = q.popleft()
            for nb, _ in g.adj[u]:
                if assign[nb] == d and nb not in excluded and nb not in vtd_comp:
                    vtd_comp[nb] = cid
                    q.append(nb)
        cid += 1
    return vtd_comp, cid


def polish_water_blocks_dinic(
    st: str,
    g: GraphV3,
    assign: list[int],
    data_dir: Path = DATA_DIR,
) -> tuple[list[int], dict[str, list[tuple[str, int]]], float]:
    """FAQ 4 Tier 2: exact Dinic s-t min-cut on 0-pop seam water components expanded to blocks.

    Clusters connected 0-pop water VTDs sharing the same L1 county (`c >= 0` or offshore `-1`)
    so multi-VTD bays and lake channels are cut jointly. Strictly enforces:
    - Rule 4: if `c >= 0`, county `c` is ALREADY split across `{d1, d2}` (and not `pop_exempt`),
    - Rule 5: if `g.n_l2 > 0`, any MCD inside the water component is ALREADY split across `{d1, d2}`,
    - Contiguity: preserves exact district contiguity even when a water chain bridges disconnected
      land components of `d1` or `d2`.

    Returns `(updated_assign, water_block_rows_by_vtd, total_saved_miles)`.
    """
    st = st.upper()
    cur_assign = list(assign)
    l1_to_ds: dict[int, set[int]] = defaultdict(set)
    l2_to_ds: dict[int, set[int]] = defaultdict(set)
    for v, d in enumerate(cur_assign):
        if g.l1[v] >= 0:
            l1_to_ds[g.l1[v]].add(d)
        if g.n_l2 > 0 and g.l2[v] >= 0:
            l2_to_ds[g.l2[v]].add(d)

    # Identify eligible 0-pop water VTDs and group into connected same-L1 components.
    eligible: set[int] = set()
    for v in range(g.n):
        if not g.is_water[v] or g.pop[v] != 0:
            continue
        gid = g.geoids[v]
        if "#" in gid or gid.startswith("VA_ENCLAVE_"):
            continue
        c = g.l1[v]
        if c >= 0 and g.pop_exempt_whole_l1[c]:
            continue
        eligible.add(v)

    vis_w: set[int] = set()
    seam_comps: list[tuple[list[int], int, int]] = []
    for v in sorted(eligible):
        if v in vis_w:
            continue
        c = g.l1[v]
        comp = []
        q = deque([v])
        vis_w.add(v)
        while q:
            u = q.popleft()
            comp.append(u)
            for nb, _ in g.adj[u]:
                if nb in eligible and nb not in vis_w and g.l1[nb] == c:
                    vis_w.add(nb)
                    q.append(nb)
        comp_set = set(comp)
        nb_ds = sorted({cur_assign[nb] for u in comp for nb, _ in g.adj[u] if nb not in comp_set})
        if len(nb_ds) != 2:
            continue
        d1, d2 = nb_ds[0], nb_ds[1]
        if c >= 0 and not ({d1, d2}.issubset(l1_to_ds[c])):
            continue
        if g.n_l2 > 0 and any(
            g.l2[u] >= 0 and not ({d1, d2}.issubset(l2_to_ds[g.l2[u]])) for u in comp
        ):
            continue
        seam_comps.append((comp, d1, d2))

    if not seam_comps:
        return cur_assign, {}, 0.0

    core_paths = ensure_state_core(st, data_dir)
    block_paths = ensure_state_blocks(st, data_dir)
    feats, _ = _load_dra_geojson_and_graph(core_paths["geojson_zip"])
    vtd_geom_map = {str(f["properties"]["id"]).strip(): _clean_geom(f["geometry"]) for f in feats}

    cand_geoms = [
        vtd_geom_map[g.geoids[u]]
        for comp, _, _ in seam_comps
        for u in comp
        if g.geoids[u] in vtd_geom_map
    ]
    if not cand_geoms:
        return cur_assign, {}, 0.0
    bbox = unary_union(cand_geoms).bounds
    tb_gdf = gpd.read_file(f"zip://{block_paths['tabblock_zip']}", bbox=bbox)
    blk_ids = [str(x).strip() for x in tb_gdf["GEOID20"]]
    blk_geoms = list(tb_gdf.geometry)
    blk_tree = STRtree(blk_geoms)

    water_rows: dict[str, list[tuple[str, int]]] = {}
    total_saved_m = 0.0

    for comp, d1, d2 in seam_comps:
        comp_set = set(comp)
        # Extract all 2020 Census blocks inside every water VTD of `comp`.
        sub_blks: list[tuple[str, Any, int]] = []  # (blk_id, geom, parent_vtd_idx)
        seen_blk: set[str] = set()
        missing_vtd = False
        for v in comp:
            gid = g.geoids[v]
            wgeom = vtd_geom_map.get(gid)
            if wgeom is None or wgeom.is_empty:
                missing_vtd = True
                break
            v_cnt = 0
            for bj_raw in blk_tree.query(wgeom, predicate="intersects"):
                bj = int(bj_raw)
                bid = blk_ids[bj]
                if bid in seen_blk:
                    continue
                bg = blk_geoms[bj]
                if bg is not None and not bg.is_empty and wgeom.covers(bg.representative_point()):
                    seen_blk.add(bid)
                    sub_blks.append((bid, bg, v))
                    v_cnt += 1
            if v_cnt == 0:
                missing_vtd = True
                break
        if missing_vtd or len(sub_blks) < 2:
            continue

        # External neighbor VTDs bordering `comp` on d1 vs d2 (tagged by exact neighbor VTD index!).
        ext_nbs = sorted({nb for u in comp for nb, _ in g.adj[u] if nb not in comp_set})
        half: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
        for bi, (_, bg, _) in enumerate(sub_blks):
            for poly in _iter_polys(bg):
                op = orient(poly, sign=1.0)
                for ring in (op.exterior, *op.interiors):
                    coords = [
                        (round(float(x), COORD_DECIMALS), round(float(y), COORD_DECIMALS))
                        for x, y in ring.coords
                    ]
                    for a, b in zip(coords, coords[1:]):
                        if a != b:
                            half[(a, b)] = bi
        for nb in ext_nbs:
            ng = vtd_geom_map.get(g.geoids[nb])
            if ng is None or ng.is_empty:
                continue
            nb_tag = -(nb + 1)
            for poly in _iter_polys(ng):
                op = orient(poly, sign=1.0)
                for ring in (op.exterior, *op.interiors):
                    coords = [
                        (round(float(x), COORD_DECIMALS), round(float(y), COORD_DECIMALS))
                        for x, y in ring.coords
                    ]
                    for a, b in zip(coords, coords[1:]):
                        if a != b and (b, a) in half and half[(b, a)] >= 0:
                            half[(a, b)] = nb_tag

        fg = nx.Graph()
        nb_cnt = len(sub_blks)
        src, snk = nb_cnt, nb_cnt + 1
        fg.add_nodes_from(range(nb_cnt + 2))
        blk_ext_nbs: list[set[int]] = [set() for _ in range(nb_cnt)]
        seen_e: set[tuple[tuple[float, float], tuple[float, float]]] = set()
        for (a, b), u_id in half.items():
            if u_id < 0 or (a, b) in seen_e:
                continue
            v_id = half.get((b, a))
            if v_id is None:
                continue
            seen_e.add((b, a))
            _, _, dist_m = GEOD.inv(a[0], a[1], b[0], b[1])
            w_m = float(dist_m) if np.isfinite(dist_m) else 0.0
            if w_m <= 0.0:
                continue
            if v_id < 0:
                ext_v = -v_id - 1
                blk_ext_nbs[u_id].add(ext_v)
                target = src if cur_assign[ext_v] == d1 else snk
            else:
                target = v_id
            if target != u_id:
                prev = fg[u_id][target]["capacity"] if fg.has_edge(u_id, target) else 0.0
                fg.add_edge(u_id, target, capacity=prev + w_m)

        # Compute exact current VTD-level cut of `comp` inside the block flow graph!
        cur_part_s = {src} | {bi for bi, (_, _, pv) in enumerate(sub_blks) if cur_assign[pv] == d1}
        cur_comp_cut = 0.0
        for u, v_node, edata in fg.edges(data=True):
            if (u in cur_part_s) != (v_node in cur_part_s):
                cur_comp_cut += float(edata["capacity"])

        cut_val, (part_s, part_t) = nx.minimum_cut(fg, src, snk, capacity="capacity")
        if cut_val + 1.0 >= cur_comp_cut:
            continue

        s_blks = [bi for bi in part_s if bi < nb_cnt]
        t_blks = [bi for bi in part_t if bi < nb_cnt]

        # Strict water-bridge contiguity check on BOTH d1 and d2!
        def _side_keeps_district_connected(d: int, side_blks: list[int]) -> bool:
            vtd_comp, n_dcomps = _district_components_excluding(g, cur_assign, d, comp_set)
            if n_dcomps == 0:
                return len(side_blks) == 0
            cg = nx.Graph()
            for ci in range(n_dcomps):
                cg.add_node(("comp", ci))
            side_set = set(side_blks)
            for bi in side_blks:
                cg.add_node(("blk", bi))
                for nb_b in fg.neighbors(bi):
                    if nb_b in side_set:
                        cg.add_edge(("blk", bi), ("blk", nb_b))
                for ext_v in blk_ext_nbs[bi]:
                    if cur_assign[ext_v] == d and ext_v in vtd_comp:
                        cg.add_edge(("blk", bi), ("comp", vtd_comp[ext_v]))
            return nx.is_connected(cg)

        if not (_side_keeps_district_connected(d1, s_blks) and _side_keeps_district_connected(d2, t_blks)):
            continue

        # Partition results back per water VTD: emit block rows ONLY for VTDs that actually split!
        by_vtd: dict[int, list[tuple[str, int]]] = defaultdict(list)
        for bi in s_blks:
            by_vtd[sub_blks[bi][2]].append((sub_blks[bi][0], d1 + 1))
        for bi in t_blks:
            by_vtd[sub_blks[bi][2]].append((sub_blks[bi][0], d2 + 1))

        new_split_rows: dict[str, list[tuple[str, int]]] = {}
        trial_assign = list(cur_assign)
        for v in comp:
            rows_v = by_vtd[v]
            ds_v = {d1_idx for _, d1_idx in rows_v}
            if len(ds_v) == 1:
                trial_assign[v] = next(iter(ds_v)) - 1
            else:
                new_split_rows[g.geoids[v]] = rows_v

        if not new_split_rows and not _is_fully_feasible(g, trial_assign):
            continue

        cur_assign = trial_assign
        water_rows.update(new_split_rows)
        saved_cut_m = cur_comp_cut - cut_val
        total_saved_m += 2.0 * saved_cut_m
        gids_str = "+".join(g.geoids[v] for v in comp[:3]) + ("..." if len(comp) > 3 else "")
        print(
            f"  [water-dinic] {st} {gids_str} ({len(comp)} VTDs / {len(sub_blks)} blocks, "
            f"d{d1+1}/d{d2+1}): saved {2.0 * saved_cut_m / METERS_PER_MILE:.4f} mi "
            f"(split_vtds={len(new_split_rows)})",
            flush=True,
        )

    return cur_assign, water_rows, total_saved_m / METERS_PER_MILE


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified seam/chain MIP + FAQ 4 water-block Dinic polisher.")
    parser.add_argument("state", help="State abbreviation")
    parser.add_argument("--in", dest="in_csv", type=Path, required=True, help="Input DRA CSV")
    parser.add_argument("--out", dest="out_csv", type=Path, required=True, help="Output DRA CSV")
    parser.add_argument(
        "--mode",
        choices=("seams", "chain", "water", "all"),
        default="all",
        help="Polishing mode",
    )
    parser.add_argument("--max-seam-units", type=int, default=2800)
    parser.add_argument("--max-chain-vtds", type=int, default=700)
    parser.add_argument("--per-step-time", type=float, default=15.0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    st = args.state.upper()
    g = load_graph_v3(st, args.data_dir)
    assign = load_csv_assignment(g, args.in_csv)
    start_mi = g.total_perimeter_miles(assign)
    print(f"[polish_mip] {st} start={start_mi:.4f} mi (mode={args.mode})", flush=True)

    if args.mode in ("seams", "all"):
        assign = polish_seams(
            g, assign, max_units=args.max_seam_units, per_pair_time=args.per_step_time, threads=args.threads
        )
    if args.mode in ("chain", "all"):
        assign = polish_chains(
            g, assign, max_vtds=args.max_chain_vtds, per_chain_time=args.per_step_time, threads=args.threads
        )

    water_rows: dict[str, list[tuple[str, int]]] = {}
    water_saved_mi = 0.0
    pre_water_mi = g.total_perimeter_miles(assign)
    if args.mode in ("water", "all"):
        assign, water_rows, water_saved_mi = polish_water_blocks_dinic(st, g, assign, args.data_dir)

    end_mi = pre_water_mi - water_saved_mi
    export_dra_csv(g, assign, args.out_csv, extra_water_block_rows=water_rows)
    print(
        f"[polish_mip] {st} done: {start_mi:.4f} -> {end_mi:.4f} mi "
        f"(total saved {start_mi - end_mi:.4f} mi, water_splits={len(water_rows)}) -> {args.out_csv}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
