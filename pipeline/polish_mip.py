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
import csv
import sys
import time
import zipfile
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
    TOWN_L1_STATES,
    GraphV3,
    export_dra_csv,
    find_bipartite_cycles,
    load_csv_assignment,
    load_graph_v3,
    req_whole_seats,
)

GEOD = Geod(ellps="WGS84")
COORD_DECIMALS = 7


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
) -> list[int] | None:
    """Optimizes the boundary between districts `(d1, d2)` via exact SCF HiGHS MIP.

    Preserves all locked `pop_exempt_whole_l1` counties, never introduces a new county split
    that would create a Rule 4 cycle, and enforces exact Rule 5 MCD acyclicity.
    """
    # Never modify a pop_exempt district (e.g., Cobb GA).
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            ds = {assign[v] for v in range(g.n) if g.l1[v] == c}
            if d1 in ds or d2 in ds:
                return None

    # Determine which counties are allowed to be split between (d1, d2) without creating a Rule 4 cycle!
    l1_to_ds: dict[int, set[int]] = defaultdict(set)
    for v, d in enumerate(assign):
        if g.l1[v] >= 0:
            l1_to_ds[g.l1[v]].add(d)

    # Counties ALREADY split between d1 and d2 may freely re-split their boundary VTDs.
    # Unsplit counties shared on the (d1, d2) border can only open a split if d1 and d2 are in
    # DIFFERENT whole-county blocks!
    split_between = {c for c, ds in l1_to_ds.items() if d1 in ds and d2 in ds}
    if not split_between:
        return None

    # Build mobile VTDs inside `split_between` belonging to {d1, d2} (plus optional 2-hop seam band
    # if total VTDs exceed `max_units`).
    cand_vtds = [
        v for v in range(g.n) if assign[v] in (d1, d2) and g.l1[v] in split_between
    ]
    if len(cand_vtds) < 2:
        return None

    # If `cand_vtds` is large (> max_units), contract deep interior VTDs far from the (d1, d2) seam.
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

    # Respect Rule 5 MCDs: keep any intact MCD (not currently split between d1, d2) as one atomic supernode!
    unit_vtds: list[list[int]] = []
    v_to_unit: dict[int, int] = {}
    if g.n_l2 > 0:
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
            # Only group as intact supernode if ALL VTDs of this MCD are in mobile_set.
            all_s2 = [v for v in range(g.n) if g.l2[v] == s2]
            if set(all_s2).issubset(mobile_set):
                uid = len(unit_vtds)
                unit_vtds.append(all_s2)
                for v in all_s2:
                    v_to_unit[v] = uid
            else:
                # MCD straddles fixed interior core — keep fixed to avoid creating an illegal MCD split!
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

    # Fixed populations and border weights to fixed d1 / fixed d2 / other districts.
    fixed_pop_1 = sum(g.pop[v] for v in range(g.n) if assign[v] == d1 and v not in mobile_set)
    fixed_pop_2 = sum(g.pop[v] for v in range(g.n) if assign[v] == d2 and v not in mobile_set)
    u_pop = [sum(g.pop[v] for v in vs) for vs in unit_vtds]
    tot_mobile = sum(u_pop)
    lo1 = max(0, g.lo_pop - fixed_pop_1, tot_mobile - (g.hi_pop - fixed_pop_2))
    hi1 = min(tot_mobile, g.hi_pop - fixed_pop_1, tot_mobile - (g.lo_pop - fixed_pop_2))
    if lo1 > hi1:
        return None

    # Unit adjacency and external border costs (`ext1` = shared with fixed d1, `ext2` = shared with fixed d2).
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
    # Linearize cut objective: x_i = 1 iff unit i -> d1 (else d2).
    # Cost(x) = sum_i [ ext2[i]*x_i + ext1[i]*(1 - x_i) ] + sum_{(i,j)} w_{ij} * z_{ij},
    # where z_{ij} >= x_i - x_j and z_{ij} >= x_j - x_i.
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
    # Only x_0..x_{m-1} need integrality; z_e are forced binary automatically at optimality!
    h.changeColsIntegrality(
        m,
        np.arange(m, dtype=np.int32),
        np.full(m, highspy.HighsVarType.kInteger),
    )

    # Constraints: population lo1 <= sum u_pop[i] x_i <= hi1, plus z_{ij} >= ±(x_i - x_j).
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

    # Warm start with current assignment.
    cur_x = [1.0 if assign[unit_vtds[i][0]] == d1 else 0.0 for i in range(m)]
    cur_cut = g.cut_length(assign)

    # Lazy separator loop: add minimal cutset contiguity cuts + Rule 4/5 no-good cuts until valid.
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
            return None  # Current solution is already optimal (or no strict improvement).

        if _is_fully_feasible(g, cand):
            return cand

        # Separate disconnected components on side 1 or side 0 via separator cutsets!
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
            # Any component NOT touching fixed core (when fixed core exists) is a detached island!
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
                # If all units in comp are side_val, at least one neighbor in `nbs` must be side_val!
                # For side_val=1: sum_{u in comp} x_u - sum_{v in nbs} x_v <= |comp| - 1.
                # For side_val=0: sum_{u in comp} (1 - x_u) - sum_{v in nbs} (1 - x_v) <= |comp| - 1
                #                 <=> -sum_{u in comp} x_u + sum_{v in nbs} x_v <= |nbs| - 1.
                c_idx = np.array(comp + nbs, dtype=np.int32)
                if side_val == 1:
                    c_val = np.array([1.0] * len(comp) + [-1.0] * len(nbs), dtype=np.float64)
                    h.addRow(-inf, float(len(comp) - 1), len(c_idx), c_idx, c_val)
                else:
                    c_val = np.array([-1.0] * len(comp) + [1.0] * len(nbs), dtype=np.float64)
                    h.addRow(-inf, float(len(nbs) - 1), len(c_idx), c_idx, c_val)
                added_sep = True

        if not added_sep:
            # Rule 3 / Rule 4 / Rule 5 violation: add exact no-good cut on `x_bin`.
            c_idx = np.arange(m, dtype=np.int32)
            c_val = np.array([1.0 if b == 1 else -1.0 for b in x_bin], dtype=np.float64)
            rhs = float(sum(x_bin) - 1)
            h.addRow(-inf, rhs, m, c_idx, c_val)

    return None


def polish_seams(
    g: GraphV3,
    assign: list[int],
    max_units: int = 2800,
    per_pair_time: float = 15.0,
    threads: int = 8,
    max_rounds: int = 3,
) -> list[int]:
    """Iteratively polishes all adjacent district pairs via seam MIP until convergence."""
    cur = list(assign)
    for rnd in range(1, max_rounds + 1):
        improved = False
        pairs = _adjacent_district_pairs(g, cur)
        for d1, d2, _ in pairs:
            cand = _solve_2dist_seam_mip(g, cur, d1, d2, max_units, per_pair_time, threads)
            if cand is not None:
                old_mi = g.total_perimeter_miles(cur)
                new_mi = g.total_perimeter_miles(cand)
                print(
                    f"  [seam r{rnd}] ({d1+1},{d2+1}): {old_mi:.4f} -> {new_mi:.4f} mi "
                    f"(saved {old_mi - new_mi:.4f} mi)",
                    flush=True,
                )
                cur = cand
                improved = True
        if not improved:
            break
    return cur


def polish_chains(
    g: GraphV3,
    assign: list[int],
    max_vtds: int = 700,
    per_chain_time: float = 20.0,
    threads: int = 8,
) -> list[int]:
    """Optimizes 3-district junction chains via multi-color MIP over boundary VTDs."""
    if g.seats < 3:
        return assign
    cur = list(assign)
    exempt_ds: set[int] = set()
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            exempt_ds.update(cur[v] for v in range(g.n) if g.l1[v] == c)

    # Identify 3-district triples that share a common split county or meet pairwise.
    d_adj: dict[int, set[int]] = defaultdict(set)
    for d1, d2, _ in _adjacent_district_pairs(g, cur):
        if d1 not in exempt_ds and d2 not in exempt_ds:
            d_adj[d1].add(d2)
            d_adj[d2].add(d1)

    triples: list[tuple[int, int, int]] = []
    seen_t: set[tuple[int, int, int]] = set()
    for d_mid in sorted(d_adj):
        nbs = sorted(d_adj[d_mid])
        for i in range(len(nbs)):
            for j in range(i + 1, len(nbs)):
                t = tuple(sorted((d_mid, nbs[i], nbs[j])))
                if t not in seen_t:
                    seen_t.add(t)
                    triples.append(t)

    # Rank triples by shared internal cut length.
    def _triple_cut(t: tuple[int, int, int]) -> float:
        ts = set(t)
        return sum(w for u, v, w in g.edges if cur[u] in ts and cur[v] in ts and cur[u] != cur[v])

    triples.sort(key=lambda t: -_triple_cut(t))

    for d_a, d_b, d_c in triples[: min(12, len(triples))]:
        dlist = [d_a, d_b, d_c]
        dset = set(dlist)
        # Only touch counties already split among `dset` to preserve Rule 4 forest structure.
        l1_to_ds: dict[int, set[int]] = defaultdict(set)
        for v, d in enumerate(cur):
            if g.l1[v] >= 0:
                l1_to_ds[g.l1[v]].add(d)
        split_in = {c for c, ds in l1_to_ds.items() if len(ds & dset) >= 2}
        if not split_in:
            continue

        # Collect seam-adjacent VTDs inside `split_in` belonging to `dset` (up to `max_vtds`).
        seeds = [
            v
            for v in range(g.n)
            if cur[v] in dset
            and g.l1[v] in split_in
            and any(cur[nb] in dset and cur[nb] != cur[v] for nb, _ in g.adj[v])
        ]
        if not seeds:
            continue
        band = set(seeds)
        q = deque(seeds)
        while q and len(band) < max_vtds:
            u = q.popleft()
            for nb, _ in g.adj[u]:
                if (
                    nb not in band
                    and cur[nb] in dset
                    and g.l1[nb] in split_in
                ):
                    band.add(nb)
                    q.append(nb)
                    if len(band) >= max_vtds:
                        break
        # Keep intact MCDs frozen in MCD states so chain MIP never introduces MCD splits.
        if g.n_l2 > 0:
            l2_ds: dict[int, set[int]] = defaultdict(set)
            for v, d in enumerate(cur):
                if g.l2[v] >= 0:
                    l2_ds[g.l2[v]].add(d)
            band = {v for v in band if g.l2[v] < 0 or len(l2_ds[g.l2[v]]) >= 2}
        mobile = sorted(band)
        if len(mobile) < 3 or len(mobile) > max_vtds:
            continue
        m = len(mobile)
        v_to_i = {v: i for i, v in enumerate(mobile)}
        fixed_pop = [sum(g.pop[v] for v in range(g.n) if cur[v] == d and v not in band) for d in dlist]

        # Build 3-color MIP: x_{i,k} in {0,1} (k=0,1,2), sum_k x_{i,k} = 1.
        # Edge cut variable y_{e,k} >= x_{u,k} - x_{v,k} -> cut_e = 0.5 * sum_k |x_{u,k} - x_{v,k}|
        # = sum_k max(0, x_{u,k} - x_{v,k})! (EXACT linearization with 3*n_e continuous vars!)
        in_edges = [
            (v_to_i[u], v_to_i[v], w)
            for u, v, w in g.edges
            if u in v_to_i and v in v_to_i
        ]
        ext_w = [[0.0, 0.0, 0.0] for _ in range(m)]
        for u, v, w in g.edges:
            iu = v_to_i.get(u, -1)
            iv = v_to_i.get(v, -1)
            if iu >= 0 and iv < 0:
                for k, dk in enumerate(dlist):
                    if cur[v] != dk:
                        ext_w[iu][k] += w
            elif iv >= 0 and iu < 0:
                for k, dk in enumerate(dlist):
                    if cur[u] != dk:
                        ext_w[iv][k] += w

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", threads)
        h.setOptionValue("time_limit", per_chain_time)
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
        # 1. Each mobile VTD assigned to exactly 1 of the 3 districts.
        for i in range(m):
            starts.append(len(idxs))
            idxs.extend([3 * i, 3 * i + 1, 3 * i + 2])
            vals.extend([1.0, 1.0, 1.0])
            r_lo.append(1.0)
            r_hi.append(1.0)
        # 2. Population bounds for each of the 3 districts.
        for k in range(3):
            starts.append(len(idxs))
            for i in range(m):
                idxs.append(3 * i + k)
                vals.append(float(g.pop[mobile[i]]))
            r_lo.append(float(max(0, g.lo_pop - fixed_pop[k])))
            r_hi.append(float(max(0, g.hi_pop - fixed_pop[k])))
        # 3. Cut linearization: y_{e,k} >= x_{a,k} - x_{b,k} (since each cut edge has +1 on one color
        #    and -1 on another, sum_k max(0, x_{a,k} - x_{b,k}) == 1 iff cut, 0 iff same color!).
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

        cur_cut = g.cut_length(cur)
        t0 = time.perf_counter()
        for _ in range(10):
            rem = per_chain_time - (time.perf_counter() - t0)
            if rem <= 0.5:
                break
            h.setOptionValue("time_limit", rem)
            h.run()
            sol = h.getSolution()
            if not sol.col_value:
                break
            cand = list(cur)
            chosen_idx = []
            for i, v in enumerate(mobile):
                best_k = max(range(3), key=lambda k: sol.col_value[3 * i + k])
                cand[v] = dlist[best_k]
                chosen_idx.append(3 * i + best_k)
            new_cut = g.cut_length(cand)
            if new_cut + 1e-3 >= cur_cut:
                break
            if _is_fully_feasible(g, cand):
                old_mi = g.total_perimeter_miles(cur)
                new_mi = g.total_perimeter_miles(cand)
                print(
                    f"  [chain] ({d_a+1},{d_b+1},{d_c+1}): {old_mi:.4f} -> {new_mi:.4f} mi "
                    f"(saved {old_mi - new_mi:.4f} mi)",
                    flush=True,
                )
                cur = cand
                break
            # No-good cut on invalid candidate.
            c_idx = np.array(chosen_idx, dtype=np.int32)
            c_val = np.ones(len(chosen_idx), dtype=np.float64)
            h.addRow(-inf, float(len(chosen_idx) - 1), len(chosen_idx), c_idx, c_val)

    return cur


def polish_water_blocks_dinic(
    st: str,
    g: GraphV3,
    assign: list[int],
    data_dir: Path = DATA_DIR,
) -> tuple[dict[str, list[tuple[str, int]]], float]:
    """FAQ 4 Tier 2: exact Dinic s-t min-cut on 0-pop seam water VTDs expanded to Census blocks.

    Strictly respects Rule 4: only splits a 0-pop water VTD `w_vtd` touching exactly 2 districts
    `(d1, d2)` when EITHER `w_vtd` has `l1 == -1` (offshore unallocated water in CT/MA/RI) OR
    `w_vtd`'s L1 county is ALREADY split between `d1` and `d2` (so splitting `w_vtd` between
    `d1` and `d2` adds ZERO county splits and ZERO cycles).

    Returns `(water_block_rows_by_vtd, total_saved_miles)`.
    """
    st = st.upper()
    l1_to_ds: dict[int, set[int]] = defaultdict(set)
    for v, d in enumerate(assign):
        if g.l1[v] >= 0:
            l1_to_ds[g.l1[v]].add(d)

    # Identify candidate 0-pop water VTDs on a 2-district seam.
    seam_water: list[tuple[int, str, int, int]] = []
    for v in range(g.n):
        if not g.is_water[v] or g.pop[v] != 0:
            continue
        gid = g.geoids[v]
        if "#" in gid or gid.startswith("VA_ENCLAVE_"):
            continue
        nb_ds = sorted({assign[nb] for nb, _ in g.adj[v] if not g.is_water[nb]})
        if len(nb_ds) != 2:
            continue
        d1, d2 = nb_ds[0], nb_ds[1]
        c = g.l1[v]
        if c >= 0:
            if g.pop_exempt_whole_l1[c]:
                continue
            # Only legal without changing Rule 4 if county `c` is ALREADY split across {d1, d2}!
            if not ({d1, d2}.issubset(l1_to_ds[c])):
                continue
        seam_water.append((v, gid, d1, d2))

    if not seam_water:
        return {}, 0.0

    # Load DRA GeoJSON + Census TABBLOCK20 only when seam water candidates exist.
    core_paths = ensure_state_core(st, data_dir)
    block_paths = ensure_state_blocks(st, data_dir)
    feats, _ = _load_dra_geojson_and_graph(core_paths["geojson_zip"])
    vtd_geom_map = {str(f["properties"]["id"]).strip(): _clean_geom(f["geometry"]) for f in feats}

    # Build bounding box over candidate seam water VTDs only.
    cand_geoms = [vtd_geom_map[gid] for _, gid, _, _ in seam_water if gid in vtd_geom_map]
    if not cand_geoms:
        return {}, 0.0
    bbox = unary_union(cand_geoms).bounds
    tb_gdf = gpd.read_file(f"zip://{block_paths['tabblock_zip']}", bbox=bbox)
    blk_ids = [str(x).strip() for x in tb_gdf["GEOID20"]]
    blk_geoms = list(tb_gdf.geometry)
    blk_tree = STRtree(blk_geoms)

    # Map original VTD GEOID -> assigned district for neighbors of each seam water VTD.
    gid_to_dist = {g.geoids[i]: assign[i] for i in range(g.n)}
    water_rows: dict[str, list[tuple[str, int]]] = {}
    total_saved_m = 0.0

    for v, gid, d1, d2 in seam_water:
        wgeom = vtd_geom_map.get(gid)
        if wgeom is None or wgeom.is_empty:
            continue
        # Extract all 2020 blocks whose representative point lies inside this water VTD.
        sub_blks: list[tuple[str, Any]] = []
        for bj_raw in blk_tree.query(wgeom, predicate="intersects"):
            bj = int(bj_raw)
            bg = blk_geoms[bj]
            if bg is not None and not bg.is_empty and wgeom.covers(bg.representative_point()):
                sub_blks.append((blk_ids[bj], bg))
        if len(sub_blks) < 2:
            continue

        # Collect neighboring VTD geometries on d1 and d2 to extract exact shared block segments.
        nb_d1 = [vtd_geom_map[g.geoids[nb]] for nb, _ in g.adj[v] if assign[nb] == d1 and g.geoids[nb] in vtd_geom_map]
        nb_d2 = [vtd_geom_map[g.geoids[nb]] for nb, _ in g.adj[v] if assign[nb] == d2 and g.geoids[nb] in vtd_geom_map]

        # Build half-edge map over sub_blks + neighbor VTDs (`-1` = d1 terminal, `-2` = d2 terminal).
        half: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
        for bi, (_, bg) in enumerate(sub_blks):
            for poly in _iter_polys(bg):
                op = orient(poly, sign=1.0)
                for ring in (op.exterior, *op.interiors):
                    coords = [(round(float(x), COORD_DECIMALS), round(float(y), COORD_DECIMALS)) for x, y in ring.coords]
                    for a, b in zip(coords, coords[1:]):
                        if a != b:
                            half[(a, b)] = bi
        for side_tag, nbg_list in ((-1, nb_d1), (-2, nb_d2)):
            for ng in nbg_list:
                for poly in _iter_polys(ng):
                    op = orient(poly, sign=1.0)
                    for ring in (op.exterior, *op.interiors):
                        coords = [(round(float(x), COORD_DECIMALS), round(float(y), COORD_DECIMALS)) for x, y in ring.coords]
                        for a, b in zip(coords, coords[1:]):
                            if a != b and (b, a) in half and half[(b, a)] >= 0:
                                half[(a, b)] = side_tag

        # Build NetworkX flow graph (Dinic / Edmonds-Karp exact s-t min-cut) with geodesic weights!
        fg = nx.Graph()
        nb_cnt = len(sub_blks)
        src, snk = nb_cnt, nb_cnt + 1
        fg.add_nodes_from(range(nb_cnt + 2))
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
            target = src if v_id == -1 else (snk if v_id == -2 else v_id)
            if target != u_id:
                prev = fg[u_id][target]["capacity"] if fg.has_edge(u_id, target) else 0.0
                fg.add_edge(u_id, target, capacity=prev + w_m)

        # Baseline cut cost when whole water VTD is assigned to d1 vs d2.
        cost_all_d1 = sum(fg[u][snk]["capacity"] for u in fg.neighbors(snk) if u < nb_cnt)
        cost_all_d2 = sum(fg[u][src]["capacity"] for u in fg.neighbors(src) if u < nb_cnt)
        best_whole = min(cost_all_d1, cost_all_d2)

        cut_val, (part_s, part_t) = nx.minimum_cut(fg, src, snk, capacity="capacity")
        if cut_val + 1.0 >= best_whole:  # Require >= 1 meter geodesic cut savings to split!
            continue

        # Check block contiguity: every block in part_s must reach `src` inside part_s, and part_t -> `snk`!
        s_blks = [bi for bi in part_s if bi < nb_cnt]
        t_blks = [bi for bi in part_t if bi < nb_cnt]
        if not s_blks or not t_blks:
            continue
        ok_s = all(nx.has_path(fg.subgraph(part_s), src, bi) for bi in s_blks)
        ok_t = all(nx.has_path(fg.subgraph(part_t), snk, bi) for bi in t_blks)
        if not (ok_s and ok_t):
            continue

        saved_cut_m = best_whole - cut_val
        total_saved_m += 2.0 * saved_cut_m  # Interior border counts 2x toward total perimeter!
        rows = [(sub_blks[bi][0], d1 + 1) for bi in s_blks] + [
            (sub_blks[bi][0], d2 + 1) for bi in t_blks
        ]
        water_rows[gid] = rows
        print(
            f"  [water-dinic] {st} {gid} ({len(sub_blks)} blocks, d{d1+1}/d{d2+1}): "
            f"saved {2.0 * saved_cut_m / METERS_PER_MILE:.4f} mi total perimeter",
            flush=True,
        )

    return water_rows, total_saved_m / METERS_PER_MILE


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
    if args.mode in ("water", "all"):
        water_rows, water_saved_mi = polish_water_blocks_dinic(st, g, assign, args.data_dir)

    end_mi = g.total_perimeter_miles(assign) - water_saved_mi
    export_dra_csv(g, assign, args.out_csv, extra_water_block_rows=water_rows)
    print(
        f"[polish_mip] {st} done: {start_mi:.4f} -> {end_mi:.4f} mi "
        f"(total saved {start_mi - end_mi:.4f} mi, water_splits={len(water_rows)}) -> {args.out_csv}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
