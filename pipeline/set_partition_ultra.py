#!/usr/bin/env python3
"""Master Set-Partitioning MIP with minimal-cycle Rule 4 & Rule 5 lazy elimination cuts.

Combines unique valid districts from multiple Rust v2.0.0 `--dump-pool` JSONL files (and optional
seed CSVs) into a globally optimal K-district set partition via HiGHS, enforcing:
- Exact VTD coverage & exact seat count K,
- Exact FAQ 7 `POP_EXEMPT` whole-county locking (Cobb County, GA),
- Exact FAQ 9 Rule 3 whole-county nesting,
- Exact FAQ 8 Rule 4 per-block bipartite-forest acyclicity via minimal-cycle lazy cuts
  (sum_{c in C_cyc} x_c <= |C_cyc| - 1 over only the 2..6 columns forming the cycle),
- Exact FAQ 6 & 10 Rule 5 per-block MCD forest acyclicity via minimal-cycle lazy cuts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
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


@dataclass
class DistrictCol:
    """One candidate legal district column for the set-partitioning master MIP."""

    vtds: tuple[int, ...]
    pop: int
    perim_m: float
    l1_touched: tuple[int, ...]
    whole_l1: int | None
    l2_by_l1: dict[int, tuple[int, ...]]


def _build_col(g: GraphV3, vtds: list[int]) -> DistrictCol | None:
    if not vtds:
        return None
    vset = sorted(set(vtds))
    pop = sum(g.pop[v] for v in vset)
    # Check population bounds (or exact whole pop_exempt county).
    l1s = sorted({g.l1[v] for v in vset if g.l1[v] >= 0})
    whole_l1 = l1s[0] if len(l1s) == 1 else None
    is_exempt_whole = (
        whole_l1 is not None
        and g.pop_exempt_whole_l1[whole_l1]
        and len(vset) == sum(1 for v in range(g.n) if g.l1[v] == whole_l1)
    )
    if not is_exempt_whole and not (g.lo_pop <= pop <= g.hi_pop):
        return None

    in_set = set(vset)
    perim_m = 0.0
    for u in vset:
        perim_m += g.ext_w[u]
        for nb, w in g.adj[u]:
            if nb not in in_set:
                perim_m += w

    l2_map: dict[int, set[int]] = defaultdict(set)
    if g.n_l2 > 0:
        for v in vset:
            s2 = g.l2[v]
            if s2 >= 0:
                l2_map[g.l1[v]].add(s2)

    return DistrictCol(
        vtds=tuple(vset),
        pop=pop,
        perim_m=perim_m,
        l1_touched=tuple(l1s),
        whole_l1=whole_l1,
        l2_by_l1={c: tuple(sorted(s2s)) for c, s2s in l2_map.items()},
    )


def _load_columns(
    g: GraphV3,
    pool_paths: list[Path],
    seed_csvs: list[Path],
    max_cols: int,
    extra_assigns: list[list[int]] | None = None,
) -> list[DistrictCol]:
    """Loads, deduplicates, and filters candidate columns up to `max_cols`.

    Uses VTD-normalized perimeter ratio pruning when `len(cols) > max_cols` so large
    rural districts and compact urban districts are retained fairly.
    """
    by_sig: dict[tuple[int, ...], DistrictCol] = {}
    pinned_sigs: set[tuple[int, ...]] = set()

    def _add_assign(assign: list[int], pin: bool) -> None:
        for d in range(g.seats):
            vtds = [v for v, ad in enumerate(assign) if ad == d]
            col = _build_col(g, vtds)
            if col is not None:
                by_sig[col.vtds] = col
                if pin:
                    pinned_sigs.add(col.vtds)

    # Always include exact columns from seed CSVs (pinned so pruning never drops them).
    for csv_p in seed_csvs:
        if not csv_p.exists():
            continue
        _add_assign(load_csv_assignment(g, csv_p), pin=True)

    if extra_assigns:
        for assign in extra_assigns:
            _add_assign(assign, pin=True)

    # Always include exact whole-county columns for any pop_exempt county (e.g., Cobb GA).
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            vtds = [v for v in range(g.n) if g.l1[v] == c]
            col = _build_col(g, vtds)
            if col is not None:
                by_sig[col.vtds] = col
                pinned_sigs.add(col.vtds)

    for ppath in pool_paths:
        if not ppath.exists():
            continue
        with ppath.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                vtds = rec.get("vtds")
                if not vtds:
                    continue
                key = tuple(sorted(set(int(v) for v in vtds)))
                if key in by_sig:
                    continue
                col = _build_col(g, list(key))
                if col is not None:
                    by_sig[key] = col

    cols = list(by_sig.values())
    if len(cols) > max_cols:
        pinned = [c for c in cols if c.vtds in pinned_sigs]
        rest = [c for c in cols if c.vtds not in pinned_sigs]
        # Scale-fair pruning: rank each column by its perimeter relative to the shortest
        # observed column covering the same VTDs (prevents urban districts crowding out rural).
        vtd_min = [float("inf")] * g.n
        for col in cols:
            pm = col.perim_m
            for v in col.vtds:
                if pm < vtd_min[v]:
                    vtd_min[v] = pm

        def _rel_score(col: DistrictCol) -> float:
            denom = sum(vtd_min[v] for v in col.vtds) / max(1, len(col.vtds))
            return col.perim_m / max(1.0, denom)

        rest.sort(key=_rel_score)
        cols = pinned + rest[: max(0, max_cols - len(pinned))]
    return cols


def solve_set_partition(
    g: GraphV3,
    cols: list[DistrictCol],
    time_limit: float = 180.0,
    threads: int = 8,
    max_lazy_rounds: int = 80,
    warm_assign: list[int] | None = None,
) -> tuple[list[int] | None, float, dict[str, int]]:
    """Solves the master set-partitioning MIP with minimal-cycle Rule 4 & Rule 5 lazy cuts."""
    n_cols = len(cols)
    if n_cols < g.seats:
        return None, float("inf"), {"cols": n_cols, "rounds": 0}

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 1e-6)

    # Variables x_j in {0, 1}, objective minimize sum perim_m[j] * x_j.
    costs = np.array([c.perim_m for c in cols], dtype=np.float64)
    lb = np.zeros(n_cols, dtype=np.float64)
    ub = np.ones(n_cols, dtype=np.float64)
    # Lock whole-county pop_exempt columns to 1; forbid any partial column touching a pop_exempt county!
    exempt_l1s = {c for c, ex in enumerate(g.pop_exempt_whole_l1) if ex}
    if exempt_l1s:
        exempt_sizes = {c: sum(1 for v in range(g.n) if g.l1[v] == c) for c in exempt_l1s}
        for j, col in enumerate(cols):
            touched_ex = [c for c in col.l1_touched if c in exempt_l1s]
            if not touched_ex:
                continue
            if len(col.l1_touched) == 1 and len(col.vtds) == exempt_sizes[touched_ex[0]]:
                lb[j] = 1.0
            else:
                ub[j] = 0.0

    h.addCols(
        n_cols,
        costs,
        lb,
        ub,
        0,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    h.changeColsIntegrality(
        n_cols,
        np.arange(n_cols, dtype=np.int32),
        np.full(n_cols, highspy.HighsVarType.kInteger),
    )

    vtd_to_cols: list[list[int]] = [[] for _ in range(g.n)]
    l1_to_cols: list[list[int]] = [[] for _ in range(g.n_l1)]
    whole_l1_to_cols: list[list[int]] = [[] for _ in range(g.n_l1)]
    for j, col in enumerate(cols):
        for v in col.vtds:
            vtd_to_cols[v].append(j)
        for c in col.l1_touched:
            l1_to_cols[c].append(j)
        if col.whole_l1 is not None:
            whole_l1_to_cols[col.whole_l1].append(j)

    if any(not lst for lst in vtd_to_cols):
        return None, float("inf"), {"cols": n_cols, "rounds": 0, "uncovered_vtds": 1}

    row_lbs: list[float] = []
    row_ubs: list[float] = []
    starts: list[int] = []
    indices: list[int] = []
    values: list[float] = []

    def _add_row(cols_vals: list[tuple[int, float]], rlo: float, rhi: float) -> None:
        starts.append(len(indices))
        for ci, val in cols_vals:
            indices.append(ci)
            values.append(val)
        row_lbs.append(rlo)
        row_ubs.append(rhi)

    for v in range(g.n):
        _add_row([(j, 1.0) for j in vtd_to_cols[v]], 1.0, 1.0)

    _add_row([(j, 1.0) for j in range(n_cols)], float(g.seats), float(g.seats))

    l1_pops = [0] * g.n_l1
    for v in range(g.n):
        if g.l1[v] >= 0:
            l1_pops[g.l1[v]] += g.pop[v]
    for c in range(g.n_l1):
        req = req_whole_seats(l1_pops[c], g.total_pop, g.seats)
        if req > 0:
            _add_row([(j, 1.0) for j in whole_l1_to_cols[c]], float(req), float(g.seats))

    active_l1 = sum(1 for c in range(g.n_l1) if l1_to_cols[c])
    max_total_incidences = active_l1 + (g.seats - 1 - len(exempt_l1s))
    _add_row(
        [(j, float(len(cols[j].l1_touched))) for j in range(n_cols) if cols[j].l1_touched],
        0.0,
        float(max_total_incidences),
    )

    h.addRows(
        len(row_lbs),
        np.array(row_lbs, dtype=np.float64),
        np.array(row_ubs, dtype=np.float64),
        len(indices),
        np.array(starts, dtype=np.int32),
        np.array(indices, dtype=np.int32),
        np.array(values, dtype=np.float64),
    )

    # Build optional warm-start primal vector from `warm_assign` so HiGHS starts with a valid incumbent!
    warm_col_vals: list[float] | None = None
    if warm_assign is not None and len(warm_assign) == g.n:
        sig_to_j = {col.vtds: j for j, col in enumerate(cols)}
        warm_js: list[int] = []
        for d in range(g.seats):
            sig = tuple(v for v, ad in enumerate(warm_assign) if ad == d)
            j = sig_to_j.get(sig)
            if j is None or ub[j] < 0.5:
                warm_js = []
                break
            warm_js.append(j)
        if len(warm_js) == g.seats:
            warm_col_vals = [0.0] * n_cols
            for j in warm_js:
                warm_col_vals[j] = 1.0

    t0 = time.perf_counter()
    cuts_added = 0
    best_assign: list[int] | None = None
    best_perim_mi = float("inf")

    for rnd in range(1, max_lazy_rounds + 1):
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 1.0:
            break
        h.setOptionValue("time_limit", rem)
        if warm_col_vals is not None:
            init_sol = highspy.HighsSolution()
            init_sol.col_value = warm_col_vals
            h.setSolution(init_sol)
        h.run()
        status = h.getModelStatus()
        sol = h.getSolution()
        if not sol.col_value or status in (
            highspy.HighsModelStatus.kInfeasible,
            highspy.HighsModelStatus.kUnbounded,
        ):
            break
        chosen = [j for j, val in enumerate(sol.col_value) if val > 0.5]
        if len(chosen) != g.seats:
            break

        l1_to_chosen: dict[int, set[int]] = defaultdict(set)
        for j in chosen:
            for c in cols[j].l1_touched:
                l1_to_chosen[c].add(j)
        r4_cycles = find_bipartite_cycles(l1_to_chosen)

        r5_cycles: list[list[int]] = []
        if g.n_l2 > 0:
            for c, ds in l1_to_chosen.items():
                if len(ds) < 2:
                    continue
                l2_to_chosen: dict[int, set[int]] = defaultdict(set)
                for j in ds:
                    for s2 in cols[j].l2_by_l1.get(c, ()):
                        l2_to_chosen[s2].add(j)
                if l2_to_chosen:
                    r5_cycles.extend(find_bipartite_cycles(l2_to_chosen))

        all_cycles = r4_cycles + r5_cycles
        if not all_cycles:
            assign = [-1] * g.n
            for d, j in enumerate(chosen):
                for v in cols[j].vtds:
                    assign[v] = d
            if -1 not in assign and g.all_contiguous(assign):
                best_assign = assign
                best_perim_mi = g.total_perimeter_miles(assign)
                return best_assign, best_perim_mi, {
                    "cols": n_cols,
                    "rounds": rnd,
                    "cuts_added": cuts_added,
                }
            all_cycles = [chosen]

        for cyc in all_cycles:
            idx_arr = np.array(cyc, dtype=np.int32)
            val_arr = np.ones(len(cyc), dtype=np.float64)
            h.addRow(0.0, float(len(cyc) - 1), len(cyc), idx_arr, val_arr)
            cuts_added += 1

    return best_assign, best_perim_mi, {
        "cols": n_cols,
        "rounds": max_lazy_rounds,
        "cuts_added": cuts_added,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Master Set-Partitioning MIP with minimal-cycle lazy cuts.")
    parser.add_argument("state", help="State abbreviation (e.g., OH, CA, GA)")
    parser.add_argument("--pools", nargs="*", type=Path, default=[], help="Rust --dump-pool JSONL files")
    parser.add_argument("--seeds", nargs="*", type=Path, default=[], help="Warm-start DRA CSV files")
    parser.add_argument("--max-cols", type=int, default=60000, help="Maximum candidate district columns")
    parser.add_argument("--time-limit", type=float, default=180.0, help="HiGHS time limit (seconds)")
    parser.add_argument("--threads", type=int, default=8, help="HiGHS thread count")
    parser.add_argument("--out", type=Path, required=True, help="Output DRA CSV path")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root data directory")
    args = parser.parse_args()

    g = load_graph_v3(args.state, args.data_dir)
    cols = _load_columns(g, args.pools, args.seeds, args.max_cols)
    warm_assign: list[int] | None = None
    best_seed_mi = float("inf")
    for csv_p in args.seeds:
        if csv_p.exists():
            a = load_csv_assignment(g, csv_p)
            mi = g.total_perimeter_miles(a)
            if mi < best_seed_mi:
                best_seed_mi = mi
                warm_assign = a
    print(
        f"[set_partition] {args.state.upper()}: loaded {len(cols)} unique columns "
        f"(K={g.seats}, N={g.n}, L1={g.n_l1}, L2={g.n_l2})",
        flush=True,
    )
    assign, perim_mi, stats = solve_set_partition(
        g, cols, time_limit=args.time_limit, threads=args.threads, warm_assign=warm_assign
    )
    if assign is None:
        print(f"[set_partition] {args.state.upper()}: NO FEASIBLE ACYCLIC PLAN ({stats})", file=sys.stderr)
        return 1

    export_dra_csv(g, assign, args.out)
    print(
        f"[set_partition] {args.state.upper()}: WINNER perim={perim_mi:.4f} mi | "
        f"stats={stats} -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
