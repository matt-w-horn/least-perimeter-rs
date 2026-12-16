#!/usr/bin/env python3
"""Independent HiGHS Single-Commodity Flow (SCF) exact 2-seat global optimality certifier.

Cross-checks Rust `least-perimeter --prove` on all 7 two-seat states (HI, ID, ME, MT, NH, RI, WV):
- Natively allows interior donut-hole districts (FAQ 12) since SCF checks pure graph connectivity.
- Respects FAQ 6 & 10 Rule 5 MCD limits (at most 1 MCD split inside any split county in ME & NH;
  zero MCD constraints in HI, ID, MT, RI, WV).
- Handles offshore islands (Block Island RI, Hawaii islands, Maine coastal islands) seamlessly
  via DRA adjacency edges.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import highspy
import numpy as np

from state_config import (
    DATA_DIR,
    METERS_PER_MILE,
    GraphV3,
    export_dra_csv,
    load_csv_assignment,
    load_graph_v3,
)


def _build_unit_groupings_for_split_l1(g: GraphV3, split_c: int | None) -> list[tuple[str, list[list[int]]]]:
    """Builds exact supernode groupings for 0-split (`None`) or 1-split (`split_c`) under FAQ 6."""
    base_units: list[list[int]] = []
    l1_vtds: list[list[int]] = [[] for _ in range(g.n_l1)]
    water_free: list[int] = []
    for v in range(g.n):
        c = g.l1[v]
        if c >= 0:
            l1_vtds[c].append(v)
        else:
            water_free.append(v)

    for c in range(g.n_l1):
        if c != split_c and l1_vtds[c]:
            base_units.append(l1_vtds[c])
    for v in water_free:
        base_units.append([v])

    if split_c is None:
        return [("0-split", base_units)]

    c_vtds = l1_vtds[split_c]
    if g.n_l2 == 0:
        return [(f"split_L1_{split_c}", base_units + [[v] for v in c_vtds])]

    l2_vtds: dict[int, list[int]] = defaultdict(list)
    free_in_c: list[int] = []
    for v in c_vtds:
        if g.l2[v] >= 0:
            l2_vtds[g.l2[v]].append(v)
        else:
            free_in_c.append(v)

    if not l2_vtds:
        return [(f"split_L1_{split_c}", base_units + [[v] for v in c_vtds])]

    splittable = [s2 for s2, vs in sorted(l2_vtds.items()) if len(vs) >= 2]
    if not splittable:
        return [
            (
                f"split_L1_{split_c}_0l2",
                base_units + [vs for _, vs in sorted(l2_vtds.items())] + [[v] for v in free_in_c],
            )
        ]

    out: list[tuple[str, list[list[int]]]] = []
    for s2_split in splittable:
        units = list(base_units)
        for s2, vs in sorted(l2_vtds.items()):
            if s2 == s2_split:
                units.extend([[v] for v in vs])
            else:
                units.append(vs)
        units.extend([[v] for v in free_in_c])
        out.append((f"split_L1_{split_c}_L2_{s2_split}", units))
    return out


def _solve_scf_2way(
    g: GraphV3,
    units: list[list[int]],
    ub_cut: float,
    time_limit: float,
    threads: int,
) -> tuple[list[int] | None, float, bool]:
    """Solves exact 2-way connected minimum-cut via HiGHS with lazy cutset connectivity cuts.

    Lazy cutset separation is 100% mathematically exact (supports donut holes natively!) and
    orders of magnitude faster than static flow formulations on planar redistricting graphs.
    Returns `(assign_0based, cut_m, proven_optimal)`.
    """
    m = len(units)
    if m < 2:
        return None, float("inf"), True

    v_to_u = [-1] * g.n
    u_pop = [0] * m
    for ui, vs in enumerate(units):
        for v in vs:
            v_to_u[v] = ui
            u_pop[ui] += g.pop[v]

    pair_w: dict[tuple[int, int], float] = defaultdict(float)
    for u, v, w in g.edges:
        iu, iv = v_to_u[u], v_to_u[v]
        if iu != iv:
            pair_w[(min(iu, iv), max(iu, iv))] += w

    u_edges = sorted((a, b, w) for (a, b), w in pair_w.items())
    u_adj: list[list[int]] = [[] for _ in range(m)]
    for a, b, _ in u_edges:
        u_adj[a].append(b)
        u_adj[b].append(a)

    # Symmetry breaking: effective symmetric bounds (`eff_lo + eff_hi == total_pop`), fix heaviest unit = 0.
    eff_lo = max(g.lo_pop, g.total_pop - g.hi_pop)
    eff_hi = min(g.hi_pop, g.total_pop - g.lo_pop)
    anchor = max(range(m), key=lambda ui: u_pop[ui])

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    h.setOptionValue("time_limit", time_limit)
    h.setOptionValue("mip_rel_gap", 1e-7)
    if ub_cut < float("inf"):
        h.setOptionValue("objective_bound", ub_cut - 1e-4)

    n_e = len(u_edges)
    n_vars = m + n_e
    costs = np.zeros(n_vars, dtype=np.float64)
    for ei, (_, _, w) in enumerate(u_edges):
        costs[m + ei] = w
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    ub[anchor] = 0.0  # Fix anchor to Side 0!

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
        m,
        np.arange(m, dtype=np.int32),
        np.full(m, highspy.HighsVarType.kInteger),
    )

    inf = highspy.kHighsInf
    r_lo, r_hi, starts, idxs, vals = [], [], [], [], []
    # Population constraint for Side 1 (`sum u_pop[i] x_i in [eff_lo, eff_hi]`).
    starts.append(0)
    for i in range(m):
        idxs.append(i)
        vals.append(float(u_pop[i]))
    r_lo.append(float(eff_lo))
    r_hi.append(float(eff_hi))

    # Cut linearization z_e >= x_a - x_b and z_e >= x_b - x_a.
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

    t0 = time.perf_counter()
    from collections import deque

    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0.1:
            return None, float("inf"), False
        h.setOptionValue("time_limit", rem)
        h.run()
        st_mod = h.getModelStatus()
        if st_mod in (
            highspy.HighsModelStatus.kInfeasible,
            highspy.HighsModelStatus.kObjectiveBound,
        ):
            return None, float("inf"), True
        if st_mod != highspy.HighsModelStatus.kOptimal:
            return None, float("inf"), False

        sol = h.getSolution()
        x_bin = [1 if sol.col_value[i] > 0.5 else 0 for i in range(m)]
        obj = h.getObjectiveValue()
        if obj >= ub_cut - 1e-4:
            return None, float("inf"), True

        # Check exact 2-side contiguity; separate any disconnected components with exact a,b-cutsets!
        sep_added = False
        for side_val in (0, 1):
            nodes = [i for i in range(m) if x_bin[i] == side_val]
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
                    for nb in u_adj[u]:
                        if nb in nset and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                comps.append(comp)
            if len(comps) <= 1:
                continue
            # Keep largest-pop component as root; separate every other component with minimal vertex cutset!
            comps.sort(key=lambda c: -sum(u_pop[u] for u in c))
            root_c = comps[0]
            r_anchor = max(root_c, key=lambda u: u_pop[u])
            for comp in comps[1:]:
                c_anchor = max(comp, key=lambda u: u_pop[u])
                # Minimal separator = neighbors of `comp` outside `comp` that can reach `r_anchor`.
                cset = set(comp)
                nbs = sorted({nb for u in comp for nb in u_adj[u] if nb not in cset})
                # Sound cut: if both c_anchor and r_anchor are on `side_val`, at least one vertex in `nbs`
                # must ALSO be on `side_val`!
                if side_val == 1:
                    c_idx = np.array([c_anchor, r_anchor] + nbs, dtype=np.int32)
                    c_val = np.array([1.0, 1.0] + [-1.0] * len(nbs), dtype=np.float64)
                    h.addRow(-inf, 1.0, len(c_idx), c_idx, c_val)
                else:
                    # (1 - x_c) + (1 - x_r) - sum_{v in nbs} (1 - x_v) <= 1
                    # <=> -x_c - x_r + sum_{v in nbs} x_v <= |nbs| - 1
                    c_idx = np.array([c_anchor, r_anchor] + nbs, dtype=np.int32)
                    c_val = np.array([-1.0, -1.0] + [1.0] * len(nbs), dtype=np.float64)
                    h.addRow(-inf, float(len(nbs) - 1), len(c_idx), c_idx, c_val)
                sep_added = True

        if not sep_added:
            assign = [0] * g.n
            for ui, vs in enumerate(units):
                for v in vs:
                    assign[v] = x_bin[ui]
            return assign, g.cut_length(assign), True


def certify_2seat_state(
    st: str,
    data_dir: Path = DATA_DIR,
    init_ub_cut: float = float("inf"),
    per_grouping_time: float = 60.0,
    threads: int = 4,
) -> tuple[list[int] | None, float, bool]:
    """Exhaustively certifies the globally optimal 2-seat plan via HiGHS exact cutset MIP."""
    g = load_graph_v3(st, data_dir)
    if g.seats != 2:
        raise ValueError(f"{st} has {g.seats} seats (expected 2)")

    best_assign: list[int] | None = None
    best_cut = init_ub_cut
    all_proven = True

    # Sort split L1 units by descending population (largest urban counties tighten UB earliest).
    l1_pops = [0] * g.n_l1
    l1_cnt = [0] * g.n_l1
    for v in range(g.n):
        if g.l1[v] >= 0:
            l1_pops[g.l1[v]] += g.pop[v]
            l1_cnt[g.l1[v]] += 1

    split_cands: list[int | None] = [None] + sorted(
        (c for c in range(g.n_l1) if l1_cnt[c] >= 2), key=lambda c: -l1_pops[c]
    )

    t0 = time.perf_counter()
    for sc in split_cands:
        for label, units in _build_unit_groupings_for_split_l1(g, sc):
            assign, cut_m, proven = _solve_scf_2way(
                g, units, best_cut, per_grouping_time, threads
            )
            if not proven:
                all_proven = False
                print(f"  [prove_2seat] {st} {label}: UNPROVEN (time limit)", flush=True)
            if assign is not None and cut_m + 1e-6 < best_cut:
                best_cut = cut_m
                best_assign = assign
                tot_mi = g.total_perimeter_miles(assign)
                print(
                    f"  [prove_2seat] {st} NEW BEST ({label}): total={tot_mi:.4f} mi "
                    f"(cut={cut_m / METERS_PER_MILE:.4f} mi)",
                    flush=True,
                )

    tot_mi = (g.state_ext_w + 2.0 * best_cut) / METERS_PER_MILE if best_assign else float("inf")
    print(
        f"[prove_2seat] {st} DONE in {time.perf_counter() - t0:.2f}s | "
        f"total={tot_mi:.4f} mi | proven={all_proven}",
        flush=True,
    )
    return best_assign, tot_mi, all_proven


def main() -> int:
    parser = argparse.ArgumentParser(description="HiGHS exact 2-seat global optimality certifier.")
    parser.add_argument("state", help="2-seat state abbreviation (HI, ID, ME, MT, NH, RI, WV)")
    parser.add_argument("--seed", type=Path, help="Optional warm-start CSV to tighten initial UB")
    parser.add_argument("--out", type=Path, help="Output DRA CSV path")
    parser.add_argument("--per-grouping-time", type=float, default=60.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    st = args.state.upper()
    g = load_graph_v3(st, args.data_dir)
    init_ub = float("inf")
    seed_assign = None
    if args.seed and args.seed.exists():
        seed_assign = load_csv_assignment(g, args.seed)
        init_ub = g.cut_length(seed_assign)
        print(f"[prove_2seat] {st} warm UB = {g.total_perimeter_miles(seed_assign):.4f} mi", flush=True)

    assign, _, proven = certify_2seat_state(
        st,
        data_dir=args.data_dir,
        init_ub_cut=init_ub + 1e-2 if init_ub < float("inf") else float("inf"),
        per_grouping_time=args.per_grouping_time,
        threads=args.threads,
    )
    final_assign = assign if assign is not None else seed_assign
    if args.out and final_assign is not None:
        export_dra_csv(g, final_assign, args.out)
    return 0 if proven else 2


if __name__ == "__main__":
    raise SystemExit(main())
