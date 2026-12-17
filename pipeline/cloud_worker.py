#!/usr/bin/env python3
"""End-to-end state solver orchestrator for local and Hetzner EPYC waves.

Pipeline per state:
1. Ensure `data/<ST>/graph.txt` v3 is ingested.
2. Run `least-perimeter` v2.0.0 across multiple seeds (`--prove` for 2-seat states, `--ultra` +
   `--dump-pool` for K >= 3 states), optionally warm-starting from a verified baseline CSV.
3. For K >= 7 states, run rolling overlapping `k_win`-district regional sub-solves (with exact
   planar duals) to escape global macro traps and enrich the full-state district pool.
4. Combine all accumulated district pools via 2-round iterative Column Generation
   (`set_partition_ultra.py`, up to 60k scale-fair columns, warm-started HiGHS + minimal-cycle
   lazy cuts) interleaved with Rust LNS and parallel warm-started `polish_mip.py` (seams +
   MCD-contracted 3-district chains).
5. Run FAQ 4 Tier 2 multi-VTD seam water-chain Dinic s-t min-cut polish.
6. Gate promotion strictly through authoritative raw-data `verify.py --dra-check` (`rdapy` +
   Karney `GeographicLib` + live DRA defaults).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from ingest import ingest_state
from polish_mip import (
    _adjacent_district_pairs,
    _is_fully_feasible,
    polish_chains,
    polish_seams,
    polish_water_blocks_dinic,
)
from set_partition_ultra import _load_columns, solve_set_partition
from state_config import (
    BIN_PATH,
    DATA_DIR,
    OUTPUTS_DIR,
    STATES,
    GraphV3,
    export_dra_csv,
    load_csv_assignment,
    load_graph_v3,
    state_data_dir,
    upload_csv_filename,
)
from verify import verify_state


def _write_node_csv(g: GraphV3, assign: list[int], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("GEOID20,District\n")
        for gid, d0 in zip(g.geoids, assign):
            fh.write(f"{gid},{d0 + 1}\n")


def _run_rust_solver(
    graph_path: Path,
    geoids_path: Path,
    out_csv: Path,
    *,
    bin_path: Path,
    seed: int,
    threads: int,
    prove: bool,
    deep: bool,
    ultra: bool,
    polish_only: bool = False,
    lns_seconds: float | None,
    trials: int | None,
    init_csv: Path | None,
    dump_pool: Path | None,
) -> tuple[bool, str]:
    cmd = [
        str(bin_path),
        "--graph",
        str(graph_path),
        "--geoids",
        str(geoids_path),
        "--threads",
        str(threads),
        "--seed",
        str(seed),
        "--out",
        str(out_csv),
    ]
    if prove:
        cmd.append("--prove")
    if polish_only:
        cmd.append("--polish-only")
    if ultra:
        cmd.append("--ultra")
    elif deep:
        cmd.append("--deep")
    if lns_seconds is not None:
        cmd.extend(["--lns-seconds", f"{lns_seconds:.1f}"])
    if trials is not None:
        cmd.extend(["--trials", str(trials)])
    if init_csv is not None and init_csv.exists():
        cmd.extend(["--init-csv", str(init_csv)])
    if dump_pool is not None:
        cmd.extend(["--dump-pool", str(dump_pool)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    ok = proc.returncode == 0 and out_csv.exists()
    tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-8:])
    return ok, tail


def _read_parent_dual(graph_path: Path) -> tuple[list[str], list[tuple[int, int, int, int, str]]]:
    """Reads raw planar dual vertex lines and dual edge tuples from `graph.txt` v3."""
    with graph_path.open("r", encoding="utf-8") as fh:
        n, m, _n_l1, n_l2, _seats, _lo, _hi, n_dv, m_de = map(int, fh.readline().split())
        for _ in range(n + n_l2 + m):
            fh.readline()
        dv_lines = [fh.readline().strip() for _ in range(n_dv)]
        de_rows: list[tuple[int, int, int, int, str]] = []
        for _ in range(m_de):
            p = fh.readline().split()
            de_rows.append((int(p[0]), int(p[1]), int(p[2]), int(p[3]), p[4]))
    return dv_lines, de_rows


def _district_blocks(g: GraphV3, assign: list[int]) -> list[int]:
    """Computes whole-county block IDs (`0..K-1`) via Union-Find over shared split counties."""
    parent = list(range(g.seats))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    l1_first: dict[int, int] = {}
    for v, d in enumerate(assign):
        c = g.l1[v]
        if c < 0:
            continue
        prev = l1_first.get(c)
        if prev is None:
            l1_first[c] = d
        else:
            r1, r2 = _find(prev), _find(d)
            if r1 != r2:
                parent[r1] = r2
    return [_find(d) for d in range(g.seats)]


def _is_subset_connected(adj: dict[int, set[int]], nodes: set[int]) -> bool:
    if len(nodes) <= 1:
        return True
    start = next(iter(nodes))
    vis = {start}
    q = deque([start])
    while q:
        u = q.popleft()
        for nb in adj.get(u, ()):
            if nb in nodes and nb not in vis:
                vis.add(nb)
                q.append(nb)
    return len(vis) == len(nodes)


def _select_regional_windows(
    g: GraphV3,
    assign: list[int],
    k_win: int,
    max_windows: int,
) -> list[tuple[list[int], bool]]:
    """Selects overlapping contiguous `k_win`-district windows prioritized by block seams & cut."""
    exempt_ds: set[int] = set()
    for c, is_ex in enumerate(g.pop_exempt_whole_l1):
        if is_ex:
            exempt_ds.update(assign[v] for v in range(g.n) if g.l1[v] == c)

    eligible = set(range(g.seats)) - exempt_ds
    if len(eligible) <= k_win:
        return []

    pair_w: dict[tuple[int, int], float] = {}
    d_adj: dict[int, set[int]] = defaultdict(set)
    d_cut: dict[int, float] = defaultdict(float)
    for d1, d2, w in _adjacent_district_pairs(g, assign):
        if d1 in eligible and d2 in eligible:
            d_adj[d1].add(d2)
            d_adj[d2].add(d1)
            pair_w[(d1, d2)] = w
            pair_w[(d2, d1)] = w
            d_cut[d1] += w
            d_cut[d2] += w

    block_id = _district_blocks(g, assign)
    touches_other_block = {
        d: any(block_id[nb] != block_id[d] for nb in d_adj[d]) for d in eligible
    }
    seeds = sorted(eligible, key=lambda d: (not touches_other_block[d], -d_cut[d], d))

    windows: list[tuple[list[int], bool]] = []
    seen: set[frozenset[int]] = set()
    for d0 in seeds:
        if len(windows) >= max_windows:
            break
        win = {d0}
        while len(win) < k_win:
            frontier = {nb for d in win for nb in d_adj[d] if nb in eligible and nb not in win}
            if not frontier:
                break
            # Prefer neighbors that keep complement connected (zero interior holes -> exact dual!)
            # and bridge distinct blocks / share maximum border with the growing cluster.
            scored = []
            for nb in frontier:
                rem = eligible - (win | {nb})
                simply_conn = _is_subset_connected(d_adj, rem)
                bridges = any(block_id[nb] != block_id[d] for d in win)
                shared = sum(pair_w.get((nb, d), 0.0) for d in win)
                scored.append((simply_conn, bridges, shared, -nb, nb))
            scored.sort(reverse=True)
            win.add(scored[0][4])
        if len(win) != k_win:
            continue
        key = frozenset(win)
        if key in seen:
            continue
        seen.add(key)
        simply_conn = _is_subset_connected(d_adj, eligible - win)
        windows.append((sorted(win), simply_conn))
    return windows


def _write_regional_subgraph_v3(
    g: GraphV3,
    sub_vtds: list[int],
    k_win: int,
    out_graph: Path,
    out_geoids: Path,
    parent_dual: tuple[list[str], list[tuple[int, int, int, int, str]]] | None,
) -> None:
    """Writes a self-contained `graph.txt` v3 for `sub_vtds` preserving statewide `[lo, hi]`."""
    old_to_new = {ov: ni for ni, ov in enumerate(sub_vtds)}
    sub_n = len(sub_vtds)

    l1_map: dict[int, int] = {}
    l2_map: dict[int, int] = {}
    l2_parent_new: list[int] = []
    for ov in sub_vtds:
        c = g.l1[ov]
        if c >= 0 and c not in l1_map:
            l1_map[c] = len(l1_map)
        s2 = g.l2[ov]
        if s2 >= 0 and s2 not in l2_map:
            l2_map[s2] = len(l2_map)
            p_old = g.l2_parent_l1[s2]
            if p_old not in l1_map:
                l1_map[p_old] = len(l1_map)
            l2_parent_new.append(l1_map[p_old])

    sub_edges: list[tuple[int, int, float]] = []
    sub_ext = [g.ext_w[ov] for ov in sub_vtds]
    for u, v, w in g.edges:
        nu = old_to_new.get(u)
        nv = old_to_new.get(v)
        if nu is not None and nv is not None:
            sub_edges.append((nu, nv, w))
        elif nu is not None:
            sub_ext[nu] += w
        elif nv is not None:
            sub_ext[nv] += w

    sub_dv_lines: list[str] = []
    sub_de_rows: list[tuple[int, int, int, int, str]] = []
    if parent_dual is not None:
        dv_lines, de_rows = parent_dual
        dv_map: dict[int, int] = {}
        for dv1, dv2, lf, rf, w_str in de_rows:
            nlf = old_to_new.get(lf, -1) if lf >= 0 else lf
            nrf = old_to_new.get(rf, -1) if rf >= 0 else rf
            if (nlf < 0 and nrf < 0) or nlf == nrf:
                continue
            if dv1 not in dv_map:
                dv_map[dv1] = len(sub_dv_lines)
                sub_dv_lines.append(dv_lines[dv1])
            if dv2 not in dv_map:
                dv_map[dv2] = len(sub_dv_lines)
                sub_dv_lines.append(dv_lines[dv2])
            sub_de_rows.append((dv_map[dv1], dv_map[dv2], nlf, nrf, w_str))

    with out_graph.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(
            f"{sub_n} {len(sub_edges)} {len(l1_map)} {len(l2_map)} {k_win} "
            f"{g.lo_pop} {g.hi_pop} {len(sub_dv_lines)} {len(sub_de_rows)}\n"
        )
        for ni, ov in enumerate(sub_vtds):
            nl1 = l1_map[g.l1[ov]] if g.l1[ov] >= 0 else -1
            nl2 = l2_map[g.l2[ov]] if g.l2[ov] >= 0 else -1
            wflag = 1 if g.is_water[ov] else 0
            fh.write(
                f"{g.pop[ov]} {nl1} {nl2} {wflag} "
                f"{g.lon[ov]:.7f} {g.lat[ov]:.7f} {sub_ext[ni]:.6f}\n"
            )
        for pl1 in l2_parent_new:
            fh.write(f"{pl1}\n")
        for nu, nv, w in sub_edges:
            fh.write(f"{nu} {nv} {w:.6f}\n")
        for line in sub_dv_lines:
            fh.write(f"{line}\n")
        for nd1, nd2, nlf, nrf, w_str in sub_de_rows:
            fh.write(f"{nd1} {nd2} {nlf} {nrf} {w_str}\n")

    with out_geoids.open("w", encoding="utf-8", newline="\n") as fh:
        for ov in sub_vtds:
            fh.write(f"{g.geoids[ov]}\n")


def solve_regional_windows(
    st: str,
    g: GraphV3,
    assign: list[int],
    work: Path,
    graph_path: Path,
    *,
    bin_path: Path,
    threads: int,
    per_window_seconds: float = 20.0,
    seed_base: int = 9001,
) -> tuple[list[int], Path | None, list[list[int]]]:
    """Runs overlapping `k_win`-district Rust `--ultra` sub-solves to escape macro traps.

    Every discovered district inside each window is mapped back to full-state VTD indices and
    dumped to `regional_pool.jsonl` for downstream iterative Column Generation, and any stitched
    plan strictly beating the full-state incumbent is immediately accepted.
    """
    if g.seats < 7:
        return assign, None, []
    k_win = 5 if g.seats <= 9 else (6 if g.seats <= 20 else 7)
    max_windows = 4 if g.seats <= 10 else (6 if g.seats <= 20 else 8)

    cur = list(assign)
    windows = _select_regional_windows(g, cur, k_win=k_win, max_windows=max_windows)
    if not windows:
        return cur, None, []

    parent_dual = _read_parent_dual(graph_path)
    reg_dir = work / "regional"
    reg_dir.mkdir(parents=True, exist_ok=True)
    reg_pool_path = work / "regional_pool.jsonl"
    collected_assigns: list[list[int]] = []
    mapped_cols = 0

    with reg_pool_path.open("w", encoding="utf-8") as pool_fh:
        for wi, (win_ds, _init_simply_conn) in enumerate(windows):
            dset = set(win_ds)
            cur_d_adj: dict[int, set[int]] = defaultdict(set)
            for d1, d2, _ in _adjacent_district_pairs(g, cur):
                cur_d_adj[d1].add(d2)
                cur_d_adj[d2].add(d1)
            if not _is_subset_connected(cur_d_adj, dset):
                continue
            simply_conn = _is_subset_connected(cur_d_adj, set(range(g.seats)) - dset)
            sub_vtds = [v for v, ad in enumerate(cur) if ad in dset]
            if len(sub_vtds) < k_win * 3:
                continue
            sub_g_path = reg_dir / f"w{wi}_graph.txt"
            sub_geo_path = reg_dir / f"w{wi}_geoids.txt"
            sub_warm_path = reg_dir / f"w{wi}_warm.csv"
            sub_out_path = reg_dir / f"w{wi}_out.csv"
            sub_pool_path = reg_dir / f"w{wi}_pool.jsonl"

            _write_regional_subgraph_v3(
                g,
                sub_vtds,
                k_win,
                sub_g_path,
                sub_geo_path,
                parent_dual if simply_conn else None,
            )
            # Also save a local warm start for diagnostics/fallback, but solve FRESH from scratch
            # on even windows and warm-started on odd windows so we get BOTH basin discovery and polish!
            d_to_local = {d: i for i, d in enumerate(win_ds)}
            with sub_warm_path.open("w", encoding="utf-8", newline="") as fh:
                fh.write("GEOID20,District\n")
                for ov in sub_vtds:
                    fh.write(f"{g.geoids[ov]},{d_to_local[cur[ov]] + 1}\n")

            w_t0 = time.perf_counter()
            ok, _tail = _run_rust_solver(
                sub_g_path,
                sub_geo_path,
                sub_out_path,
                bin_path=bin_path,
                seed=seed_base + wi * 131,
                threads=threads,
                prove=False,
                deep=True,
                ultra=False,
                lns_seconds=per_window_seconds,
                trials=12,
                init_csv=sub_warm_path if (wi % 2 == 1) else None,
                dump_pool=sub_pool_path,
            )
            if not ok:
                continue

            # Map discovered window columns back to full-state VTD indices!
            win_cols = 0
            if sub_pool_path.exists():
                with sub_pool_path.open("r", encoding="utf-8") as sfh:
                    for line in sfh:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        loc_vtds = rec.get("vtds")
                        if not loc_vtds:
                            continue
                        full_vtds = [sub_vtds[int(idx)] for idx in loc_vtds]
                        pool_fh.write(json.dumps({"vtds": full_vtds}) + "\n")
                        mapped_cols += 1
                        win_cols += 1
            print(
                f"  [{st}] regional w{wi} ({[d + 1 for d in win_ds]}, dual={simply_conn}): "
                f"solved in {time.perf_counter() - w_t0:.1f}s (+{win_cols} cols)",
                flush=True,
            )

            # Stitch window winner back into full-state assignment and check strict feasibility!
            gid_to_local = {g.geoids[ov]: ov for ov in sub_vtds}
            cand = list(cur)
            valid_read = True
            with sub_out_path.open("r", encoding="utf-8") as cfh:
                hdr = cfh.readline()
                if not hdr:
                    valid_read = False
                for line in cfh:
                    parts = line.strip().split(",")
                    if len(parts) < 2:
                        continue
                    ov = gid_to_local.get(parts[0].strip())
                    if ov is None:
                        continue
                    ld = int(parts[1].strip()) - 1
                    if not (0 <= ld < k_win):
                        valid_read = False
                        break
                    cand[ov] = win_ds[ld]

            if valid_read and _is_fully_feasible(g, cand):
                collected_assigns.append(cand)
                old_mi = g.total_perimeter_miles(cur)
                new_mi = g.total_perimeter_miles(cand)
                if new_mi + 1e-4 < old_mi:
                    print(
                        f"  [{st}] regional w{wi} ({[d + 1 for d in win_ds]}, dual={simply_conn}): "
                        f"{old_mi:.4f} -> {new_mi:.4f} mi (saved {old_mi - new_mi:.4f} mi)",
                        flush=True,
                    )
                    cur = cand

    if mapped_cols > 0:
        print(
            f"  [{st}] regional windows finished ({len(windows)} windows, "
            f"+{mapped_cols} full-state pool columns)",
            flush=True,
        )
        return cur, reg_pool_path, collected_assigns
    return cur, None, collected_assigns


def solve_one_state(
    st: str,
    *,
    data_dir: Path = DATA_DIR,
    out_dir: Path = OUTPUTS_DIR,
    bin_path: Path = BIN_PATH,
    threads: int = 8,
    seeds: list[int] | None = None,
    lns_seconds: float | None = None,
    trials: int | None = None,
    ultra: bool = True,
    run_regional: bool = True,
    regional_seconds: float = 20.0,
    run_set_partition: bool = True,
    max_cols: int = 60000,
    run_mip_polish: bool = True,
    run_water_dinic: bool = True,
    dra_check: bool = True,
    baseline_dir: Path | None = None,
    split_noncontig: bool = False,
) -> dict[str, Any]:
    """Executes the full Dec 15 FAQ solve + regional + iterative CG + MIP polish + DRA verify loop."""
    t0 = time.perf_counter()
    st = st.upper()
    info = STATES[st]
    sdir = state_data_dir(st, data_dir)
    if not (sdir / "graph.txt").exists():
        ingest_state(st, data_dir=data_dir, split_noncontig=split_noncontig)

    g = load_graph_v3(st, data_dir)
    work = out_dir / "_work" / st
    work.mkdir(parents=True, exist_ok=True)
    final_csv = out_dir / upload_csv_filename(st)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior_verified_mi = float("inf")
    prior_verify: dict[str, Any] | None = None
    best_assign: list[int] | None = None
    best_mi = float("inf")
    extra_assigns: list[list[int]] = []

    def _try_accept_assign(cand: list[int], tag: str) -> bool:
        nonlocal best_assign, best_mi
        if not _is_fully_feasible(g, cand):
            print(f"  [{st}] {tag}: REJECTED (infeasible on GraphV3)", flush=True)
            return False
        extra_assigns.append(list(cand))
        mi = g.total_perimeter_miles(cand)
        if mi + 1e-4 < best_mi:
            old = best_mi
            best_mi = mi
            best_assign = list(cand)
            delta = f" (saved {old - mi:.4f} mi)" if old < float("inf") else ""
            print(f"  [{st}] {tag}: NEW INCUMBENT = {mi:.4f} mi{delta}", flush=True)
            return True
        print(f"  [{st}] {tag}: feasible {mi:.4f} mi (not better than {best_mi:.4f} mi)", flush=True)
        return False

    # 0. Validate existing final_csv / baseline_dir CSV first (authoritative verify on inputs).
    for label, cand in (
        ("existing", final_csv),
        ("baseline", (baseline_dir / upload_csv_filename(st)) if baseline_dir else None),
    ):
        if cand is None or not cand.exists():
            continue
        v = verify_state(st, cand, data_dir=data_dir, verbose=False)
        if v["status"] != "PASS":
            print(f"  [{st}] {label}: REJECTED ({v['errors'][:2]})", flush=True)
            continue
        v_mi = float(v["dra_geod_mi"])
        if label == "existing" and v_mi < prior_verified_mi:
            prior_verified_mi = v_mi
            prior_verify = v
        try:
            a = load_csv_assignment(g, cand)
            _try_accept_assign(a, label)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{st}] {label}: could not load as VTD assignment ({exc})", flush=True)

    # 1. Rust v2.0.0 multi-seed solve (`--prove` for 2-seat states; `--ultra` + pool for K >= 3).
    is_2seat = info.seats == 2
    run_seeds = seeds if seeds is not None else ([42] if is_2seat else [42, 137, 2026])
    pool_paths: list[Path] = []
    seed_csvs: list[Path] = []
    graph_path = sdir / "graph.txt"
    geoids_path = sdir / "geoids.txt"

    rust_warm_csv: Path | None = None
    if best_assign is not None:
        rust_warm_csv = work / "warm_nodes.csv"
        _write_node_csv(g, best_assign, rust_warm_csv)

    for si, seed in enumerate(run_seeds):
        raw_out = work / f"rust_s{seed}_raw.csv"
        pool_out = None if is_2seat else (work / f"pool_s{seed}.jsonl")
        ok, tail = _run_rust_solver(
            graph_path,
            geoids_path,
            raw_out,
            bin_path=bin_path,
            seed=seed,
            threads=threads,
            prove=is_2seat,
            deep=not is_2seat,
            ultra=(ultra and not is_2seat),
            lns_seconds=lns_seconds,
            trials=trials,
            init_csv=rust_warm_csv if si == 0 else None,
            dump_pool=pool_out,
        )
        if not ok:
            print(f"  [{st}] rust seed={seed} failed:\n{tail}", file=sys.stderr, flush=True)
            continue
        node_assign = load_csv_assignment(g, raw_out)
        _try_accept_assign(node_assign, f"rust(seed={seed})")
        if pool_out is not None and pool_out.exists():
            pool_paths.append(pool_out)

    def _rust_polish_incumbent(tag: str, pol_seed: int) -> bool:
        if best_assign is None:
            return False
        pol_warm = work / f"{tag}_warm_nodes.csv"
        _write_node_csv(g, best_assign, pol_warm)
        pol_raw = work / f"{tag}_rust_polish_raw.csv"
        pol_pool = work / f"{tag}_polish_pool.jsonl"
        ok_p, _ = _run_rust_solver(
            graph_path,
            geoids_path,
            pol_raw,
            bin_path=bin_path,
            seed=pol_seed,
            threads=threads,
            prove=False,
            deep=False,
            ultra=True,
            polish_only=True,
            lns_seconds=lns_seconds or 45.0,
            trials=None,
            init_csv=pol_warm,
            dump_pool=pol_pool,
        )
        if pol_pool.exists():
            pool_paths.append(pol_pool)
        if ok_p:
            return _try_accept_assign(load_csv_assignment(g, pol_raw), f"{tag}_rust_polish")
        return False

    # 2. Rolling overlapping regional sub-solves for K >= 7 (escapes global macro traps & adds columns).
    if run_regional and not is_2seat and g.seats >= 7 and best_assign is not None:
        reg_assign, reg_pool, reg_cands = solve_regional_windows(
            st,
            g,
            best_assign,
            work,
            graph_path,
            bin_path=bin_path,
            threads=threads,
            per_window_seconds=regional_seconds,
        )
        for rc in reg_cands:
            extra_assigns.append(rc)
        reg_improved = False
        if reg_assign != best_assign:
            reg_improved = _try_accept_assign(reg_assign, "regional_windows")
        if reg_pool is not None and reg_pool.exists():
            pool_paths.append(reg_pool)
        if reg_improved:
            _rust_polish_incumbent("regional", pol_seed=6666)

    def _run_cg_and_rust_polish(round_tag: str, cg_time: float, pol_seed: int) -> bool:
        if not pool_paths and len(extra_assigns) < 2:
            return False
        cols = _load_columns(g, pool_paths, seed_csvs, max_cols=max_cols, extra_assigns=extra_assigns)
        sp_assign, _, sp_stats = solve_set_partition(
            g, cols, time_limit=cg_time, threads=threads, warm_assign=best_assign
        )
        if sp_assign is None:
            return False
        improved = _try_accept_assign(sp_assign, f"{round_tag}(cols={sp_stats.get('cols', 0)})")
        if improved:
            _rust_polish_incumbent(round_tag, pol_seed=pol_seed)
        return improved

    # 3. Iterative Column Generation Round 1 (Rust pools + regional pools).
    if run_set_partition and not is_2seat:
        _run_cg_and_rust_polish("cg_r1", cg_time=180.0, pol_seed=7777)

    # 4. Parallel warm-started MIP seam + MCD-contracted 3-district chain polish (K >= 3).
    mip_improved = False
    if run_mip_polish and not is_2seat and best_assign is not None:
        try:
            pol = polish_seams(
                g, best_assign, max_units=2800, per_pair_time=15.0, threads=threads
            )
            pol = polish_chains(
                g, pol, max_vtds=700, per_chain_time=20.0, threads=threads
            )
            if pol != best_assign:
                mip_improved = _try_accept_assign(pol, "polish_mip(seams+chain)")
        except Exception as exc:  # noqa: BLE001
            print(f"  [{st}] polish_mip warning: {exc}", file=sys.stderr, flush=True)

    # 5. Iterative Column Generation Round 2 (recombine post-polish & post-CG1 columns).
    if run_set_partition and not is_2seat and mip_improved and best_assign is not None:
        if _run_cg_and_rust_polish("cg_r2", cg_time=120.0, pol_seed=8888):
            if run_mip_polish:
                try:
                    pol2 = polish_seams(
                        g, best_assign, max_units=2800, per_pair_time=15.0, threads=threads
                    )
                    pol2 = polish_chains(
                        g, pol2, max_vtds=700, per_chain_time=20.0, threads=threads
                    )
                    if pol2 != best_assign:
                        _try_accept_assign(pol2, "polish_mip_r2(seams+chain)")
                except Exception as exc:  # noqa: BLE001
                    print(f"  [{st}] polish_mip_r2 warning: {exc}", file=sys.stderr, flush=True)

    # 6. FAQ 4 Tier 2 exact multi-VTD seam water-block Dinic polish (all states!).
    water_rows: dict[str, list[tuple[str, int]]] = {}
    pre_water_assign = list(best_assign) if best_assign is not None else None
    if run_water_dinic and best_assign is not None:
        try:
            w_assign, w_rows, w_saved = polish_water_blocks_dinic(
                st, g, best_assign, data_dir=data_dir
            )
            if (w_rows or w_assign != best_assign) and w_saved > 1e-4:
                best_assign = w_assign
                water_rows = w_rows
        except Exception as exc:  # noqa: BLE001
            print(f"  [{st}] water_dinic warning: {exc}", file=sys.stderr, flush=True)

    # 7. Authoritative final independent verification (including `--dra-check`!).
    best_verify: dict[str, Any] | None = prior_verify
    final_mi = prior_verified_mi
    if best_assign is not None:
        cand_csv = work / "final_candidate.csv"
        export_dra_csv(g, best_assign, cand_csv, extra_water_block_rows=water_rows)
        v = verify_state(st, cand_csv, data_dir=data_dir, verbose=False, dra_check=dra_check)
        if v["status"] != "PASS" and water_rows and pre_water_assign is not None:
            print(
                f"  [{st}] water_dinic candidate failed verify ({v['errors'][:2]}); "
                "falling back to pre-water incumbent",
                file=sys.stderr,
                flush=True,
            )
            export_dra_csv(g, pre_water_assign, cand_csv)
            v = verify_state(st, cand_csv, data_dir=data_dir, verbose=False, dra_check=dra_check)

        if v["status"] == "PASS":
            v_mi = float(v["dra_geod_mi"])
            if v_mi + 1e-4 < final_mi or not final_csv.exists():
                shutil.copy2(cand_csv, final_csv)
                final_mi = v_mi
                best_verify = v
                print(
                    f"  [{st}] PROMOTED VERIFIED PASS (dra_check={dra_check}): {v_mi:.4f} mi "
                    f"(splits={v['splits']}/{v['split_limit']}, dev={v['max_dev_pct']:.4f}%)",
                    flush=True,
                )
            else:
                print(
                    f"  [{st}] VERIFIED PASS {v_mi:.4f} mi (keeping existing {final_mi:.4f} mi)",
                    flush=True,
                )
        else:
            print(
                f"  [{st}] FINAL VERIFY FAILED ({v['errors'][:3]})",
                file=sys.stderr,
                flush=True,
            )

    summary = {
        "state": st,
        "seats": info.seats,
        "status": best_verify["status"] if best_verify else "FAIL",
        "dra_geod_mi": final_mi if best_verify else None,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "verify": best_verify,
    }
    (work / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[worker] {st} FINISHED in {summary['elapsed_sec']:.1f}s | "
        f"status={summary['status']} | perim={summary['dra_geod_mi']}",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end Dec 15 FAQ state solver worker.")
    parser.add_argument("states", nargs="+", help="State abbreviations to solve")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seeds", type=str, help="Comma-separated seed list (e.g., 42,137,2026)")
    parser.add_argument("--lns-seconds", type=float, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--no-ultra", action="store_true")
    parser.add_argument("--no-regional", action="store_true")
    parser.add_argument("--regional-seconds", type=float, default=20.0)
    parser.add_argument("--no-set-partition", action="store_true")
    parser.add_argument("--max-cols", type=int, default=60000)
    parser.add_argument("--no-mip-polish", action="store_true")
    parser.add_argument("--no-water-dinic", action="store_true")
    parser.add_argument("--no-dra-check", action="store_true")
    parser.add_argument("--split-noncontig", action="store_true")
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--bin", type=Path, default=BIN_PATH)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    failed = 0
    for st in args.states:
        res = solve_one_state(
            st,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            bin_path=args.bin,
            threads=args.threads,
            seeds=seeds,
            lns_seconds=args.lns_seconds,
            trials=args.trials,
            ultra=not args.no_ultra,
            run_regional=not args.no_regional,
            regional_seconds=args.regional_seconds,
            run_set_partition=not args.no_set_partition,
            max_cols=args.max_cols,
            run_mip_polish=not args.no_mip_polish,
            run_water_dinic=not args.no_water_dinic,
            dra_check=not args.no_dra_check,
            baseline_dir=args.baseline_dir,
            split_noncontig=args.split_noncontig,
        )
        if res["status"] != "PASS":
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
