#!/usr/bin/env python3
"""End-to-end state solver orchestrator for local and Hetzner EPYC waves.

Pipeline per state:
1. Ensure `data/<ST>/graph.txt` v3 is ingested.
2. Run `least-perimeter` v2.0.0 across multiple seeds (`--prove` for 2-seat states, `--ultra` +
   `--dump-pool` for K >= 3 states), optionally warm-starting from a verified baseline CSV.
3. Combine all discovered district pools via `set_partition_ultra.py` (minimal-cycle lazy cuts).
4. Polish the incumbent via `polish_mip.py --mode all` (seams + 3-district chains + FAQ 4 water Dinic).
5. Gate EVERY candidate strictly through independent raw-data `verify.py` — only verified `PASS`
   solutions with strictly lower WGS84 geodesic perimeter are promoted to `outputs/<Name>_<ST>.csv`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ingest import ingest_state
from polish_mip import polish_chains, polish_seams, polish_water_blocks_dinic
from set_partition_ultra import _load_columns, solve_set_partition
from state_config import (
    BIN_PATH,
    DATA_DIR,
    OUTPUTS_DIR,
    STATES,
    TWO_SEAT_STATES,
    export_dra_csv,
    load_csv_assignment,
    load_graph_v3,
    state_data_dir,
    upload_csv_filename,
)
from verify import verify_state


def _run_rust_solver(
    st: str,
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
    run_set_partition: bool = True,
    run_mip_polish: bool = True,
    run_water_dinic: bool = True,
    baseline_dir: Path | None = None,
    split_noncontig: bool = False,
) -> dict[str, Any]:
    """Executes the full Dec 15 FAQ solve + verify + polish loop for state `st`."""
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

    best_mi = float("inf")
    best_verify: dict[str, Any] | None = None
    best_raw_csv: Path | None = None

    def _try_accept(cand_csv: Path, tag: str) -> bool:
        nonlocal best_mi, best_verify, best_raw_csv
        if not cand_csv.exists():
            return False
        v = verify_state(st, cand_csv, data_dir=data_dir, verbose=False)
        if v["status"] != "PASS":
            print(f"  [{st}] {tag}: REJECTED ({v['errors'][:2]})", flush=True)
            return False
        mi = float(v["dra_geod_mi"])
        if mi + 1e-4 < best_mi:
            old = best_mi
            best_mi = mi
            best_verify = v
            best_raw_csv = work / "incumbent.csv"
            if cand_csv.resolve() != best_raw_csv.resolve():
                shutil.copy2(cand_csv, best_raw_csv)
            if cand_csv.resolve() != final_csv.resolve():
                shutil.copy2(cand_csv, final_csv)
            delta = f" (saved {old - mi:.4f} mi)" if old < float("inf") else ""
            print(
                f"  [{st}] {tag}: NEW VERIFIED PASS = {mi:.4f} mi{delta} "
                f"(splits={v['splits']}/{v['split_limit']}, dev={v['max_dev_pct']:.4f}%)",
                flush=True,
            )
            return True
        print(f"  [{st}] {tag}: PASS {mi:.4f} mi (not better than {best_mi:.4f} mi)", flush=True)
        return False

    # 0. Check existing final_csv or baseline_dir CSV first (accept ONLY if it passes Dec 15 FAQ!).
    for label, cand in (
        ("existing", final_csv),
        ("baseline", (baseline_dir / upload_csv_filename(st)) if baseline_dir else None),
    ):
        if cand is not None and cand.exists():
            _try_accept(cand, label)

    # 1. Rust v2.0.0 multi-seed solve (exact `--prove` for 2-seat states; `--ultra` + pool for K>=3).
    is_2seat = info.seats == 2
    run_seeds = seeds if seeds is not None else ([42] if is_2seat else [42, 137, 2026])
    pool_paths: list[Path] = []
    seed_csvs: list[Path] = []
    graph_path = sdir / "graph.txt"
    geoids_path = sdir / "geoids.txt"

    # Note: for VA enclaves or split_noncontig, Rust outputs node-ID CSVs; convert via export_dra_csv
    # before feeding to independent raw-data verify.py!
    needs_export_map = bool(g.meta.get("supernode_expansion") or g.meta.get("comp_to_blocks"))

    # If we already have a verified incumbent, prepare a node-level warm-start CSV for Rust.
    rust_warm_csv: Path | None = None
    if best_raw_csv is not None:
        try:
            w_assign = load_csv_assignment(g, best_raw_csv)
            rust_warm_csv = work / "warm_nodes.csv"
            with rust_warm_csv.open("w", encoding="utf-8", newline="") as fh:
                fh.write("GEOID20,District\n")
                for gid, d0 in zip(g.geoids, w_assign):
                    fh.write(f"{gid},{d0 + 1}\n")
        except Exception:
            rust_warm_csv = None

    for si, seed in enumerate(run_seeds):
        raw_out = work / f"rust_s{seed}_raw.csv"
        dra_out = work / f"rust_s{seed}.csv"
        pool_out = None if is_2seat else (work / f"pool_s{seed}.jsonl")
        ok, tail = _run_rust_solver(
            st,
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
        if needs_export_map:
            node_assign = load_csv_assignment(g, raw_out)
            export_dra_csv(g, node_assign, dra_out)
        else:
            shutil.copy2(raw_out, dra_out)
        _try_accept(dra_out, f"rust(seed={seed})")
        seed_csvs.append(dra_out)
        if pool_out is not None and pool_out.exists():
            pool_paths.append(pool_out)

    # 2. Master Set-Partitioning MIP across all accumulated Rust district pools (K >= 3).
    if run_set_partition and not is_2seat and pool_paths:
        if best_raw_csv is not None and best_raw_csv not in seed_csvs:
            seed_csvs.append(best_raw_csv)
        cols = _load_columns(g, pool_paths, seed_csvs, max_cols=24000)
        sp_assign, _, sp_stats = solve_set_partition(
            g, cols, time_limit=180.0, threads=threads
        )
        if sp_assign is not None:
            sp_csv = work / "set_partition.csv"
            export_dra_csv(g, sp_assign, sp_csv)
            if _try_accept(sp_csv, f"set_partition(cols={sp_stats.get('cols', 0)})"):
                # Polish the newly assembled cross-basin winner with Rust 2-opt/3-opt/Pass-H LNS!
                sp_warm = work / "sp_warm_nodes.csv"
                with sp_warm.open("w", encoding="utf-8", newline="") as fh:
                    fh.write("GEOID20,District\n")
                    for gid, d0 in zip(g.geoids, sp_assign):
                        fh.write(f"{gid},{d0 + 1}\n")
                sp_pol_raw = work / "sp_rust_polish_raw.csv"
                sp_pol_dra = work / "sp_rust_polish.csv"
                pol_cmd = [
                    str(bin_path),
                    "--graph",
                    str(graph_path),
                    "--geoids",
                    str(geoids_path),
                    "--init-csv",
                    str(sp_warm),
                    "--polish-only",
                    "--ultra",
                    "--lns-seconds",
                    f"{(lns_seconds or 45.0):.1f}",
                    "--threads",
                    str(threads),
                    "--seed",
                    "7777",
                    "--out",
                    str(sp_pol_raw),
                ]
                proc = subprocess.run(pol_cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and sp_pol_raw.exists():
                    if needs_export_map:
                        export_dra_csv(g, load_csv_assignment(g, sp_pol_raw), sp_pol_dra)
                    else:
                        shutil.copy2(sp_pol_raw, sp_pol_dra)
                    _try_accept(sp_pol_dra, "rust_post_sp_polish")

    # 3. Unified MIP seam + chain polish (K >= 3).
    if run_mip_polish and not is_2seat and best_raw_csv is not None:
        try:
            cur_assign = load_csv_assignment(g, best_raw_csv)
            pol = polish_seams(g, cur_assign, max_units=2800, per_pair_time=15.0, threads=threads)
            pol = polish_chains(g, pol, max_vtds=700, per_chain_time=20.0, threads=threads)
            if pol != cur_assign:
                mip_csv = work / "mip_polished.csv"
                export_dra_csv(g, pol, mip_csv)
                _try_accept(mip_csv, "polish_mip(seams+chain)")
        except Exception as exc:  # noqa: BLE001
            print(f"  [{st}] polish_mip warning: {exc}", file=sys.stderr, flush=True)

    # 4. FAQ 4 Tier 2 exact seam water-block Dinic polish (all states, including 2-seat states!).
    if run_water_dinic and best_raw_csv is not None:
        try:
            cur_assign = load_csv_assignment(g, best_raw_csv)
            w_rows, w_saved = polish_water_blocks_dinic(st, g, cur_assign, data_dir=data_dir)
            if w_rows and w_saved > 1e-4:
                w_csv = work / "water_dinic.csv"
                export_dra_csv(g, cur_assign, w_csv, extra_water_block_rows=w_rows)
                _try_accept(w_csv, f"water_dinic({len(w_rows)} VTDs)")
        except Exception as exc:  # noqa: BLE001
            print(f"  [{st}] water_dinic warning: {exc}", file=sys.stderr, flush=True)

    summary = {
        "state": st,
        "seats": info.seats,
        "status": best_verify["status"] if best_verify else "FAIL",
        "dra_geod_mi": best_mi if best_verify else None,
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
    parser.add_argument("--no-set-partition", action="store_true")
    parser.add_argument("--no-mip-polish", action="store_true")
    parser.add_argument("--no-water-dinic", action="store_true")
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
            run_set_partition=not args.no_set_partition,
            run_mip_polish=not args.no_mip_polish,
            run_water_dinic=not args.no_water_dinic,
            baseline_dir=args.baseline_dir,
            split_noncontig=args.split_noncontig,
        )
        if res["status"] != "PASS":
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
