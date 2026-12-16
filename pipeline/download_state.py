#!/usr/bin/env python3
"""Downloads and caches raw DRA v07/v08 VTD data and Census TIGER 2020 COUSUB / TABBLOCK20 files."""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from state_config import (
    ALL_STATES,
    DATA_DIR,
    MCD_11_STATES,
    STATES,
    TOWN_L1_STATES,
    state_data_dir,
)

DRA_VTD_BASE = "https://raw.githubusercontent.com/dra2020/vtd_data/master/2020_VTD"
DRA_BLOCK_DEMO_BASE = "https://data.dra2020.net/file/dra-block-data"
TIGER_COUSUB_BASE = "https://www2.census.gov/geo/tiger/TIGER2020/COUSUB"
TIGER_BLOCK_BASE = "https://www2.census.gov/geo/tiger/TIGER2020/TABBLOCK20"

# Optional local cache from earlier workspace downloads (reused without re-fetching if present).
SCRATCH_DEMO_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox"
    "/519f21aa-5768-498b-a7fa-f58fbe200507/scratch/demo_all"
)


def _download_file(url: str, dest: Path, timeout: int = 180) -> Path:
    """Streams `url` atomically to `dest` if not already cached."""
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest


def ensure_state_core(st: str, base_dir: Path | None = None) -> dict[str, Path]:
    """Ensures core DRA GeoJSON (v07), DRA Demographics (v08), and TIGER COUSUB (if needed) exist."""
    st = st.upper()
    info = STATES[st]
    raw = state_data_dir(st, base_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. DRA GeoJSON archive containing BOTH `.geojson` polygons AND `<ST>_2020_graph.json`.
    #    Note: v08 archives omitted the .geojson; some states use v07 and others v06.
    geo_dest: Path | None = None
    for ver in ("v07", "v06", "v05", "v04"):
        cand = raw / f"Geojson_{st}.{ver}.zip"
        if cand.exists() and cand.stat().st_size > 100:
            geo_dest = cand
            break
    if geo_dest is None:
        import zipfile

        for ver in ("v07", "v06", "v05", "v04"):
            cand = raw / f"Geojson_{st}.{ver}.zip"
            try:
                _download_file(f"{DRA_VTD_BASE}/{st}/Geojson_{st}.{ver}.zip", cand)
                with zipfile.ZipFile(cand) as zf:
                    if any(n.lower().endswith(".geojson") for n in zf.namelist()):
                        geo_dest = cand
                        break
                cand.unlink(missing_ok=True)
            except requests.HTTPError as exc:
                cand.unlink(missing_ok=True)
                if exc.response is not None and exc.response.status_code == 404:
                    continue
                raise
    if geo_dest is None:
        raise FileNotFoundError(f"Could not find DRA GeoJSON archive with .geojson for {st}")
    paths["geojson_zip"] = geo_dest

    # 2. DRA v08 Demographic archive (authoritative T_20_CENS_Total & T_20_CENS_ADJ_Total).
    demo_dest = raw / f"Demographic_Data_{st}.v08.zip"
    if not (demo_dest.exists() and demo_dest.stat().st_size > 100):
        scratch_cached = SCRATCH_DEMO_DIR / f"{st}.zip"
        if scratch_cached.exists() and scratch_cached.stat().st_size > 100:
            shutil.copy2(scratch_cached, demo_dest)
        else:
            _download_file(f"{DRA_VTD_BASE}/{st}/Demographic_Data_{st}.v08.zip", demo_dest)
    paths["demo_zip"] = demo_dest

    # 3. Census TIGER 2020 COUSUB for the 11 FAQ MCD states + 3 New England town-L1 states.
    if st in MCD_11_STATES or st in TOWN_L1_STATES:
        cousub_dest = raw / f"tl_2020_{info.fips}_cousub.zip"
        _download_file(f"{TIGER_COUSUB_BASE}/tl_2020_{info.fips}_cousub.zip", cousub_dest)
        paths["cousub_zip"] = cousub_dest

    return paths


def ensure_state_blocks(st: str, base_dir: Path | None = None) -> dict[str, Path]:
    """On-demand download of Census TIGER 2020 TABBLOCK20 + DRA v08 block demographics for FAQ 4."""
    st = st.upper()
    info = STATES[st]
    raw = state_data_dir(st, base_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    tb_dest = raw / f"tl_2020_{info.fips}_tabblock20.zip"
    _download_file(
        f"{TIGER_BLOCK_BASE}/tl_2020_{info.fips}_tabblock20.zip", tb_dest, timeout=300
    )

    bd_dest = raw / f"Demographic_Data_Block_{st}.v08.zip"
    _download_file(
        f"{DRA_BLOCK_DEMO_BASE}/Demographic_Data_Block_{st}.v08.zip", bd_dest, timeout=300
    )
    return {"tabblock_zip": tb_dest, "block_demo_zip": bd_dest}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download DRA & TIGER datasets for competition states.")
    parser.add_argument("states", nargs="*", help="State abbreviations (or --all)")
    parser.add_argument("--all", action="store_true", help="Download all 44 multi-district states")
    parser.add_argument("--blocks", action="store_true", help="Also fetch FAQ 4 TABBLOCK20 + DRA block data")
    parser.add_argument("--workers", type=int, default=6, help="Parallel download threads")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root data directory")
    args = parser.parse_args()

    targets = list(ALL_STATES) if args.all else [s.upper() for s in args.states]
    if not targets:
        parser.error("Specify state abbreviations or --all")

    def _run_one(st: str) -> str:
        ensure_state_core(st, args.data_dir)
        if args.blocks:
            ensure_state_blocks(st, args.data_dir)
        return st

    failed: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_run_one, st): st for st in targets}
        for fut in as_completed(futs):
            st = futs[fut]
            try:
                fut.result()
                print(f"[download] {st}: OK", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed.append((st, exc))
                print(f"[download] {st}: ERROR {exc}", file=sys.stderr, flush=True)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
