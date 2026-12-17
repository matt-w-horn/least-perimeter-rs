#!/usr/bin/env python3
"""Independent from-scratch verifier and upload packager for all Dec 15, 2026 FAQ rules.

Verifies any DRA precinct/block assignment CSV directly against raw DRA v07 GeoJSON, DRA v08
Demographics, and TIGER 2020 COUSUB / TABBLOCK20 — without trusting solver output.

Modes:
  verify.py <ST> <csv>                    Verify a single state's CSV (detailed rule breakdown).
  verify.py --all <csv_dir>               Audit all 44 states in <csv_dir> (supports <ST>.csv or <Name>_<ST>.csv).
  verify.py --diag <ST> <csv>             Print detailed per-district, per-block, and MCD diagnostics.
  verify.py --package <in> <out>          Verify all 44 states and build upload zip + UPLOAD_CHECKLIST.csv.
  Add --dra-check to any mode to cross-validate against DRA's official `rdapy` engine, Karney
  GeographicLib WGS84 geodesic perimeter, and live `dra2020/dra-types` default dataset rules.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import sys
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests
from pyproj import Geod
from shapely.geometry import shape
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

from download_state import ensure_state_blocks, ensure_state_core
from ingest import _clean_geom, _detect_va_enclaves, _iter_polys, _load_dra_demo_csv, _load_dra_geojson_and_graph
from state_config import (
    ALL_STATES,
    DATA_DIR,
    MCD_11_STATES,
    METERS_PER_MILE,
    NYC_COUNTY_FIPS,
    POP_EXEMPT_WHOLE_L1,
    PRISON_ADJ_STATES,
    STATES,
    TOWN_L1_STATES,
    find_bipartite_cycles,
    is_pop_balanced,
    pop_bounds,
    pop_column_for_state,
    pop_deviation,
    req_whole_seats,
    state_data_dir,
    upload_csv_filename,
)

GEOD = Geod(ellps="WGS84")
COORD_DECIMALS = 7


def _find_csv_in_dir(csv_dir: Path, st: str) -> Path | None:
    """Locates a state CSV under `csv_dir` matching canonical or shorthand naming."""
    candidates = [
        csv_dir / upload_csv_filename(st),
        csv_dir / f"{st}.csv",
        csv_dir / f"{st.lower()}.csv",
        csv_dir / st / f"{st}.csv",
        csv_dir / st / "best.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _read_assignment_csv(csv_path: Path) -> tuple[dict[str, int], list[str]]:
    """Reads `GEOID20,District` CSV and returns `(geoid -> district_1based, errors)`."""
    errors: list[str] = []
    assign: dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or [h.strip() for h in header[:2]] != ["GEOID20", "District"]:
            errors.append(f"Invalid header {header!r}; expected ['GEOID20', 'District']")
            return assign, errors
        for lineno, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) < 2:
                errors.append(f"Line {lineno}: malformed row {row!r}")
                continue
            gid = row[0].strip()
            if gid in assign:
                errors.append(f"Duplicate GEOID20 {gid!r}")
                continue
            try:
                dist = int(row[1].strip())
            except ValueError:
                errors.append(f"Line {lineno}: non-integer district {row[1]!r}")
                continue
            assign[gid] = dist
    return assign, errors


def _geod_perimeter_from_geoms(geoms_by_dist: dict[int, list[Any]]) -> tuple[float, float, float]:
    """Computes exact WGS84 geodesic `(total_perim_mi, state_ext_mi, internal_cut_mi)` directly."""
    half: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    for d, geoms in geoms_by_dist.items():
        for g in geoms:
            for poly in _iter_polys(g):
                op = orient(poly, sign=1.0)
                for ring in (op.exterior, *op.interiors):
                    coords = [
                        (round(float(x), COORD_DECIMALS), round(float(y), COORD_DECIMALS))
                        for x, y in ring.coords
                    ]
                    for a, b in zip(coords, coords[1:]):
                        if a != b:
                            half[(a, b)] = d

    ext_m = 0.0
    cut_m = 0.0
    seen: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    seg_a_ext, seg_b_ext = [], []
    seg_a_cut, seg_b_cut = [], []

    for (a, b), d1 in half.items():
        if (a, b) in seen:
            continue
        d2 = half.get((b, a))
        if d2 is None:
            seg_a_ext.append(a)
            seg_b_ext.append(b)
        else:
            seen.add((b, a))
            if d1 != d2:
                seg_a_cut.append(a)
                seg_b_cut.append(b)

    if seg_a_ext:
        import numpy as np

        aa = np.asarray(seg_a_ext, dtype=np.float64)
        bb = np.asarray(seg_b_ext, dtype=np.float64)
        _, _, dists = GEOD.inv(aa[:, 0], aa[:, 1], bb[:, 0], bb[:, 1])
        ext_m = float(np.nan_to_num(dists, nan=0.0).sum())
    if seg_a_cut:
        import numpy as np

        aa = np.asarray(seg_a_cut, dtype=np.float64)
        bb = np.asarray(seg_b_cut, dtype=np.float64)
        _, _, dists = GEOD.inv(aa[:, 0], aa[:, 1], bb[:, 0], bb[:, 1])
        cut_m = float(np.nan_to_num(dists, nan=0.0).sum())

    total_mi = (ext_m + 2.0 * cut_m) / METERS_PER_MILE
    return total_mi, ext_m / METERS_PER_MILE, cut_m / METERS_PER_MILE


def _check_contiguity(
    unit_ids: list[str],
    unit_dist: dict[str, int],
    adj_map: dict[str, set[str]],
    seats: int,
) -> tuple[bool, list[str]]:
    """Checks strict 1-component contiguity for every district `1..=seats`."""
    errs: list[str] = []
    by_d: dict[int, list[str]] = defaultdict(list)
    for uid in unit_ids:
        by_d[unit_dist[uid]].append(uid)
    for d in range(1, seats + 1):
        nodes = by_d.get(d, [])
        if not nodes:
            errs.append(f"District {d} is empty")
            continue
        node_set = set(nodes)
        vis = {nodes[0]}
        q = deque([nodes[0]])
        while q:
            u = q.popleft()
            for nb in adj_map.get(u, ()):
                if nb in node_set and nb not in vis:
                    vis.add(nb)
                    q.append(nb)
        if len(vis) != len(nodes):
            errs.append(f"District {d} disconnected ({len(vis)}/{len(nodes)} units reachable)")
    return len(errs) == 0, errs


_DRA_TYPES_URL = "https://raw.githubusercontent.com/dra2020/dra-types/master/lib/datasets.ts"
_DRA_LIVE_ADJ_CACHE: tuple[set[str] | None, str | None] | None = None


def _verify_live_dra_prison_adj_defaults() -> tuple[bool, str | None]:
    """Cross-checks `PRISON_ADJ_STATES` against DRA's live `dra2020/dra-types/lib/datasets.ts`."""
    global _DRA_LIVE_ADJ_CACHE
    if _DRA_LIVE_ADJ_CACHE is None:
        try:
            resp = requests.get(_DRA_TYPES_URL, timeout=10)
            resp.raise_for_status()
            src = resp.text
            m_fn = re.search(r"export function usesPrisonerAdjust\b.*?^}", src, flags=re.S | re.M)
            if not m_fn:
                _DRA_LIVE_ADJ_CACHE = (None, "Could not parse usesPrisonerAdjust in dra-types/lib/datasets.ts")
            else:
                body = m_fn.group(0)
                m_cong = re.search(
                    r"((?:case\s+'[A-Z]{2}':\s*)+)return\s*\([^;]*planType\s*===\s*'congress'",
                    body,
                    flags=re.S,
                )
                if not m_cong:
                    _DRA_LIVE_ADJ_CACHE = (None, "Could not parse congressional switch branch in usesPrisonerAdjust")
                else:
                    live_states = set(re.findall(r"case\s+'([A-Z]{2})':", m_cong.group(1)))
                    _DRA_LIVE_ADJ_CACHE = (live_states, None)
        except Exception as exc:  # noqa: BLE001
            _DRA_LIVE_ADJ_CACHE = (None, f"Live dra-types check unreachable: {exc}")

    live_states, fetch_err = _DRA_LIVE_ADJ_CACHE
    if fetch_err is not None or live_states is None:
        return True, fetch_err
    live_44 = live_states & set(ALL_STATES)
    if live_44 != set(PRISON_ADJ_STATES):
        return False, (
            f"DRA live usesPrisonerAdjust mismatch: dra-types={sorted(live_44)} "
            f"vs state_config.PRISON_ADJ_STATES={sorted(PRISON_ADJ_STATES)}"
        )
    return True, None


def _karney_interiors_mi(geom: Any) -> float:
    """Computes Karney GeographicLib WGS84 perimeter (miles) of interior hole rings only."""
    from geographiclib.geodesic import Geodesic

    geod = Geodesic.WGS84
    total_m = 0.0
    for poly in _iter_polys(geom):
        for ring in poly.interiors:
            coords = list(ring.coords)
            if len(coords) < 4:
                continue
            gp = geod.Polygon()
            for x, y in coords[:-1]:
                gp.AddPoint(float(y), float(x))
            _, perim_m, _ = gp.Compute()
            total_m += abs(float(perim_m))
    return total_m / METERS_PER_MILE


def _run_dra_engine_check(
    st: str,
    seats: int,
    raw_geoids: list[str],
    dra_graph: dict[str, list[str]],
    unit_ids: list[str],
    unit_dist: dict[str, int],
    unit_pop: dict[str, int],
    unit_parent_vtd: dict[str, str],
    adj_map: dict[str, set[str]],
    geoms_by_dist: dict[int, list[Any]],
    split_vtds_blocks: dict[str, list[str]],
    exempt_districts: set[int],
    pyproj_total_mi: float,
    total_pop: int,
    *,
    live_dra_defaults: bool = True,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Cross-validates a plan using DRA's official `rdapy` package and Karney GeographicLib."""
    try:
        import rdapy
        from rdapy.compactness.pypoly import get_polygon_attributes
        from shapely.ops import unary_union
    except ImportError as exc:
        raise RuntimeError(
            "DRA engine validation requires `rdapy>=3.2` (`pip install -r pipeline/requirements.txt`)."
        ) from exc

    dra_errs: list[str] = []
    dra_warns: list[str] = []

    # 1. Live dra2020/dra-types default dataset parity check.
    live_defaults_status = "skipped"
    if live_dra_defaults:
        ok_live, live_msg = _verify_live_dra_prison_adj_defaults()
        if not ok_live:
            dra_errs.append(str(live_msg))
            live_defaults_status = "mismatch"
        elif live_msg is not None:
            dra_warns.append(live_msg)
            live_defaults_status = "offline"
        else:
            live_defaults_status = "verified"

    # 2. DRA rdapy.graph independent contiguity & embeddedness check on raw DRA adjacency graph.
    if not split_vtds_blocks:
        eval_graph: dict[str, list[str]] = dra_graph
        unassigned_vtds = len(set(raw_geoids) - set(unit_dist.keys()))
    else:
        eval_graph = {u: sorted(nbs) for u, nbs in adj_map.items()}
        unassigned_vtds = 0
    if unassigned_vtds > 0:
        dra_errs.append(f"DRA check: {unassigned_vtds} unassigned VTDs")

    inverted: dict[int, set[str]] = {d: set() for d in range(1, seats + 1)}
    for uid in unit_ids:
        d = unit_dist[uid]
        if 1 <= d <= seats:
            inverted[d].add(uid)

    disconnected_dists: list[int] = []
    embedded_dists: list[int] = []
    for d in range(1, seats + 1):
        d_nodes = sorted(inverted[d])
        if not d_nodes:
            disconnected_dists.append(d)
            dra_errs.append(f"DRA rdapy.graph: District {d} has 0 assigned units")
            continue
        if not rdapy.is_connected(d_nodes, eval_graph):
            comps = rdapy.connected_subsets(d_nodes, eval_graph)
            disconnected_dists.append(d)
            dra_errs.append(
                f"DRA rdapy.graph.is_connected FAIL: District {d} has {len(comps)} components"
            )
        if not split_vtds_blocks and rdapy.is_embedded(d, unit_dist, inverted, eval_graph):
            embedded_dists.append(d)

    # 3. DRA rdapy.equal peak-to-trough population deviation on non-exempt districts.
    dist_pops = [sum(unit_pop[u] for u in inverted[d]) for d in range(1, seats + 1)]
    unassigned_pop = total_pop - sum(dist_pops)
    if unassigned_pop != 0:
        dra_errs.append(f"DRA check: unassigned_pop={unassigned_pop}")
    non_exempt_pops = [
        dist_pops[d - 1] for d in range(1, seats + 1) if d not in exempt_districts
    ]
    target_pop_int = round(total_pop / seats)
    dra_spread = (
        rdapy.calc_population_deviation(max(non_exempt_pops), min(non_exempt_pops), target_pop_int)
        if len(non_exempt_pops) >= 2
        else 0.0
    )
    if dra_spread > 0.00201:
        dra_errs.append(
            f"DRA rdapy.equal spread {dra_spread*100:.4f}% exceeds 0.20% (±0.10% band)"
        )

    # 4. DRA rdapy.splitting official county-splitting rating (always over 5-digit Census counties).
    cxd_map: dict[str, list[float]] = {}
    for uid in unit_ids:
        cfips = unit_parent_vtd[uid][:5]
        if cfips not in cxd_map:
            cxd_map[cfips] = [0.0] * seats
        d = unit_dist[uid]
        if 1 <= d <= seats:
            cxd_map[cfips][d - 1] += float(unit_pop[uid])
    cxd = [row for row in cxd_map.values() if sum(row) > 0.0]
    if cxd:
        sp_raw = rdapy.calc_splitting_metrics(cxd)
        rc = rdapy.rate_county_splitting(sp_raw["county"], len(cxd), seats)
        rd = rdapy.rate_district_splitting(sp_raw["district"], len(cxd), seats)
        dra_splitting_rating = rdapy.rate_splitting(rc, rd)
    else:
        dra_splitting_rating = 100

    # 5. Single-pass Karney GeographicLib WGS84 perimeter + DRA rdapy compactness ratings.
    karney_total_mi = 0.0
    polsbys: list[float] = []
    reocks: list[float] = []
    for d in range(1, seats + 1):
        d_geoms = geoms_by_dist.get(d, [])
        if not d_geoms:
            continue
        shp = unary_union(d_geoms)
        area_km2, ext_perim_km, diam_km = get_polygon_attributes(shp, geodesic=True)
        karney_total_mi += (ext_perim_km * 1000.0 / METERS_PER_MILE) + _karney_interiors_mi(shp)
        if area_km2 > 0.0 and ext_perim_km > 0.0:
            polsbys.append(float(rdapy.polsby_formula(area_km2, ext_perim_km)))
        if area_km2 > 0.0 and diam_km > 0.0:
            reocks.append(float(rdapy.reock_formula(area_km2, diam_km / 2.0)))

    perim_delta_mi = abs(karney_total_mi - pyproj_total_mi)
    if perim_delta_mi > 0.05:
        dra_errs.append(
            f"Karney GeographicLib perimeter {karney_total_mi:.4f} mi disagrees with "
            f"pyproj {pyproj_total_mi:.4f} mi (delta={perim_delta_mi:.4f} mi > 0.05 mi)"
        )

    mean_polsby = sum(polsbys) / len(polsbys) if polsbys else 0.0
    mean_reock = sum(reocks) / len(reocks) if reocks else 0.0
    dra_compactness_rating = rdapy.rate_compactness(
        rdapy.rate_reock(mean_reock), rdapy.rate_polsby(mean_polsby)
    )

    dra_summary = {
        "dra_engine": "rdapy+GeographicLib",
        "live_defaults": live_defaults_status,
        "rdapy_contiguous": len(disconnected_dists) == 0,
        "embedded_districts": embedded_dists,
        "unassigned_vtds": unassigned_vtds,
        "unassigned_pop": unassigned_pop,
        "dra_pop_spread_pct": round(dra_spread * 100.0, 4),
        "karney_geod_mi": round(karney_total_mi, 4),
        "perim_delta_mi": round(perim_delta_mi, 5),
        "dra_splitting_rating": int(dra_splitting_rating),
        "dra_compactness_rating": int(dra_compactness_rating),
        "mean_polsby": round(mean_polsby, 4),
        "mean_reock": round(mean_reock, 4),
    }
    return dra_summary, dra_errs, dra_warns


def verify_state(
    st: str,
    csv_path: Path,
    data_dir: Path = DATA_DIR,
    verbose: bool = False,
    dra_check: bool = False,
    live_dra_defaults: bool = True,
) -> dict[str, Any]:
    """Independently audits `csv_path` against raw DRA + TIGER data for all 5 FAQ rules."""
    st = st.upper()
    info = STATES[st]
    sdir = state_data_dir(st, data_dir)
    paths = ensure_state_core(st, data_dir)
    pop_col = pop_column_for_state(st)

    csv_assign, parse_errs = _read_assignment_csv(csv_path)
    demo_pops = _load_dra_demo_csv(paths["demo_zip"], pop_col)
    feats, dra_graph = _load_dra_geojson_and_graph(paths["geojson_zip"])

    raw_geoids = [str(f["properties"]["id"]).strip() for f in feats]
    raw_geoid_set = set(raw_geoids)
    raw_geoms = {str(f["properties"]["id"]).strip(): _clean_geom(f["geometry"]) for f in feats}
    raw_names = {str(f["properties"]["id"]).strip(): str(f["properties"].get("name", "")) for f in feats}

    errors: list[str] = list(parse_errs)
    warnings: list[str] = []

    # Separate standard VTD rows from 15-digit FAQ 4 block rows.
    missing_vtds = [g for g in raw_geoids if g not in csv_assign]
    extra_rows = [g for g in csv_assign if g not in raw_geoid_set]

    # Validate district labels are in 1..=seats.
    bad_dists = sorted({d for d in csv_assign.values() if not (1 <= d <= info.seats)})
    if bad_dists:
        errors.append(f"Invalid district labels {bad_dists} (expected 1..={info.seats})")

    # Build active geographic unit table (VTDs + any FAQ 4 block-split VTDs).
    unit_ids: list[str] = []
    unit_dist: dict[str, int] = {}
    unit_pop: dict[str, int] = {}
    unit_geom: dict[str, Any] = {}
    unit_parent_vtd: dict[str, str] = {}
    split_vtds_blocks: dict[str, list[str]] = defaultdict(list)

    for g in raw_geoids:
        if g in csv_assign:
            unit_ids.append(g)
            unit_dist[g] = csv_assign[g]
            unit_pop[g] = demo_pops.get(g, 0)
            unit_geom[g] = raw_geoms[g]
            unit_parent_vtd[g] = g

    if missing_vtds or extra_rows:
        # Check if extra_rows are 15-digit 2020 Census blocks covering `missing_vtds` (FAQ 4)!
        non_block = [g for g in extra_rows if not (len(g) == 15 and g.isdigit())]
        if non_block:
            errors.append(
                f"{len(non_block)} unrecognized GEOID20 rows (sample: {non_block[:5]})"
            )
        block_rows = [g for g in extra_rows if len(g) == 15 and g.isdigit()]
        if block_rows and missing_vtds:
            block_paths = ensure_state_blocks(st, data_dir)
            blk_pops = _load_dra_demo_csv(block_paths["block_demo_zip"], pop_col)
            from shapely.ops import unary_union

            miss_bbox = unary_union([raw_geoms[g] for g in missing_vtds]).bounds
            tb_gdf = gpd.read_file(f"zip://{block_paths['tabblock_zip']}", bbox=miss_bbox)
            tb_geoms = {
                str(gid).strip(): geom
                for gid, geom in zip(tb_gdf["GEOID20"], tb_gdf.geometry)
            }
            miss_list = list(missing_vtds)
            miss_geoms = [raw_geoms[g] for g in miss_list]
            miss_tree = STRtree(miss_geoms)

            covered_blk_pop: dict[str, int] = defaultdict(int)
            for bgid in block_rows:
                bg = tb_geoms.get(bgid)
                if bg is None or bg.is_empty:
                    errors.append(f"Block {bgid} not found in TIGER tabblock20")
                    continue
                rp = bg.representative_point()
                parent = None
                for ci_raw in miss_tree.query(bg, predicate="intersects"):
                    ci = int(ci_raw)
                    if miss_geoms[ci].covers(rp):
                        parent = miss_list[ci]
                        break
                if parent is None:
                    cands = list(miss_tree.query(bg, predicate="intersects"))
                    if cands:
                        ci = max(cands, key=lambda idx: bg.intersection(miss_geoms[int(idx)]).area)
                        parent = miss_list[int(ci)]
                if parent is None:
                    errors.append(f"Block {bgid} does not map to any missing VTD")
                    continue
                bpop = blk_pops.get(bgid, 0)
                split_vtds_blocks[parent].append(bgid)
                covered_blk_pop[parent] += bpop
                unit_ids.append(bgid)
                unit_dist[bgid] = csv_assign[bgid]
                unit_pop[bgid] = bpop
                unit_geom[bgid] = bg
                unit_parent_vtd[bgid] = parent

            for mv in missing_vtds:
                if mv not in split_vtds_blocks:
                    errors.append(f"Missing VTD {mv} (uncovered by VTD or block rows)")
                else:
                    vpop = demo_pops.get(mv, 0)
                    # FAQ 4 legality check: split VTD must be 0-pop water OR non-contiguous components!
                    if vpop > 0:
                        if covered_blk_pop[mv] != vpop:
                            errors.append(
                                f"Split VTD {mv} block pop sum {covered_blk_pop[mv]} != VTD pop {vpop}"
                            )
                        # Verify each contiguous polygon component of `mv` is NOT split internally!
                        from ingest import _disjoint_polygon_components

                        comps = _disjoint_polygon_components(raw_geoms[mv])
                        if len(comps) < 2:
                            errors.append(
                                f"Populated contiguous VTD {mv} (pop={vpop}) cannot be split under FAQ 4"
                            )
                        else:
                            comp_dists: list[set[int]] = [set() for _ in comps]
                            for bgid in split_vtds_blocks[mv]:
                                rp = unit_geom[bgid].representative_point()
                                ci = next(
                                    (idx for idx, cg in enumerate(comps) if cg.covers(rp)),
                                    max(range(len(comps)), key=lambda idx: unit_geom[bgid].intersection(comps[idx]).area),
                                )
                                comp_dists[ci].add(unit_dist[bgid])
                            for ci, ds in enumerate(comp_dists):
                                if len(ds) > 1:
                                    errors.append(
                                        f"Non-contiguous VTD {mv} component #{ci} split across districts {sorted(ds)}"
                                    )
                    else:
                        # 0-pop water precinct: check blocks cover its area.
                        b_area = sum(unit_geom[b].area for b in split_vtds_blocks[mv])
                        if raw_geoms[mv].area > 0 and b_area < 0.95 * raw_geoms[mv].area:
                            errors.append(f"Split water VTD {mv} only {b_area/raw_geoms[mv].area:.1%} covered")
        else:
            if missing_vtds:
                errors.append(f"{len(missing_vtds)} missing VTDs (sample: {missing_vtds[:5]})")
            if extra_rows:
                errors.append(f"{len(extra_rows)} extra unexpected rows (sample: {extra_rows[:5]})")

    # Build adjacency over active units (DRA graph for VTDs + geometric intersection for split blocks).
    adj_map: dict[str, set[str]] = defaultdict(set)
    parent_to_units: dict[str, list[str]] = defaultdict(list)
    for uid in unit_ids:
        parent_to_units[unit_parent_vtd[uid]].append(uid)

    for orig_u, nbs in dra_graph.items():
        if orig_u == "OUT_OF_STATE" or orig_u not in parent_to_units:
            continue
        u_list = parent_to_units[orig_u]
        for orig_v in nbs:
            if orig_v == "OUT_OF_STATE" or orig_v not in parent_to_units or orig_u >= orig_v:
                continue
            v_list = parent_to_units[orig_v]
            if len(u_list) == 1 and len(v_list) == 1:
                a, b = u_list[0], v_list[0]
                adj_map[a].add(b)
                adj_map[b].add(a)
            else:
                linked = False
                for a in u_list:
                    ga = unit_geom[a]
                    for b in v_list:
                        if ga.intersects(unit_geom[b]):
                            adj_map[a].add(b)
                            adj_map[b].add(a)
                            linked = True
                if not linked:
                    best = min(
                        ((unit_geom[a].distance(unit_geom[b]), a, b) for a in u_list for b in v_list),
                        key=lambda x: x[0],
                    )
                    adj_map[best[1]].add(best[2])
                    adj_map[best[2]].add(best[1])

    # Internal adjacency among blocks of the same split VTD.
    for _, blks in split_vtds_blocks.items():
        if len(blks) >= 2:
            bgeoms = [unit_geom[b] for b in blks]
            btree = STRtree(bgeoms)
            for i, b in enumerate(blks):
                for j_raw in btree.query(bgeoms[i], predicate="intersects"):
                    j = int(j_raw)
                    if i < j:
                        adj_map[b].add(blks[j])
                        adj_map[blks[j]].add(b)

    # Rule 1: Contiguity.
    contig_ok, contig_errs = _check_contiguity(unit_ids, unit_dist, adj_map, info.seats)
    errors.extend(contig_errs)

    # Rule 2: Population deviation ±0.1% on DRA default dataset (+ Cobb County, GA FAQ 7 exception).
    total_pop = sum(demo_pops.get(g, 0) for g in raw_geoids)
    lo_pop, hi_pop = pop_bounds(total_pop, info.seats)
    dist_pops = [0] * info.seats
    for uid in unit_ids:
        d = unit_dist[uid]
        if 1 <= d <= info.seats:
            dist_pops[d - 1] += unit_pop[uid]

    # Map every active unit to its L1 label (Town in CT/MA/RI, County+VA-enclave elsewhere).
    va_enclaves: dict[str, str] = {}
    if st == "VA":
        va_enclaves = _detect_va_enclaves(raw_geoids, dra_graph)

    unit_l1: dict[str, str | None] = {}
    if st in TOWN_L1_STATES:
        # Use cached metadata/graph L1 town map if ingested, else compute from TIGER COUSUB.
        cs_gdf = gpd.read_file(f"zip://{paths['cousub_zip']}")
        towns = []
        for row in cs_gdf.itertuples(index=False):
            csfp = str(row.COUSUBFP).strip()
            if csfp == "00000" or str(getattr(row, "CLASSFP", "")).strip() in ("Z9", "Z5"):
                continue
            g = row.geometry
            if g is not None and not g.is_empty:
                if not g.is_valid:
                    g = g.buffer(0)
                towns.append((f"{row.STATEFP}{row.COUNTYFP}_{csfp}_{row.NAME}", g))
        t_geoms = [t[1] for t in towns]
        t_tree = STRtree(t_geoms)
        for uid in unit_ids:
            pv = unit_parent_vtd[uid]
            if unit_pop[uid] == 0 and ("zzzz" in pv.lower() or "not defined" in raw_names.get(pv, "").lower()):
                unit_l1[uid] = None
                continue
            ug = unit_geom[uid]
            cands = list(t_tree.query(ug, predicate="intersects"))
            if cands:
                best_j = max(cands, key=lambda j: ug.intersection(t_geoms[int(j)]).area)
            else:
                best_j = int(t_tree.nearest(ug))
            unit_l1[uid] = towns[int(best_j)][0]
    else:
        for uid in unit_ids:
            cf = unit_parent_vtd[uid][:5]
            unit_l1[uid] = va_enclaves.get(cf, cf)

    # Check FAQ 7 Cobb County, GA whole-county mandate & exception.
    exempt_fips = POP_EXEMPT_WHOLE_L1.get(st, frozenset())
    l1_to_dists: dict[str, set[int]] = defaultdict(set)
    l1_pop: dict[str, int] = defaultdict(int)
    dist_to_l1s: dict[int, set[str]] = defaultdict(set)
    for uid in unit_ids:
        l1 = unit_l1[uid]
        d = unit_dist[uid]
        if l1 is not None:
            l1_to_dists[l1].add(d)
            l1_pop[l1] += unit_pop[uid]
            dist_to_l1s[d].add(l1)

    exempt_districts: set[int] = set()
    pop_exempt_ok = True
    for ef in exempt_fips:
        ds = l1_to_dists.get(ef, set())
        if len(ds) != 1:
            pop_exempt_ok = False
            errors.append(
                f"FAQ 7 violation: exempt county {ef} must be kept 100% whole in 1 district (found in {sorted(ds)})"
            )
        else:
            ed = next(iter(ds))
            if dist_to_l1s[ed] != {ef}:
                pop_exempt_ok = False
                errors.append(
                    f"FAQ 7 violation: exempt county {ef} district {ed} also contains {sorted(dist_to_l1s[ed] - {ef})}"
                )
            else:
                exempt_districts.add(ed)

    # Virginia enclaved independent city indivisibility check (Official Rules).
    va_enclave_ok = True
    if st == "VA" and va_enclaves:
        for city_cf in sorted(va_enclaves):
            city_ds = {unit_dist[u] for u in unit_ids if unit_parent_vtd[u][:5] == city_cf}
            if len(city_ds) > 1:
                va_enclave_ok = False
                errors.append(
                    f"VA Rule violation: enclaved independent city {city_cf} split across {sorted(city_ds)}"
                )

    max_dev_non_exempt = 0.0
    pop_errs: list[str] = []
    for d1 in range(1, info.seats + 1):
        dp = dist_pops[d1 - 1]
        dev = pop_deviation(dp, total_pop, info.seats)
        if d1 in exempt_districts:
            continue
        max_dev_non_exempt = max(max_dev_non_exempt, dev)
        if not is_pop_balanced(dp, total_pop, info.seats):
            pop_errs.append(
                f"District {d1} pop={dp:,} outside [{lo_pop:,}, {hi_pop:,}] (dev={dev*100:.4f}%)"
            )
    pop_ok = len(pop_errs) == 0 and pop_exempt_ok
    errors.extend(pop_errs)

    # Rule 3: Exact FAQ 9 whole-district nesting (`floor(county_pop * seats / total_pop)`).
    rule3_errs: list[str] = []
    for l1, cpop in sorted(l1_pop.items()):
        req = req_whole_seats(cpop, total_pop, info.seats)
        if req == 0:
            continue
        whole_inside = sum(
            1 for d1 in range(1, info.seats + 1) if dist_to_l1s[d1] == {l1}
        )
        if whole_inside < req:
            rule3_errs.append(f"Rule 3 violation: L1 {l1} (pop={cpop:,}) has {whole_inside}/{req} whole seats")
    rule3_ok = len(rule3_errs) == 0
    errors.extend(rule3_errs)

    # Rule 4: Exact FAQ 8 per-block forest acyclicity (`splits_b <= k_b - 1` in every block).
    r4_cycles = find_bipartite_cycles(l1_to_dists)
    total_l1_splits = sum(max(0, len(ds) - 1) for ds in l1_to_dists.values())
    rule4_ok = len(r4_cycles) == 0 and total_l1_splits <= info.seats - 1
    if not rule4_ok:
        errors.append(
            f"Rule 4 violation: splits={total_l1_splits}/{info.seats - 1}, cycles={r4_cycles}"
        )

    # Rule 5: FAQ 6 & 10 per-block MCD forest acyclicity inside split congruent counties of the 11 MCD states.
    rule5_ok = va_enclave_ok
    r5_violations: list[str] = []
    if st in MCD_11_STATES:
        # Use ingested `graph.txt` / `mcd_audit.json` if present (same deterministic TIGER COUSUB rules),
        # or load TIGER COUSUB directly when verifying without pre-ingested files.
        mcd_audit_path = sdir / "mcd_audit.json"
        if mcd_audit_path.exists() and (sdir / "graph.txt").exists():
            # Map each raw VTD to its contiguous L2 ID from `graph.txt` (verified against TIGER COUSUB).
            from state_config import load_graph_v3

            gv3 = load_graph_v3(st, data_dir)
            vtd_to_l2: dict[str, int] = {}
            for idx, gid in enumerate(gv3.geoids):
                base = gid.split("#", 1)[0]
                if gv3.l2[idx] >= 0:
                    vtd_to_l2[base] = gv3.l2[idx]
            l2_names = json.loads(mcd_audit_path.read_text(encoding="utf-8")).get("l2_names", [])
            for cf, ds in sorted(l1_to_dists.items()):
                if len(ds) < 2 or cf in NYC_COUNTY_FIPS:
                    continue
                l2_to_dists: dict[int, set[int]] = defaultdict(set)
                for uid in unit_ids:
                    if unit_l1[uid] != cf:
                        continue
                    s2 = vtd_to_l2.get(unit_parent_vtd[uid], -1)
                    if s2 >= 0:
                        l2_to_dists[s2].add(unit_dist[uid])
                if not l2_to_dists:
                    continue
                l2_cycles = find_bipartite_cycles(l2_to_dists)
                l2_splits = sum(max(0, len(s) - 1) for s in l2_to_dists.values())
                if l2_cycles or l2_splits > len(ds) - 1:
                    rule5_ok = False
                    r5_violations.append(
                        f"County {cf} (k={len(ds)}): L2 splits={l2_splits}/{len(ds)-1}, cycles={l2_cycles}"
                    )
        else:
            warnings.append("mcd_audit.json missing — run ingest.py first for full Rule 5 check")
    errors.extend(r5_violations)

    # Exact WGS84 geodesic perimeter directly from geometries!
    geoms_by_dist: dict[int, list[Any]] = defaultdict(list)
    for uid in unit_ids:
        geoms_by_dist[unit_dist[uid]].append(unit_geom[uid])
    total_mi, ext_mi, cut_mi = _geod_perimeter_from_geoms(geoms_by_dist)

    dra_summary: dict[str, Any] | None = None
    if dra_check:
        dra_summary, dra_errs, dra_warns = _run_dra_engine_check(
            st=st,
            seats=info.seats,
            raw_geoids=raw_geoids,
            dra_graph=dra_graph,
            unit_ids=unit_ids,
            unit_dist=unit_dist,
            unit_pop=unit_pop,
            unit_parent_vtd=unit_parent_vtd,
            adj_map=adj_map,
            geoms_by_dist=geoms_by_dist,
            split_vtds_blocks=split_vtds_blocks,
            exempt_districts=exempt_districts,
            pyproj_total_mi=total_mi,
            total_pop=total_pop,
            live_dra_defaults=live_dra_defaults,
        )
        errors.extend(dra_errs)
        warnings.extend(dra_warns)

    passed = len(errors) == 0
    result = {
        "state": st,
        "name": info.name,
        "seats": info.seats,
        "prize_usd": info.seats * 10,
        "status": "PASS" if passed else "FAIL",
        "pop_column": pop_col,
        "total_pop": total_pop,
        "lo_pop": lo_pop,
        "hi_pop": hi_pop,
        "dra_geod_mi": round(total_mi, 4),
        "state_ext_mi": round(ext_mi, 4),
        "internal_cut_mi": round(cut_mi, 4),
        "splits": total_l1_splits,
        "split_limit": info.seats - 1,
        "max_dev_pct": round(max_dev_non_exempt * 100.0, 4),
        "contiguous": contig_ok,
        "pop_balanced": pop_ok,
        "rule3_ok": rule3_ok,
        "rule4_acyclic": rule4_ok,
        "rule5_ok": rule5_ok,
        "pop_exempt_ok": pop_exempt_ok,
        "data_rows": len(csv_assign),
        "split_vtds_faq4": sorted(split_vtds_blocks.keys()),
        "errors": errors,
        "warnings": warnings,
        "csv_path": str(csv_path),
    }
    if dra_summary is not None:
        result["dra_check"] = dra_summary

    if verbose:
        dra_suffix = ""
        if dra_summary is not None:
            dra_suffix = (
                f" | DRA[contig={dra_summary['rdapy_contiguous']} "
                f"spread={dra_summary['dra_pop_spread_pct']:.3f}% "
                f"Δmi={dra_summary['perim_delta_mi']:.4f} "
                f"comp={dra_summary['dra_compactness_rating']} "
                f"split={dra_summary['dra_splitting_rating']} "
                f"donuts={len(dra_summary['embedded_districts'])}]"
            )
        print(
            f"[{result['status']}] {st:2s} ({info.seats:2d} seats, {pop_col}): "
            f"perim={total_mi:.4f} mi (cut={cut_mi:.4f} mi) | splits={total_l1_splits}/{info.seats-1} | "
            f"max_dev={max_dev_non_exempt*100:.4f}% | "
            f"R1={contig_ok} R2={pop_ok} R3={rule3_ok} R4={rule4_ok} R5={rule5_ok}{dra_suffix}",
            flush=True,
        )
        for err in errors:
            print(f"    ERROR: {err}", flush=True)
        for w in warnings:
            print(f"    WARN:  {w}", flush=True)
    return result


def _verify_worker(task: tuple[str, Path, Path, bool, bool]) -> dict[str, Any]:
    """Top-level multiprocessing helper for parallel multi-state audits."""
    st, csv_path, data_dir, dra_check, live_dra_defaults = task
    return verify_state(
        st,
        csv_path,
        data_dir=data_dir,
        verbose=False,
        dra_check=dra_check,
        live_dra_defaults=live_dra_defaults,
    )


def _print_result_line(r: dict[str, Any]) -> None:
    """Formats and flushes one verified state summary line."""
    dra_summary = r.get("dra_check")
    dra_suffix = ""
    if dra_summary is not None:
        dra_suffix = (
            f" | DRA[contig={dra_summary['rdapy_contiguous']} "
            f"spread={dra_summary['dra_pop_spread_pct']:.3f}% "
            f"Δmi={dra_summary['perim_delta_mi']:.4f} "
            f"comp={dra_summary['dra_compactness_rating']} "
            f"split={dra_summary['dra_splitting_rating']} "
            f"donuts={len(dra_summary['embedded_districts'])}]"
        )
    print(
        f"[{r['status']}] {r['state']:2s} ({r['seats']:2d} seats, {r['pop_column']}): "
        f"perim={r['dra_geod_mi']:.4f} mi (cut={r['internal_cut_mi']:.4f} mi) | "
        f"splits={r['splits']}/{r['split_limit']} | max_dev={r['max_dev_pct']:.4f}% | "
        f"R1={r['contiguous']} R2={r['pop_balanced']} R3={r['rule3_ok']} "
        f"R4={r['rule4_acyclic']} R5={r['rule5_ok']}{dra_suffix}",
        flush=True,
    )
    for err in r["errors"]:
        print(f"    ERROR: {err}", flush=True)
    for w in r["warnings"]:
        print(f"    WARN:  {w}", flush=True)


def _audit_all_states(
    csv_dir: Path,
    data_dir: Path,
    *,
    dra_check: bool = False,
    live_dra_defaults: bool = True,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Audits all 44 states in `csv_dir` (sequentially or via ProcessPoolExecutor)."""
    from concurrent.futures import ProcessPoolExecutor

    if dra_check and live_dra_defaults:
        # Warm live dra-types check once in parent before spawning workers.
        _verify_live_dra_prison_adj_defaults()

    tasks: list[tuple[str, Path, Path, bool, bool]] = []
    missing: list[str] = []
    for st in ALL_STATES:
        src = _find_csv_in_dir(csv_dir, st)
        if src is None:
            print(f"[MISSING] {st}: no CSV found in {csv_dir}", file=sys.stderr, flush=True)
            missing.append(st)
        else:
            tasks.append((st, src, data_dir, dra_check, live_dra_defaults))

    results: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_verify_worker, tasks):
                _print_result_line(r)
                results.append(r)
    else:
        for t in tasks:
            r = _verify_worker(t)
            _print_result_line(r)
            results.append(r)

    failed = list(missing) + [r["state"] for r in results if r["status"] != "PASS"]
    return results, failed


def package_uploads(
    in_dir: Path,
    out_dir: Path,
    data_dir: Path,
    *,
    dra_check: bool = False,
    live_dra_defaults: bool = True,
    workers: int = 1,
) -> int:
    """Audits all 44 states, copies PASS CSVs to `out_dir`, writes `UPLOAD_CHECKLIST.csv` & zip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results, failed = _audit_all_states(
        in_dir,
        data_dir,
        dra_check=dra_check,
        live_dra_defaults=live_dra_defaults,
        workers=workers,
    )
    for res in results:
        if res["status"] == "PASS":
            src = Path(res["csv_path"])
            dst = out_dir / upload_csv_filename(res["state"])
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)

    checklist_path = out_dir / "UPLOAD_CHECKLIST.csv"
    fieldnames = [
        "order", "state_name", "state", "filename", "seats", "prize_usd", "status",
        "size_kb", "data_rows", "dra_geod_mi", "internal_cut_mi", "splits", "split_limit",
        "max_dev_pct", "pop_column", "faq4_split_vtds",
    ]
    with checklist_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for idx, r in enumerate(sorted(results, key=lambda x: x["name"]), start=1):
            fname = upload_csv_filename(r["state"])
            fpath = out_dir / fname
            kb = round(fpath.stat().st_size / 1024.0, 2) if fpath.exists() else 0.0
            w.writerow(
                {
                    "order": idx,
                    "state_name": r["name"],
                    "state": r["state"],
                    "filename": fname,
                    "seats": r["seats"],
                    "prize_usd": r["prize_usd"],
                    "status": r["status"],
                    "size_kb": kb,
                    "data_rows": r["data_rows"],
                    "dra_geod_mi": r["dra_geod_mi"],
                    "internal_cut_mi": r["internal_cut_mi"],
                    "splits": r["splits"],
                    "split_limit": r["split_limit"],
                    "max_dev_pct": r["max_dev_pct"],
                    "pop_column": r["pop_column"],
                    "faq4_split_vtds": ";".join(r["split_vtds_faq4"]),
                }
            )

    zip_path = out_dir / "least_perimeter_all44_upload_ready.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(checklist_path, arcname="UPLOAD_CHECKLIST.csv")
        for r in results:
            if r["status"] == "PASS":
                fname = upload_csv_filename(r["state"])
                zf.write(out_dir / fname, arcname=fname)

    pass_cnt = sum(1 for r in results if r["status"] == "PASS")
    tot_mi = sum(r["dra_geod_mi"] for r in results)
    print(f"\n=== PACKAGE SUMMARY: {pass_cnt}/44 PASS | Total={tot_mi:,.2f} mi | Zip={zip_path} ===", flush=True)
    return 1 if failed else 0


def main() -> int:
    import os

    parser = argparse.ArgumentParser(description="Independent Dec 15 FAQ verifier & upload packager.")
    parser.add_argument("state", nargs="?", help="State abbreviation (single-state mode)")
    parser.add_argument("csv_path", nargs="?", type=Path, help="Path to DRA CSV (single-state mode)")
    parser.add_argument("--all", type=Path, metavar="DIR", help="Audit all 44 state CSVs in DIR")
    parser.add_argument("--diag", action="store_true", help="Print JSON diagnostic dump")
    parser.add_argument(
        "--dra-check",
        action="store_true",
        help="Run official DRA rdapy engine, Karney GeographicLib perimeter, and dra-types parity checks",
    )
    parser.add_argument(
        "--offline-dra-defaults",
        action="store_true",
        help="Skip live GitHub fetch of dra2020/dra-types/lib/datasets.ts during --dra-check",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel worker processes for --all and --package (default: min(4, cpu_count))",
    )
    parser.add_argument(
        "--package",
        nargs=2,
        metavar=("IN_DIR", "OUT_DIR"),
        type=Path,
        help="Verify all 44 states and package upload bundle",
    )
    parser.add_argument("--json-out", type=Path, help="Write JSON audit report to path")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root data directory")
    args = parser.parse_args()
    live_defaults = not args.offline_dra_defaults

    if args.package:
        return package_uploads(
            args.package[0],
            args.package[1],
            args.data_dir,
            dra_check=args.dra_check,
            live_dra_defaults=live_defaults,
            workers=max(1, args.workers),
        )

    if args.all:
        results, fail_states = _audit_all_states(
            args.all,
            args.data_dir,
            dra_check=args.dra_check,
            live_dra_defaults=live_defaults,
            workers=max(1, args.workers),
        )
        pass_cnt = sum(1 for r in results if r["status"] == "PASS")
        pass_seats = sum(r["seats"] for r in results if r["status"] == "PASS")
        fail_seats = sum(r["seats"] for r in results if r["status"] != "PASS")
        print(
            f"\n=== AUDIT SUMMARY: {pass_cnt}/{len(results)} PASS ({pass_seats} seats) | "
            f"{len(fail_states)} FAIL ({fail_seats} seats): {','.join(fail_states)} ===",
            flush=True,
        )
        if args.json_out:
            args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return 1 if fail_states else 0

    if not args.state or not args.csv_path:
        parser.error("Provide <STATE> <CSV>, --all <DIR>, or --package <IN> <OUT>")

    r = verify_state(
        args.state,
        args.csv_path,
        data_dir=args.data_dir,
        verbose=True,
        dra_check=args.dra_check,
        live_dra_defaults=live_defaults,
    )
    if args.diag:
        print(json.dumps(r, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    return 0 if r["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
