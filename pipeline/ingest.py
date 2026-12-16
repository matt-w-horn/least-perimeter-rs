#!/usr/bin/env python3
"""Ingests DRA v07 GeoJSON + DRA v08 Demographics + TIGER 2020 COUSUB/TABBLOCK20 into graph.txt v3.

Implements all Dec 15, 2026 Competition FAQ clarifications:
- FAQ 4 (Tier 1): Optional exact splitting of non-contiguous land VTDs into polygon components
  backed by 2020 Census `tabblock20` + DRA v08 block demographics.
- FAQ 5: Authoritative DRA default Congressional population (`T_20_CENS_ADJ_Total` in the 7
  prison-adjusted states: CA, MD, NJ, NV, PA, VA, WA; `T_20_CENS_Total` in the other 37).
- FAQ 6 & 10: Rule 5 MCD subdivisions ONLY in the 11 fully subdivided MCD states (excluding NYC's
  5 boroughs, unorganized territories, IL's 17 commission counties, and non-congruent counties),
  with cross-county municipalities split at county lines and non-contiguous MCDs split into
  separate contiguous L2 component IDs.
- Original Rules (VA): Auto-detects Virginia independent cities wholly surrounded by a single
  county and contracts each enclave into one atomic supernode merged into its surrounding county's L1.
- FAQ 7: Emits `POP_EXEMPT` trailer for Cobb County, GA (`13067`).
- FAQ 11: Single-metric WGS84 ellipsoid geodesic (`dra_geod`) edge/exterior weights and planar dual.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import Geod
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

from download_state import ensure_state_blocks, ensure_state_core
from state_config import (
    ALL_STATES,
    DATA_DIR,
    MCD_11_STATES,
    METERS_PER_MILE,
    NYC_COUNTY_FIPS,
    POP_EXEMPT_WHOLE_L1,
    STATES,
    TOWN_L1_STATES,
    pop_bounds,
    pop_column_for_state,
    state_data_dir,
)

GEOD = Geod(ellps="WGS84")
COORD_DECIMALS = 7
MCD_CONGRUENCE_THRESHOLD = 0.98
MCD_LAND_FRAC_MATCH = 0.95


def _load_dra_demo_csv(demo_zip: Path, pop_col: str) -> dict[str, int]:
    """Loads `{GEOID20: population}` from a DRA v08 demographic archive."""
    with zipfile.ZipFile(demo_zip) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV found in {demo_zip}")
        with zf.open(csv_names[0]) as raw_fh:
            reader = csv.DictReader(io.TextIOWrapper(raw_fh, encoding="utf-8-sig"))
            if reader.fieldnames is None or pop_col not in reader.fieldnames:
                raise ValueError(
                    f"Column {pop_col!r} missing from {demo_zip} ({reader.fieldnames})"
                )
            gid_col = next(
                (c for c in ("GEOID20", "GEOID", "id") if c in reader.fieldnames),
                None,
            )
            if gid_col is None:
                raise ValueError(
                    f"No GEOID column found in {demo_zip} ({reader.fieldnames})"
                )
            out: dict[str, int] = {}
            for row in reader:
                gid = row[gid_col].strip()
                out[gid] = int(round(float(row[pop_col] or 0)))
            return out


def _load_dra_geojson_and_graph(
    geojson_zip: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Loads sorted DRA GeoJSON features and DRA's official adjacency dict."""
    with zipfile.ZipFile(geojson_zip) as zf:
        geo_names = [n for n in zf.namelist() if n.lower().endswith(".geojson")]
        gr_names = [n for n in zf.namelist() if n.lower().endswith("_graph.json")]
        if not geo_names or not gr_names:
            raise ValueError(f"Expected .geojson and _graph.json inside {geojson_zip}")
        geo = json.loads(zf.read(geo_names[0]))
        graph = json.loads(zf.read(gr_names[0]))
    feats = sorted(geo["features"], key=lambda f: str(f["properties"]["id"]).strip())
    return feats, graph


def _clean_geom(raw_geom: dict[str, Any]) -> Polygon | MultiPolygon:
    g = shape(raw_geom)
    if not g.is_valid:
        g = g.buffer(0)
    if g.geom_type == "GeometryCollection":
        polys = [p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")]
        g = unary_union(polys) if polys else Polygon()
    return g


def _iter_polys(geom: Polygon | MultiPolygon) -> list[Polygon]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for p in geom.geoms if not p.is_empty and p.area > 0]


def _disjoint_polygon_components(geom: Polygon | MultiPolygon) -> list[Polygon | MultiPolygon]:
    """Groups polygon parts of `geom` into touching connected components."""
    polys = _iter_polys(geom)
    if len(polys) <= 1:
        return [geom]
    n = len(polys)
    tree = STRtree(polys)
    vis = [False] * n
    comps: list[Polygon | MultiPolygon] = []
    for s in range(n):
        if vis[s]:
            continue
        vis[s] = true_flag = True
        _ = true_flag
        q = deque([s])
        grp = []
        while q:
            u = q.popleft()
            grp.append(polys[u])
            for cand in tree.query(polys[u], predicate="intersects"):
                ci = int(cand)
                if not vis[ci]:
                    vis[ci] = True
                    q.append(ci)
        comps.append(grp[0] if len(grp) == 1 else MultiPolygon(grp))
    comps.sort(key=lambda p: -p.area)
    return comps


def _is_water_vtd(geoid: str, name: str, pop: int) -> bool:
    """Identifies unpopulated Census water precincts / water block groups."""
    if pop != 0:
        return False
    low = name.lower()
    if "zzzz" in geoid.lower() or "voting districts not defined" in low:
        return True
    # Block group water tracts: 12-digit GEOID where tract (chars 5..11) starts with '99'.
    if len(geoid) == 12 and geoid[5:7] == "99":
        return True
    return False


def _geod_lengths_batch(
    seg_a: list[tuple[float, float]], seg_b: list[tuple[float, float]]
) -> np.ndarray:
    """Vectorized WGS84 ellipsoid geodesic segment lengths in meters."""
    if not seg_a:
        return np.empty(0, dtype=np.float64)
    a_arr = np.asarray(seg_a, dtype=np.float64)
    b_arr = np.asarray(seg_b, dtype=np.float64)
    _, _, dists = GEOD.inv(a_arr[:, 0], a_arr[:, 1], b_arr[:, 0], b_arr[:, 1])
    return np.nan_to_num(dists, nan=0.0)


def _geom_geod_length(geom: Any) -> float:
    """Computes exact WGS84 geodesic length of a LineString/MultiLineString/GeometryCollection."""
    if geom.is_empty:
        return 0.0
    gtype = geom.geom_type
    if gtype == "LineString":
        return float(abs(GEOD.geometry_length(geom)))
    if gtype in ("MultiLineString", "GeometryCollection"):
        return sum(_geom_geod_length(sub) for sub in geom.geoms)
    return 0.0


def _extract_half_edges_and_dual(
    geoms: list[Polygon | MultiPolygon],
    dra_adj_pairs: set[tuple[int, int]],
) -> tuple[
    list[float],
    dict[tuple[int, int], float],
    list[tuple[float, float]],
    list[tuple[int, int, int, int, float]],
]:
    """Extracts exact WGS84 exterior/edge lengths and contracted planar dual from polygon rings.

    Every exterior polygon ring is oriented CCW (and interior hole rings CW) so every directed
    half-edge `(a -> b)` has its owning face strictly on the LEFT, guaranteeing globally consistent
    Discrete Green's Theorem flux orientation `(dv1, dv2, lf, rf, w)`.
    """
    n = len(geoms)
    half_edges: dict[tuple[tuple[float, float], tuple[float, float]], list[int]] = defaultdict(list)

    for idx, geom in enumerate(geoms):
        for poly in _iter_polys(geom):
            op = orient(poly, sign=1.0)
            for ring in (op.exterior, *op.interiors):
                coords = [(round(float(x), COORD_DECIMALS), round(float(y), COORD_DECIMALS)) for x, y in ring.coords]
                for a, b in zip(coords, coords[1:]):
                    if a != b:
                        half_edges[(a, b)].append(idx)

    # Pair opposite half-edges into oriented dual segments `(a, b, lf, rf)`.
    raw_segs: list[tuple[tuple[float, float], tuple[float, float], int, int]] = []
    seen_rev: set[tuple[tuple[float, float], tuple[float, float]]] = set()

    for (a, b), owners in half_edges.items():
        if (a, b) in seen_rev:
            continue
        rev = half_edges.get((b, a))
        if rev is not None:
            seen_rev.add((b, a))
            u = owners[0]
            v = rev[0]
            if u != v:
                if u < v:
                    raw_segs.append((a, b, u, v))
                else:
                    raw_segs.append((b, a, v, u))
        else:
            u = owners[0]
            raw_segs.append((a, b, u, -1))

    seg_lens = _geod_lengths_batch([s[0] for s in raw_segs], [s[1] for s in raw_segs])

    ext_w = [0.0] * n
    pair_w: dict[tuple[int, int], float] = defaultdict(float)
    for (a, b, lf, rf), w in zip(raw_segs, seg_lens):
        _ = (a, b)
        wf = float(w)
        if rf == -1:
            ext_w[lf] += wf
        else:
            pair_w[(lf, rf)] += wf

    # Fallback for any DRA-adjacent pair that shares a 1D border across a rare T-junction.
    for u, v in dra_adj_pairs:
        if (u, v) not in pair_w:
            inter = geoms[u].intersection(geoms[v])
            w_extra = _geom_geod_length(inter)
            pair_w[(u, v)] = w_extra
            if w_extra > 1e-3:
                # Avoid double-counting T-junction segments in exterior length.
                ext_w[u] = max(0.0, ext_w[u] - w_extra)
                ext_w[v] = max(0.0, ext_w[v] - w_extra)

    # Contract degree-2 chains along identical `(lf, rf)` boundaries into planar dual edges.
    pt_to_id: dict[tuple[float, float], int] = {}
    pts_xy: list[tuple[float, float]] = []
    seg_records: list[tuple[int, int, int, int, float]] = []

    for (a, b, lf, rf), w in zip(raw_segs, seg_lens):
        ia = pt_to_id.get(a)
        if ia is None:
            ia = len(pts_xy)
            pt_to_id[a] = ia
            pts_xy.append(a)
        ib = pt_to_id.get(b)
        if ib is None:
            ib = len(pts_xy)
            pt_to_id[b] = ib
            pts_xy.append(b)
        seg_records.append((ia, ib, lf, rf, float(w)))

    n_pts = len(pts_xy)
    inc: list[list[tuple[int, int, bool]]] = [[] for _ in range(n_pts)]
    for sid, (ia, ib, _, _, _) in enumerate(seg_records):
        inc[ia].append((sid, ib, True))
        inc[ib].append((sid, ia, False))

    is_junc = [False] * n_pts
    for p in range(n_pts):
        if len(inc[p]) != 2:
            is_junc[p] = True
            continue
        s0, _, f0 = inc[p][0]
        s1, _, f1 = inc[p][1]
        if s0 == s1:
            is_junc[p] = True
            continue
        _, _, l0, r0, _ = seg_records[s0]
        _, _, l1, r1, _ = seg_records[s1]
        # Walk direction entering p along s0 then leaving p along s1 must see identical (left, right).
        la, ra = (r0, l0) if f0 else (l0, r0)
        lb, rb = (l1, r1) if f1 else (r1, l1)
        if (la, ra) != (lb, rb):
            is_junc[p] = True

    vis_seg = [False] * len(seg_records)
    dv_map: dict[int, int] = {}
    dual_xy: list[tuple[float, float]] = []
    dual_edges: list[tuple[int, int, int, int, float]] = []

    def _get_dv(pid: int) -> int:
        res = dv_map.get(pid)
        if res is None:
            res = len(dual_xy)
            dv_map[pid] = res
            dual_xy.append(pts_xy[pid])
        return res

    # Pass 1: trace chains starting at junction vertices.
    for start_p in range(n_pts):
        if not is_junc[start_p]:
            continue
        for sid0, nb0, fwd0 in inc[start_p]:
            if vis_seg[sid0]:
                continue
            vis_seg[sid0] = True
            _, _, l0, r0, w0 = seg_records[sid0]
            lf, rf = (l0, r0) if fwd0 else (r0, l0)
            total_w = w0
            cur_p = nb0
            while not is_junc[cur_p]:
                nxt = None
                for sid_n, nb_n, _ in inc[cur_p]:
                    if not vis_seg[sid_n]:
                        nxt = (sid_n, nb_n)
                        break
                if nxt is None:
                    break
                sid_n, nb_n = nxt
                vis_seg[sid_n] = True
                total_w += seg_records[sid_n][4]
                cur_p = nb_n
            d1 = _get_dv(start_p)
            d2 = _get_dv(cur_p)
            dual_edges.append((d1, d2, lf, rf, total_w))

    # Pass 2: pure closed loops with zero junctions (1-edge enclaves or island outer rings).
    for sid0, (ia, ib, l0, r0, w0) in enumerate(seg_records):
        if vis_seg[sid0]:
            continue
        vis_seg[sid0] = True
        total_w = w0
        cur_p = ib
        while cur_p != ia:
            nxt = None
            for sid_n, nb_n, _ in inc[cur_p]:
                if not vis_seg[sid_n]:
                    nxt = (sid_n, nb_n)
                    break
            if nxt is None:
                break
            sid_n, nb_n = nxt
            vis_seg[sid_n] = True
            total_w += seg_records[sid_n][4]
            cur_p = nb_n
        d1 = _get_dv(ia)
        dual_edges.append((d1, d1, l0, r0, total_w))

    # Tag strictly interior holes (extra exterior loops inside a single dual-face component) as -4, -5, ...
    dual_edges = _tag_interior_holes(n, dual_xy, dual_edges)

    return ext_w, pair_w, dual_xy, dual_edges


def _tag_interior_holes(
    n_faces: int,
    dual_xy: list[tuple[float, float]],
    dual_edges: list[tuple[int, int, int, int, float]],
) -> list[tuple[int, int, int, int, float]]:
    """Keeps outer boundary loops as `-1` and tags interior holes per dual component as `< -3`."""
    fadj: list[list[int]] = [[] for _ in range(n_faces)]
    for _, _, lf, rf, _ in dual_edges:
        if lf >= 0 and rf >= 0 and lf != rf:
            fadj[lf].append(rf)
            fadj[rf].append(lf)

    fcomp = [-1] * n_faces
    cid = 0
    for s in range(n_faces):
        if fcomp[s] != -1:
            continue
        q = deque([s])
        fcomp[s] = cid
        while q:
            u = q.popleft()
            for nb in fadj[u]:
                if fcomp[nb] == -1:
                    fcomp[nb] = cid
                    q.append(nb)
        cid += 1

    # Group exterior edges (lf >= 0, rf == -1 or vice versa) by (fcomp, connected dv cycle).
    ext_by_comp: dict[int, list[int]] = defaultdict(list)
    for eid, (_, _, lf, rf, _) in enumerate(dual_edges):
        if (lf >= 0) ^ (rf >= 0):
            face = lf if lf >= 0 else rf
            ext_by_comp[fcomp[face]].append(eid)

    out = list(dual_edges)
    next_hole_id = -4
    for _, eids in ext_by_comp.items():
        if len(eids) <= 1:
            continue
        eadj: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for eid in eids:
            d1, d2, _, _, _ = dual_edges[eid]
            eadj[d1].append((d2, eid))
            eadj[d2].append((d1, eid))
        vis_e: set[int] = set()
        loops: list[tuple[float, list[int]]] = []
        for eid0 in eids:
            if eid0 in vis_e:
                continue
            loop_eids: list[int] = []
            d1_0 = dual_edges[eid0][0]
            q = deque([d1_0])
            vis_v = {d1_0}
            xs, ys = [dual_xy[d1_0][0]], [dual_xy[d1_0][1]]
            while q:
                u = q.popleft()
                for nb, ee in eadj[u]:
                    if ee not in vis_e:
                        vis_e.add(ee)
                        loop_eids.append(ee)
                    if nb not in vis_v:
                        vis_v.add(nb)
                        xs.append(dual_xy[nb][0])
                        ys.append(dual_xy[nb][1])
                        q.append(nb)
            bbox_span = (max(xs) - min(xs)) * (max(ys) - min(ys)) + sum(
                dual_edges[ee][4] for ee in loop_eids
            ) * 1e-12
            loops.append((bbox_span, loop_eids))

        if len(loops) <= 1:
            continue
        loops.sort(key=lambda item: -item[0])
        # Largest loop is the component's outer ring (-1); smaller loops are interior holes.
        for _, hole_eids in loops[1:]:
            hid = next_hole_id
            next_hole_id -= 1
            for eid in hole_eids:
                d1, d2, lf, rf, w = out[eid]
                out[eid] = (d1, d2, hid if lf < 0 else lf, hid if rf < 0 else rf, w)
    return out


def _detect_va_enclaves(
    geoids: list[str],
    dra_graph: dict[str, list[str]],
) -> dict[str, str]:
    """Detects Virginia independent cities wholly surrounded by a single county (Official Rules).

    Returns `{city_county_fips: surrounding_county_fips}`.
    """
    fips_to_gids: dict[str, list[str]] = defaultdict(list)
    gid_to_fips: dict[str, str] = {}
    for g in geoids:
        cf = g[:5]
        fips_to_gids[cf].append(g)
        gid_to_fips[g] = cf

    enclaves: dict[str, str] = {}
    for cf, gids in sorted(fips_to_gids.items()):
        # Virginia independent cities have COUNTYFP >= 510 (`51510`..`51840`).
        if int(cf[2:]) < 510:
            continue
        ext_counties: set[str] = set()
        touches_oos = False
        for g in gids:
            for nb in dra_graph.get(g, []):
                if nb == "OUT_OF_STATE":
                    touches_oos = True
                    break
                nf = gid_to_fips.get(nb)
                if nf is not None and nf != cf:
                    ext_counties.add(nf)
            if touches_oos:
                break
        if not touches_oos and len(ext_counties) == 1:
            host = next(iter(ext_counties))
            if int(host[2:]) < 510:
                enclaves[cf] = host
    return enclaves


def _assign_cousub_units(
    st: str,
    cousub_zip: Path,
    geoids: list[str],
    geoms: list[Polygon | MultiPolygon],
    pops: list[int],
    is_water: list[bool],
    county_fips_per_node: list[str],
    adj_pairs: set[tuple[int, int]],
) -> tuple[list[int], list[str], list[int], list[int], dict[str, Any]]:
    """Assigns Town-L1 (CT/MA/RI) or Rule 5 MCD L2 (11 MCD states) from TIGER 2020 COUSUB.

    Returns `(l1_ids, l1_names, l2_ids, l2_parent_l1, audit_dict)`.
    For TOWN_L1_STATES: `l2_ids` is all `-1` and `l1_ids` maps to towns (`-1` for 00000 water).
    For MCD_11_STATES: `l1_ids` maps to counties and `l2_ids` maps to contiguous governmental MCDs
    inside congruent counties only (excluding NYC, unorganized territories, and IL commission counties).
    """
    cs_gdf = gpd.read_file(f"zip://{cousub_zip}")
    # Filter to valid governmental/named subdivisions (drop 00000 water / Z9 / Z5 unorganized / S statistical).
    valid_rows = []
    for row in cs_gdf.itertuples(index=False):
        csfp = str(row.COUSUBFP).strip()
        classfp = str(getattr(row, "CLASSFP", "")).strip()
        funcstat = str(getattr(row, "FUNCSTAT", "")).strip()
        cf = f"{str(row.STATEFP).strip()}{str(row.COUNTYFP).strip()}"
        name = str(getattr(row, "NAME", "")).strip()
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        if csfp == "00000" or classfp in ("Z9", "Z5"):
            continue
        is_gov = classfp in ("C5", "T1", "T2", "T5", "T9")
        valid_rows.append((cf, csfp, name, classfp, funcstat, geom, is_gov))

    cs_geoms = [r[5] for r in valid_rows]
    tree = STRtree(cs_geoms)

    n = len(geoms)
    matched_idx = [-1] * n
    matched_frac = [0.0] * n

    for i, g in enumerate(geoms):
        if g.is_empty or g.area <= 0:
            continue
        cands = tree.query(g, predicate="intersects")
        best_j = -1
        best_ov = 0.0
        g_cf = county_fips_per_node[i]
        for j_raw in cands:
            j = int(j_raw)
            # FAQ 10: county boundaries take precedence — only match MCDs in the VTD's own county!
            if st in MCD_11_STATES and valid_rows[j][0] != g_cf:
                continue
            ov = g.intersection(cs_geoms[j]).area
            if ov > best_ov:
                best_ov = ov
                best_j = j
        if best_j >= 0:
            frac = best_ov / g.area
            if is_water[i] and frac < 0.25:
                continue
            matched_idx[i] = best_j
            matched_frac[i] = frac

    if st in TOWN_L1_STATES:
        town_key_to_id: dict[tuple[str, str], int] = {}
        l1_names: list[str] = []
        l1_ids = [-1] * n
        for i in range(n):
            if is_water[i]:
                l1_ids[i] = -1
                continue
            j = matched_idx[i]
            if j < 0:
                # Fallback: nearest town geometry for tiny coastal sliver VTDs.
                j = int(tree.nearest(geoms[i]))
            cf, csfp, name, *_ = valid_rows[j]
            key = (cf, csfp)
            tid = town_key_to_id.get(key)
            if tid is None:
                tid = len(l1_names)
                town_key_to_id[key] = tid
                l1_names.append(f"{cf}_{csfp}_{name}")
            l1_ids[i] = tid
        return l1_ids, l1_names, [-1] * n, [], {"mode": "town_l1", "n_towns": len(l1_names)}

    # MCD_11_STATES: build county L1 first, then audit per-county MCD coverage & congruence.
    unique_counties = sorted(set(county_fips_per_node))
    cf_to_l1 = {cf: idx for idx, cf in enumerate(unique_counties)}
    l1_ids = [cf_to_l1[cf] for cf in county_fips_per_node]

    county_nodes: dict[str, list[int]] = defaultdict(list)
    for i, cf in enumerate(county_fips_per_node):
        county_nodes[cf].append(i)

    # Check per-county congruence:
    # 1. Exclude NYC boroughs (FAQ 6).
    # 2. County must have >= 2 active governmental MCDs (C5/T1/T2/T5/T9), automatically excluding
    #    IL's 17 commission counties whose subdivisions are purely Z1 non-governmental Election Precincts.
    # 3. >= 95% of land VTDs must match a COUSUB with >= 90% area containment (accounts for DRA
    #    polygon simplification along coastal/river borders while catching incongruent city/county mixes).
    audit_counties: dict[str, Any] = {}
    congruent_counties: set[str] = set()
    for cf in unique_counties:
        nodes = county_nodes[cf]
        land_nodes = [i for i in nodes if not is_water[i]]
        if cf in NYC_COUNTY_FIPS:
            audit_counties[cf] = {"enabled": False, "reason": "nyc_excluded"}
            continue
        if not land_nodes:
            audit_counties[cf] = {"enabled": False, "reason": "no_land_vtds"}
            continue
        covered = [i for i in land_nodes if matched_idx[i] >= 0]
        congruent = [i for i in land_nodes if matched_idx[i] >= 0 and matched_frac[i] >= 0.90]
        distinct_mcds = {valid_rows[matched_idx[i]][1] for i in covered}
        distinct_gov_mcds = {valid_rows[matched_idx[i]][1] for i in covered if valid_rows[matched_idx[i]][6]}
        cov_ratio = len(covered) / len(land_nodes)
        cong_ratio = len(congruent) / len(land_nodes)
        ok = (
            len(distinct_gov_mcds) >= 2
            and cov_ratio >= 0.95
            and cong_ratio >= 0.85
        )
        if ok:
            congruent_counties.add(cf)
        audit_counties[cf] = {
            "enabled": ok,
            "land_vtds": len(land_nodes),
            "distinct_mcds": len(distinct_mcds),
            "gov_mcds": len(distinct_gov_mcds),
            "coverage_ratio": round(cov_ratio, 4),
            "congruence_ratio": round(cong_ratio, 4),
        }

    # Build node adjacency within each county to split non-contiguous MCDs into contiguous L2 IDs!
    node_adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in adj_pairs:
        node_adj[u].append(v)
        node_adj[v].append(u)

    l2_ids = [-1] * n
    l2_parent_l1: list[int] = []
    l2_names: list[str] = []

    for cf in unique_counties:
        if cf not in congruent_counties:
            continue
        c_idx = cf_to_l1[cf]
        mcd_groups: dict[str, list[int]] = defaultdict(list)
        for i in county_nodes[cf]:
            if is_water[i]:
                continue
            j = matched_idx[i]
            if j >= 0:
                mcd_groups[valid_rows[j][1]].append(i)

        for csfp, members in sorted(mcd_groups.items()):
            member_set = set(members)
            vis: set[int] = set()
            comp_num = 0
            for start in sorted(members):
                if start in vis:
                    continue
                comp: list[int] = []
                q = deque([start])
                vis.add(start)
                while q:
                    u = q.popleft()
                    comp.append(u)
                    for nb in node_adj[u]:
                        if nb in member_set and nb not in vis:
                            vis.add(nb)
                            q.append(nb)
                l2_id = len(l2_parent_l1)
                l2_parent_l1.append(c_idx)
                l2_names.append(f"{cf}_{csfp}#{comp_num}")
                for u in comp:
                    l2_ids[u] = l2_id
                comp_num += 1

    audit = {
        "mode": "mcd_11",
        "congruent_counties": len(congruent_counties),
        "total_counties": len(unique_counties),
        "n_l2_contiguous_units": len(l2_parent_l1),
        "counties": audit_counties,
        "l2_names": l2_names,
    }
    return l1_ids, unique_counties, l2_ids, l2_parent_l1, audit


def _split_noncontig_land_vtds(
    st: str,
    raw_dir: Path,
    pop_col: str,
    feats: list[dict[str, Any]],
    geoms: list[Polygon | MultiPolygon],
    pops: list[int],
    dra_graph: dict[str, list[str]],
) -> tuple[
    list[str],
    list[str],
    list[Polygon | MultiPolygon],
    list[int],
    list[tuple[float, float]],
    dict[str, list[str]],
    dict[str, list[str]],
    list[str],
]:
    """FAQ 4 Tier 1: splits multi-component non-contiguous land VTDs using 2020 Census blocks.

    Returns expanded `(node_ids, names, node_geoms, node_pops, centroids, node_adj_map,
    comp_to_blocks, split_vtd_list)`.
    """
    noncontig_indices: list[int] = []
    comp_lists: dict[int, list[Polygon | MultiPolygon]] = {}
    for i, (f, g, p) in enumerate(zip(feats, geoms, pops)):
        gid = str(f["properties"]["id"]).strip()
        name = str(f["properties"].get("name", ""))
        if _is_water_vtd(gid, name, p):
            continue
        comps = _disjoint_polygon_components(g)
        if len(comps) >= 2:
            noncontig_indices.append(i)
            comp_lists[i] = comps

    if not noncontig_indices:
        node_ids = [str(f["properties"]["id"]).strip() for f in feats]
        names = [str(f["properties"].get("name", "")) for f in feats]
        centroids = [
            (
                float(f["properties"].get("labelx", g.representative_point().x)),
                float(f["properties"].get("labely", g.representative_point().y)),
            )
            for f, g in zip(feats, geoms)
        ]
        return node_ids, names, geoms, pops, centroids, dra_graph, {}, []

    block_paths = ensure_state_blocks(st, raw_dir.parent.parent)
    block_pops = _load_dra_demo_csv(block_paths["block_demo_zip"], pop_col)

    # Read only blocks intersecting the bounding box of the non-contiguous VTDs.
    nc_union_bbox = unary_union([geoms[i] for i in noncontig_indices]).bounds
    blocks_gdf = gpd.read_file(
        f"zip://{block_paths['tabblock_zip']}", bbox=nc_union_bbox
    )
    blk_geoms = list(blocks_gdf.geometry)
    blk_ids = [str(x).strip() for x in blocks_gdf["GEOID20"]]
    blk_tree = STRtree(blk_geoms)

    node_ids: list[str] = []
    names: list[str] = []
    out_geoms: list[Polygon | MultiPolygon] = []
    out_pops: list[int] = []
    centroids: list[tuple[float, float]] = []
    comp_to_blocks: dict[str, list[str]] = {}
    orig_to_nodes: dict[str, list[int]] = {}
    actually_split: list[str] = []

    for i, (f, g, p) in enumerate(zip(feats, geoms, pops)):
        gid = str(f["properties"]["id"]).strip()
        name = str(f["properties"].get("name", ""))
        if i not in comp_lists:
            idx = len(node_ids)
            node_ids.append(gid)
            names.append(name)
            out_geoms.append(g)
            out_pops.append(p)
            centroids.append(
                (
                    float(f["properties"].get("labelx", g.representative_point().x)),
                    float(f["properties"].get("labely", g.representative_point().y)),
                )
            )
            orig_to_nodes[gid] = [idx]
            continue

        comps = comp_lists[i]
        # Find all blocks whose representative point lies inside this VTD, then assign to component.
        cand_blks = blk_tree.query(g, predicate="intersects")
        c_blks: list[list[str]] = [[] for _ in comps]
        c_pops = [0] * len(comps)
        assigned_any = 0
        for bj_raw in cand_blks:
            bj = int(bj_raw)
            bg = blk_geoms[bj]
            if bg is None or bg.is_empty:
                continue
            rp = bg.representative_point()
            if not g.covers(rp):
                continue
            assigned_any += 1
            best_c = -1
            for ci, cg in enumerate(comps):
                if cg.covers(rp):
                    best_c = ci
                    break
            if best_c < 0:
                best_c = max(range(len(comps)), key=lambda ci: bg.intersection(comps[ci]).area)
            bgid = blk_ids[bj]
            c_blks[best_c].append(bgid)
            c_pops[best_c] += block_pops.get(bgid, 0)

        # Verify exact population conservation; if block match disagrees with DRA VTD pop, keep VTD intact!
        if assigned_any == 0 or sum(c_pops) != p or any(not bl for bl in c_blks):
            idx = len(node_ids)
            node_ids.append(gid)
            names.append(name)
            out_geoms.append(g)
            out_pops.append(p)
            centroids.append(
                (
                    float(f["properties"].get("labelx", g.representative_point().x)),
                    float(f["properties"].get("labely", g.representative_point().y)),
                )
            )
            orig_to_nodes[gid] = [idx]
            continue

        actually_split.append(gid)
        orig_to_nodes[gid] = []
        for ci, (cg, cp, bl) in enumerate(zip(comps, c_pops, c_blks)):
            cid = f"{gid}#{ci}"
            idx = len(node_ids)
            node_ids.append(cid)
            names.append(f"{name} [part {ci}]")
            out_geoms.append(cg)
            out_pops.append(cp)
            rp = cg.representative_point()
            centroids.append((float(rp.x), float(rp.y)))
            comp_to_blocks[cid] = sorted(bl)
            orig_to_nodes[gid].append(idx)

    # Rebuild DRA adjacency over expanded component nodes using geometric intersection
    # (and nearest component fallback for 0-weight ferry bridges).
    new_graph: dict[str, list[str]] = {nid: [] for nid in node_ids}
    seen_edges: set[tuple[str, str]] = set()
    for orig_u, nbs in dra_graph.items():
        if orig_u == "OUT_OF_STATE" or orig_u not in orig_to_nodes:
            continue
        u_nodes = orig_to_nodes[orig_u]
        for orig_v in nbs:
            if orig_v == "OUT_OF_STATE" or orig_v not in orig_to_nodes or orig_u >= orig_v:
                continue
            v_nodes = orig_to_nodes[orig_v]
            linked = False
            for ui in u_nodes:
                for vi in v_nodes:
                    if out_geoms[ui].intersects(out_geoms[vi]):
                        a, b = node_ids[ui], node_ids[vi]
                        if (a, b) not in seen_edges:
                            seen_edges.add((a, b))
                            new_graph[a].append(b)
                            new_graph[b].append(a)
                        linked = True
            if not linked:
                # Non-touching ferry/water bridge: link closest pair of components.
                best_pair = min(
                    ((out_geoms[ui].distance(out_geoms[vi]), ui, vi) for ui in u_nodes for vi in v_nodes),
                    key=lambda x: x[0],
                )
                a, b = node_ids[best_pair[1]], node_ids[best_pair[2]]
                if (a, b) not in seen_edges:
                    seen_edges.add((a, b))
                    new_graph[a].append(b)
                    new_graph[b].append(a)

    return node_ids, names, out_geoms, out_pops, centroids, new_graph, comp_to_blocks, actually_split


def ingest_state(
    st: str,
    data_dir: Path = DATA_DIR,
    split_noncontig: bool = False,
) -> dict[str, Any]:
    """Ingests one state into `graph.txt` v3, `geoids.txt`, `metadata.json`, and `mcd_audit.json`."""
    t0 = time.perf_counter()
    st = st.upper()
    info = STATES[st]
    sdir = state_data_dir(st, data_dir)
    paths = ensure_state_core(st, data_dir)

    pop_col = pop_column_for_state(st)
    demo_pops = _load_dra_demo_csv(paths["demo_zip"], pop_col)
    feats, dra_graph = _load_dra_geojson_and_graph(paths["geojson_zip"])

    raw_geoids = [str(f["properties"]["id"]).strip() for f in feats]
    raw_names = [str(f["properties"].get("name", "")) for f in feats]
    raw_geoms = [_clean_geom(f["geometry"]) for f in feats]
    raw_pops = [demo_pops.get(gid, 0) for gid in raw_geoids]

    # Count multi-component land VTDs for metadata telemetry.
    noncontig_count = sum(
        1
        for gid, nm, g, p in zip(raw_geoids, raw_names, raw_geoms, raw_pops)
        if not _is_water_vtd(gid, nm, p) and len(_disjoint_polygon_components(g)) >= 2
    )

    if split_noncontig and noncontig_count > 0:
        (
            node_ids,
            node_names,
            node_geoms,
            node_pops,
            centroids,
            work_graph,
            comp_to_blocks,
            split_vtds,
        ) = _split_noncontig_land_vtds(
            st, sdir / "raw", pop_col, feats, raw_geoms, raw_pops, dra_graph
        )
    else:
        node_ids = raw_geoids
        node_names = raw_names
        node_geoms = raw_geoms
        node_pops = raw_pops
        centroids = [
            (
                float(f["properties"].get("labelx", g.representative_point().x)),
                float(f["properties"].get("labely", g.representative_point().y)),
            )
            for f, g in zip(feats, raw_geoms)
        ]
        work_graph = dra_graph
        comp_to_blocks = {}
        split_vtds = []

    # Virginia special rule: contract enclaved independent cities into atomic supernodes merged
    # into their surrounding county's L1 (so they count as one county unit and can never be split).
    va_enclaves: dict[str, str] = {}
    supernode_expansion: dict[str, list[str]] = {}
    if st == "VA":
        va_enclaves = _detect_va_enclaves(node_ids, work_graph)
        if va_enclaves:
            enc_groups: dict[str, list[int]] = defaultdict(list)
            keep_indices: list[int] = []
            for i, nid in enumerate(node_ids):
                cf = nid[:5]
                if cf in va_enclaves:
                    enc_groups[cf].append(i)
                else:
                    keep_indices.append(i)

            new_ids: list[str] = []
            new_names: list[str] = []
            new_geoms: list[Polygon | MultiPolygon] = []
            new_pops: list[int] = []
            new_centroids: list[tuple[float, float]] = []
            old_to_new: dict[str, str] = {}

            for i in keep_indices:
                new_ids.append(node_ids[i])
                new_names.append(node_names[i])
                new_geoms.append(node_geoms[i])
                new_pops.append(node_pops[i])
                new_centroids.append(centroids[i])
                old_to_new[node_ids[i]] = node_ids[i]

            for cf, idxs in sorted(enc_groups.items()):
                host = va_enclaves[cf]
                sid = f"VA_ENCLAVE_{cf}_IN_{host}"
                g_merged = unary_union([node_geoms[i] for i in idxs])
                if not g_merged.is_valid:
                    g_merged = g_merged.buffer(0)
                rp = g_merged.representative_point()
                new_ids.append(sid)
                new_names.append(f"Enclave {cf} in {host}")
                new_geoms.append(g_merged)
                new_pops.append(sum(node_pops[i] for i in idxs))
                new_centroids.append((float(rp.x), float(rp.y)))
                supernode_expansion[sid] = [node_ids[i] for i in idxs]
                for i in idxs:
                    old_to_new[node_ids[i]] = sid

            merged_graph: dict[str, set[str]] = defaultdict(set)
            for u, nbs in work_graph.items():
                nu = old_to_new.get(u)
                if nu is None:
                    continue
                for v in nbs:
                    nv = old_to_new.get(v)
                    if nv is not None and nu != nv:
                        merged_graph[nu].add(nv)
                        merged_graph[nv].add(nu)
            work_graph = {k: sorted(v) for k, v in merged_graph.items()}
            node_ids = new_ids
            node_names = new_names
            node_geoms = new_geoms
            node_pops = new_pops
            centroids = new_centroids

    n = len(node_ids)
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    is_water = [_is_water_vtd(nid, nm, p) for nid, nm, p in zip(node_ids, node_names, node_pops)]

    # Build DRA adjacency pair set (u < v).
    dra_adj_pairs: set[tuple[int, int]] = set()
    for nid, nbs in work_graph.items():
        u = id_to_idx.get(nid)
        if u is None:
            continue
        for nb in nbs:
            v = id_to_idx.get(nb)
            if v is not None and u != v:
                dra_adj_pairs.add((min(u, v), max(u, v)))

    ext_w, pair_w, dual_xy, dual_edges = _extract_half_edges_and_dual(node_geoms, dra_adj_pairs)

    # Ensure every DRA edge is present (including 0-weight ferry/water bridges like Block Island).
    all_edges_map: dict[tuple[int, int], float] = dict(pair_w)
    for pair in dra_adj_pairs:
        if pair not in all_edges_map:
            all_edges_map[pair] = 0.0
    primal_edges = sorted((u, v, w) for (u, v), w in all_edges_map.items())

    # County FIPS per node (VA enclaves inherit host county FIPS!).
    county_fips_per_node: list[str] = []
    for nid in node_ids:
        if nid.startswith("VA_ENCLAVE_"):
            county_fips_per_node.append(nid.split("_IN_")[-1])
        else:
            county_fips_per_node.append(nid[:5])

    # Assign L1 & L2 according to FAQ 6 & 10.
    mcd_audit: dict[str, Any] = {}
    if st in TOWN_L1_STATES or st in MCD_11_STATES:
        l1_ids, l1_names, l2_ids, l2_parent_l1, mcd_audit = _assign_cousub_units(
            st,
            paths["cousub_zip"],
            node_ids,
            node_geoms,
            node_pops,
            is_water,
            county_fips_per_node,
            set(all_edges_map.keys()),
        )
    else:
        unique_counties = sorted(set(county_fips_per_node))
        cf_to_l1 = {cf: idx for idx, cf in enumerate(unique_counties)}
        l1_ids = [cf_to_l1[cf] for cf in county_fips_per_node]
        l1_names = unique_counties
        l2_ids = [-1] * n
        l2_parent_l1 = []
        mcd_audit = {"mode": "non_mcd_zero_l2", "n_l1": len(l1_names), "n_l2": 0}

    n_l1 = len(l1_names)
    n_l2 = len(l2_parent_l1)
    total_pop = sum(node_pops)
    lo_pop, hi_pop = pop_bounds(total_pop, info.seats)

    # FAQ 7: POP_EXEMPT trailer (Cobb County, GA = 13067).
    pop_exempt_l1_indices: list[int] = []
    exempt_fips = POP_EXEMPT_WHOLE_L1.get(st, frozenset())
    for c_idx, cname in enumerate(l1_names):
        if cname in exempt_fips:
            pop_exempt_l1_indices.append(c_idx)

    # Write graph.txt v3 (single-metric dra_geod).
    sdir.mkdir(parents=True, exist_ok=True)
    graph_path = sdir / "graph.txt"
    with graph_path.open("w", encoding="utf-8") as fh:
        fh.write(
            f"{n} {len(primal_edges)} {n_l1} {n_l2} {info.seats} "
            f"{lo_pop} {hi_pop} {len(dual_xy)} {len(dual_edges)}\n"
        )
        for i in range(n):
            lon, lat = centroids[i]
            fh.write(
                f"{node_pops[i]} {l1_ids[i]} {l2_ids[i]} {1 if is_water[i] else 0} "
                f"{lon:.6f} {lat:.6f} {ext_w[i]:.4f}\n"
            )
        for parent_c in l2_parent_l1:
            fh.write(f"{parent_c}\n")
        for u, v, w in primal_edges:
            fh.write(f"{u} {v} {w:.4f}\n")
        for dx, dy in dual_xy:
            fh.write(f"{dx:.7f} {dy:.7f}\n")
        for d1, d2, lf, rf, w in dual_edges:
            fh.write(f"{d1} {d2} {lf} {rf} {w:.4f}\n")
        if pop_exempt_l1_indices:
            toks = " ".join(str(c) for c in pop_exempt_l1_indices)
            fh.write(f"POP_EXEMPT {len(pop_exempt_l1_indices)} {toks}\n")

    # Write geoids.txt (one node ID per line).
    geoids_path = sdir / "geoids.txt"
    geoids_path.write_text("\n".join(node_ids) + "\n", encoding="utf-8")

    # Write metadata.json and mcd_audit.json.
    meta = {
        "state": st,
        "name": info.name,
        "fips": info.fips,
        "seats": info.seats,
        "pop_column": pop_col,
        "total_pop": total_pop,
        "lo_pop": lo_pop,
        "hi_pop": hi_pop,
        "n_nodes": n,
        "n_raw_vtds": len(raw_geoids),
        "n_edges": len(primal_edges),
        "n_l1": n_l1,
        "n_l2": n_l2,
        "n_dv": len(dual_xy),
        "n_de": len(dual_edges),
        "state_ext_miles": round(sum(ext_w) / METERS_PER_MILE, 6),
        "l1_names": l1_names,
        "pop_exempt_l1": pop_exempt_l1_indices,
        "va_enclaves": va_enclaves,
        "supernode_expansion": supernode_expansion,
        "noncontig_vtd_count": noncontig_count,
        "split_noncontig_vtds": split_vtds,
        "comp_to_blocks": comp_to_blocks,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (sdir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (sdir / "mcd_audit.json").write_text(json.dumps(mcd_audit, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ingest] {st}: N={n} M={len(primal_edges)} L1={n_l1} L2={n_l2} "
        f"pop={total_pop:,} ({pop_col}) ext={meta['state_ext_miles']:.2f}mi "
        f"noncontig={noncontig_count} (split={len(split_vtds)}) in {meta['elapsed_sec']:.1f}s",
        flush=True,
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build graph.txt v3 for Dec 15 FAQ competition states.")
    parser.add_argument("states", nargs="*", help="State abbreviations (or --all)")
    parser.add_argument("--all", action="store_true", help="Ingest all 44 multi-district states")
    parser.add_argument(
        "--split-noncontig",
        action="store_true",
        help="FAQ 4 Tier 1: split multi-component non-contiguous land VTDs via TABBLOCK20",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root data directory")
    args = parser.parse_args()

    targets = list(ALL_STATES) if args.all else [s.upper() for s in args.states]
    if not targets:
        parser.error("Specify state abbreviations or --all")

    failed = 0
    for st in targets:
        try:
            ingest_state(st, data_dir=args.data_dir, split_noncontig=args.split_noncontig)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ingest] {st}: FAILED: {exc}", file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
