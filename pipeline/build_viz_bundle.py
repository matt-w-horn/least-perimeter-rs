#!/usr/bin/env python3
"""Builds updated `atlas_bundle.json` and partisan/mileage summaries for all 44 FAQ-verified maps.

Supports mixed VTD + 15-digit FAQ 4 block CSVs, DRA default prison-adjusted datasets (FAQ 5),
Cobb County GA whole-county annotation (FAQ 7), and DRA `E_24_PRES` / `E_20_PRES` / `E_16-20_COMP`
partisan lean statistics per district.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.ops import unary_union

from download_state import ensure_state_blocks, ensure_state_core
from ingest import _clean_geom, _iter_polys, _load_dra_demo_csv, _load_dra_geojson_and_graph
from state_config import (
    ALL_STATES,
    DATA_DIR,
    POP_EXEMPT_WHOLE_L1,
    PRISON_ADJ_STATES,
    STATES,
    TWO_SEAT_STATES,
    pop_column_for_state,
    upload_csv_filename,
)
from verify import _find_csv_in_dir, _read_assignment_csv, verify_state


def _geom_to_svg_path(
    geom: Any,
    minx: float,
    miny: float,
    scale: float,
    height: float,
    simplify_tol: float,
) -> str:
    """Converts a Shapely Polygon/MultiPolygon to compact integer-rounded SVG path commands."""
    simp = geom.simplify(simplify_tol, preserve_topology=True)
    parts: list[str] = []
    for poly in _iter_polys(simp):
        for ring in (poly.exterior, *poly.interiors):
            coords = list(ring.coords)
            if len(coords) < 4:
                continue
            pts = [
                (round((x - minx) * scale), round(height - (y - miny) * scale))
                for x, y in coords[:-1]
            ]
            # Collapse consecutive identical integer pixels.
            clean = [pts[0]]
            for pt in pts[1:]:
                if pt != clean[-1]:
                    clean.append(pt)
            if len(clean) < 3:
                continue
            segs = [f"M{clean[0][0]} {clean[0][1]}"]
            px, py = clean[0]
            for nx, ny in clean[1:]:
                dx, dy = nx - px, ny - py
                if dx == 0:
                    segs.append(f"v{dy}")
                elif dy == 0:
                    segs.append(f"h{dx}")
                else:
                    segs.append(f"l{dx} {dy}")
                px, py = nx, ny
            segs.append("Z")
            parts.append("".join(segs))
    return "".join(parts)


def build_bundle(
    csv_dir: Path,
    out_json: Path,
    data_dir: Path = DATA_DIR,
    template_bundle: Path | None = None,
) -> dict[str, Any]:
    """Builds the complete 44-state visualization + partisan stats JSON bundle."""
    template: dict[str, Any] = {}
    if template_bundle and template_bundle.exists():
        template = json.loads(template_bundle.read_text(encoding="utf-8"))
    tmpl_states: dict[str, Any] = template.get("states", {})

    states_out: dict[str, Any] = {}
    tot_mi = 0.0
    tot_strict_mi = 0.0
    tot_seats = 0
    pass_cnt = 0
    dem_24 = 0
    rep_24 = 0
    dem_20 = 0
    rep_20 = 0

    for st in ALL_STATES:
        csv_path = _find_csv_in_dir(csv_dir, st)
        if csv_path is None:
            raise FileNotFoundError(f"Missing CSV for {st} in {csv_dir}")
        ver = verify_state(st, csv_path, data_dir=data_dir, verbose=False)
        info = STATES[st]
        paths = ensure_state_core(st, data_dir)
        feats, _ = _load_dra_geojson_and_graph(paths["geojson_zip"])
        pop_col = pop_column_for_state(st)
        demo_pops = _load_dra_demo_csv(paths["demo_zip"], pop_col)
        csv_assign, _ = _read_assignment_csv(csv_path)

        feat_map = {str(f["properties"]["id"]).strip(): f for f in feats}
        raw_geoms = {gid: _clean_geom(f["geometry"]) for gid, f in feat_map.items()}

        # Collect district geometries and election/population totals (handling FAQ 4 block rows too).
        d_geoms: dict[int, list[Any]] = defaultdict(list)
        d_pop: dict[int, int] = defaultdict(int)
        d_e24: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [dem, rep]
        d_e20: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])

        missing_vtds = [g for g in feat_map if g not in csv_assign]
        block_geoms: dict[str, Any] = {}
        block_pops: dict[str, int] = {}
        if missing_vtds:
            bp = ensure_state_blocks(st, data_dir)
            block_pops = _load_dra_demo_csv(bp["block_demo_zip"], pop_col)
            bbox = unary_union([raw_geoms[g] for g in missing_vtds]).bounds
            tb_gdf = gpd.read_file(f"zip://{bp['tabblock_zip']}", bbox=bbox)
            block_geoms = {
                str(gid).strip(): geom for gid, geom in zip(tb_gdf["GEOID20"], tb_gdf.geometry)
            }

        # Load authoritative DRA v08 Election_Data (v07 GeoJSON omitted E_24_PRES in 9 states).
        elec_zip = paths["demo_zip"].parent / f"Election_Data_{st}.v08.zip"
        if not (elec_zip.exists() and elec_zip.stat().st_size > 100):
            from download_state import DRA_VTD_BASE, _download_file

            _download_file(f"{DRA_VTD_BASE}/{st}/Election_Data_{st}.v08.zip", elec_zip)
        elec_24: dict[str, tuple[float, float]] = {}
        elec_20: dict[str, tuple[float, float]] = {}
        import io
        import zipfile

        with zipfile.ZipFile(elec_zip) as zf:
            cn = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(cn) as fh:
                rdr = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig"))
                for row in rdr:
                    gid = row["GEOID20"].strip()
                    if "E_24_PRES_Dem" in row and "E_24_PRES_Rep" in row:
                        elec_24[gid] = (float(row["E_24_PRES_Dem"] or 0), float(row["E_24_PRES_Rep"] or 0))
                    if "E_20_PRES_Dem" in row and "E_20_PRES_Rep" in row:
                        elec_20[gid] = (float(row["E_20_PRES_Dem"] or 0), float(row["E_20_PRES_Rep"] or 0))

        for gid, d1 in csv_assign.items():
            if gid in feat_map:
                f = feat_map[gid]
                d_geoms[d1].append(raw_geoms[gid])
                d_pop[d1] += demo_pops.get(gid, 0)
                if gid in elec_24:
                    d_e24[d1][0] += elec_24[gid][0]
                    d_e24[d1][1] += elec_24[gid][1]
                else:
                    e24 = f["properties"].get("datasets", {}).get("E_24_PRES", {})
                    d_e24[d1][0] += float(e24.get("Dem", 0) or 0)
                    d_e24[d1][1] += float(e24.get("Rep", 0) or 0)
                if gid in elec_20:
                    d_e20[d1][0] += elec_20[gid][0]
                    d_e20[d1][1] += elec_20[gid][1]
                else:
                    e20 = f["properties"].get("datasets", {}).get("E_20_PRES", {})
                    d_e20[d1][0] += float(e20.get("Dem", 0) or 0)
                    d_e20[d1][1] += float(e20.get("Rep", 0) or 0)
            elif gid in block_geoms:
                d_geoms[d1].append(block_geoms[gid])
                d_pop[d1] += block_pops.get(gid, 0)

        # Compute state projection box (equirectangular cos-lat scaled to max dim 1000).
        all_g = [g for gl in d_geoms.values() for g in gl if not g.is_empty]
        union_all = unary_union(all_g)
        minx, miny, maxx, maxy = union_all.bounds
        cos_lat = math.cos(math.radians(0.5 * (miny + maxy)))
        span_x = max((maxx - minx) * cos_lat, 1e-6)
        span_y = max(maxy - miny, 1e-6)
        scale = 1000.0 / max(span_x, span_y)
        width = round(span_x * scale)
        height = round(span_y * scale)
        simp_tol = max(maxx - minx, maxy - miny) / 600.0

        def _scale_poly(geom: Any) -> Any:
            from shapely.affinity import scale as shp_scale

            return shp_scale(geom, xfact=cos_lat, yfact=1.0, origin=(minx, miny))

        ds_entries = []
        st_dem24 = st_rep24 = st_dem20 = st_rep20 = 0
        for d1 in range(1, info.seats + 1):
            dg = unary_union(d_geoms[d1])
            svg_p = _geom_to_svg_path(_scale_poly(dg), minx, miny, scale, float(height), simp_tol)
            d24, r24 = d_e24[d1]
            d20, r20 = d_e20[d1]
            margin24 = round((d24 - r24) / max(d24 + r24, 1.0) * 100.0, 2)
            margin20 = round((d20 - r20) / max(d20 + r20, 1.0) * 100.0, 2)
            if d24 >= r24:
                st_dem24 += 1
            else:
                st_rep24 += 1
            if d20 >= r20:
                st_dem20 += 1
            else:
                st_rep20 += 1
            ds_entries.append(
                {
                    "d": d1,
                    "p": d_pop[d1],
                    "m24": margin24,
                    "m20": margin20,
                    "svg": svg_p,
                }
            )

        dem_24 += st_dem24
        rep_24 += st_rep24
        dem_20 += st_dem20
        rep_20 += st_rep20

        old_st = tmpl_states.get(st, {})
        smi = float(old_st.get("smi", ver["dra_geod_mi"]))
        tot_mi += ver["dra_geod_mi"]
        tot_strict_mi += smi
        tot_seats += info.seats
        if ver["status"] == "PASS":
            pass_cnt += 1

        r3_note = "0 waivers"
        if st == "GA":
            r3_note = "0 waivers (Cobb County whole per FAQ 7 0.1% exception)"
        elif st == "IL":
            r3_note = "0 waivers (Cook County 6 whole seats per FAQ 9)"

        states_out[st] = {
            "n": info.name,
            "k": info.seats,
            "pz": info.seats * 10,
            "fn": upload_csv_filename(st),
            "kb": round(csv_path.stat().st_size / 1024.0, 2),
            "mi": round(ver["dra_geod_mi"], 2),
            "cut_mi": round(ver["internal_cut_mi"], 2),
            "sp": ver["splits"],
            "sl": ver["split_limit"],
            "dv": round(ver["max_dev_pct"], 4),
            "smi": round(smi, 2),
            "r3": r3_note,
            "pop_col": pop_col,
            "adj": 1 if st in PRISON_ADJ_STATES else 0,
            "po": 1 if st in TWO_SEAT_STATES else 0,
            "faq4_splits": len(ver["split_vtds_faq4"]),
            "dem24": st_dem24,
            "rep24": st_rep24,
            "dem20": st_dem20,
            "rep20": st_rep20,
            "w": width,
            "h": height,
            "us": old_st.get("us", []),
            "cb": old_st.get("cb", ""),
            "ds": ds_entries,
        }

    bundle = {
        "summary": {
            "states": len(ALL_STATES),
            "districts": tot_seats,
            "prize": tot_seats * 10,
            "geod_mi": round(tot_mi, 2),
            "strict_mi": round(tot_strict_mi, 2),
            "saved_mi": round(tot_strict_mi - tot_mi, 2),
            "waivers": 0,
            "pass": pass_cnt,
            "dem24_44": dem_24,
            "rep24_44": rep_24,
            "dem20_44": dem_20,
            "rep20_44": rep_20,
            "faq_version": "2026-12-15",
        },
        "states": states_out,
        "at_large": template.get("at_large", []),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(
        f"[viz_bundle] Built {out_json}: {pass_cnt}/44 PASS | Total={tot_mi:,.2f} mi | "
        f"2024 Pres (44 st)={dem_24}D-{rep_24}R | 2020 Pres={dem_20}D-{rep_20}R",
        flush=True,
    )
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Build updated 44-state atlas_bundle.json & partisan metrics.")
    parser.add_argument("--csv-dir", type=Path, required=True, help="Directory with 44 verified CSVs")
    parser.add_argument("--out", type=Path, required=True, help="Output atlas_bundle.json path")
    parser.add_argument("--template", type=Path, default=None, help="Existing atlas_bundle.json for county borders")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    build_bundle(args.csv_dir, args.out, data_dir=args.data_dir, template_bundle=args.template)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
