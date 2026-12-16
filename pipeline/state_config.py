"""Canonical competition metadata, graph.txt v3 loader, forest-cycle audit, and DRA CSV export helpers."""

from __future__ import annotations

import csv
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StateInfo:
    """Static metadata for a multi-district U.S. state in the 2026 competition."""

    abbr: str
    name: str
    fips: str
    seats: int


STATES: dict[str, StateInfo] = {
    "AL": StateInfo("AL", "Alabama", "01", 7),
    "AZ": StateInfo("AZ", "Arizona", "04", 9),
    "AR": StateInfo("AR", "Arkansas", "05", 4),
    "CA": StateInfo("CA", "California", "06", 52),
    "CO": StateInfo("CO", "Colorado", "08", 8),
    "CT": StateInfo("CT", "Connecticut", "09", 5),
    "FL": StateInfo("FL", "Florida", "12", 28),
    "GA": StateInfo("GA", "Georgia", "13", 14),
    "HI": StateInfo("HI", "Hawaii", "15", 2),
    "ID": StateInfo("ID", "Idaho", "16", 2),
    "IL": StateInfo("IL", "Illinois", "17", 17),
    "IN": StateInfo("IN", "Indiana", "18", 9),
    "IA": StateInfo("IA", "Iowa", "19", 4),
    "KS": StateInfo("KS", "Kansas", "20", 4),
    "KY": StateInfo("KY", "Kentucky", "21", 6),
    "LA": StateInfo("LA", "Louisiana", "22", 6),
    "ME": StateInfo("ME", "Maine", "23", 2),
    "MD": StateInfo("MD", "Maryland", "24", 8),
    "MA": StateInfo("MA", "Massachusetts", "25", 9),
    "MI": StateInfo("MI", "Michigan", "26", 13),
    "MN": StateInfo("MN", "Minnesota", "27", 8),
    "MS": StateInfo("MS", "Mississippi", "28", 4),
    "MO": StateInfo("MO", "Missouri", "29", 8),
    "MT": StateInfo("MT", "Montana", "30", 2),
    "NE": StateInfo("NE", "Nebraska", "31", 3),
    "NV": StateInfo("NV", "Nevada", "32", 4),
    "NH": StateInfo("NH", "New Hampshire", "33", 2),
    "NJ": StateInfo("NJ", "New Jersey", "34", 12),
    "NM": StateInfo("NM", "New Mexico", "35", 3),
    "NY": StateInfo("NY", "New York", "36", 26),
    "NC": StateInfo("NC", "North Carolina", "37", 14),
    "OH": StateInfo("OH", "Ohio", "39", 15),
    "OK": StateInfo("OK", "Oklahoma", "40", 5),
    "OR": StateInfo("OR", "Oregon", "41", 6),
    "PA": StateInfo("PA", "Pennsylvania", "42", 17),
    "RI": StateInfo("RI", "Rhode Island", "44", 2),
    "SC": StateInfo("SC", "South Carolina", "45", 7),
    "TN": StateInfo("TN", "Tennessee", "47", 9),
    "TX": StateInfo("TX", "Texas", "48", 38),
    "UT": StateInfo("UT", "Utah", "49", 4),
    "VA": StateInfo("VA", "Virginia", "51", 11),
    "WA": StateInfo("WA", "Washington", "53", 10),
    "WV": StateInfo("WV", "West Virginia", "54", 2),
    "WI": StateInfo("WI", "Wisconsin", "55", 8),
}

ALL_STATES: tuple[str, ...] = tuple(sorted(STATES.keys()))
TWO_SEAT_STATES: tuple[str, ...] = ("HI", "ID", "ME", "MT", "NH", "RI", "WV")

# FAQ 5: States where DRA's default Congressional dataset uses prison-adjusted 2020 Census counts
# (`T_20_CENS_ADJ_Total`), verified directly in dra2020/dra-types/lib/datasets.ts::usesPrisonerAdjust.
PRISON_ADJ_STATES: frozenset[str] = frozenset({"CA", "MD", "NJ", "NV", "PA", "VA", "WA"})

# FAQ 6: The 11 states with counties fully subdivided into governmental MCDs (cities/townships).
MCD_11_STATES: frozenset[str] = frozenset(
    {"IL", "IN", "ME", "MI", "MN", "NH", "NJ", "NY", "OH", "PA", "WI"}
)

# FAQ 6: New York City's 5 boroughs are explicitly excluded from Rule 5 ("New York (outside of NYC)").
NYC_COUNTY_FIPS: frozenset[str] = frozenset({"36005", "36047", "36061", "36081", "36085"})

# Original Rules + FAQ 6: CT, MA, RI use cities/towns (TIGER COUSUB) as Level-1 units (no L2).
TOWN_L1_STATES: frozenset[str] = frozenset({"CT", "MA", "RI"})

# DRA uses 2020 Census Block Groups rather than VTDs in these 4 states.
BLOCK_GROUP_STATES: frozenset[str] = frozenset({"CA", "HI", "OR", "WV"})

# FAQ 7: Counties granted an explicit 0.1% whole-county population deviation exception (Cobb County, GA).
POP_EXEMPT_WHOLE_L1: dict[str, frozenset[str]] = {
    "GA": frozenset({"13067"}),
}

# States disqualified under the Dec 15 FAQ (union of ADJ pop, Rule 4 per-block cycles, Cobb GA, Rule 5 MCDs).
DQ_21_STATES: tuple[str, ...] = (
    "AL", "CA", "CT", "FL", "GA", "IL", "MA", "MD", "MI", "MS",
    "NC", "NJ", "NV", "NY", "OH", "PA", "TX", "UT", "VA", "WA", "WI",
)

METERS_PER_MILE: float = 1609.344

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = REPO_ROOT / "data"
OUTPUTS_DIR: Path = REPO_ROOT / "outputs"
BIN_PATH: Path = REPO_ROOT / "target" / "release" / "least-perimeter"


def pop_column_for_state(st: str) -> str:
    """Returns the authoritative DRA default Congressional population column for `st` (FAQ 5)."""
    return "T_20_CENS_ADJ_Total" if st.upper() in PRISON_ADJ_STATES else "T_20_CENS_Total"


def pop_bounds(total_pop: int, seats: int) -> tuple[int, int]:
    """Exact integer ±0.1% population bounds: |pop - target| / target <= 0.001."""
    denom = seats * 1000
    lo = (total_pop * 999 + denom - 1) // denom
    hi = (total_pop * 1001) // denom
    return lo, hi


def req_whole_seats(county_pop: int, total_pop: int, seats: int) -> int:
    """Exact FAQ 9 Rule 3 required whole districts inside a county: floor(pop / target)."""
    if total_pop <= 0 or county_pop <= 0:
        return 0
    return (county_pop * seats) // total_pop


def is_pop_balanced(pop: int, total_pop: int, seats: int) -> bool:
    """Exact integer check for |pop - target| / target <= 0.001."""
    return abs(pop * seats - total_pop) * 1000 <= total_pop


def pop_deviation(pop: int, total_pop: int, seats: int) -> float:
    """Fractional population deviation |pop - target| / target."""
    target = total_pop / seats
    return abs(pop - target) / target


def state_data_dir(st: str, base: Path | None = None) -> Path:
    """Returns data directory for state `st`."""
    root = base if base is not None else DATA_DIR
    return root / st.upper()


def upload_csv_filename(st: str) -> str:
    """Canonical upload CSV filename (e.g., Rhode_Island_RI.csv)."""
    info = STATES[st.upper()]
    return f"{info.name.replace(' ', '_')}_{info.abbr}.csv"


@dataclass
class GraphV3:
    """In-memory representation of a `graph.txt` v3 file (single-metric WGS84 geodesic)."""

    n: int
    n_l1: int
    n_l2: int
    seats: int
    lo_pop: int
    hi_pop: int
    total_pop: int
    pop: list[int]
    l1: list[int]
    l2: list[int]
    is_water: list[bool]
    lon: list[float]
    lat: list[float]
    ext_w: list[float]
    state_ext_w: float
    l2_parent_l1: list[int]
    edges: list[tuple[int, int, float]]
    adj: list[list[tuple[int, float]]]
    pop_exempt_whole_l1: list[bool]
    geoids: list[str]
    meta: dict[str, Any]

    def cut_length(self, assign: list[int]) -> float:
        return sum(w for u, v, w in self.edges if assign[u] != assign[v])

    def total_perimeter_miles(self, assign: list[int]) -> float:
        return (self.state_ext_w + 2.0 * self.cut_length(assign)) / METERS_PER_MILE

    def all_contiguous(self, assign: list[int]) -> bool:
        for d in range(self.seats):
            nodes = [v for v, ad in enumerate(assign) if ad == d]
            if not nodes:
                return False
            vis = {nodes[0]}
            q = deque([nodes[0]])
            while q:
                u = q.popleft()
                for nb, _ in self.adj[u]:
                    if assign[nb] == d and nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            if len(vis) != len(nodes):
                return False
        return True


def load_graph_v3(st: str, data_dir: Path = DATA_DIR) -> GraphV3:
    """Loads `data/<ST>/graph.txt` v3, `geoids.txt`, and `metadata.json`."""
    sdir = state_data_dir(st, data_dir)
    gpath = sdir / "graph.txt"
    with gpath.open("r", encoding="utf-8") as fh:
        n, m, n_l1, n_l2, seats, lo_pop, hi_pop, n_dv, m_de = map(int, fh.readline().split())
        pop, l1, l2, is_water, lon, lat, ext_w = [], [], [], [], [], [], []
        for _ in range(n):
            p = fh.readline().split()
            pop.append(int(p[0]))
            l1.append(int(p[1]))
            l2.append(int(p[2]))
            is_water.append(int(p[3]) != 0)
            lon.append(float(p[4]))
            lat.append(float(p[5]))
            ext_w.append(float(p[6]))
        l2_parent_l1 = [int(fh.readline().strip()) for _ in range(n_l2)]
        edges: list[tuple[int, int, float]] = []
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for _ in range(m):
            p = fh.readline().split()
            u, v, w = int(p[0]), int(p[1]), float(p[2])
            edges.append((u, v, w))
            adj[u].append((v, w))
            adj[v].append((u, w))
        for _ in range(n_dv):
            fh.readline()
        for _ in range(m_de):
            fh.readline()
        pop_exempt = [False] * n_l1
        for line in fh:
            toks = line.split()
            if toks and toks[0] == "POP_EXEMPT":
                for tok in toks[2:]:
                    pop_exempt[int(tok)] = True

    geoids = [ln.strip() for ln in (sdir / "geoids.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = json.loads((sdir / "metadata.json").read_text(encoding="utf-8"))
    return GraphV3(
        n=n,
        n_l1=n_l1,
        n_l2=n_l2,
        seats=seats,
        lo_pop=lo_pop,
        hi_pop=hi_pop,
        total_pop=sum(pop),
        pop=pop,
        l1=l1,
        l2=l2,
        is_water=is_water,
        lon=lon,
        lat=lat,
        ext_w=ext_w,
        state_ext_w=sum(ext_w),
        l2_parent_l1=l2_parent_l1,
        edges=edges,
        adj=adj,
        pop_exempt_whole_l1=pop_exempt,
        geoids=geoids,
        meta=meta,
    )


def find_bipartite_cycles(unit_to_dists: dict[Any, set[int]]) -> list[list[int]]:
    """Checks if the bipartite incidence graph `(units, districts)` is an acyclic forest.

    Returns a list of minimal district-set cycles (each a sorted list of district IDs forming a
    cycle via split units). Empty list iff the graph is an acyclic forest (`splits_b <= k_b - 1`
    in every connected block).
    """
    # Only units touching >= 2 districts can participate in a cycle!
    split_units = {u: ds for u, ds in unit_to_dists.items() if len(ds) >= 2}
    if not split_units:
        return []

    # Build explicit bipartite adjacency (string-tagged nodes to avoid ID collision).
    badj: dict[tuple[str, Any], list[tuple[str, Any]]] = defaultdict(list)
    for u, ds in split_units.items():
        un = ("U", u)
        for d in sorted(ds):
            dn = ("D", d)
            badj[un].append(dn)
            badj[dn].append(un)

    # First fast Union-Find check: detect if ANY cycle exists at all.
    parent: dict[tuple[str, Any], tuple[str, Any]] = {}

    def _find(x: tuple[str, Any]) -> tuple[str, Any]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    cycle_edges: list[tuple[tuple[str, Any], tuple[str, Any]]] = []
    tree_adj: dict[tuple[str, Any], list[tuple[str, Any]]] = defaultdict(list)
    for u, ds in sorted(split_units.items(), key=lambda kv: str(kv[0])):
        un = ("U", u)
        for d in sorted(ds):
            dn = ("D", d)
            ru, rd = _find(un), _find(dn)
            if ru == rd:
                cycle_edges.append((un, dn))
            else:
                parent[ru] = rd
                tree_adj[un].append(dn)
                tree_adj[dn].append(un)

    if not cycle_edges:
        return []

    # Extract shortest/fundamental cycles via BFS in `tree_adj` for each back-edge.
    cycles: list[list[int]] = []
    seen_sigs: set[tuple[int, ...]] = set()
    for a, b in cycle_edges:
        prev: dict[tuple[str, Any], tuple[str, Any] | None] = {a: None}
        q = deque([a])
        while q:
            cur = q.popleft()
            if cur == b:
                break
            for nb in tree_adj[cur]:
                if nb not in prev:
                    prev[nb] = cur
                    q.append(nb)
        if b in prev:
            dists: list[int] = []
            cur: tuple[str, Any] | None = b
            while cur is not None:
                if cur[0] == "D":
                    dists.append(int(cur[1]))
                cur = prev[cur]
            sig = tuple(sorted(set(dists)))
            if len(sig) >= 2 and sig not in seen_sigs:
                seen_sigs.add(sig)
                cycles.append(list(sig))
    return cycles


def export_dra_csv(
    graph: GraphV3,
    assign_0based: list[int],
    out_path: Path,
    extra_water_block_rows: dict[str, list[tuple[str, int]]] | None = None,
) -> int:
    """Writes a clean live-DRA-importable `GEOID20,District` CSV (1-based districts).

    - Expands VA enclaved-city supernodes back to all constituent VTD GEOIDs.
    - For FAQ 4 Tier 1 split non-contiguous VTDs (`<VTD>#<k>`): emits the single VTD row if all
      components received the same district, and 15-digit Census block rows ONLY if split.
    - For FAQ 4 Tier 2 water-block Dinic splits (`extra_water_block_rows`): replaces the split
      water VTD row with its 15-digit Census block rows.
    """
    super_exp: dict[str, list[str]] = graph.meta.get("supernode_expansion", {})
    comp_blocks: dict[str, list[str]] = graph.meta.get("comp_to_blocks", {})
    water_splits = extra_water_block_rows or {}

    # Group split non-contiguous component nodes by base VTD GEOID.
    split_groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    rows: list[tuple[str, int]] = []

    for nid, d0 in zip(graph.geoids, assign_0based):
        d1 = int(d0) + 1
        if nid in super_exp:
            for orig_gid in super_exp[nid]:
                rows.append((orig_gid, d1))
        elif "#" in nid and nid in comp_blocks:
            base_gid = nid.split("#", 1)[0]
            split_groups[base_gid].append((nid, d1))
        elif nid in water_splits:
            rows.extend(water_splits[nid])
        else:
            rows.append((nid, d1))

    for base_gid, parts in split_groups.items():
        distinct_d = {d1 for _, d1 in parts}
        if len(distinct_d) == 1:
            rows.append((base_gid, next(iter(distinct_d))))
        else:
            for cid, d1 in parts:
                for bgid in comp_blocks[cid]:
                    rows.append((bgid, d1))

    rows.sort(key=lambda r: r[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["GEOID20", "District"])
        w.writerows(rows)
    return len(rows)


def load_csv_assignment(graph: GraphV3, csv_path: Path) -> list[int]:
    """Loads a DRA `GEOID20,District` CSV onto `graph` nodes (0-based districts)."""
    csv_map: dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gid = row["GEOID20"].strip()
            csv_map[gid] = int(row["District"].strip()) - 1

    super_exp: dict[str, list[str]] = graph.meta.get("supernode_expansion", {})
    comp_blocks: dict[str, list[str]] = graph.meta.get("comp_to_blocks", {})
    assign = [-1] * graph.n
    for i, nid in enumerate(graph.geoids):
        if nid in csv_map:
            assign[i] = csv_map[nid]
        elif nid in super_exp:
            vals = {csv_map[g] for g in super_exp[nid] if g in csv_map}
            if len(vals) != 1:
                raise ValueError(f"Supernode {nid} split or missing in {csv_path}: {vals}")
            assign[i] = next(iter(vals))
        elif "#" in nid and nid in comp_blocks:
            base = nid.split("#", 1)[0]
            if base in csv_map:
                assign[i] = csv_map[base]
            else:
                vals = {csv_map[b] for b in comp_blocks[nid] if b in csv_map}
                if len(vals) != 1:
                    raise ValueError(f"Component {nid} split or missing in {csv_path}: {vals}")
                assign[i] = next(iter(vals))
        else:
            raise ValueError(f"Node {nid} missing from {csv_path}")
    return assign
