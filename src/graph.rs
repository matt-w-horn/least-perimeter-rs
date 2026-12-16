//! State precinct graph, contracted planar dual graph, and political-unit hierarchy.
//!
//! [`StateGraph`] stores the single-metric DRA WGS84 geodesic primal/dual VTD graph (`graph.txt` v3)
//! together with the contracted Level-1 (county or New England town) macro graph used for
//! [`BitSet512`]-accelerated contiguity checks, exact `O(K)` bipartite-forest Rule 4/5 auditing,
//! exact `i128` Rule 3 whole-county containment, and whole-county population exceptions (Cobb GA).

use crate::bitset::BitSet512;
use crate::error::{Result, SolverError};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;

/// Directed adjacency entry in the primal DRA-contiguity VTD graph (WGS84 geodesic meters).
#[derive(Clone, Copy, Debug)]
pub struct PrimalEdge {
    /// Neighbor VTD index.
    pub to: usize,
    /// Shared DRA boundary length in WGS84 geodesic meters.
    pub w: f64,
}

/// Oriented edge in the contracted DRA planar dual graph.
///
/// Walking from `dv1` to `dv2` keeps face `lf` on the left and face `rf` on the right.
/// Negative face IDs denote exterior regions (`-1` = outer state boundary; `-2, -3, ...` =
/// distinct interior holes produced by subgraph extraction).
#[derive(Clone, Copy, Debug)]
pub struct DualEdge {
    /// Source dual vertex index.
    pub dv1: usize,
    /// Target dual vertex index.
    pub dv2: usize,
    /// Primal face index on the left when walking `dv1 -> dv2` (`< 0` = exterior/hole).
    pub lf: i32,
    /// Primal face index on the right when walking `dv1 -> dv2` (`< 0` = exterior/hole).
    pub rf: i32,
    /// Shared boundary length in WGS84 geodesic meters.
    pub w: f64,
}

/// Exact Rule 4 per-block split audit returned by [`StateGraph::rule4_block_audit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule4BlockAudit {
    /// Number of connected whole-county blocks (components of the county–district bipartite graph).
    pub num_blocks: usize,
    /// Total Level-1 county/town splits (`sum_c max(0, |D(c)| - 1)`).
    pub total_splits: usize,
    /// Maximum legal splits given the current block partition (`seats - num_blocks`).
    pub max_legal_splits: usize,
    /// `true` iff every whole-county block of `k_b` districts has `<= k_b - 1` splits
    /// (equivalently, the county–district bipartite incidence graph is an acyclic forest).
    pub is_acyclic: bool,
}

/// Raw parsed fields used to construct a [`StateGraph`] via [`StateGraph::from_raw`].
#[derive(Clone, Debug)]
pub struct RawGraphData {
    /// Number of VTD vertices.
    pub n: usize,
    /// Number of Level-1 political units (counties, or towns in CT/MA/RI).
    pub n_l1: usize,
    /// Number of Level-2 sub-units (congruent contiguous MCDs in the 11 MCD states; `0` elsewhere).
    pub n_l2: usize,
    /// Target number of congressional districts `K`.
    pub seats: usize,
    /// Minimum legal district population (`ceil(ideal * 0.999)`).
    pub lo_pop: i64,
    /// Maximum legal district population (`floor(ideal * 1.001)`).
    pub hi_pop: i64,
    /// Total state (or subgraph) population.
    pub total_pop: i64,
    /// Per-VTD 2020 Census population (DRA default dataset: prisoner-adjusted in 7 states).
    pub pop: Vec<i64>,
    /// Per-VTD Level-1 unit index (`-1` for offshore water VTDs outside any L1 unit).
    pub l1: Vec<i32>,
    /// Per-VTD Level-2 MCD index (`-1` when `n_l2 == 0` or offshore water).
    pub l2: Vec<i32>,
    /// Whether each VTD is a zero-population water precinct.
    pub is_water: Vec<bool>,
    /// Per-VTD centroid longitude (or projected X coordinate).
    pub cx: Vec<f64>,
    /// Per-VTD centroid latitude (or projected Y coordinate).
    pub cy: Vec<f64>,
    /// Per-VTD exterior state-boundary length in WGS84 geodesic meters.
    pub ext_w: Vec<f64>,
    /// Sum of exterior state-boundary lengths in meters.
    pub state_ext_w: f64,
    /// Parent Level-1 index for each Level-2 MCD (all L2s are single-county & contiguous).
    pub l2_parent_l1: Vec<usize>,
    /// Per-Level-1 whole-county 0.1% population-exception flag (e.g., Cobb County, GA under FAQ 7).
    pub pop_exempt_whole_l1: Vec<bool>,
    /// Optional explicit Rule 3 whole-seat requirements inherited from a parent state graph.
    pub req_whole_seats_override: Option<Vec<usize>>,
    /// Primal DRA-contiguity adjacency lists.
    pub adj: Vec<Vec<PrimalEdge>>,
    /// Undirected primal DRA edges `(u, v, weight_m)` with `u < v`.
    pub edges: Vec<(usize, usize, f64)>,
    /// Number of planar dual vertices.
    pub n_dv: usize,
    /// Coordinates `(lon, lat)` of each dual vertex.
    pub dual_xy: Vec<(f64, f64)>,
    /// Oriented edges of the planar dual graph.
    pub dual_edges: Vec<DualEdge>,
    /// Whether the planar dual graph borders at least one strictly interior hole (`face < -1`).
    pub has_interior_holes: bool,
    /// List of Level-2 MCD indices belonging to each Level-1 unit.
    pub l1_l2s: Vec<Vec<usize>>,
}

/// Summary metrics computed by [`StateGraph::validate_plan`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "Each boolean corresponds 1-to-1 with an independent competition rule check"
)]
#[derive(Clone, Debug)]
pub struct PlanValidation {
    /// Total district perimeter in meters (`state_ext_w + 2 * cut_m`).
    pub total_perim_m: f64,
    /// Total internal district-boundary cut length in meters.
    pub cut_m: f64,
    /// Per-district population sums.
    pub district_pops: Vec<i64>,
    /// Maximum absolute fractional deviation from ideal population across non-exempt districts.
    pub max_pop_deviation: f64,
    /// Number of Level-1 county/town splits (`sum_c max(0, touches(c) - 1)`).
    pub l1_splits: usize,
    /// Number of whole-county blocks in the county–district incidence graph.
    pub rule4_blocks: usize,
    /// Whether all districts are DRA-contiguous (Rule 1).
    pub contiguous: bool,
    /// Whether all non-exempt districts fall within `[lo_pop, hi_pop]` (Rule 2).
    pub population_balanced: bool,
    /// Whether all `pop_exempt_whole_l1` counties are kept 100% intact as dedicated districts (FAQ 7).
    pub pop_exempt_ok: bool,
    /// Whether exact-target Rule 3 whole-county containment holds (FAQ 9).
    pub rule3_ok: bool,
    /// Whether every whole-county block satisfies `splits_b <= k_b - 1` (acyclic forest, FAQ 8).
    pub rule4_acyclic: bool,
    /// Whether Rule 5 per-block MCD forest acyclicity holds inside split counties (FAQ 6).
    pub rule5_ok: bool,
}

impl PlanValidation {
    /// Returns `true` iff every competition rule passes under the Dec 15 FAQ.
    #[must_use]
    pub const fn is_fully_valid(&self) -> bool {
        self.contiguous
            && self.population_balanced
            && self.pop_exempt_ok
            && self.rule3_ok
            && self.rule4_acyclic
            && self.rule5_ok
    }
}

/// Complete representation of a state's VTD primal graph, planar dual graph, and macro graph.
#[derive(Clone, Debug)]
pub struct StateGraph {
    /// Number of VTDs.
    pub n: usize,
    /// Number of Level-1 political units (counties or New England towns).
    pub n_l1: usize,
    /// Number of Level-2 MCD sub-units (`0` in the 30 non-MCD states and town-L1 states).
    pub n_l2: usize,
    /// Number of congressional seats `K`.
    pub seats: usize,
    /// Minimum allowed population per non-exempt district.
    pub lo_pop: i64,
    /// Maximum allowed population per non-exempt district.
    pub hi_pop: i64,
    /// Total population across all VTDs.
    pub total_pop: i64,

    /// Per-VTD 2020 Census population (DRA default dataset).
    pub pop: Vec<i64>,
    /// Per-VTD Level-1 unit index (`-1` for offshore water VTDs outside any L1 unit).
    pub l1: Vec<i32>,
    /// Per-VTD Level-2 MCD index (`-1` when `n_l2 == 0` or offshore water).
    pub l2: Vec<i32>,
    /// Per-VTD zero-population water indicator.
    pub is_water: Vec<bool>,
    /// Per-VTD centroid X coordinate (longitude).
    pub cx: Vec<f64>,
    /// Per-VTD centroid Y coordinate (latitude).
    pub cy: Vec<f64>,
    /// Per-VTD exterior boundary length (WGS84 geodesic meters).
    pub ext_w: Vec<f64>,
    /// Total exterior perimeter of the state/subgraph (meters).
    pub state_ext_w: f64,

    /// Parent Level-1 index for each Level-2 MCD (all L2s are single-county & contiguous).
    pub l2_parent_l1: Vec<usize>,
    /// Per-Level-1 whole-county 0.1% population-exception flag (e.g., Cobb County, GA).
    pub pop_exempt_whole_l1: Vec<bool>,
    /// Required whole congressional districts wholly contained inside each Level-1 unit (Rule 3).
    pub req_whole_seats: Vec<usize>,

    /// Primal DRA-contiguity adjacency lists.
    pub adj: Vec<Vec<PrimalEdge>>,
    /// Raw undirected primal DRA edges `(u, v, weight_m)` with `u < v`.
    pub edges: Vec<(usize, usize, f64)>,

    /// Number of contracted planar dual vertices.
    pub n_dv: usize,
    /// Coordinates `(lon, lat)` of planar dual vertices.
    pub dual_xy: Vec<(f64, f64)>,
    /// Oriented edges of the contracted planar dual graph.
    pub dual_edges: Vec<DualEdge>,
    /// Whether the planar dual graph has strictly interior holes (`face < -1`).
    pub has_interior_holes: bool,

    /// Number of macro nodes (`0..n_l1` are L1 units; `n_l1..n_macro` are offshore water groups).
    pub n_macro: usize,
    /// Macro node index owning each VTD.
    pub macro_of_vtd: Vec<usize>,
    /// Whether each macro node is an offshore water group.
    pub macro_is_water: Vec<bool>,
    /// Population of each macro node.
    pub macro_pop: Vec<i64>,
    /// VTD indices belonging to each macro node.
    pub macro_vtds: Vec<Vec<usize>>,
    /// Deterministic macro adjacency lists `(neighbor_macro, shared_length_m)`.
    pub macro_adj: Vec<Vec<(usize, f64)>>,
    /// Bitset adjacency masks for ~25 ns macro contiguity checks.
    pub macro_adj_mask: Vec<BitSet512>,
    /// Exterior boundary length of each macro node (meters).
    pub macro_ext_w: Vec<f64>,
    /// Mean X centroid of each macro node.
    pub macro_cx: Vec<f64>,
    /// Mean Y centroid of each macro node.
    pub macro_cy: Vec<f64>,

    /// Level-2 MCD sub-units belonging to each Level-1 unit.
    pub l1_l2s: Vec<Vec<usize>>,
    /// VTD indices belonging to each Level-2 MCD sub-unit.
    pub l2_vtds: Vec<Vec<usize>>,
}

struct LineParser<'a> {
    tokens: std::str::SplitWhitespace<'a>,
    line_no: usize,
}

impl<'a> LineParser<'a> {
    fn new(line: &'a str, line_no: usize) -> Self {
        Self {
            tokens: line.split_whitespace(),
            line_no,
        }
    }

    fn next<T: FromStr>(&mut self, field: &str) -> Result<T> {
        let tok = self
            .tokens
            .next()
            .ok_or_else(|| SolverError::InvalidGraphFormat {
                line: self.line_no,
                message: format!("missing field '{field}'"),
            })?;
        tok.parse::<T>()
            .map_err(|_| SolverError::InvalidGraphFormat {
                line: self.line_no,
                message: format!("failed to parse '{field}' from '{tok}'"),
            })
    }
}

fn read_line_checked(
    reader: &mut BufReader<File>,
    buf: &mut String,
    line_no: &mut usize,
    path: &Path,
    section: &str,
) -> Result<()> {
    buf.clear();
    *line_no += 1;
    let bytes = reader
        .read_line(buf)
        .map_err(|e| SolverError::io(path, e))?;
    if bytes == 0 {
        return Err(SolverError::InvalidGraphFormat {
            line: *line_no,
            message: format!("unexpected EOF while reading {section}"),
        });
    }
    Ok(())
}

struct ParsedHeader {
    n: usize,
    m_primal: usize,
    n_l1: usize,
    n_l2: usize,
    seats: usize,
    lo_pop: i64,
    hi_pop: i64,
    n_dv: usize,
    m_de: usize,
}

fn parse_header(line: &str, line_no: usize) -> Result<ParsedHeader> {
    let mut p = LineParser::new(line, line_no);
    let hdr = ParsedHeader {
        n: p.next("n")?,
        m_primal: p.next("m_primal")?,
        n_l1: p.next("n_l1")?,
        n_l2: p.next("n_l2")?,
        seats: p.next("seats")?,
        lo_pop: p.next("lo_pop")?,
        hi_pop: p.next("hi_pop")?,
        n_dv: p.next("n_dv")?,
        m_de: p.next("m_de")?,
    };
    if hdr.seats == 0 {
        return Err(SolverError::InvalidGraphFormat {
            line: line_no,
            message: "seats must be >= 1".to_string(),
        });
    }
    if hdr.lo_pop > hdr.hi_pop {
        return Err(SolverError::InvalidGraphFormat {
            line: line_no,
            message: format!("lo_pop ({}) exceeds hi_pop ({})", hdr.lo_pop, hdr.hi_pop),
        });
    }
    Ok(hdr)
}

struct ParsedVtdRows {
    pop: Vec<i64>,
    l1: Vec<i32>,
    l2: Vec<i32>,
    is_water: Vec<bool>,
    cx: Vec<f64>,
    cy: Vec<f64>,
    ext_w: Vec<f64>,
    total_pop: i64,
    state_ext_w: f64,
}

fn read_vtd_rows(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    hdr: &ParsedHeader,
) -> Result<ParsedVtdRows> {
    let n = hdr.n;
    let mut pop = Vec::with_capacity(n);
    let mut l1 = Vec::with_capacity(n);
    let mut l2 = Vec::with_capacity(n);
    let mut is_water = Vec::with_capacity(n);
    let mut cx = Vec::with_capacity(n);
    let mut cy = Vec::with_capacity(n);
    let mut ext_w = Vec::with_capacity(n);
    let mut total_pop = 0i64;
    let mut state_ext_w = 0.0f64;

    for v in 0..n {
        read_line_checked(reader, line, line_no, path, "VTD row")?;
        let mut p = LineParser::new(line, *line_no);
        let v_pop: i64 = p.next("pop")?;
        let c1: i32 = p.next("l1")?;
        let c2: i32 = p.next("l2")?;
        let iw: u8 = p.next("is_water")?;
        let x: f64 = p.next("cx")?;
        let y: f64 = p.next("cy")?;
        let ew: f64 = p.next("ext_w")?;
        if v_pop < 0 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("VTD {v} has negative population {v_pop}"),
            });
        }
        if c1 >= 0 && (c1 as usize) >= hdr.n_l1 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("VTD {v} l1={c1} >= n_l1 ({})", hdr.n_l1),
            });
        }
        if c2 >= 0 && (c2 as usize) >= hdr.n_l2 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("VTD {v} l2={c2} >= n_l2 ({})", hdr.n_l2),
            });
        }
        if !x.is_finite() || !y.is_finite() || !ew.is_finite() || ew < 0.0 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("VTD {v} has invalid coordinate or ext_w ({x}, {y}, {ew})"),
            });
        }
        pop.push(v_pop);
        total_pop += v_pop;
        l1.push(c1);
        l2.push(c2);
        is_water.push(iw != 0);
        cx.push(x);
        cy.push(y);
        ext_w.push(ew);
        state_ext_w += ew;
    }

    Ok(ParsedVtdRows {
        pop,
        l1,
        l2,
        is_water,
        cx,
        cy,
        ext_w,
        total_pop,
        state_ext_w,
    })
}

fn read_l2_rows(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    n_l1: usize,
    n_l2: usize,
) -> Result<(Vec<usize>, Vec<Vec<usize>>)> {
    let mut l2_parent_l1 = Vec::with_capacity(n_l2);
    let mut l1_l2s = vec![Vec::new(); n_l1];
    for j in 0..n_l2 {
        read_line_checked(reader, line, line_no, path, "L2 row")?;
        let mut p = LineParser::new(line, *line_no);
        let p1: usize = p.next("l2_parent_l1")?;
        if p1 >= n_l1 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("L2 {j} parent_l1={p1} >= n_l1 ({n_l1})"),
            });
        }
        l2_parent_l1.push(p1);
        l1_l2s[p1].push(j);
    }
    Ok((l2_parent_l1, l1_l2s))
}

type PrimalEdgeList = Vec<(usize, usize, f64)>;

fn read_primal_edges(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    n: usize,
    m_primal: usize,
) -> Result<(Vec<Vec<PrimalEdge>>, PrimalEdgeList)> {
    let mut adj = vec![Vec::new(); n];
    let mut edges = Vec::with_capacity(m_primal);
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(m_primal);
    for _ in 0..m_primal {
        read_line_checked(reader, line, line_no, path, "primal edge")?;
        let mut p = LineParser::new(line, *line_no);
        let u: usize = p.next("u")?;
        let v: usize = p.next("v")?;
        let w: f64 = p.next("w")?;
        if u >= n || v >= n || u == v {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("invalid primal edge ({u}, {v}) for n={n}"),
            });
        }
        if !w.is_finite() || w < 0.0 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("primal edge ({u}, {v}) has invalid weight {w}"),
            });
        }
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        if !seen.insert((a, b)) {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("duplicate primal edge ({a}, {b})"),
            });
        }
        edges.push((a, b, w));
        adj[a].push(PrimalEdge { to: b, w });
        adj[b].push(PrimalEdge { to: a, w });
    }
    Ok((adj, edges))
}

fn read_dual_vertices(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    count: usize,
) -> Result<Vec<(f64, f64)>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        read_line_checked(reader, line, line_no, path, "dual vertex")?;
        let mut p = LineParser::new(line, *line_no);
        let lon: f64 = p.next("lon")?;
        let lat: f64 = p.next("lat")?;
        if !lon.is_finite() || !lat.is_finite() {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("non-finite dual vertex ({lon}, {lat})"),
            });
        }
        out.push((lon, lat));
    }
    Ok(out)
}

fn read_dual_edges(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    hdr: &ParsedHeader,
) -> Result<(Vec<DualEdge>, bool)> {
    let mut out = Vec::with_capacity(hdr.m_de);
    let mut has_holes = false;
    for _ in 0..hdr.m_de {
        read_line_checked(reader, line, line_no, path, "dual edge")?;
        let mut p = LineParser::new(line, *line_no);
        let dv1: usize = p.next("dv1")?;
        let dv2: usize = p.next("dv2")?;
        let lf: i32 = p.next("lf")?;
        let rf: i32 = p.next("rf")?;
        let w: f64 = p.next("w")?;
        if dv1 >= hdr.n_dv || dv2 >= hdr.n_dv {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("dual edge ({dv1}, {dv2}) out of range n_dv={}", hdr.n_dv),
            });
        }
        if (lf >= 0 && (lf as usize) >= hdr.n) || (rf >= 0 && (rf as usize) >= hdr.n) {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("dual edge face ({lf}, {rf}) out of range n={}", hdr.n),
            });
        }
        if !w.is_finite() || w < 0.0 {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("dual edge has invalid weight {w}"),
            });
        }
        if lf < -1 || rf < -1 {
            has_holes = true;
        }
        out.push(DualEdge {
            dv1,
            dv2,
            lf,
            rf,
            w,
        });
    }
    Ok((out, has_holes))
}

fn read_optional_trailers(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    n_l1: usize,
) -> Result<Vec<bool>> {
    let mut pop_exempt = vec![false; n_l1];
    loop {
        line.clear();
        *line_no += 1;
        let bytes = reader
            .read_line(line)
            .map_err(|e| SolverError::io(path, e))?;
        if bytes == 0 {
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "POP_EXEMPT" => {
                if parts.len() < 2 {
                    return Err(SolverError::InvalidGraphFormat {
                        line: *line_no,
                        message: "POP_EXEMPT trailer requires a count".to_string(),
                    });
                }
                let declared: usize =
                    parts[1]
                        .parse()
                        .map_err(|_| SolverError::InvalidGraphFormat {
                            line: *line_no,
                            message: format!("invalid POP_EXEMPT count '{}'", parts[1]),
                        })?;
                if parts.len() != declared + 2 {
                    return Err(SolverError::InvalidGraphFormat {
                        line: *line_no,
                        message: format!(
                            "POP_EXEMPT declared {declared} entries but found {}",
                            parts.len().saturating_sub(2)
                        ),
                    });
                }
                for tok in parts.iter().skip(2) {
                    let c: usize = tok.parse().map_err(|_| SolverError::InvalidGraphFormat {
                        line: *line_no,
                        message: format!("invalid POP_EXEMPT L1 index '{tok}'"),
                    })?;
                    if c >= n_l1 {
                        return Err(SolverError::InvalidGraphFormat {
                            line: *line_no,
                            message: format!("POP_EXEMPT L1 index {c} >= n_l1 ({n_l1})"),
                        });
                    }
                    pop_exempt[c] = true;
                }
            }
            other => {
                return Err(SolverError::InvalidGraphFormat {
                    line: *line_no,
                    message: format!("unrecognized trailer keyword '{other}'"),
                });
            }
        }
    }
    Ok(pop_exempt)
}

/// Computes exact integer Rule 3 whole-county seat requirements (`floor(pop * seats / total_pop)`).
#[must_use]
pub fn compute_req_whole_seats(
    n_l1: usize,
    seats: usize,
    total_pop: i64,
    macro_pop: &[i64],
) -> Vec<usize> {
    let mut req = vec![0usize; n_l1];
    if seats == 0 || total_pop <= 0 {
        return req;
    }
    let seats_128 = seats as i128;
    let total_128 = i128::from(total_pop);
    for (c, slot) in req.iter_mut().enumerate() {
        if macro_pop[c] > 0 {
            *slot = ((i128::from(macro_pop[c]) * seats_128) / total_128) as usize;
        }
    }
    req
}

struct MacroAssignment {
    n_macro: usize,
    macro_of_vtd: Vec<usize>,
    macro_is_water: Vec<bool>,
}

fn assign_macro_units(raw: &RawGraphData) -> Result<MacroAssignment> {
    let mut macro_of_vtd = vec![0usize; raw.n];
    let mut n_macro = raw.n_l1;
    let mut macro_is_water = vec![false; raw.n_l1];
    let water_unassigned: Vec<usize> = (0..raw.n).filter(|&i| raw.l1[i] < 0).collect();

    for (i, &c_raw) in raw.l1.iter().enumerate() {
        if c_raw >= 0 {
            let c = c_raw as usize;
            if c >= raw.n_l1 {
                return Err(SolverError::InvalidGraphFormat {
                    line: 0,
                    message: format!("VTD {i} references L1 id {c} >= n_l1 ({})", raw.n_l1),
                });
            }
            macro_of_vtd[i] = c;
        }
    }

    if raw.n_l1 + water_unassigned.len() <= BitSet512::CAPACITY {
        for &i in &water_unassigned {
            macro_of_vtd[i] = n_macro;
            macro_is_water.push(true);
            n_macro += 1;
        }
    } else {
        let wset: HashSet<usize> = water_unassigned.iter().copied().collect();
        let mut vis: HashSet<usize> = HashSet::new();
        for &w0 in &water_unassigned {
            if !vis.insert(w0) {
                continue;
            }
            let mid = n_macro;
            macro_is_water.push(true);
            n_macro += 1;
            let mut stk = vec![w0];
            while let Some(u) = stk.pop() {
                macro_of_vtd[u] = mid;
                for e in &raw.adj[u] {
                    if wset.contains(&e.to) && vis.insert(e.to) {
                        stk.push(e.to);
                    }
                }
            }
        }
    }

    if n_macro > BitSet512::CAPACITY {
        return Err(SolverError::InvalidGraphFormat {
            line: 0,
            message: format!(
                "macro graph has {n_macro} nodes, exceeding BitSet512 capacity ({})",
                BitSet512::CAPACITY
            ),
        });
    }

    Ok(MacroAssignment {
        n_macro,
        macro_of_vtd,
        macro_is_water,
    })
}

fn validate_raw_l2_consistency(raw: &RawGraphData) -> Result<()> {
    if raw.l2_parent_l1.len() != raw.n_l2 {
        return Err(SolverError::InvalidGraphFormat {
            line: 0,
            message: format!(
                "l2_parent_l1 len ({}) != n_l2 ({})",
                raw.l2_parent_l1.len(),
                raw.n_l2
            ),
        });
    }
    if raw.pop_exempt_whole_l1.len() != raw.n_l1 {
        return Err(SolverError::InvalidGraphFormat {
            line: 0,
            message: format!(
                "pop_exempt_whole_l1 len ({}) != n_l1 ({})",
                raw.pop_exempt_whole_l1.len(),
                raw.n_l1
            ),
        });
    }
    for (v, (&c1, &c2)) in raw.l1.iter().zip(raw.l2.iter()).enumerate() {
        if c2 >= 0 {
            let s2 = c2 as usize;
            if s2 >= raw.n_l2 {
                return Err(SolverError::InvalidGraphFormat {
                    line: 0,
                    message: format!("VTD {v} l2={s2} >= n_l2 ({})", raw.n_l2),
                });
            }
            let parent = raw.l2_parent_l1[s2];
            if c1 < 0 || c1 as usize != parent {
                return Err(SolverError::InvalidGraphFormat {
                    line: 0,
                    message: format!(
                        "VTD {v} has l2={s2} (parent l1={parent}) but l1={c1} (cross-county L2 forbidden)"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Small stack-allocated Union-Find for exact O(K) bipartite-forest acyclicity checks (`K <= 64`).
struct SmallUf {
    parent: [u8; 64],
}

impl SmallUf {
    fn new(k: usize) -> Self {
        let mut parent = [0u8; 64];
        for (i, slot) in parent.iter_mut().enumerate().take(k) {
            *slot = i as u8;
        }
        Self { parent }
    }

    #[inline]
    fn find(&mut self, mut x: usize) -> usize {
        while usize::from(self.parent[x]) != x {
            let p = usize::from(self.parent[x]);
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    /// Unions `a` and `b`; returns `false` if they were already in the same block (cycle!).
    #[inline]
    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if ra < rb {
            self.parent[rb] = ra as u8;
        } else {
            self.parent[ra] = rb as u8;
        }
        true
    }
}

struct SubgraphL1Layout {
    n_l1: usize,
    n_l2: usize,
    l1: Vec<i32>,
    l2: Vec<i32>,
    l2_parent_l1: Vec<usize>,
    pop_exempt_whole_l1: Vec<bool>,
    req_whole_seats_override: Vec<usize>,
    l1_l2s: Vec<Vec<usize>>,
}

impl StateGraph {
    /// Loads a preprocessed v3 single-metric (`dra_geod`) `graph.txt` file.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Io`] or [`SolverError::InvalidGraphFormat`] on read/parse errors.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| SolverError::io(path, e))?;
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        let mut line_no = 0usize;

        read_line_checked(&mut reader, &mut line, &mut line_no, path, "header")?;
        let hdr = parse_header(&line, line_no)?;
        let vtds = read_vtd_rows(&mut reader, &mut line, &mut line_no, path, &hdr)?;
        let (l2_parent_l1, l1_l2s) = read_l2_rows(
            &mut reader,
            &mut line,
            &mut line_no,
            path,
            hdr.n_l1,
            hdr.n_l2,
        )?;
        let (adj, edges) = read_primal_edges(
            &mut reader,
            &mut line,
            &mut line_no,
            path,
            hdr.n,
            hdr.m_primal,
        )?;
        let dual_xy = read_dual_vertices(&mut reader, &mut line, &mut line_no, path, hdr.n_dv)?;
        let (dual_edges, has_interior_holes) =
            read_dual_edges(&mut reader, &mut line, &mut line_no, path, &hdr)?;
        let pop_exempt_whole_l1 =
            read_optional_trailers(&mut reader, &mut line, &mut line_no, path, hdr.n_l1)?;

        Self::from_raw(RawGraphData {
            n: hdr.n,
            n_l1: hdr.n_l1,
            n_l2: hdr.n_l2,
            seats: hdr.seats,
            lo_pop: hdr.lo_pop,
            hi_pop: hdr.hi_pop,
            total_pop: vtds.total_pop,
            pop: vtds.pop,
            l1: vtds.l1,
            l2: vtds.l2,
            is_water: vtds.is_water,
            cx: vtds.cx,
            cy: vtds.cy,
            ext_w: vtds.ext_w,
            state_ext_w: vtds.state_ext_w,
            l2_parent_l1,
            pop_exempt_whole_l1,
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: hdr.n_dv,
            dual_xy,
            dual_edges,
            has_interior_holes,
            l1_l2s,
        })
    }

    /// Marks the given Level-1 county/town indices as whole-county 0.1% population-exempt seats
    /// (e.g., Cobb County, GA under FAQ 7).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidConfig`] if any L1 index is `>= self.n_l1`.
    pub fn set_pop_exempt_whole_l1(&mut self, l1_ids: &[usize]) -> Result<()> {
        for &c in l1_ids {
            if c >= self.n_l1 {
                return Err(SolverError::InvalidConfig(format!(
                    "lock_whole_l1 index {c} out of range (n_l1 = {})",
                    self.n_l1
                )));
            }
            self.pop_exempt_whole_l1[c] = true;
        }
        Ok(())
    }

    /// Finalizes a [`StateGraph`] from parsed [`RawGraphData`], constructing deterministic
    /// macro-unit mappings, bitset adjacency masks, and exact `i128` Rule 3 requirements.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidGraphFormat`] on inconsistent L1/L2 metadata or if the
    /// macro graph exceeds [`BitSet512::CAPACITY`] (`512` nodes).
    pub fn from_raw(raw: RawGraphData) -> Result<Self> {
        validate_raw_l2_consistency(&raw)?;
        let MacroAssignment {
            n_macro,
            macro_of_vtd,
            macro_is_water,
        } = assign_macro_units(&raw)?;

        let mut macro_pop = vec![0i64; n_macro];
        let mut macro_vtds = vec![Vec::new(); n_macro];
        let mut macro_ext_w = vec![0.0f64; n_macro];
        let mut macro_cx = vec![0.0f64; n_macro];
        let mut macro_cy = vec![0.0f64; n_macro];
        let mut l2_vtds = vec![Vec::new(); raw.n_l2];

        for i in 0..raw.n {
            let m = macro_of_vtd[i];
            macro_pop[m] += raw.pop[i];
            macro_vtds[m].push(i);
            macro_ext_w[m] += raw.ext_w[i];
            macro_cx[m] += raw.cx[i];
            macro_cy[m] += raw.cy[i];
            if raw.l2[i] >= 0 {
                l2_vtds[raw.l2[i] as usize].push(i);
            }
        }
        for m in 0..n_macro {
            if !macro_vtds[m].is_empty() {
                let cnt = macro_vtds[m].len() as f64;
                macro_cx[m] /= cnt;
                macro_cy[m] /= cnt;
            }
        }

        let req_whole_seats = match raw.req_whole_seats_override {
            Some(ov) if ov.len() == raw.n_l1 => ov,
            _ => compute_req_whole_seats(raw.n_l1, raw.seats, raw.total_pop, &macro_pop),
        };

        let mut pair_w: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for &(u, v, w) in &raw.edges {
            let mu = macro_of_vtd[u];
            let mv = macro_of_vtd[v];
            if mu != mv {
                let key = if mu < mv { (mu, mv) } else { (mv, mu) };
                *pair_w.entry(key).or_insert(0.0) += w;
            }
        }

        let mut macro_adj = vec![Vec::new(); n_macro];
        let mut macro_adj_mask = vec![BitSet512::empty(); n_macro];
        for (&(mu, mv), &w) in &pair_w {
            macro_adj[mu].push((mv, w));
            macro_adj[mv].push((mu, w));
            macro_adj_mask[mu].set(mv);
            macro_adj_mask[mv].set(mu);
        }

        Ok(Self {
            n: raw.n,
            n_l1: raw.n_l1,
            n_l2: raw.n_l2,
            seats: raw.seats,
            lo_pop: raw.lo_pop,
            hi_pop: raw.hi_pop,
            total_pop: raw.total_pop,
            pop: raw.pop,
            l1: raw.l1,
            l2: raw.l2,
            is_water: raw.is_water,
            cx: raw.cx,
            cy: raw.cy,
            ext_w: raw.ext_w,
            state_ext_w: raw.state_ext_w,
            l2_parent_l1: raw.l2_parent_l1,
            pop_exempt_whole_l1: raw.pop_exempt_whole_l1,
            req_whole_seats,
            adj: raw.adj,
            edges: raw.edges,
            n_dv: raw.n_dv,
            dual_xy: raw.dual_xy,
            dual_edges: raw.dual_edges,
            has_interior_holes: raw.has_interior_holes,
            n_macro,
            macro_of_vtd,
            macro_is_water,
            macro_pop,
            macro_vtds,
            macro_adj,
            macro_adj_mask,
            macro_ext_w,
            macro_cx,
            macro_cy,
            l1_l2s: raw.l1_l2s,
            l2_vtds,
        })
    }

    /// Extracts a self-contained [`StateGraph`] on a VTD subset for `sub_seats` districts.
    ///
    /// - Preserves statewide `[self.lo_pop, self.hi_pop]` and inherited Rule 3 requirements for
    ///   intact L1 counties (avoiding subgraph-average Rule 3 drift).
    /// - Distinctly tags interior holes in the planar dual (`-2, -3, ...`) instead of collapsing
    ///   them into the outer state boundary `-1`.
    /// - When `use_l2_as_macro == true`, cleanly promotes contiguous MCDs (`<= hi_pop`) and
    ///   strict-budget spatial BFS chunks into macro units (with `n_l2 = 0` on the subproblem).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidGraphFormat`] on out-of-bounds/duplicate VTDs or macro overflow.
    pub fn extract_subgraph(
        &self,
        sub_vtds: &[usize],
        sub_seats: usize,
        use_l2_as_macro: bool,
    ) -> Result<(Self, Vec<usize>)> {
        let sn = sub_vtds.len();
        let mut old_to_new = vec![usize::MAX; self.n];
        for (ni, &ov) in sub_vtds.iter().enumerate() {
            if ov >= self.n {
                return Err(SolverError::InvalidGraphFormat {
                    line: 0,
                    message: format!("extract_subgraph VTD {ov} out of range (n={})", self.n),
                });
            }
            if old_to_new[ov] != usize::MAX {
                return Err(SolverError::InvalidGraphFormat {
                    line: 0,
                    message: format!("extract_subgraph contains duplicate VTD {ov}"),
                });
            }
            old_to_new[ov] = ni;
        }

        let mut pop = Vec::with_capacity(sn);
        let mut is_water = Vec::with_capacity(sn);
        let mut cx = Vec::with_capacity(sn);
        let mut cy = Vec::with_capacity(sn);
        let mut ext_w = Vec::with_capacity(sn);
        let mut total_pop = 0i64;
        for &ov in sub_vtds {
            pop.push(self.pop[ov]);
            total_pop += self.pop[ov];
            is_water.push(self.is_water[ov]);
            cx.push(self.cx[ov]);
            cy.push(self.cy[ov]);
            ext_w.push(self.ext_w[ov]);
        }

        let mut adj = vec![Vec::new(); sn];
        let mut edges = Vec::new();
        for &(u, v, w) in &self.edges {
            let nu = old_to_new[u];
            let nv = old_to_new[v];
            if nu != usize::MAX && nv != usize::MAX {
                let (a, b) = if nu < nv { (nu, nv) } else { (nv, nu) };
                edges.push((a, b, w));
                adj[a].push(PrimalEdge { to: b, w });
                adj[b].push(PrimalEdge { to: a, w });
            } else if nu != usize::MAX {
                ext_w[nu] += w;
            } else if nv != usize::MAX {
                ext_w[nv] += w;
            }
        }
        let state_ext_w: f64 = ext_w.iter().sum();

        let (dual_xy, dual_edges, has_interior_holes) = self.induce_dual_edges(&old_to_new);
        let n_dv = dual_xy.len();

        let layout = if use_l2_as_macro {
            self.build_l2_promoted_layout(sub_vtds, &pop, &cx, &cy, &adj)
        } else {
            self.build_l1_preserved_layout(sub_vtds, &adj)
        };

        let sub_g = Self::from_raw(RawGraphData {
            n: sn,
            n_l1: layout.n_l1,
            n_l2: layout.n_l2,
            seats: sub_seats,
            lo_pop: self.lo_pop,
            hi_pop: self.hi_pop,
            total_pop,
            pop,
            l1: layout.l1,
            l2: layout.l2,
            is_water,
            cx,
            cy,
            ext_w,
            state_ext_w,
            l2_parent_l1: layout.l2_parent_l1,
            pop_exempt_whole_l1: layout.pop_exempt_whole_l1,
            req_whole_seats_override: Some(layout.req_whole_seats_override),
            adj,
            edges,
            n_dv,
            dual_xy,
            dual_edges,
            has_interior_holes,
            l1_l2s: layout.l1_l2s,
        })?;
        Ok((sub_g, sub_vtds.to_vec()))
    }

    /// Induces planar dual edges for a subgraph while distinguishing the outer state exterior
    /// (`-1`) from strictly interior holes (`-2, -3, ...`).
    fn induce_dual_edges(&self, old_to_new: &[usize]) -> (Vec<(f64, f64)>, Vec<DualEdge>, bool) {
        // Compute connected components of excluded faces so exterior-connected faces map to -1
        // and strictly interior holes map to distinct IDs -2, -3, ...
        let mut excl_adj: Vec<Vec<usize>> = vec![Vec::new(); self.n];
        let mut touches_outer_ext = vec![false; self.n];
        for de in &self.dual_edges {
            let l_in = de.lf >= 0 && old_to_new[de.lf as usize] != usize::MAX;
            let r_in = de.rf >= 0 && old_to_new[de.rf as usize] != usize::MAX;
            if !l_in && !r_in {
                if de.lf >= 0 && de.rf >= 0 {
                    let lu = de.lf as usize;
                    let ru = de.rf as usize;
                    excl_adj[lu].push(ru);
                    excl_adj[ru].push(lu);
                } else if de.lf >= 0 && de.rf == -1 {
                    touches_outer_ext[de.lf as usize] = true;
                } else if de.rf >= 0 && de.lf == -1 {
                    touches_outer_ext[de.rf as usize] = true;
                }
            }
        }

        let mut excl_face_id = vec![0i32; self.n];
        let mut q = VecDeque::new();
        for f in 0..self.n {
            if old_to_new[f] == usize::MAX && touches_outer_ext[f] && excl_face_id[f] == 0 {
                excl_face_id[f] = -1;
                q.push_back(f);
                while let Some(u) = q.pop_front() {
                    for &nb in &excl_adj[u] {
                        if excl_face_id[nb] == 0 {
                            excl_face_id[nb] = -1;
                            q.push_back(nb);
                        }
                    }
                }
            }
        }
        let mut next_hole_id = -2i32;
        for f in 0..self.n {
            if old_to_new[f] == usize::MAX && excl_face_id[f] == 0 {
                let hid = next_hole_id;
                next_hole_id -= 1;
                excl_face_id[f] = hid;
                q.push_back(f);
                while let Some(u) = q.pop_front() {
                    for &nb in &excl_adj[u] {
                        if excl_face_id[nb] == 0 {
                            excl_face_id[nb] = hid;
                            q.push_back(nb);
                        }
                    }
                }
            }
        }

        let map_face = |f: i32| -> i32 {
            if f < 0 {
                return f;
            }
            let fu = f as usize;
            if old_to_new[fu] != usize::MAX {
                old_to_new[fu] as i32
            } else if excl_face_id[fu] < 0 {
                excl_face_id[fu]
            } else {
                -1
            }
        };

        let mut dv_map = vec![usize::MAX; self.n_dv];
        let mut dual_xy = Vec::new();
        let mut dual_edges = Vec::new();
        let mut has_holes = false;

        for de in &self.dual_edges {
            let nl = map_face(de.lf);
            let nr = map_face(de.rf);
            if nl == nr || (nl < 0 && nr < 0) {
                continue;
            }
            if nl < -1 || nr < -1 {
                has_holes = true;
            }
            let d1 = if dv_map[de.dv1] == usize::MAX {
                let id = dual_xy.len();
                dv_map[de.dv1] = id;
                dual_xy.push(self.dual_xy[de.dv1]);
                id
            } else {
                dv_map[de.dv1]
            };
            let d2 = if dv_map[de.dv2] == usize::MAX {
                let id = dual_xy.len();
                dv_map[de.dv2] = id;
                dual_xy.push(self.dual_xy[de.dv2]);
                id
            } else {
                dv_map[de.dv2]
            };
            dual_edges.push(DualEdge {
                dv1: d1,
                dv2: d2,
                lf: nl,
                rf: nr,
                w: de.w,
            });
        }
        (dual_xy, dual_edges, has_holes)
    }

    fn build_l1_preserved_layout(
        &self,
        sub_vtds: &[usize],
        adj: &[Vec<PrimalEdge>],
    ) -> SubgraphL1Layout {
        let sn = sub_vtds.len();
        let mut l1_counts: HashMap<usize, usize> = HashMap::new();
        for &ov in sub_vtds {
            if self.l1[ov] >= 0 {
                *l1_counts.entry(self.l1[ov] as usize).or_insert(0) += 1;
            }
        }

        let mut l1_remap: HashMap<usize, usize> = HashMap::new();
        let mut new_l1 = vec![-1i32; sn];
        let mut new_exempt = Vec::new();
        let mut new_req = Vec::new();
        for (ni, &ov) in sub_vtds.iter().enumerate() {
            let oc = self.l1[ov];
            if oc >= 0 {
                let ocu = oc as usize;
                let nc = *l1_remap.entry(ocu).or_insert_with(|| {
                    let id = new_exempt.len();
                    let intact =
                        l1_counts.get(&ocu).copied().unwrap_or(0) == self.macro_vtds[ocu].len();
                    new_exempt.push(intact && self.pop_exempt_whole_l1[ocu]);
                    new_req.push(if intact { self.req_whole_seats[ocu] } else { 0 });
                    id
                });
                new_l1[ni] = nc as i32;
            }
        }
        let nl1 = new_exempt.len();

        // Only emit contiguous L2 MCD components inside the subgraph (splitting clipped MCDs cleanly).
        let mut new_l2 = vec![-1i32; sn];
        let mut nl2_parent = Vec::new();
        let mut nl1_l2s = vec![Vec::new(); nl1];
        if self.n_l2 > 0 {
            let mut by_l2: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (ni, &ov) in sub_vtds.iter().enumerate() {
                if self.l2[ov] >= 0 && new_l1[ni] >= 0 {
                    by_l2
                        .entry((new_l1[ni] as usize, self.l2[ov] as usize))
                        .or_default()
                        .push(ni);
                }
            }
            for ((p1, _os), members) in by_l2 {
                let mset: HashSet<usize> = members.iter().copied().collect();
                let mut vis: HashSet<usize> = HashSet::with_capacity(members.len());
                for &start in &members {
                    if !vis.insert(start) {
                        continue;
                    }
                    let id = nl2_parent.len();
                    nl2_parent.push(p1);
                    nl1_l2s[p1].push(id);
                    let mut stk = vec![start];
                    while let Some(u) = stk.pop() {
                        new_l2[u] = id as i32;
                        for e in &adj[u] {
                            if mset.contains(&e.to) && vis.insert(e.to) {
                                stk.push(e.to);
                            }
                        }
                    }
                }
            }
        }

        SubgraphL1Layout {
            n_l1: nl1,
            n_l2: nl2_parent.len(),
            l1: new_l1,
            l2: new_l2,
            l2_parent_l1: nl2_parent,
            pop_exempt_whole_l1: new_exempt,
            req_whole_seats_override: new_req,
            l1_l2s: nl1_l2s,
        }
    }

    fn build_l2_promoted_layout(
        &self,
        sub_vtds: &[usize],
        pop: &[i64],
        cx: &[f64],
        cy: &[f64],
        adj: &[Vec<PrimalEdge>],
    ) -> SubgraphL1Layout {
        let sn = sub_vtds.len();
        let mut new_l1 = vec![-1i32; sn];
        let mut next_g = 0usize;
        let mut unassigned: Vec<usize> = Vec::new();

        if self.n_l2 > 0 {
            let mut by_l2: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (ni, &ov) in sub_vtds.iter().enumerate() {
                if self.l2[ov] >= 0 {
                    by_l2.entry(self.l2[ov] as usize).or_default().push(ni);
                } else {
                    unassigned.push(ni);
                }
            }
            for members in by_l2.values() {
                let mset: HashSet<usize> = members.iter().copied().collect();
                let mut vis: HashSet<usize> = HashSet::with_capacity(members.len());
                for &start in members {
                    if !vis.insert(start) {
                        continue;
                    }
                    let mut comp = Vec::new();
                    let mut stk = vec![start];
                    let mut cpop = 0i64;
                    while let Some(u) = stk.pop() {
                        comp.push(u);
                        cpop += pop[u];
                        for e in &adj[u] {
                            if mset.contains(&e.to) && vis.insert(e.to) {
                                stk.push(e.to);
                            }
                        }
                    }
                    if cpop <= self.hi_pop {
                        let gid = next_g as i32;
                        next_g += 1;
                        for u in comp {
                            new_l1[u] = gid;
                        }
                    } else {
                        unassigned.extend(comp);
                    }
                }
            }
        } else {
            unassigned.extend(0..sn);
        }

        if next_g + unassigned.len() <= 260 {
            for u in unassigned {
                new_l1[u] = next_g as i32;
                next_g += 1;
            }
        } else {
            next_g = self.chunk_unassigned_vtds(
                sub_vtds,
                pop,
                cx,
                cy,
                adj,
                &mut unassigned,
                &mut new_l1,
                next_g,
            );
        }

        SubgraphL1Layout {
            n_l1: next_g,
            n_l2: 0,
            l1: new_l1,
            l2: vec![-1i32; sn],
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![false; next_g],
            req_whole_seats_override: vec![0; next_g],
            l1_l2s: vec![Vec::new(); next_g],
        }
    }

    /// Strict pre-enqueue BFS chunker keeping promoted macro subgraphs compact (`<= 480` nodes).
    #[expect(
        clippy::too_many_arguments,
        reason = "Private subgraph chunker receives borrowed vertex attribute slices directly"
    )]
    fn chunk_unassigned_vtds(
        &self,
        sub_vtds: &[usize],
        pop: &[i64],
        cx: &[f64],
        cy: &[f64],
        adj: &[Vec<PrimalEdge>],
        unassigned: &mut [usize],
        new_l1: &mut [i32],
        mut next_g: usize,
    ) -> usize {
        let sn = sub_vtds.len();
        let budget = 240usize.saturating_sub(next_g).max(40);
        let un_pop: i64 = unassigned.iter().map(|&u| pop[u]).sum();
        let chunk_pop = (un_pop / budget as i64).max(18_000);
        let chunk_cnt = (unassigned.len() / budget).max(5);
        let uset: HashSet<usize> = unassigned.iter().copied().collect();
        let mut assigned_u = vec![false; sn];

        unassigned.sort_by(|&a, &b| {
            self.l2[sub_vtds[a]]
                .cmp(&self.l2[sub_vtds[b]])
                .then_with(|| cx[a].total_cmp(&cx[b]))
                .then_with(|| cy[a].total_cmp(&cy[b]))
        });

        for &seed_u in unassigned.iter() {
            if assigned_u[seed_u] {
                continue;
            }
            let seed_l2 = self.l2[sub_vtds[seed_u]];
            let gid = next_g as i32;
            next_g += 1;
            let mut q = VecDeque::new();
            assigned_u[seed_u] = true;
            new_l1[seed_u] = gid;
            let mut cur_p = pop[seed_u];
            let mut cur_c = 1usize;
            q.push_back(seed_u);
            while let Some(u) = q.pop_front() {
                if cur_p >= chunk_pop || cur_c >= chunk_cnt {
                    break;
                }
                for e in &adj[u] {
                    if cur_p >= chunk_pop || cur_c >= chunk_cnt {
                        break;
                    }
                    if uset.contains(&e.to)
                        && !assigned_u[e.to]
                        && self.l2[sub_vtds[e.to]] == seed_l2
                    {
                        assigned_u[e.to] = true;
                        new_l1[e.to] = gid;
                        cur_p += pop[e.to];
                        cur_c += 1;
                        q.push_back(e.to);
                    }
                }
            }
        }

        // Only merge synthetic chunks (never real promoted MCDs!) if next_g > 480.
        while next_g > 480 {
            if !merge_smallest_group(sn, next_g, pop, adj, new_l1) {
                break;
            }
            next_g = compact_group_ids(new_l1);
        }
        next_g
    }

    /// Exact total internal cut length (WGS84 geodesic meters) of a full VTD district assignment.
    #[must_use]
    pub fn cut_length(&self, assign: &[usize]) -> f64 {
        let mut cut = 0.0;
        for &(u, v, w) in &self.edges {
            if assign[u] != assign[v] {
                cut += w;
            }
        }
        cut
    }

    /// Exact total district perimeter (meters): `state_ext_w + 2 * cut_length(assign)`.
    #[must_use]
    pub fn total_perimeter(&self, assign: &[usize]) -> f64 {
        self.state_ext_w + 2.0 * self.cut_length(assign)
    }

    /// Checks exact-target Rule 3 whole-county containment (`county_pop * K / total_pop`).
    #[must_use]
    pub fn satisfies_rule3(&self, assign: &[usize]) -> bool {
        if assign.len() != self.n {
            return false;
        }
        if !self.req_whole_seats.iter().any(|&m| m > 0) {
            return true;
        }
        // -2 = empty, >= 0 = unique L1 owner, -1 = spans multiple L1 units
        let mut dist_l1 = vec![-2i32; self.seats];
        for (v, &d) in assign.iter().enumerate() {
            let c = self.l1[v];
            if c < 0 {
                continue;
            }
            if d >= self.seats {
                return false;
            }
            if dist_l1[d] == -2 {
                dist_l1[d] = c;
            } else if dist_l1[d] != c {
                dist_l1[d] = -1;
            }
        }
        let mut whole_cnt = vec![0usize; self.n_l1];
        for &owner in &dist_l1 {
            if owner >= 0 {
                whole_cnt[owner as usize] += 1;
            }
        }
        for c in 0..self.n_l1 {
            if self.req_whole_seats[c] > 0 && whole_cnt[c] < self.req_whole_seats[c] {
                return false;
            }
        }
        true
    }

    /// Counts total Level-1 splits: `sum_c max(0, num_districts_touching(c) - 1)`.
    #[must_use]
    pub fn count_l1_splits(&self, assign: &[usize]) -> usize {
        if assign.len() != self.n {
            return usize::MAX;
        }
        if self.seats <= 64 {
            let mut c_mask = vec![0u64; self.n_l1];
            for (v, &d) in assign.iter().enumerate() {
                let c = self.l1[v];
                if c >= 0 && d < self.seats {
                    c_mask[c as usize] |= 1u64 << d;
                }
            }
            return c_mask
                .iter()
                .map(|&m| (m.count_ones() as usize).saturating_sub(1))
                .sum();
        }
        let mut touched: Vec<HashSet<usize>> = vec![HashSet::new(); self.n_l1];
        for (v, &d) in assign.iter().enumerate() {
            let c = self.l1[v];
            if c >= 0 && d < self.seats {
                touched[c as usize].insert(d);
            }
        }
        touched.iter().map(|s| s.len().saturating_sub(1)).sum()
    }

    /// Computes exact per-block Rule 4 forest audit (`splits_b <= k_b - 1` iff acyclic forest).
    #[must_use]
    pub fn rule4_block_audit(&self, assign: &[usize]) -> Rule4BlockAudit {
        if assign.len() != self.n || self.seats == 0 {
            return Rule4BlockAudit {
                num_blocks: 0,
                total_splits: usize::MAX,
                max_legal_splits: 0,
                is_acyclic: false,
            };
        }
        if self.seats <= 64 {
            let mut c_mask = vec![0u64; self.n_l1];
            for (v, &d) in assign.iter().enumerate() {
                if d >= self.seats {
                    return Rule4BlockAudit {
                        num_blocks: 0,
                        total_splits: usize::MAX,
                        max_legal_splits: 0,
                        is_acyclic: false,
                    };
                }
                let c = self.l1[v];
                if c >= 0 {
                    c_mask[c as usize] |= 1u64 << d;
                }
            }
            let mut uf = SmallUf::new(self.seats);
            let mut total_splits = 0usize;
            let mut is_acyclic = true;
            for &mask_in in &c_mask {
                let deg = mask_in.count_ones() as usize;
                if deg >= 2 {
                    total_splits += deg - 1;
                    let d0 = mask_in.trailing_zeros() as usize;
                    let mut m = mask_in & (mask_in - 1);
                    while m != 0 {
                        let dj = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if !uf.union(d0, dj) {
                            is_acyclic = false;
                        }
                    }
                }
            }
            let mut roots = 0u64;
            for d in 0..self.seats {
                roots |= 1u64 << uf.find(d);
            }
            let num_blocks = roots.count_ones() as usize;
            return Rule4BlockAudit {
                num_blocks,
                total_splits,
                max_legal_splits: self.seats.saturating_sub(num_blocks),
                is_acyclic,
            };
        }
        self.rule4_block_audit_large(assign)
    }

    fn rule4_block_audit_large(&self, assign: &[usize]) -> Rule4BlockAudit {
        let mut touched: Vec<Vec<usize>> = vec![Vec::new(); self.n_l1];
        for (v, &d) in assign.iter().enumerate() {
            if d >= self.seats {
                return Rule4BlockAudit {
                    num_blocks: 0,
                    total_splits: usize::MAX,
                    max_legal_splits: 0,
                    is_acyclic: false,
                };
            }
            let c = self.l1[v];
            if c >= 0 {
                let row = &mut touched[c as usize];
                if !row.contains(&d) {
                    row.push(d);
                }
            }
        }
        let mut parent: Vec<usize> = (0..self.seats).collect();
        let find = |p: &mut [usize], mut x: usize| -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        };
        let mut total_splits = 0usize;
        let mut is_acyclic = true;
        for row in &touched {
            if row.len() >= 2 {
                total_splits += row.len() - 1;
                let d0 = row[0];
                for &dj in &row[1..] {
                    let r0 = find(&mut parent, d0);
                    let rj = find(&mut parent, dj);
                    if r0 == rj {
                        is_acyclic = false;
                    } else {
                        parent[rj] = r0;
                    }
                }
            }
        }
        let mut roots: HashSet<usize> = HashSet::new();
        for d in 0..self.seats {
            roots.insert(find(&mut parent, d));
        }
        let num_blocks = roots.len();
        Rule4BlockAudit {
            num_blocks,
            total_splits,
            max_legal_splits: self.seats.saturating_sub(num_blocks),
            is_acyclic,
        }
    }

    /// Returns `true` iff every whole-county block of `k_b` districts has `<= k_b - 1` L1 splits
    /// (equivalently, the county–district bipartite incidence graph is an acyclic forest).
    #[must_use]
    pub fn satisfies_rule4_per_block(&self, assign: &[usize]) -> bool {
        if assign.len() != self.n {
            return false;
        }
        if self.seats <= 1 || self.n_l1 == 0 {
            return true;
        }
        if self.seats <= 64 {
            let mut c_mask = vec![0u64; self.n_l1];
            for (v, &d) in assign.iter().enumerate() {
                if d >= self.seats {
                    return false;
                }
                let c = self.l1[v];
                if c >= 0 {
                    c_mask[c as usize] |= 1u64 << d;
                }
            }
            let mut uf = SmallUf::new(self.seats);
            for &mask_in in &c_mask {
                if mask_in.count_ones() >= 2 {
                    let d0 = mask_in.trailing_zeros() as usize;
                    let mut m = mask_in & (mask_in - 1);
                    while m != 0 {
                        let dj = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if !uf.union(d0, dj) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        self.rule4_block_audit_large(assign).is_acyclic
    }

    /// Returns the whole-county block ID for each district `0..self.seats`.
    ///
    /// Two districts share the same block ID iff they are connected by a path of split counties.
    #[must_use]
    pub fn district_blocks(&self, assign: &[usize]) -> Vec<usize> {
        if self.seats <= 64 && assign.len() == self.n {
            let mut c_mask = vec![0u64; self.n_l1];
            for (v, &d) in assign.iter().enumerate() {
                let c = self.l1[v];
                if c >= 0 && d < self.seats {
                    c_mask[c as usize] |= 1u64 << d;
                }
            }
            let mut uf = SmallUf::new(self.seats);
            for &mask_in in &c_mask {
                if mask_in.count_ones() >= 2 {
                    let d0 = mask_in.trailing_zeros() as usize;
                    let mut m = mask_in & (mask_in - 1);
                    while m != 0 {
                        let dj = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let _ = uf.union(d0, dj);
                    }
                }
            }
            return (0..self.seats).map(|d| uf.find(d)).collect();
        }
        (0..self.seats).collect()
    }

    /// Checks Rule 5 per-block MCD forest acyclicity inside every split county (FAQ 6).
    ///
    /// Short-circuits in `O(1)` when `self.n_l2 == 0` (all 30 non-MCD states + town-L1 states).
    #[must_use]
    pub fn satisfies_rule5(&self, assign: &[usize]) -> bool {
        if self.n_l2 == 0 {
            return true;
        }
        if assign.len() != self.n {
            return false;
        }
        if self.seats <= 64 {
            let mut c_mask = vec![0u64; self.n_l1];
            let mut l2_mask = vec![0u64; self.n_l2];
            for (v, &d) in assign.iter().enumerate() {
                if d >= self.seats {
                    return false;
                }
                let bit = 1u64 << d;
                let c = self.l1[v];
                if c >= 0 {
                    c_mask[c as usize] |= bit;
                }
                let s2 = self.l2[v];
                if s2 >= 0 {
                    l2_mask[s2 as usize] |= bit;
                }
            }
            for c in 0..self.n_l1 {
                if c_mask[c].count_ones() <= 1 || self.l1_l2s[c].is_empty() {
                    continue;
                }
                let mut uf = SmallUf::new(self.seats);
                for &s2 in &self.l1_l2s[c] {
                    let mask_in = l2_mask[s2];
                    if mask_in.count_ones() >= 2 {
                        let d0 = mask_in.trailing_zeros() as usize;
                        let mut m = mask_in & (mask_in - 1);
                        while m != 0 {
                            let dj = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if !uf.union(d0, dj) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }
        self.satisfies_rule5_large(assign)
    }

    fn satisfies_rule5_large(&self, assign: &[usize]) -> bool {
        let mut l2_dists: Vec<Vec<usize>> = vec![Vec::new(); self.n_l2];
        for (v, &d) in assign.iter().enumerate() {
            if d >= self.seats {
                return false;
            }
            let s2 = self.l2[v];
            if s2 >= 0 {
                let row = &mut l2_dists[s2 as usize];
                if !row.contains(&d) {
                    row.push(d);
                }
            }
        }
        let find = |p: &mut [usize], mut x: usize| -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        };
        for c in 0..self.n_l1 {
            if self.l1_l2s[c].is_empty() {
                continue;
            }
            let mut parent: Vec<usize> = (0..self.seats).collect();
            for &s2 in &self.l1_l2s[c] {
                let row = &l2_dists[s2];
                if row.len() >= 2 {
                    let d0 = row[0];
                    for &dj in &row[1..] {
                        let r0 = find(&mut parent, d0);
                        let rj = find(&mut parent, dj);
                        if r0 == rj {
                            return false;
                        }
                        parent[rj] = r0;
                    }
                }
            }
        }
        true
    }

    /// Evaluates Rule 2 population balance and FAQ 7 whole-county population-exception compliance.
    ///
    /// Returns `(population_balanced, pop_exempt_ok, district_pops, max_pop_deviation)`.
    #[must_use]
    pub fn check_population_balance(&self, assign: &[usize]) -> (bool, bool, Vec<i64>, f64) {
        let mut district_pops = vec![0i64; self.seats];
        let mut dist_l1 = vec![-2i32; self.seats];
        for (v, &d) in assign.iter().enumerate() {
            if d >= self.seats {
                return (false, false, district_pops, f64::INFINITY);
            }
            district_pops[d] += self.pop[v];
            let c = self.l1[v];
            if c >= 0 {
                if dist_l1[d] == -2 {
                    dist_l1[d] = c;
                } else if dist_l1[d] != c {
                    dist_l1[d] = -1;
                }
            }
        }

        let mut exempt_dist = vec![false; self.seats];
        let mut pop_exempt_ok = true;
        for c in 0..self.n_l1 {
            if !self.pop_exempt_whole_l1[c] || self.macro_vtds[c].is_empty() {
                continue;
            }
            let d0 = assign[self.macro_vtds[c][0]];
            let all_same = self.macro_vtds[c].iter().all(|&v| assign[v] == d0);
            if all_same && d0 < self.seats && dist_l1[d0] == c as i32 && !exempt_dist[d0] {
                exempt_dist[d0] = true;
            } else {
                pop_exempt_ok = false;
            }
        }

        let ideal = if self.seats > 0 && self.total_pop > 0 {
            (self.total_pop as f64) / (self.seats as f64)
        } else {
            0.0
        };
        let mut population_balanced = true;
        let mut max_pop_deviation = 0.0f64;
        for d in 0..self.seats {
            if exempt_dist[d] {
                continue;
            }
            let p = district_pops[d];
            if p < self.lo_pop || p > self.hi_pop {
                population_balanced = false;
            }
            if ideal > 0.0 {
                let dev = ((p as f64) - ideal).abs() / ideal;
                if dev > max_pop_deviation {
                    max_pop_deviation = dev;
                }
            }
        }

        (
            population_balanced,
            pop_exempt_ok,
            district_pops,
            max_pop_deviation,
        )
    }

    /// Returns `true` iff `target_d` is an intact whole-county `pop_exempt_whole_l1` district.
    #[must_use]
    pub fn district_is_pop_exempt(&self, assign: &[usize], target_d: usize) -> bool {
        if assign.len() != self.n || target_d >= self.seats {
            return false;
        }
        let mut owner = -2i32;
        for (v, &d) in assign.iter().enumerate() {
            if d != target_d {
                continue;
            }
            let c = self.l1[v];
            if c < 0 {
                continue;
            }
            if owner == -2 {
                owner = c;
            } else if owner != c {
                return false;
            }
        }
        if owner < 0 {
            return false;
        }
        let cu = owner as usize;
        self.pop_exempt_whole_l1[cu] && self.macro_vtds[cu].iter().all(|&v| assign[v] == target_d)
    }

    /// Checks exact DRA-graph contiguity of every district `0..self.seats`.
    #[must_use]
    pub fn all_districts_contiguous(&self, assign: &[usize]) -> bool {
        if assign.len() != self.n {
            return false;
        }
        let mut by_d = vec![Vec::new(); self.seats];
        for (i, &d) in assign.iter().enumerate() {
            if d >= self.seats {
                return false;
            }
            by_d[d].push(i);
        }
        let mut vis = vec![0u32; self.n];
        let mut stamp = 0u32;
        let mut stack = Vec::new();
        for (d, members) in by_d.iter().enumerate() {
            if members.is_empty() {
                return false;
            }
            stamp += 1;
            let s = members[0];
            vis[s] = stamp;
            stack.clear();
            stack.push(s);
            let mut cnt = 1usize;
            while let Some(u) = stack.pop() {
                for e in &self.adj[u] {
                    if assign[e.to] == d && vis[e.to] != stamp {
                        vis[e.to] = stamp;
                        cnt += 1;
                        stack.push(e.to);
                    }
                }
            }
            if cnt != members.len() {
                return false;
            }
        }
        true
    }

    /// Checks exact DRA-graph contiguity of a single district `target_d`.
    #[must_use]
    pub fn district_is_contiguous(&self, assign: &[usize], target_d: usize) -> bool {
        if assign.len() != self.n || target_d >= self.seats {
            return false;
        }
        let mut total = 0usize;
        let mut start = usize::MAX;
        for (i, &d) in assign.iter().enumerate() {
            if d == target_d {
                total += 1;
                if start == usize::MAX {
                    start = i;
                }
            }
        }
        if total == 0 {
            return false;
        }
        let mut vis = vec![false; self.n];
        let mut stack = Vec::with_capacity(total.min(512));
        vis[start] = true;
        stack.push(start);
        let mut seen = 1usize;
        while let Some(u) = stack.pop() {
            for e in &self.adj[u] {
                if assign[e.to] == target_d && !vis[e.to] {
                    vis[e.to] = true;
                    seen += 1;
                    stack.push(e.to);
                }
            }
        }
        seen == total
    }

    /// Single canonical fast legality check across all 5 competition rules (Rules 1–5 + FAQ 7).
    #[must_use]
    pub fn is_feasible_plan(&self, assign: &[usize]) -> bool {
        if assign.len() != self.n {
            return false;
        }
        let (pop_ok, exempt_ok, _, _) = self.check_population_balance(assign);
        pop_ok
            && exempt_ok
            && self.satisfies_rule4_per_block(assign)
            && self.satisfies_rule5(assign)
            && self.satisfies_rule3(assign)
            && self.all_districts_contiguous(assign)
    }

    /// Runs a comprehensive 5-rule audit of a candidate VTD district assignment.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::ValidationFailed`] if `assign.len() != self.n` or any district ID
    /// is out of range `0..self.seats`.
    pub fn validate_plan(&self, assign: &[usize]) -> Result<PlanValidation> {
        if assign.len() != self.n {
            return Err(SolverError::ValidationFailed(format!(
                "assignment length ({}) does not match VTD count ({})",
                assign.len(),
                self.n
            )));
        }
        for (v, &d) in assign.iter().enumerate() {
            if d >= self.seats {
                return Err(SolverError::ValidationFailed(format!(
                    "VTD {v} assigned to invalid district {d} (seats = {})",
                    self.seats
                )));
            }
        }
        let (population_balanced, pop_exempt_ok, district_pops, max_pop_deviation) =
            self.check_population_balance(assign);
        let r4 = self.rule4_block_audit(assign);
        let cut_m = self.cut_length(assign);

        Ok(PlanValidation {
            total_perim_m: self.state_ext_w + 2.0 * cut_m,
            cut_m,
            district_pops,
            max_pop_deviation,
            l1_splits: r4.total_splits,
            rule4_blocks: r4.num_blocks,
            contiguous: self.all_districts_contiguous(assign),
            population_balanced,
            pop_exempt_ok,
            rule3_ok: self.satisfies_rule3(assign),
            rule4_acyclic: r4.is_acyclic,
            rule5_ok: self.satisfies_rule5(assign),
        })
    }
}

fn merge_smallest_group(
    sn: usize,
    next_g: usize,
    pop: &[i64],
    adj: &[Vec<PrimalEdge>],
    new_l1: &mut [i32],
) -> bool {
    let mut gpop = vec![0i64; next_g];
    let mut gnodes = vec![Vec::new(); next_g];
    for u in 0..sn {
        if new_l1[u] >= 0 {
            let g = new_l1[u] as usize;
            gpop[g] += pop[u];
            gnodes[g].push(u);
        }
    }
    let mut order: Vec<usize> = (0..next_g).filter(|&g| !gnodes[g].is_empty()).collect();
    order.sort_by_key(|&g| gpop[g]);
    for &g in &order {
        let mut best_nb = usize::MAX;
        let mut best_p = i64::MAX;
        for &u in &gnodes[g] {
            for e in &adj[u] {
                if new_l1[e.to] < 0 {
                    continue;
                }
                let nb = new_l1[e.to] as usize;
                if nb != g && gpop[nb] < best_p {
                    best_p = gpop[nb];
                    best_nb = nb;
                }
            }
        }
        if best_nb != usize::MAX {
            for &u in &gnodes[g] {
                new_l1[u] = best_nb as i32;
            }
            return true;
        }
    }
    false
}

fn compact_group_ids(new_l1: &mut [i32]) -> usize {
    let mut cmap: HashMap<i32, i32> = HashMap::new();
    let mut next_id = 0i32;
    for slot in new_l1.iter_mut() {
        let g = *slot;
        if g >= 0 {
            let ng = *cmap.entry(g).or_insert_with(|| {
                let r = next_id;
                next_id += 1;
                r
            });
            *slot = ng;
        }
    }
    next_id as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(
        clippy::too_many_arguments,
        reason = "Compact test graph builder fixture"
    )]
    fn chain_graph(
        pops: &[i64],
        l1: &[i32],
        l2: &[i32],
        l2_parent_l1: Vec<usize>,
        seats: usize,
        lo_pop: i64,
        hi_pop: i64,
        pop_exempt_whole_l1: Vec<bool>,
    ) -> Result<StateGraph> {
        let n = pops.len();
        let n_l1 = pop_exempt_whole_l1.len();
        let n_l2 = l2_parent_l1.len();
        let mut adj = vec![Vec::new(); n];
        let mut edges = Vec::new();
        for i in 0..n.saturating_sub(1) {
            edges.push((i, i + 1, 100.0));
            adj[i].push(PrimalEdge {
                to: i + 1,
                w: 100.0,
            });
            adj[i + 1].push(PrimalEdge { to: i, w: 100.0 });
        }
        let mut l1_l2s = vec![Vec::new(); n_l1];
        for (s2, &p1) in l2_parent_l1.iter().enumerate() {
            l1_l2s[p1].push(s2);
        }
        let total_pop: i64 = pops.iter().sum();
        StateGraph::from_raw(RawGraphData {
            n,
            n_l1,
            n_l2,
            seats,
            lo_pop,
            hi_pop,
            total_pop,
            pop: pops.to_vec(),
            l1: l1.to_vec(),
            l2: l2.to_vec(),
            is_water: vec![false; n],
            cx: (0..n).map(|i| i as f64).collect(),
            cy: vec![0.0; n],
            ext_w: vec![200.0; n],
            state_ext_w: 200.0 * n as f64,
            l2_parent_l1,
            pop_exempt_whole_l1,
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s,
        })
    }

    #[test]
    fn rule4_per_block_rejects_multi_block_cycle() -> Result<()> {
        // 4 seats, 4 counties:
        // Block 1: County 0 -> District 0 (1 seat, 0 splits)
        // Block 2: Counties {1, 2, 3} -> Districts {1, 2, 3} with a 4-cycle on {C1, C2} x {D1, D2}
        // plus C3 split {D2, D3} => total splits = 3 <= K - 1, yet Block 2 has 3 splits for 3 seats!
        let n = 6;
        let mut adj = vec![Vec::new(); n];
        let mut edges = Vec::new();
        for &(u, v) in &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 3), (2, 4)] {
            edges.push((u, v, 100.0));
            adj[u].push(PrimalEdge { to: v, w: 100.0 });
            adj[v].push(PrimalEdge { to: u, w: 100.0 });
        }
        let g = StateGraph::from_raw(RawGraphData {
            n,
            n_l1: 4,
            n_l2: 0,
            seats: 4,
            lo_pop: 999,
            hi_pop: 1001,
            total_pop: 4000,
            pop: vec![1000, 500, 500, 500, 500, 1000],
            l1: vec![0, 1, 1, 2, 2, 3],
            l2: vec![-1; n],
            is_water: vec![false; n],
            cx: (0..n).map(|i| i as f64).collect(),
            cy: vec![0.0; n],
            ext_w: vec![100.0; n],
            state_ext_w: 600.0,
            l2_parent_l1: Vec::new(),
            pop_exempt_whole_l1: vec![false; 4],
            req_whole_seats_override: None,
            adj,
            edges,
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            has_interior_holes: false,
            l1_l2s: vec![Vec::new(); 4],
        })?;

        // D0={0} (C0), D1={1,3} (C1,C2), D2={2,4} (C1,C2), D3={5} (C3) -> 2 splits, 4-cycle on {C1,C2}x{D1,D2}!
        let assign_cyc = vec![0, 1, 2, 1, 2, 3];
        assert_eq!(g.count_l1_splits(&assign_cyc), 2);
        assert!(!g.satisfies_rule4_per_block(&assign_cyc));
        let val = g.validate_plan(&assign_cyc)?;
        assert!(!val.rule4_acyclic);
        assert!(!val.is_fully_valid());

        // Acyclic forest: D0={0}, D1={1,2}, D2={3,4}, D3={5} -> 0 splits, 4 blocks
        let assign_ok = vec![0, 1, 1, 2, 2, 3];
        let val_ok = g.validate_plan(&assign_ok)?;
        assert!(val_ok.rule4_acyclic);
        assert_eq!(val_ok.rule4_blocks, 4);
        assert!(val_ok.is_fully_valid());
        Ok(())
    }

    #[test]
    fn rule5_rejects_intra_county_l2_cycle() -> Result<()> {
        // Single county (L1=0) with 3 MCDs (L2=0,1,2) and 3 districts:
        // D0 takes MCD 0 intact; D1 and D2 form a 4-cycle across MCD 1 & MCD 2 (2 splits <= 3-1, cyclic!)
        let g = chain_graph(
            &[1000, 500, 500, 500, 500],
            &[0, 0, 0, 0, 0],
            &[0, 1, 1, 2, 2],
            vec![0, 0, 0],
            3,
            999,
            1001,
            vec![false],
        )?;
        assert!(!g.satisfies_rule5(&[0, 1, 2, 1, 2]));
        assert!(g.satisfies_rule5(&[0, 1, 1, 2, 2]));
        Ok(())
    }

    #[test]
    fn pop_exempt_whole_county_validates_cobb_exception() -> Result<()> {
        // 3 seats, ideal = 1000, [999, 1001]. County 0 has pop 1002 (+0.2%!) and is pop-exempt.
        // Counties 1 and 2 have pop 999 each.
        let g = chain_graph(
            &[501, 501, 999, 999],
            &[0, 0, 1, 2],
            &[-1; 4],
            Vec::new(),
            3,
            999,
            1001,
            vec![true, false, false],
        )?;
        // Keeping County 0 whole passes all rules!
        let val_whole = g.validate_plan(&[0, 0, 1, 2])?;
        assert!(val_whole.is_fully_valid());
        assert!(val_whole.pop_exempt_ok);
        assert!(val_whole.population_balanced);

        // Splitting County 0 fails pop_exempt_ok!
        let val_split = g.validate_plan(&[0, 1, 1, 2])?;
        assert!(!val_split.pop_exempt_ok);
        assert!(!val_split.is_fully_valid());
        Ok(())
    }

    #[test]
    fn rule3_exact_i128_boundary_and_subgraph_inheritance() -> Result<()> {
        // Cook IL: 5,275,541 in 12,812,508 / 17 -> 6 (not 7); 5,275,739 -> 7
        assert_eq!(
            compute_req_whole_seats(1, 17, 12_812_508, &[5_275_541]),
            vec![6]
        );
        assert_eq!(
            compute_req_whole_seats(1, 17, 12_812_508, &[5_275_739]),
            vec![7]
        );
        // DeKalb GA: 764,382 in 10,711,908 / 14 -> 0 (not 1); 765,137 -> 1
        assert_eq!(
            compute_req_whole_seats(1, 14, 10_711_908, &[764_382]),
            vec![0]
        );
        assert_eq!(
            compute_req_whole_seats(1, 14, 10_711_908, &[765_137]),
            vec![1]
        );

        // Subgraph inheritance: county 0 has 999 in a 2000-pop 2-seat state => req=0.
        // Extracting county 0 + half of county 1 (total 1500, 2 seats => sub_ideal=750)
        // must STILL inherit req=0 for county 0, NOT recompute floor(999/750) = 1!
        let g = chain_graph(
            &[999, 501, 500],
            &[0, 1, 1],
            &[-1; 3],
            Vec::new(),
            2,
            999,
            1001,
            vec![false, false],
        )?;
        assert_eq!(g.req_whole_seats, vec![0, 1]);
        let (sg, _) = g.extract_subgraph(&[0, 1], 2, false)?;
        assert_eq!(sg.req_whole_seats[0], 0);
        assert_eq!(sg.req_whole_seats[1], 0); // partial county 1 -> 0
        Ok(())
    }
}
