//! State precinct graph, contracted planar dual graph, and political-unit hierarchy.
//!
//! [`StateGraph`] holds both the Voting Tabulation District (VTD) primal/dual graph
//! and the contracted Level-1 (county or New England town) macro graph used for
//! ultra-fast [`BitSet512`]-accelerated contiguity checks and rule validation.

use crate::bitset::BitSet512;
use crate::config::{Metric, Rule3Threshold};
use crate::error::{Result, SolverError};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;

/// Directed adjacency entry in the primal DRA-contiguity VTD graph.
#[derive(Clone, Copy, Debug)]
pub struct PrimalEdge {
    /// Neighbor VTD index.
    pub to: usize,
    /// Shared boundary length in meters under the active [`Metric`].
    pub w: f64,
    /// Whether this edge is recognized as contiguous in Dave's Redistricting App.
    pub in_dra: bool,
}

/// Oriented edge in the contracted planar dual graph.
///
/// Walking from `dv1` to `dv2` keeps face `lf` on the left and face `rf` on the right.
/// Negative face IDs denote exterior regions (`-1` = out-of-state / other exterior).
#[derive(Clone, Copy, Debug)]
pub struct DualEdge {
    /// Source dual vertex index.
    pub dv1: usize,
    /// Target dual vertex index.
    pub dv2: usize,
    /// Primal face index on the left when walking `dv1 -> dv2` (`-1` = exterior).
    pub lf: i32,
    /// Primal face index on the right when walking `dv1 -> dv2` (`-1` = exterior).
    pub rf: i32,
    /// Shared boundary length in meters.
    pub w: f64,
}

/// Raw parsed fields used to construct a [`StateGraph`] via [`StateGraph::from_raw`].
#[derive(Clone, Debug)]
pub struct RawGraphData {
    /// Number of VTD vertices.
    pub n: usize,
    /// Number of Level-1 political units (counties, or towns in CT/MA/RI).
    pub n_l1: usize,
    /// Number of Level-2 sub-units (municipalities / county subdivisions).
    pub n_l2: usize,
    /// Target number of congressional districts `K`.
    pub seats: usize,
    /// Minimum legal district population (`ceil(ideal * 0.999)`).
    pub lo_pop: i64,
    /// Maximum legal district population (`floor(ideal * 1.001)`).
    pub hi_pop: i64,
    /// Total state (or subgraph) population.
    pub total_pop: i64,
    /// Per-VTD 2020 Census total population.
    pub pop: Vec<i64>,
    /// Per-VTD Level-1 unit index (`-1` for offshore water VTDs).
    pub l1: Vec<i32>,
    /// Per-VTD Level-2 sub-unit index (`-1` for unincorporated VTDs).
    pub l2: Vec<i32>,
    /// Whether each VTD is a zero-population water precinct.
    pub is_water: Vec<bool>,
    /// Per-VTD centroid longitude (or projected X coordinate).
    pub cx: Vec<f64>,
    /// Per-VTD centroid latitude (or projected Y coordinate).
    pub cy: Vec<f64>,
    /// Per-VTD exterior state-boundary length in meters.
    pub ext_w: Vec<f64>,
    /// Sum of exterior state-boundary lengths in meters.
    pub state_ext_w: f64,
    /// Parent Level-1 index for each Level-2 sub-unit.
    pub l2_parent_l1: Vec<usize>,
    /// Whether each Level-2 sub-unit is geographically contiguous.
    pub l2_is_contig: Vec<bool>,
    /// Whether each Level-2 sub-unit is indivisible (e.g., Virginia enclaved independent cities).
    pub l2_indivisible: Vec<bool>,
    /// Per-Level-1 Rule 3 sole-link waiver flag.
    pub sole_link_waiver: Vec<bool>,
    /// Primal DRA-contiguity adjacency lists.
    pub adj: Vec<Vec<PrimalEdge>>,
    /// Undirected primal edges `(u, v, in_dra, weight_m)`.
    pub edges: Vec<(usize, usize, bool, f64)>,
    /// Number of planar dual vertices.
    pub n_dv: usize,
    /// Coordinates `(lon, lat)` of each dual vertex.
    pub dual_xy: Vec<(f64, f64)>,
    /// Oriented edges of the planar dual graph.
    pub dual_edges: Vec<DualEdge>,
    /// List of Level-2 sub-unit indices belonging to each Level-1 unit.
    pub l1_l2s: Vec<Vec<usize>>,
    /// Population denominator used for Rule 3 whole-county containment counts.
    pub rule3_threshold: Rule3Threshold,
}

/// Summary metrics computed by [`StateGraph::validate_plan`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct PlanValidation {
    /// Total district perimeter in meters (`state_ext_w + 2 * cut_m`).
    pub total_perim_m: f64,
    /// Total internal district-boundary cut length in meters.
    pub cut_m: f64,
    /// Per-district population sums.
    pub district_pops: Vec<i64>,
    /// Maximum absolute fractional deviation from ideal district population.
    pub max_pop_deviation: f64,
    /// Number of Level-1 county/town splits (`sum_c max(0, touches(c) - 1)`).
    pub l1_splits: usize,
    /// Whether all districts are DRA-contiguous (Rule 1).
    pub contiguous: bool,
    /// Whether all districts fall within `[lo_pop, hi_pop]` (Rule 2).
    pub population_balanced: bool,
    /// Whether Rule 3 holds (allowing sole-link waivers).
    pub rule3_ok: bool,
    /// Whether Rule 3 holds with zero waivers.
    pub rule3_strict_ok: bool,
    /// Whether Rule 5 sub-unit preservation holds.
    pub rule5_ok: bool,
}

/// Complete representation of a state's VTD primal graph, planar dual graph, and macro graph.
#[derive(Clone, Debug)]
pub struct StateGraph {
    /// Number of VTDs.
    pub n: usize,
    /// Number of Level-1 political units (counties or towns).
    pub n_l1: usize,
    /// Number of Level-2 sub-units.
    pub n_l2: usize,
    /// Number of congressional seats `K`.
    pub seats: usize,
    /// Minimum allowed population per district.
    pub lo_pop: i64,
    /// Maximum allowed population per district.
    pub hi_pop: i64,
    /// Total population across all VTDs.
    pub total_pop: i64,

    /// Per-VTD 2020 Census total population.
    pub pop: Vec<i64>,
    /// Per-VTD Level-1 unit index (`-1` for offshore water VTDs outside any L1 unit).
    pub l1: Vec<i32>,
    /// Per-VTD Level-2 sub-unit index (`-1` for unincorporated VTDs in CCD states).
    pub l2: Vec<i32>,
    /// Per-VTD water indicator.
    pub is_water: Vec<bool>,
    /// Per-VTD centroid X coordinate.
    pub cx: Vec<f64>,
    /// Per-VTD centroid Y coordinate.
    pub cy: Vec<f64>,
    /// Per-VTD exterior boundary length (meters).
    pub ext_w: Vec<f64>,
    /// Total exterior perimeter of the state/subgraph (meters).
    pub state_ext_w: f64,

    /// Parent Level-1 index for each Level-2 sub-unit.
    pub l2_parent_l1: Vec<usize>,
    /// Whether each Level-2 sub-unit is contiguous.
    pub l2_is_contig: Vec<bool>,
    /// Whether each Level-2 sub-unit is indivisible (e.g., Virginia independent city enclaves).
    pub l2_indivisible: Vec<bool>,

    /// Per-Level-1 Rule 3 sole-link waiver flag.
    pub sole_link_waiver: Vec<bool>,
    /// Required whole congressional districts wholly contained inside each Level-1 unit (Rule 3).
    pub req_whole_seats: Vec<usize>,
    /// Active Rule 3 threshold mode used to populate `req_whole_seats`.
    pub rule3_threshold: Rule3Threshold,

    /// Primal DRA-contiguity adjacency lists.
    pub adj: Vec<Vec<PrimalEdge>>,
    /// Raw undirected primal edges `(u, v, in_dra, weight_m)`.
    pub edges: Vec<(usize, usize, bool, f64)>,

    /// Number of contracted planar dual vertices.
    pub n_dv: usize,
    /// Coordinates `(lon, lat)` of planar dual vertices.
    pub dual_xy: Vec<(f64, f64)>,
    /// Oriented edges of the contracted planar dual graph.
    pub dual_edges: Vec<DualEdge>,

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

    /// Level-2 sub-units belonging to each Level-1 unit.
    pub l1_l2s: Vec<Vec<usize>>,
    /// VTD indices belonging to each Level-2 sub-unit.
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

    fn next_optional<T: FromStr>(&mut self, field: &str) -> Result<Option<T>> {
        let Some(tok) = self.tokens.next() else {
            return Ok(None);
        };
        tok.parse::<T>()
            .map(Some)
            .map_err(|_| SolverError::InvalidGraphFormat {
                line: self.line_no,
                message: format!("failed to parse optional '{field}' from '{tok}'"),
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
    n_dv_dra: usize,
    m_de_dra: usize,
    n_dv_tiger: usize,
    m_de_tiger: usize,
}

fn parse_header(line: &str, line_no: usize) -> Result<ParsedHeader> {
    let mut p = LineParser::new(line, line_no);
    Ok(ParsedHeader {
        n: p.next("n")?,
        m_primal: p.next("m_primal")?,
        n_l1: p.next("n_l1")?,
        n_l2: p.next("n_l2")?,
        seats: p.next("seats")?,
        lo_pop: p.next("lo_pop")?,
        hi_pop: p.next("hi_pop")?,
        n_dv_dra: p.next("n_dv_dra")?,
        m_de_dra: p.next("m_de_dra")?,
        n_dv_tiger: p.next("n_dv_tiger")?,
        m_de_tiger: p.next("m_de_tiger")?,
    })
}

fn read_dual_vertices(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    count: usize,
    section: &str,
) -> Result<Vec<(f64, f64)>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        read_line_checked(reader, line, line_no, path, section)?;
        let mut p = LineParser::new(line, *line_no);
        let lon: f64 = p.next("lon")?;
        let lat: f64 = p.next("lat")?;
        out.push((lon, lat));
    }
    Ok(out)
}

#[derive(Clone, Copy)]
enum DualWeightKind {
    Single,
    FirstOfTwo,
    SecondOfTwo,
}

fn read_dual_edges(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    count: usize,
    weight_kind: DualWeightKind,
    section: &str,
) -> Result<Vec<DualEdge>> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        read_line_checked(reader, line, line_no, path, section)?;
        let mut p = LineParser::new(line, *line_no);
        let dv1: usize = p.next("dv1")?;
        let dv2: usize = p.next("dv2")?;
        let lf: i32 = p.next("lf")?;
        let rf: i32 = p.next("rf")?;
        let w = match weight_kind {
            DualWeightKind::Single => p.next("w")?,
            DualWeightKind::FirstOfTwo => {
                let w1: f64 = p.next("w_hav")?;
                let _w2: f64 = p.next("w_geod")?;
                w1
            }
            DualWeightKind::SecondOfTwo => {
                let _w1: f64 = p.next("w_hav")?;
                p.next("w_geod")?
            }
        };
        out.push(DualEdge {
            dv1,
            dv2,
            lf,
            rf,
            w,
        });
    }
    Ok(out)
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
    n: usize,
    metric: Metric,
) -> Result<ParsedVtdRows> {
    let mut pop = Vec::with_capacity(n);
    let mut l1 = Vec::with_capacity(n);
    let mut l2 = Vec::with_capacity(n);
    let mut is_water = Vec::with_capacity(n);
    let mut cx = Vec::with_capacity(n);
    let mut cy = Vec::with_capacity(n);
    let mut ext_w = Vec::with_capacity(n);
    let mut total_pop = 0i64;
    let mut state_ext_w = 0.0f64;

    for _ in 0..n {
        read_line_checked(reader, line, line_no, path, "VTD row")?;
        let mut p = LineParser::new(line, *line_no);
        let v_pop: i64 = p.next("pop")?;
        let c1: i32 = p.next("l1")?;
        let c2: i32 = p.next("l2")?;
        let iw: u8 = p.next("is_water")?;
        let x: f64 = p.next("cx")?;
        let y: f64 = p.next("cy")?;
        let edh: f64 = p.next("ext_dra_hav")?;
        let edg: f64 = p.next("ext_dra_geod")?;
        let etg: f64 = p.next("ext_tiger_geod")?;
        let ew = match metric {
            Metric::DraHav => edh,
            Metric::DraGeod => edg,
            Metric::TigerGeod => etg,
        };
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

struct ParsedL2Rows {
    l2_parent_l1: Vec<usize>,
    l2_is_contig: Vec<bool>,
    l2_indivisible: Vec<bool>,
    l1_l2s: Vec<Vec<usize>>,
}

fn read_l2_rows(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    n_l1: usize,
    n_l2: usize,
) -> Result<ParsedL2Rows> {
    let mut l2_parent_l1 = Vec::with_capacity(n_l2);
    let mut l2_is_contig = Vec::with_capacity(n_l2);
    let mut l2_indivisible = Vec::with_capacity(n_l2);
    let mut l1_l2s = vec![Vec::new(); n_l1];
    for j in 0..n_l2 {
        read_line_checked(reader, line, line_no, path, "L2 row")?;
        let mut p = LineParser::new(line, *line_no);
        let p1: usize = p.next("l2_parent_l1")?;
        let cg: u8 = p.next("l2_is_contig")?;
        let indiv: u8 = p.next_optional("l2_indivisible")?.unwrap_or(0);
        l2_parent_l1.push(p1);
        l2_is_contig.push(cg != 0);
        l2_indivisible.push(indiv != 0);
        if p1 < n_l1 {
            l1_l2s[p1].push(j);
        }
    }
    Ok(ParsedL2Rows {
        l2_parent_l1,
        l2_is_contig,
        l2_indivisible,
        l1_l2s,
    })
}

type PrimalEdgeList = Vec<(usize, usize, bool, f64)>;

fn read_primal_edges(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    n: usize,
    m_primal: usize,
    metric: Metric,
) -> Result<(Vec<Vec<PrimalEdge>>, PrimalEdgeList)> {
    let mut adj = vec![Vec::new(); n];
    let mut edges = Vec::with_capacity(m_primal);
    for _ in 0..m_primal {
        read_line_checked(reader, line, line_no, path, "primal edge")?;
        let mut p = LineParser::new(line, *line_no);
        let u: usize = p.next("u")?;
        let v: usize = p.next("v")?;
        if u >= n || v >= n {
            return Err(SolverError::InvalidGraphFormat {
                line: *line_no,
                message: format!("edge endpoint ({u}, {v}) out of bounds for n={n}"),
            });
        }
        let in_dra = p.next::<u8>("in_dra")? != 0;
        let wdh: f64 = p.next("w_dra_hav")?;
        let wdg: f64 = p.next("w_dra_geod")?;
        let wtg: f64 = p.next("w_tiger_geod")?;
        let w = match metric {
            Metric::DraHav => wdh,
            Metric::DraGeod => wdg,
            Metric::TigerGeod => wtg,
        };
        edges.push((u, v, in_dra, w));
        if in_dra {
            adj[u].push(PrimalEdge {
                to: v,
                w,
                in_dra: true,
            });
            adj[v].push(PrimalEdge {
                to: u,
                w,
                in_dra: true,
            });
        }
    }
    Ok((adj, edges))
}

fn compute_req_whole_seats(
    n_l1: usize,
    seats: usize,
    total_pop: i64,
    lo_pop: i64,
    macro_is_water: &[bool],
    macro_pop: &[i64],
    threshold: Rule3Threshold,
) -> Vec<usize> {
    let denom = match threshold {
        Rule3Threshold::TargetPopulation => {
            if seats > 0 {
                (total_pop as f64) / (seats as f64)
            } else {
                lo_pop as f64
            }
        }
        Rule3Threshold::MinimumPopulation => lo_pop as f64,
    };
    let mut req = vec![0usize; n_l1];
    if denom > 0.0 {
        for c in 0..n_l1 {
            if !macro_is_water[c] {
                req[c] = ((macro_pop[c] as f64) / denom).floor() as usize;
            }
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

fn read_waivers_trailer(
    reader: &mut BufReader<File>,
    line: &mut String,
    line_no: &mut usize,
    path: &Path,
    n_l1: usize,
) -> Result<Vec<bool>> {
    let mut sole_link_waiver = vec![false; n_l1];
    line.clear();
    *line_no += 1;
    let bytes = reader
        .read_line(line)
        .map_err(|e| SolverError::io(path, e))?;
    if bytes > 0 {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.first() == Some(&"WAIVERS") && parts.len() >= 2 {
            for tok in parts.iter().skip(2) {
                let c: usize = tok.parse().map_err(|_| SolverError::InvalidGraphFormat {
                    line: *line_no,
                    message: format!("invalid WAIVERS county index '{tok}'"),
                })?;
                if c >= n_l1 {
                    return Err(SolverError::InvalidGraphFormat {
                        line: *line_no,
                        message: format!("WAIVERS county index {c} out of range (n_l1={n_l1})"),
                    });
                }
                sole_link_waiver[c] = true;
            }
        }
    }
    Ok(sole_link_waiver)
}

struct SubgraphL1Layout {
    n_l1: usize,
    n_l2: usize,
    l1: Vec<i32>,
    l2: Vec<i32>,
    l2_parent_l1: Vec<usize>,
    l2_is_contig: Vec<bool>,
    l2_indivisible: Vec<bool>,
    sole_link_waiver: Vec<bool>,
    l1_l2s: Vec<Vec<usize>>,
}

impl StateGraph {
    /// Loads a preprocessed `graph.txt` file using the default [`Rule3Threshold::TargetPopulation`].
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Io`] or [`SolverError::InvalidGraphFormat`] on read/parse errors.
    pub fn load(path: impl AsRef<Path>, metric: Metric) -> Result<Self> {
        Self::load_with_threshold(path, metric, Rule3Threshold::TargetPopulation)
    }

    /// Loads a preprocessed `graph.txt` file with an explicit [`Rule3Threshold`] mode.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Io`] or [`SolverError::InvalidGraphFormat`] on read/parse errors.
    pub fn load_with_threshold(
        path: impl AsRef<Path>,
        metric: Metric,
        rule3_threshold: Rule3Threshold,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| SolverError::io(path, e))?;
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        let mut line_no = 0usize;

        read_line_checked(&mut reader, &mut line, &mut line_no, path, "header")?;
        let hdr = parse_header(&line, line_no)?;

        let vtds = read_vtd_rows(&mut reader, &mut line, &mut line_no, path, hdr.n, metric)?;
        let l2s = read_l2_rows(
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
            metric,
        )?;

        let dra_dv_xy = read_dual_vertices(
            &mut reader,
            &mut line,
            &mut line_no,
            path,
            hdr.n_dv_dra,
            "DRA dual vertex",
        )?;
        let dra_wk = if metric == Metric::DraHav {
            DualWeightKind::FirstOfTwo
        } else {
            DualWeightKind::SecondOfTwo
        };
        let dra_de = read_dual_edges(
            &mut reader,
            &mut line,
            &mut line_no,
            path,
            hdr.m_de_dra,
            dra_wk,
            "DRA dual edge",
        )?;
        let tig_dv_xy = read_dual_vertices(
            &mut reader,
            &mut line,
            &mut line_no,
            path,
            hdr.n_dv_tiger,
            "TIGER dual vertex",
        )?;
        let tig_de = read_dual_edges(
            &mut reader,
            &mut line,
            &mut line_no,
            path,
            hdr.m_de_tiger,
            DualWeightKind::Single,
            "TIGER dual edge",
        )?;

        let sole_link_waiver =
            read_waivers_trailer(&mut reader, &mut line, &mut line_no, path, hdr.n_l1)?;

        let (n_dv, dual_xy, dual_edges) = match metric {
            Metric::TigerGeod => (hdr.n_dv_tiger, tig_dv_xy, tig_de),
            Metric::DraGeod | Metric::DraHav => (hdr.n_dv_dra, dra_dv_xy, dra_de),
        };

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
            l2_parent_l1: l2s.l2_parent_l1,
            l2_is_contig: l2s.l2_is_contig,
            l2_indivisible: l2s.l2_indivisible,
            sole_link_waiver,
            adj,
            edges,
            n_dv,
            dual_xy,
            dual_edges,
            l1_l2s: l2s.l1_l2s,
            rule3_threshold,
        })
    }

    /// Recomputes `req_whole_seats` under a new [`Rule3Threshold`] mode without reloading disk data.
    pub fn set_rule3_threshold(&mut self, threshold: Rule3Threshold) {
        self.rule3_threshold = threshold;
        self.req_whole_seats = compute_req_whole_seats(
            self.n_l1,
            self.seats,
            self.total_pop,
            self.lo_pop,
            &self.macro_is_water,
            &self.macro_pop,
            threshold,
        );
    }

    /// Finalizes a [`StateGraph`] from parsed [`RawGraphData`], constructing deterministic
    /// macro-unit mappings, bitset adjacency masks, and Rule 3 seat requirements.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidGraphFormat`] if the resulting macro graph exceeds
    /// [`BitSet512::CAPACITY`] (`512` nodes) or contains out-of-range L1 IDs.
    pub fn from_raw(raw: RawGraphData) -> Result<Self> {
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
            if raw.l2[i] >= 0 && (raw.l2[i] as usize) < raw.n_l2 {
                l2_vtds[raw.l2[i] as usize].push(i);
            }
        }
        for m in 0..n_macro {
            let cnt = macro_vtds[m].len().max(1) as f64;
            macro_cx[m] /= cnt;
            macro_cy[m] /= cnt;
        }

        let req_whole_seats = compute_req_whole_seats(
            raw.n_l1,
            raw.seats,
            raw.total_pop,
            raw.lo_pop,
            &macro_is_water,
            &macro_pop,
            raw.rule3_threshold,
        );

        let mut pair_w: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut pair_dra: BTreeMap<(usize, usize), bool> = BTreeMap::new();
        for &(u, v, in_dra, w) in &raw.edges {
            let mu = macro_of_vtd[u];
            let mv = macro_of_vtd[v];
            if mu != mv {
                let key = if mu < mv { (mu, mv) } else { (mv, mu) };
                *pair_w.entry(key).or_insert(0.0) += w;
                if in_dra {
                    pair_dra.insert(key, true);
                }
            }
        }

        let mut macro_adj = vec![Vec::new(); n_macro];
        let mut macro_adj_mask = vec![BitSet512::empty(); n_macro];
        for (&(mu, mv), &w) in &pair_w {
            if pair_dra.get(&(mu, mv)).copied().unwrap_or(false) {
                macro_adj[mu].push((mv, w));
                macro_adj[mv].push((mu, w));
                macro_adj_mask[mu].set(mv);
                macro_adj_mask[mv].set(mu);
            }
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
            l2_is_contig: raw.l2_is_contig,
            l2_indivisible: raw.l2_indivisible,
            sole_link_waiver: raw.sole_link_waiver,
            req_whole_seats,
            rule3_threshold: raw.rule3_threshold,
            adj: raw.adj,
            edges: raw.edges,
            n_dv: raw.n_dv,
            dual_xy: raw.dual_xy,
            dual_edges: raw.dual_edges,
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
    /// - Preserves statewide `[self.lo_pop, self.hi_pop]`.
    /// - When `use_l2_as_macro == false`: retains original Level-1 units (for county-cluster
    ///   decomposition in the spirit of Shahmizad & Buchanan, 2025).
    /// - When `use_l2_as_macro == true`: promotes Level-2 sub-units and compact BFS chunks of
    ///   unincorporated VTDs to macro units (for partitioning inside Rule 3 mega-counties).
    ///
    /// Returns `(sub_graph, new_to_old_vtd_map)`.
    ///
    /// # Errors
    ///
    /// Propagates [`SolverError::InvalidGraphFormat`] if the extracted macro graph exceeds
    /// [`BitSet512::CAPACITY`].
    pub fn extract_subgraph(
        &self,
        sub_vtds: &[usize],
        sub_seats: usize,
        use_l2_as_macro: bool,
    ) -> Result<(Self, Vec<usize>)> {
        let sn = sub_vtds.len();
        let mut old_to_new = vec![usize::MAX; self.n];
        for (ni, &ov) in sub_vtds.iter().enumerate() {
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
        for &(u, v, in_dra, w) in &self.edges {
            let nu = old_to_new[u];
            let nv = old_to_new[v];
            if nu != usize::MAX && nv != usize::MAX {
                let (a, b) = if nu < nv { (nu, nv) } else { (nv, nu) };
                edges.push((a, b, in_dra, w));
                if in_dra {
                    adj[a].push(PrimalEdge {
                        to: b,
                        w,
                        in_dra: true,
                    });
                    adj[b].push(PrimalEdge {
                        to: a,
                        w,
                        in_dra: true,
                    });
                }
            } else if nu != usize::MAX {
                ext_w[nu] += w;
            } else if nv != usize::MAX {
                ext_w[nv] += w;
            }
        }
        let state_ext_w: f64 = ext_w.iter().sum();

        let (dual_xy, dual_edges) = self.induce_dual_edges(&old_to_new);
        let n_dv = dual_xy.len();

        let layout = if use_l2_as_macro {
            self.build_l2_promoted_layout(sub_vtds, &pop, &cx, &cy, &adj)
        } else {
            self.build_l1_preserved_layout(sub_vtds)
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
            l2_is_contig: layout.l2_is_contig,
            l2_indivisible: layout.l2_indivisible,
            sole_link_waiver: layout.sole_link_waiver,
            adj,
            edges,
            n_dv,
            dual_xy,
            dual_edges,
            l1_l2s: layout.l1_l2s,
            rule3_threshold: self.rule3_threshold,
        })?;
        Ok((sub_g, sub_vtds.to_vec()))
    }

    fn induce_dual_edges(&self, old_to_new: &[usize]) -> (Vec<(f64, f64)>, Vec<DualEdge>) {
        let mut dv_map: HashMap<usize, usize> = HashMap::new();
        let mut dual_xy = Vec::new();
        let mut dual_edges = Vec::new();
        for de in &self.dual_edges {
            let nl = if de.lf >= 0 && old_to_new[de.lf as usize] != usize::MAX {
                old_to_new[de.lf as usize] as i32
            } else {
                -1
            };
            let nr = if de.rf >= 0 && old_to_new[de.rf as usize] != usize::MAX {
                old_to_new[de.rf as usize] as i32
            } else {
                -1
            };
            if nl == nr || (nl < 0 && nr < 0) {
                continue;
            }
            let d1 = *dv_map.entry(de.dv1).or_insert_with(|| {
                let id = dual_xy.len();
                dual_xy.push(self.dual_xy[de.dv1]);
                id
            });
            let d2 = *dv_map.entry(de.dv2).or_insert_with(|| {
                let id = dual_xy.len();
                dual_xy.push(self.dual_xy[de.dv2]);
                id
            });
            dual_edges.push(DualEdge {
                dv1: d1,
                dv2: d2,
                lf: nl,
                rf: nr,
                w: de.w,
            });
        }
        (dual_xy, dual_edges)
    }

    fn build_l1_preserved_layout(&self, sub_vtds: &[usize]) -> SubgraphL1Layout {
        let sn = sub_vtds.len();
        let mut l1_remap: HashMap<i32, usize> = HashMap::new();
        let mut new_l1 = vec![-1i32; sn];
        let mut new_waiver = Vec::new();
        for (ni, &ov) in sub_vtds.iter().enumerate() {
            let oc = self.l1[ov];
            if oc >= 0 {
                let nc = *l1_remap.entry(oc).or_insert_with(|| {
                    let id = new_waiver.len();
                    new_waiver.push(self.sole_link_waiver[oc as usize]);
                    id
                });
                new_l1[ni] = nc as i32;
            }
        }
        let nl1 = new_waiver.len();
        let mut l2_remap: HashMap<i32, usize> = HashMap::new();
        let mut new_l2 = vec![-1i32; sn];
        let mut nl2_parent = Vec::new();
        let mut nl2_contig = Vec::new();
        let mut nl2_indiv = Vec::new();
        let mut nl1_l2s = vec![Vec::new(); nl1];
        for (ni, &ov) in sub_vtds.iter().enumerate() {
            let os = self.l2[ov];
            if os >= 0 && new_l1[ni] >= 0 {
                let ns = *l2_remap.entry(os).or_insert_with(|| {
                    let id = nl2_parent.len();
                    let p1 = new_l1[ni] as usize;
                    nl2_parent.push(p1);
                    nl2_contig.push(self.l2_is_contig[os as usize]);
                    nl2_indiv.push(self.l2_indivisible[os as usize]);
                    nl1_l2s[p1].push(id);
                    id
                });
                new_l2[ni] = ns as i32;
            }
        }
        SubgraphL1Layout {
            n_l1: nl1,
            n_l2: nl2_parent.len(),
            l1: new_l1,
            l2: new_l2,
            l2_parent_l1: nl2_parent,
            l2_is_contig: nl2_contig,
            l2_indivisible: nl2_indiv,
            sole_link_waiver: new_waiver,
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
        let mut promoted_contig: Vec<bool> = Vec::new();
        let mut promoted_indiv: Vec<bool> = Vec::new();

        let mut by_l2: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        let mut unassigned: Vec<usize> = Vec::new();
        for (ni, &ov) in sub_vtds.iter().enumerate() {
            let os = self.l2[ov];
            if os >= 0 {
                by_l2.entry(os).or_default().push(ni);
            } else {
                unassigned.push(ni);
            }
        }

        for (os, members) in &by_l2 {
            let mset: HashSet<usize> = members.iter().copied().collect();
            let mut vis: HashSet<usize> = HashSet::new();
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
                if (self.l2_is_contig[*os as usize] || (cpop >= 5_000 && comp.len() >= 2))
                    && cpop <= self.hi_pop
                {
                    let gid = next_g as i32;
                    next_g += 1;
                    let is_real_contig =
                        self.l2_is_contig[*os as usize] && comp.len() == members.len();
                    promoted_contig.push(is_real_contig);
                    promoted_indiv.push(is_real_contig && self.l2_indivisible[*os as usize]);
                    for u in comp {
                        new_l1[u] = gid;
                    }
                } else {
                    unassigned.extend(comp);
                }
            }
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

        let nl1 = next_g;
        promoted_contig.resize(nl1, false);
        promoted_indiv.resize(nl1, false);
        let new_l2 = new_l1.clone();
        SubgraphL1Layout {
            n_l1: nl1,
            n_l2: nl1,
            l1: new_l1,
            l2: new_l2,
            l2_parent_l1: (0..nl1).collect(),
            l2_is_contig: promoted_contig,
            l2_indivisible: promoted_indiv,
            sole_link_waiver: vec![true; nl1],
            l1_l2s: (0..nl1).map(|i| vec![i]).collect(),
        }
    }

    #[allow(clippy::too_many_arguments)]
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
            q.push_back(seed_u);
            assigned_u[seed_u] = true;
            let mut cur_p = 0i64;
            let mut cur_c = 0usize;
            while let Some(u) = q.pop_front() {
                new_l1[u] = gid;
                cur_p += pop[u];
                cur_c += 1;
                if cur_p >= chunk_pop || cur_c >= chunk_cnt {
                    continue;
                }
                for e in &adj[u] {
                    if uset.contains(&e.to)
                        && !assigned_u[e.to]
                        && self.l2[sub_vtds[e.to]] == seed_l2
                    {
                        assigned_u[e.to] = true;
                        q.push_back(e.to);
                    }
                }
            }
        }

        while next_g > 480 {
            if !merge_smallest_group(sn, next_g, pop, adj, new_l1) {
                break;
            }
            next_g = compact_group_ids(new_l1);
        }
        next_g
    }

    /// Exact total internal cut length (meters) of a full VTD district assignment.
    #[must_use]
    pub fn cut_length(&self, assign: &[usize]) -> f64 {
        let mut cut = 0.0;
        for &(u, v, _, w) in &self.edges {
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

    /// Checks Rule 3 whole-county containment for all non-waived L1 units
    /// (or all L1 units when `strict_no_waivers` is `true`).
    #[must_use]
    pub fn satisfies_rule3(&self, assign: &[usize], strict_no_waivers: bool) -> bool {
        if !self.req_whole_seats.iter().any(|&m| m > 0) {
            return true;
        }
        // -2 = empty, >= 0 = unique L1 owner, -1 = spans multiple L1 units
        let mut dist_l1: Vec<i32> = vec![-2; self.seats];
        for v in 0..self.n {
            let c = self.l1[v];
            if c < 0 {
                continue;
            }
            let d = assign[v];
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
            let req = self.req_whole_seats[c];
            if req > 0 && whole_cnt[c] < req && (strict_no_waivers || !self.sole_link_waiver[c]) {
                return false;
            }
        }
        true
    }

    /// Counts total Level-1 splits: `sum_c max(0, num_districts_touching(c) - 1)`.
    #[must_use]
    pub fn count_l1_splits(&self, assign: &[usize]) -> usize {
        if self.seats <= 128 {
            let mut c_mask = vec![0u128; self.n_l1];
            for v in 0..self.n {
                let c = self.l1[v];
                let d = assign[v];
                if c >= 0 && d < 128 {
                    c_mask[c as usize] |= 1u128 << d;
                }
            }
            return c_mask
                .iter()
                .map(|&m| (m.count_ones() as usize).saturating_sub(1))
                .sum();
        }
        let mut touched: Vec<HashSet<usize>> = vec![HashSet::new(); self.n_l1];
        for v in 0..self.n {
            let c = self.l1[v];
            if c >= 0 {
                touched[c as usize].insert(assign[v]);
            }
        }
        touched.iter().map(|s| s.len().saturating_sub(1)).sum()
    }

    /// Checks Rule 5 sub-unit preservation inside split counties:
    /// - No indivisible enclave (`l2_indivisible`) is ever split across districts.
    /// - Inside each split county touched by `k_c` districts, contiguous L2 splits `<= k_c - 1`.
    #[must_use]
    pub fn satisfies_rule5(&self, assign: &[usize]) -> bool {
        if self.n_l2 == 0 {
            return true;
        }
        let mut c_mask = vec![0u128; self.n_l1];
        let mut l2_mask = vec![0u128; self.n_l2];
        for v in 0..self.n {
            let d = assign[v];
            if d >= self.seats || d >= 128 {
                return false;
            }
            let bit = 1u128 << d;
            let c = self.l1[v];
            if c >= 0 {
                c_mask[c as usize] |= bit;
            }
            let s2 = self.l2[v];
            if s2 >= 0 {
                l2_mask[s2 as usize] |= bit;
            }
        }
        for s2 in 0..self.n_l2 {
            if self.l2_indivisible[s2] && l2_mask[s2].count_ones() > 1 {
                return false;
            }
        }
        for c in 0..self.n_l1 {
            let kc = c_mask[c].count_ones() as usize;
            if kc <= 1 {
                continue;
            }
            let mut contig_splits = 0usize;
            for &s2 in &self.l1_l2s[c] {
                if s2 < self.n_l2 && self.l2_is_contig[s2] {
                    let cnt = l2_mask[s2].count_ones() as usize;
                    if cnt > 1 {
                        contig_splits += cnt - 1;
                    }
                }
            }
            if contig_splits > kc - 1 {
                return false;
            }
        }
        true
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
        let mut district_pops = vec![0i64; self.seats];
        for (v, &d) in assign.iter().enumerate() {
            if d >= self.seats {
                return Err(SolverError::ValidationFailed(format!(
                    "VTD {v} assigned to invalid district {d} (seats = {})",
                    self.seats
                )));
            }
            district_pops[d] += self.pop[v];
        }
        let ideal = if self.seats > 0 {
            (self.total_pop as f64) / (self.seats as f64)
        } else {
            1.0
        };
        let max_pop_deviation = district_pops
            .iter()
            .map(|&p| ((p as f64) - ideal).abs() / ideal)
            .fold(0.0f64, f64::max);
        let population_balanced = district_pops
            .iter()
            .all(|&p| p >= self.lo_pop && p <= self.hi_pop);
        let cut_m = self.cut_length(assign);

        Ok(PlanValidation {
            total_perim_m: self.state_ext_w + 2.0 * cut_m,
            cut_m,
            district_pops,
            max_pop_deviation,
            l1_splits: self.count_l1_splits(assign),
            contiguous: self.all_districts_contiguous(assign),
            population_balanced,
            rule3_ok: self.satisfies_rule3(assign, false),
            rule3_strict_ok: self.satisfies_rule3(assign, true),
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

    fn synthetic_two_county_graph() -> Result<StateGraph> {
        let adj = vec![
            vec![PrimalEdge {
                to: 1,
                w: 100.0,
                in_dra: true,
            }],
            vec![
                PrimalEdge {
                    to: 0,
                    w: 100.0,
                    in_dra: true,
                },
                PrimalEdge {
                    to: 2,
                    w: 200.0,
                    in_dra: true,
                },
            ],
            vec![
                PrimalEdge {
                    to: 1,
                    w: 200.0,
                    in_dra: true,
                },
                PrimalEdge {
                    to: 3,
                    w: 100.0,
                    in_dra: true,
                },
            ],
            vec![PrimalEdge {
                to: 2,
                w: 100.0,
                in_dra: true,
            }],
        ];
        StateGraph::from_raw(RawGraphData {
            n: 4,
            n_l1: 2,
            n_l2: 0,
            seats: 2,
            lo_pop: 999,
            hi_pop: 1001,
            total_pop: 2000,
            pop: vec![500, 500, 500, 500],
            l1: vec![0, 0, 1, 1],
            l2: vec![-1, -1, -1, -1],
            is_water: vec![false; 4],
            cx: vec![0.0, 1.0, 2.0, 3.0],
            cy: vec![0.0; 4],
            ext_w: vec![300.0, 200.0, 200.0, 300.0],
            state_ext_w: 1000.0,
            l2_parent_l1: Vec::new(),
            l2_is_contig: Vec::new(),
            l2_indivisible: Vec::new(),
            sole_link_waiver: vec![false, false],
            adj,
            edges: vec![
                (0, 1, true, 100.0),
                (1, 2, true, 200.0),
                (2, 3, true, 100.0),
            ],
            n_dv: 0,
            dual_xy: Vec::new(),
            dual_edges: Vec::new(),
            l1_l2s: vec![Vec::new(); 2],
            rule3_threshold: Rule3Threshold::TargetPopulation,
        })
    }

    #[test]
    fn validates_zero_split_and_detects_violations() -> Result<()> {
        let g = synthetic_two_county_graph()?;
        let val = g.validate_plan(&[0, 0, 1, 1])?;
        assert!(val.contiguous);
        assert!(val.population_balanced);
        assert!(val.rule3_strict_ok);
        assert!(val.rule5_ok);
        assert_eq!(val.l1_splits, 0);
        assert!((val.cut_m - 200.0).abs() < 1e-9);
        assert!((val.total_perim_m - 1400.0).abs() < 1e-9);

        // Non-contiguous assignment
        let bad = g.validate_plan(&[0, 1, 0, 1])?;
        assert!(!bad.contiguous);
        assert_eq!(bad.l1_splits, 2);
        Ok(())
    }

    #[test]
    fn rule3_threshold_distinguishes_near_quota_county() -> Result<()> {
        let mut g = synthetic_two_county_graph()?;
        // Set county 0 pop to 999 (below target 1000, equal to lo_pop 999)
        g.macro_pop[0] = 999;
        g.set_rule3_threshold(Rule3Threshold::TargetPopulation);
        assert_eq!(g.req_whole_seats[0], 0);
        g.set_rule3_threshold(Rule3Threshold::MinimumPopulation);
        assert_eq!(g.req_whole_seats[0], 1);
        Ok(())
    }
}
