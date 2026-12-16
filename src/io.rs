//! File I/O utilities for GEOID loading, DRA CSV export, and cluster subgraph extraction.

use crate::error::{Result, SolverError};
use crate::graph::StateGraph;
use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Canonical header required by Dave's Redistricting App (DRA) precinct assignment imports.
pub const DRA_CSV_HEADER: &str = "GEOID20,District";

/// Loads precinct GEOID20 identifiers from either a plain newline-delimited `.txt` file
/// or a `metadata.json` file containing a `"geoids": [...]` JSON array.
///
/// # Errors
///
/// Returns [`SolverError::Io`] if the file cannot be read, or [`SolverError::InvalidGeoidsFormat`]
/// if no GEOIDs can be parsed.
pub fn load_geoids(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|e| SolverError::io(path, e))?;
    parse_geoids_str(&content)
}

/// Parses GEOIDs from either JSON (`"geoids": [...]`) or newline-delimited plain text.
///
/// # Errors
///
/// Returns [`SolverError::InvalidGeoidsFormat`] if the payload is malformed or empty.
pub fn parse_geoids_str(content: &str) -> Result<Vec<String>> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Err(SolverError::InvalidGeoidsFormat {
            message: "input file is empty".to_string(),
        });
    }

    if trimmed.starts_with('{') {
        let key_idx =
            trimmed
                .find("\"geoids\"")
                .ok_or_else(|| SolverError::InvalidGeoidsFormat {
                    message: "JSON object is missing \"geoids\" key".to_string(),
                })?;
        let after_key = &trimmed[key_idx + "\"geoids\"".len()..];
        let open_bracket = after_key
            .find('[')
            .ok_or_else(|| SolverError::InvalidGeoidsFormat {
                message: "\"geoids\" array opening '[' missing".to_string(),
            })?;
        let after_open = &after_key[open_bracket + 1..];
        let close_bracket =
            after_open
                .find(']')
                .ok_or_else(|| SolverError::InvalidGeoidsFormat {
                    message: "\"geoids\" array closing ']' missing".to_string(),
                })?;
        let geoids: Vec<String> = after_open[..close_bracket]
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if geoids.is_empty() {
            return Err(SolverError::InvalidGeoidsFormat {
                message: "\"geoids\" array is empty".to_string(),
            });
        }
        return Ok(geoids);
    }

    let geoids: Vec<String> = trimmed
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && *line != "GEOID20")
        .map(ToOwned::to_owned)
        .collect();
    if geoids.is_empty() {
        return Err(SolverError::InvalidGeoidsFormat {
            message: "no GEOIDs found in plain-text file".to_string(),
        });
    }
    Ok(geoids)
}

/// Formats a district assignment into DRA-compliant CSV text (`GEOID20,District`, 1-based districts,
/// Unix LF line endings).
///
/// # Errors
///
/// Returns [`SolverError::ValidationFailed`] if `geoids.len() != assign.len()`.
pub fn format_dra_csv(geoids: &[String], assign: &[usize]) -> Result<String> {
    if geoids.len() != assign.len() {
        return Err(SolverError::ValidationFailed(format!(
            "GEOID count ({}) does not match assignment length ({})",
            geoids.len(),
            assign.len()
        )));
    }
    let mut out = String::with_capacity(geoids.len() * 18 + 32);
    out.push_str(DRA_CSV_HEADER);
    out.push('\n');
    for (gid, &district) in geoids.iter().zip(assign.iter()) {
        use std::fmt::Write as _;
        let _ = writeln!(out, "{gid},{}", district + 1);
    }
    Ok(out)
}

/// Writes a DRA-compliant precinct assignment CSV (`GEOID20,District`, 1-based districts, Unix LF)
/// to `out_path`, creating parent directories as needed.
///
/// # Errors
///
/// Returns [`SolverError::ValidationFailed`] on length mismatch or [`SolverError::Io`] on write
/// failure.
pub fn write_dra_csv(
    out_path: impl AsRef<Path>,
    geoids: &[String],
    assign: &[usize],
) -> Result<()> {
    let path = out_path.as_ref();
    if geoids.len() != assign.len() {
        return Err(SolverError::ValidationFailed(format!(
            "GEOID count ({}) does not match assignment length ({})",
            geoids.len(),
            assign.len()
        )));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| SolverError::io(parent, e))?;
        }
    }
    let file = File::create(path).map_err(|e| SolverError::io(path, e))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{DRA_CSV_HEADER}").map_err(|e| SolverError::io(path, e))?;
    for (gid, &district) in geoids.iter().zip(assign.iter()) {
        writeln!(writer, "{gid},{}", district + 1).map_err(|e| SolverError::io(path, e))?;
    }
    writer.flush().map_err(|e| SolverError::io(path, e))?;
    Ok(())
}

/// Loads a DRA precinct assignment CSV (`GEOID20,District`, 1-based districts) and aligns it
/// with `geoids`, returning a 0-based `Vec<usize>` assignment of length `geoids.len()`.
///
/// # Errors
///
/// Returns [`SolverError::Io`] if the file cannot be read, or [`SolverError::ValidationFailed`]
/// if rows are malformed, district IDs are outside `1..=seats`, or any GEOID is missing.
pub fn load_dra_csv(path: impl AsRef<Path>, geoids: &[String], seats: usize) -> Result<Vec<usize>> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|e| SolverError::io(path, e))?;
    let mut gid_to_idx = std::collections::HashMap::with_capacity(geoids.len());
    for (idx, gid) in geoids.iter().enumerate() {
        gid_to_idx.insert(gid.as_str(), idx);
    }
    let mut assign = vec![usize::MAX; geoids.len()];
    let mut filled = 0usize;
    for (line_no, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line_no == 0
            && (line.starts_with("GEOID") || line.to_ascii_lowercase().contains("district"))
        {
            continue;
        }
        let mut parts = line.split(',');
        let Some(gid) = parts.next().map(str::trim) else {
            continue;
        };
        let Some(dist_raw) = parts.next().map(str::trim) else {
            return Err(SolverError::ValidationFailed(format!(
                "malformed CSV row {} in {}: '{line}'",
                line_no + 1,
                path.display()
            )));
        };
        if let Some(&idx) = gid_to_idx.get(gid) {
            let d1: usize = dist_raw.parse().map_err(|_| {
                SolverError::ValidationFailed(format!(
                    "invalid district integer '{dist_raw}' at row {} in {}",
                    line_no + 1,
                    path.display()
                ))
            })?;
            if d1 == 0 || d1 > seats {
                return Err(SolverError::ValidationFailed(format!(
                    "district {d1} out of range 1..={seats} for GEOID {gid} in {}",
                    path.display()
                )));
            }
            if assign[idx] != usize::MAX {
                return Err(SolverError::ValidationFailed(format!(
                    "duplicate GEOID {gid} at row {} in {}",
                    line_no + 1,
                    path.display()
                )));
            }
            filled += 1;
            assign[idx] = d1 - 1;
        }
    }
    if filled != geoids.len() {
        return Err(SolverError::ValidationFailed(format!(
            "warm-start CSV {} covered {filled}/{} graph GEOIDs",
            path.display(),
            geoids.len()
        )));
    }
    Ok(assign)
}

/// Extracts a whole-county cluster subgraph (for Shahmizad–Buchanan cluster decomposition),
/// automatically attaching any adjacent offshore water VTDs (`l1 == -1`).
///
/// # Errors
///
/// Returns [`SolverError::InvalidConfig`] if `sub_seats == 0` or the selected Level-1 IDs yield
/// no VTDs, or propagates any subgraph construction error.
pub fn extract_l1_cluster(
    full_graph: &StateGraph,
    full_geoids: Option<&[String]>,
    l1_ids: &BTreeSet<usize>,
    sub_seats: usize,
) -> Result<(StateGraph, Option<Vec<String>>)> {
    if sub_seats == 0 {
        return Err(SolverError::InvalidConfig(
            "sub_seats must be at least 1".to_string(),
        ));
    }
    if let Some(geoids) = full_geoids {
        if geoids.len() != full_graph.n {
            return Err(SolverError::ValidationFailed(format!(
                "GEOID count ({}) does not match graph VTD count ({})",
                geoids.len(),
                full_graph.n
            )));
        }
    }

    let mut sub_vtds: Vec<usize> = Vec::new();
    for (v, &c) in full_graph.l1.iter().enumerate() {
        if c >= 0 && l1_ids.contains(&(c as usize)) {
            sub_vtds.push(v);
        }
    }
    if sub_vtds.is_empty() {
        return Err(SolverError::InvalidConfig(
            "selected --subset-l1 cluster contains zero VTDs".to_string(),
        ));
    }

    let sub_set: HashSet<usize> = sub_vtds.iter().copied().collect();
    for v in 0..full_graph.n {
        if full_graph.l1[v] < 0 && full_graph.adj[v].iter().any(|e| sub_set.contains(&e.to)) {
            sub_vtds.push(v);
        }
    }
    sub_vtds.sort_unstable();

    let (mut sg, vmap) = full_graph.extract_subgraph(&sub_vtds, sub_seats, false)?;
    if sub_seats == 2 {
        let eff_lo = sg.lo_pop.max(sg.total_pop - sg.hi_pop);
        let eff_hi = sg.hi_pop.min(sg.total_pop - sg.lo_pop);
        sg.lo_pop = eff_lo;
        sg.hi_pop = eff_hi;
    }
    let sub_geoids = full_geoids.map(|geoids| vmap.iter().map(|&ov| geoids[ov].clone()).collect());
    Ok((sg, sub_geoids))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_geoids_supports_json_and_plaintext() -> Result<()> {
        let json = r#"{"state": "RI", "geoids": ["440010001", "440010002", "440010003"]}"#;
        assert_eq!(
            parse_geoids_str(json)?,
            vec!["440010001", "440010002", "440010003"]
        );

        let txt = "GEOID20\n440010001\n# comment\n440010002\n\n440010003\n";
        assert_eq!(
            parse_geoids_str(txt)?,
            vec!["440010001", "440010002", "440010003"]
        );

        assert!(parse_geoids_str("").is_err());
        assert!(parse_geoids_str("{}").is_err());
        Ok(())
    }

    #[test]
    fn format_dra_csv_uses_canonical_header_and_one_based_districts() -> Result<()> {
        let geoids = vec!["440010001".to_string(), "440010002".to_string()];
        let csv = format_dra_csv(&geoids, &[0, 1])?;
        assert_eq!(csv, "GEOID20,District\n440010001,1\n440010002,2\n");
        assert!(format_dra_csv(&geoids, &[0]).is_err());
        Ok(())
    }
}
