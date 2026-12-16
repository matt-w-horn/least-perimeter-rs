//! Zero-dependency, panic-free command-line argument parser.

use crate::config::{Metric, Rule3Threshold, SolveConfig};
use crate::error::{Result, SolverError};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// High-level action parsed from CLI arguments.
#[derive(Clone, Debug)]
pub enum CliAction {
    /// Print usage text and exit with status 0.
    Help,
    /// Print crate version and exit with status 0.
    Version,
    /// Run the solver with the parsed arguments.
    Run(Box<CliOptions>),
}

/// Resolved command-line invocation for running the solver.
#[derive(Clone, Debug)]
pub struct CliOptions {
    /// Human-readable label (e.g., `"RI"` or graph filename stem) for logging.
    pub label: String,
    /// Input `graph.txt` file path.
    pub graph_path: PathBuf,
    /// Optional input GEOIDs path (`metadata.json` or newline-delimited `.txt`).
    pub geoids_path: Option<PathBuf>,
    /// Optional input warm-start DRA CSV file path.
    pub init_csv: Option<PathBuf>,
    /// Optional output DRA CSV file path.
    pub out_csv: Option<PathBuf>,
    /// Optional cluster subset of Level-1 county/town indices.
    pub subset_l1: Option<BTreeSet<usize>>,
    /// Seat count for `--subset-l1` cluster extraction.
    pub sub_seats: Option<usize>,
    /// Validated solver configuration.
    pub config: SolveConfig,
}

/// Returns formatted CLI help text.
#[must_use]
pub fn usage_text() -> String {
    format!(
        "least-perimeter {} — Zero-dependency Rust solver & exact optimality certifier\n\
         \n\
         USAGE:\n\
           least-perimeter <STATE> [OPTIONS]\n\
           least-perimeter --graph <PATH> [--geoids <PATH>] [OPTIONS]\n\
         \n\
         INPUTS:\n\
           <STATE>                        Two-letter state code (loads data/processed/<STATE>/graph.txt)\n\
           --graph <PATH>                 Explicit path to a preprocessed graph.txt file\n\
           --geoids <PATH>                Explicit path to GEOIDs (.txt or metadata.json)\n\
         \n\
         OPTIONS:\n\
           --metric <NAME>                dra_geod (default), dra_hav, or tiger_geod\n\
           --rule3-threshold <MODE>       target (default) or min_pop\n\
           --threads <N>                  Worker threads (default: available parallelism)\n\
           --max-splits <S>               Explicit upper bound on Level-1 splits\n\
           --init-csv <PATH>              Warm-start DRA CSV to polish and seed the pool\n\
           --polish-only                  With --init-csv, run multi-trajectory LNS only\n\
           --out <PATH>                   Output DRA CSV path (GEOID20,District header)\n\
           --also-1split                  For 2-seat states, also solve a 1-split comparison\n\
           --seed <N>                     Deterministic PRNG seed (default: 42)\n\
           --relaxed-rule5                Relax strict Rule 5 sub-unit preservation\n\
           --pure-perimeter               Minimize perimeter under K - 1 ceiling\n\
           --deep                         Run deeper multi-restart SA search\n\
           --ultra                        Enable high-compute multi-core search, 3-opt LNS, and deep proving\n\
           --trials <N>                   Override multi-start trial count\n\
           --lns-seconds <SECS>           Override per-plan LNS polish time limit in seconds\n\
           --prove                        Run exact Dual-A* / Pigeonhole B&B optimality certification\n\
           --dump-pool <PATH>             Export unique discovered districts to JSONL\n\
           --subset-l1 <c1,c2,...>        Restrict to a whole-county cluster (requires --sub-seats)\n\
           --sub-seats <K>                Seat count for --subset-l1 cluster\n\
           -q, --quiet                    Suppress solver progress logs\n\
           -h, --help                     Print this help message\n\
           -V, --version                  Print version information\n",
        env!("CARGO_PKG_VERSION")
    )
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| SolverError::InvalidCli(format!("flag '{flag}' requires a value")))
}

fn parse_usize(raw: &str, flag: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|_| SolverError::InvalidCli(format!("invalid integer '{raw}' for '{flag}'")))
}

fn parse_u64(raw: &str, flag: &str) -> Result<u64> {
    raw.parse::<u64>()
        .map_err(|_| SolverError::InvalidCli(format!("invalid u64 '{raw}' for '{flag}'")))
}

fn parse_f64(raw: &str, flag: &str) -> Result<f64> {
    raw.parse::<f64>()
        .map_err(|_| SolverError::InvalidCli(format!("invalid float '{raw}' for '{flag}'")))
}

/// Parses command-line arguments (excluding `argv[0]`).
///
/// # Errors
///
/// Returns [`SolverError::InvalidCli`] or [`SolverError::InvalidConfig`] on malformed flags,
/// missing required values, or inconsistent options.
#[allow(clippy::too_many_lines)]
pub fn parse_args(args: &[String]) -> Result<CliAction> {
    if args.is_empty() {
        return Err(SolverError::InvalidCli(
            "expected <STATE> or --graph <PATH>; run with --help for usage".to_string(),
        ));
    }

    let mut state: Option<String> = None;
    let mut graph_path: Option<PathBuf> = None;
    let mut geoids_path: Option<PathBuf> = None;
    let mut init_csv: Option<PathBuf> = None;
    let mut out_csv: Option<PathBuf> = None;
    let mut subset_l1: Option<BTreeSet<usize>> = None;
    let mut sub_seats: Option<usize> = None;
    let mut config = SolveConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => return Ok(CliAction::Help),
            "-V" | "--version" => return Ok(CliAction::Version),
            "--graph" => graph_path = Some(PathBuf::from(next_arg(args, &mut i, arg)?)),
            "--geoids" => geoids_path = Some(PathBuf::from(next_arg(args, &mut i, arg)?)),
            "--init-csv" => init_csv = Some(PathBuf::from(next_arg(args, &mut i, arg)?)),
            "--polish-only" => config.polish_only = true,
            "--metric" => config.metric = next_arg(args, &mut i, arg)?.parse::<Metric>()?,
            "--rule3-threshold" => {
                config.rule3_threshold = next_arg(args, &mut i, arg)?.parse::<Rule3Threshold>()?;
            }
            "--threads" => config.threads = parse_usize(next_arg(args, &mut i, arg)?, arg)?,
            "--max-splits" => {
                config.max_splits = Some(parse_usize(next_arg(args, &mut i, arg)?, arg)?);
            }
            "--out" => out_csv = Some(PathBuf::from(next_arg(args, &mut i, arg)?)),
            "--also-1split" => config.also_1split = true,
            "--seed" => config.seed = parse_u64(next_arg(args, &mut i, arg)?, arg)?,
            "--relaxed-rule5" => config.strict_rule5 = false,
            "--pure-perimeter" => config.pure_perimeter = true,
            "--deep" => config.deep = true,
            "--ultra" => {
                config.ultra = true;
                config.deep = true;
            }
            "--trials" => {
                config.trials_override = Some(parse_usize(next_arg(args, &mut i, arg)?, arg)?);
            }
            "--lns-seconds" => {
                config.lns_seconds = Some(parse_f64(next_arg(args, &mut i, arg)?, arg)?);
            }
            "--prove" => config.prove = true,
            "--dump-pool" => {
                config.dump_pool_path = Some(PathBuf::from(next_arg(args, &mut i, arg)?));
            }
            "--subset-l1" => {
                let raw = next_arg(args, &mut i, arg)?;
                let mut set = BTreeSet::new();
                for tok in raw.split(',').filter(|s| !s.is_empty()) {
                    set.insert(parse_usize(tok, arg)?);
                }
                if set.is_empty() {
                    return Err(SolverError::InvalidCli(
                        "--subset-l1 requires at least one integer L1 index".to_string(),
                    ));
                }
                subset_l1 = Some(set);
            }
            "--sub-seats" => {
                sub_seats = Some(parse_usize(next_arg(args, &mut i, arg)?, arg)?);
            }
            "-q" | "--quiet" => config.verbose = false,
            other if other.starts_with('-') => {
                return Err(SolverError::InvalidCli(format!("unknown flag '{other}'")));
            }
            positional => {
                if state.is_some() {
                    return Err(SolverError::InvalidCli(format!(
                        "unexpected extra positional argument '{positional}'"
                    )));
                }
                state = Some(positional.to_uppercase());
            }
        }
        i += 1;
    }

    if subset_l1.is_some() != sub_seats.is_some() {
        return Err(SolverError::InvalidCli(
            "--subset-l1 and --sub-seats must be provided together".to_string(),
        ));
    }
    if config.polish_only && init_csv.is_none() {
        return Err(SolverError::InvalidCli(
            "--polish-only requires --init-csv <PATH>".to_string(),
        ));
    }
    config.validate()?;

    let (label, resolved_graph, resolved_geoids, resolved_out) = match (state, graph_path) {
        (Some(st), explicit_graph) => {
            let gpath = explicit_graph
                .unwrap_or_else(|| PathBuf::from(format!("data/processed/{st}/graph.txt")));
            let mpath = geoids_path
                .or_else(|| Some(PathBuf::from(format!("data/processed/{st}/metadata.json"))));
            let opath = out_csv.or_else(|| {
                Some(PathBuf::from(format!(
                    "outputs/{st}/{st}_least_perimeter.csv"
                )))
            });
            (st, gpath, mpath, opath)
        }
        (None, Some(gpath)) => {
            let lbl = gpath
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("graph")
                .to_string();
            (lbl, gpath, geoids_path, out_csv)
        }
        (None, None) => {
            return Err(SolverError::InvalidCli(
                "must supply either <STATE> or --graph <PATH>".to_string(),
            ));
        }
    };

    if (resolved_out.is_some() || init_csv.is_some()) && resolved_geoids.is_none() {
        return Err(SolverError::InvalidCli(
            "--out / --init-csv require --geoids (or <STATE> shorthand)".to_string(),
        ));
    }

    Ok(CliAction::Run(Box::new(CliOptions {
        label,
        graph_path: resolved_graph,
        geoids_path: resolved_geoids,
        init_csv,
        out_csv: resolved_out,
        subset_l1,
        sub_seats,
        config,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_s(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parses_help_version_and_graph_mode() -> Result<()> {
        assert!(matches!(parse_args(&vec_s(&["--help"]))?, CliAction::Help));
        assert!(matches!(parse_args(&vec_s(&["-V"]))?, CliAction::Version));

        let action = parse_args(&vec_s(&[
            "--graph",
            "examples/data/ri_graph.txt",
            "--geoids",
            "examples/data/ri_geoids.txt",
            "--metric",
            "dra_geod",
            "--rule3-threshold",
            "min_pop",
            "--threads",
            "4",
            "--also-1split",
            "--seed",
            "7",
            "--deep",
            "--prove",
            "--out",
            "out.csv",
        ]))?;
        let CliAction::Run(opts) = action else {
            return Err(SolverError::InvalidCli("expected Run".to_string()));
        };
        assert_eq!(opts.config.threads, 4);
        assert_eq!(opts.config.seed, 7);
        assert_eq!(
            opts.config.rule3_threshold,
            Rule3Threshold::MinimumPopulation
        );
        assert!(opts.config.also_1split && opts.config.deep && opts.config.prove);
        Ok(())
    }

    #[test]
    fn rejects_missing_flag_values_and_mismatched_subset() {
        assert!(parse_args(&vec_s(&["RI", "--threads"])).is_err());
        assert!(parse_args(&vec_s(&["RI", "--threads", "0"])).is_err());
        assert!(parse_args(&vec_s(&["RI", "--subset-l1", "1,2"])).is_err());
        assert!(parse_args(&vec_s(&["--graph", "g.txt", "--out", "o.csv"])).is_err());
    }
}
