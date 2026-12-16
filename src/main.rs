//! Thin CLI binary for the `least-perimeter` redistricting solver.

use least_perimeter::cli::{parse_args, usage_text, CliAction, CliOptions};
use least_perimeter::error::Result;
use least_perimeter::io::{extract_l1_cluster, load_dra_csv, load_geoids, write_dra_csv};
use least_perimeter::{Solver, StateGraph};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

fn comparison_csv_path(out_path: &Path) -> PathBuf {
    let raw = out_path.to_string_lossy();
    let prefix = raw.strip_suffix(".csv").unwrap_or(&raw);
    PathBuf::from(format!("{prefix}_1split_comparison.csv"))
}

fn run(mut opts: CliOptions) -> Result<()> {
    let t0 = Instant::now();
    let full_graph = StateGraph::load_with_threshold(
        &opts.graph_path,
        opts.config.metric,
        opts.config.rule3_threshold,
    )?;
    let full_geoids = match opts.geoids_path.as_ref() {
        Some(path) => Some(load_geoids(path)?),
        None => None,
    };

    let (graph, geoids) = if let (Some(ref l1_ids), Some(sk)) = (opts.subset_l1, opts.sub_seats) {
        extract_l1_cluster(&full_graph, full_geoids.as_deref(), l1_ids, sk)?
    } else {
        (full_graph, full_geoids)
    };

    if let (Some(ref init_path), Some(ref gids)) = (&opts.init_csv, &geoids) {
        let init_assign = load_dra_csv(init_path, gids, graph.seats)?;
        opts.config.init_assign = Some(init_assign);
    }

    if opts.config.verbose {
        println!(
            "=== least-perimeter {} | Target={} | K={} | N={} VTDs | L1={} | L2={} | Metric={} | Rule3={} | Deep={} | Ultra={} | Prove={} | Threads={} | Load={:.3}s ===",
            env!("CARGO_PKG_VERSION"),
            opts.label,
            graph.seats,
            graph.n,
            graph.n_l1,
            graph.n_l2,
            opts.config.metric,
            opts.config.rule3_threshold,
            opts.config.deep,
            opts.config.ultra,
            opts.config.prove,
            opts.config.threads,
            t0.elapsed().as_secs_f64(),
        );
    }

    let outcome = Solver::new(&graph, opts.config.clone()).solve()?;

    if let (Some(ref out_path), Some(ref gids)) = (&opts.out_csv, &geoids) {
        if let Some(ref p1) = outcome.one_split_comparison {
            let p1_path = comparison_csv_path(out_path);
            write_dra_csv(&p1_path, gids, &p1.assign)?;
            if opts.config.verbose {
                println!(
                    "Wrote 1-split comparison CSV to {} (total={:.4} mi, proven={})",
                    p1_path.display(),
                    p1.total_perim_miles(),
                    p1.proven_optimal,
                );
            }
        }
        write_dra_csv(out_path, gids, &outcome.primary.assign)?;
    }

    let plan = &outcome.primary;
    println!(
        "\n>>> WINNER ({}): Total Perimeter = {:.4} mi ({:.1} m) | Internal Cut = {:.4} mi | L1 Splits = {} | Proven = {} | Elapsed = {:.2}s",
        opts.label,
        plan.total_perim_miles(),
        plan.total_perim_m,
        plan.cut_miles(),
        plan.l1_splits,
        plan.proven_optimal,
        t0.elapsed().as_secs_f64(),
    );
    if let Some(ref out_path) = opts.out_csv {
        println!(
            ">>> Wrote DRA precinct assignment CSV (GEOID20,District) to {}",
            out_path.display()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(CliAction::Help) => {
            print!("{}", usage_text());
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            println!("least-perimeter {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(opts)) => match run(*opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("ERROR: {err}");
                ExitCode::from(2)
            }
        },
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}
