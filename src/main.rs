//! Thin CLI binary for the `least-perimeter` redistricting solver.

use least_perimeter::cli::{CliAction, CliOptions, parse_args, usage_text};
use least_perimeter::error::Result;
use least_perimeter::io::{extract_l1_cluster, load_dra_csv, load_geoids, write_dra_csv};
use least_perimeter::{Solver, StateGraph};
use std::process::ExitCode;
use std::time::Instant;

fn run(mut opts: CliOptions) -> Result<()> {
    let t0 = Instant::now();
    let mut full_graph = StateGraph::load(&opts.graph_path)?;
    if !opts.config.lock_whole_l1.is_empty() {
        full_graph.set_pop_exempt_whole_l1(&opts.config.lock_whole_l1)?;
    }
    let full_geoids = match opts.geoids_path.as_ref() {
        Some(path) => Some(load_geoids(path)?),
        None => None,
    };

    let (graph, geoids) = if let (Some(ref l1_ids), Some(sk)) = (opts.subset_l1, opts.sub_seats) {
        extract_l1_cluster(&full_graph, full_geoids.as_deref(), l1_ids, sk)?
    } else {
        (full_graph, full_geoids)
    };

    if let (Some(init_path), Some(gids)) = (&opts.init_csv, &geoids) {
        let init_assign = load_dra_csv(init_path, gids, graph.seats)?;
        opts.config.init_assign = Some(init_assign);
    }

    if opts.config.verbose {
        let n_exempt = graph.pop_exempt_whole_l1.iter().filter(|&&b| b).count();
        println!(
            "=== least-perimeter {} | Target={} | K={} | N={} VTDs | L1={} | L2={} | PopExempt={} | Deep={} | Ultra={} | Prove={} | Threads={} | Load={:.3}s ===",
            env!("CARGO_PKG_VERSION"),
            opts.label,
            graph.seats,
            graph.n,
            graph.n_l1,
            graph.n_l2,
            n_exempt,
            opts.config.deep,
            opts.config.ultra,
            opts.config.prove,
            opts.config.threads,
            t0.elapsed().as_secs_f64(),
        );
    }

    let outcome = Solver::new(&graph, opts.config.clone()).solve()?;

    if let (Some(out_path), Some(gids)) = (&opts.out_csv, &geoids) {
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
    if let Some(out_path) = &opts.out_csv {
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
