//! Bundled Rhode Island (2 seats, 423 VTDs, 39 towns) end-to-end solver example.
//!
//! Run with:
//! ```bash
//! cargo run --release --example solve_ri
//! ```

use least_perimeter::io::{format_dra_csv, load_geoids};
use least_perimeter::{Result, SolveConfig, Solver, StateGraph};
use std::path::Path;

fn main() -> Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let graph_path = manifest_dir.join("examples/data/ri_graph.txt");
    let geoids_path = manifest_dir.join("examples/data/ri_geoids.txt");

    let graph = StateGraph::load(&graph_path)?;
    let geoids = load_geoids(&geoids_path)?;

    let config = SolveConfig::builder().prove(true).seed(42).build()?;

    let outcome = Solver::new(&graph, config).solve()?;
    let audit = graph.validate_plan(&outcome.primary.assign)?;

    println!("\n=== Rhode Island Summary ===");
    println!(
        "Global optimum  : {:.4} mi (cut {:.4} mi, splits={}, proven={})",
        outcome.primary.total_perim_miles(),
        outcome.primary.cut_miles(),
        outcome.primary.l1_splits,
        outcome.primary.proven_optimal,
    );
    println!(
        "Rule compliance : valid={}, contiguous={}, balanced={} (max dev {:.4}%), rule3={}, rule4_acyclic={}, rule5={}",
        audit.is_fully_valid(),
        audit.contiguous,
        audit.population_balanced,
        audit.max_pop_deviation * 100.0,
        audit.rule3_ok,
        audit.rule4_acyclic,
        audit.rule5_ok,
    );

    let csv = format_dra_csv(&geoids, &outcome.primary.assign)?;
    println!("DRA CSV preview (first 4 lines):");
    for line in csv.lines().take(4) {
        println!("  {line}");
    }
    Ok(())
}
