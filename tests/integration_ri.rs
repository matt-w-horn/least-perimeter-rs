//! End-to-end integration tests on the bundled 423-VTD Rhode Island v3 state graph.

use least_perimeter::io::{DRA_CSV_HEADER, format_dra_csv, load_geoids};
use least_perimeter::{Result, SolveConfig, Solver, StateGraph};
use std::path::Path;

fn load_ri() -> Result<(StateGraph, Vec<String>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let g = StateGraph::load(root.join("examples/data/ri_graph.txt"))?;
    let geoids = load_geoids(root.join("examples/data/ri_geoids.txt"))?;
    Ok((g, geoids))
}

#[test]
fn ri_global_optimum_is_certified_and_passes_all_faq_rules() -> Result<()> {
    let (graph, geoids) = load_ri()?;
    assert_eq!(graph.seats, 2);
    assert_eq!(graph.n, 423);
    assert_eq!(graph.n_l1, 39);
    assert_eq!(graph.n_l2, 0);
    assert_eq!(geoids.len(), 423);

    let cfg = SolveConfig::builder()
        .threads(2)
        .seed(42)
        .prove(true)
        .verbose(false)
        .build()?;
    let outcome = Solver::new(&graph, cfg).solve()?;
    let plan = &outcome.primary;

    assert!(
        plan.proven_optimal,
        "RI global 0/1-split + donut optimum must be certified"
    );
    assert_eq!(plan.l1_splits, 1);
    // Verified DRA WGS84 geodesic global optimum for Rhode Island (~290.25 mi, 1-split).
    assert!(
        (plan.total_perim_miles() - 290.2536).abs() < 0.25,
        "unexpected RI proven optimal perimeter: {:.4} mi",
        plan.total_perim_miles()
    );

    let audit = graph.validate_plan(&plan.assign)?;
    assert!(audit.is_fully_valid());
    assert!(audit.max_pop_deviation <= 0.001);
    assert!(audit.rule4_acyclic);
    assert_eq!(audit.l1_splits, 1);

    // Verify DRA CSV formatting matches live DRA import requirements.
    let csv = format_dra_csv(&geoids, &plan.assign)?;
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 424);
    assert_eq!(lines[0], DRA_CSV_HEADER);
    for row in &lines[1..] {
        let mut parts = row.split(',');
        let gid = parts.next().unwrap_or("");
        let dist = parts.next().unwrap_or("");
        assert_ne!(gid, "");
        assert!(dist == "1" || dist == "2");
        assert!(parts.next().is_none());
    }
    Ok(())
}

#[test]
fn ri_solver_is_bit_identical_deterministic() -> Result<()> {
    let (graph, _) = load_ri()?;
    let cfg = SolveConfig::builder()
        .threads(2)
        .seed(42)
        .prove(true)
        .verbose(false)
        .build()?;

    let out1 = Solver::new(&graph, cfg.clone()).solve()?;
    let out2 = Solver::new(&graph, cfg).solve()?;

    assert_eq!(out1.primary.assign, out2.primary.assign);
    assert_eq!(
        out1.primary.total_perim_m.to_bits(),
        out2.primary.total_perim_m.to_bits()
    );
    assert!(out1.primary.proven_optimal);
    assert!(out2.primary.proven_optimal);
    Ok(())
}
