//! End-to-end integration tests on the bundled 423-VTD Rhode Island state graph.

use least_perimeter::io::{format_dra_csv, load_geoids, DRA_CSV_HEADER};
use least_perimeter::{Metric, Result, SolveConfig, Solver, StateGraph};
use std::path::Path;

fn load_ri() -> Result<(StateGraph, Vec<String>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let g = StateGraph::load(root.join("examples/data/ri_graph.txt"), Metric::DraGeod)?;
    let geoids = load_geoids(root.join("examples/data/ri_geoids.txt"))?;
    Ok((g, geoids))
}

#[test]
fn ri_zero_split_is_proven_optimal_and_passes_all_rules() -> Result<()> {
    let (graph, geoids) = load_ri()?;
    assert_eq!(graph.seats, 2);
    assert_eq!(graph.n, 423);
    assert_eq!(geoids.len(), 423);

    let cfg = SolveConfig::builder()
        .threads(2)
        .seed(42)
        .verbose(false)
        .build()?;
    let outcome = Solver::new(&graph, cfg).solve()?;
    let plan = &outcome.primary;

    assert!(plan.proven_optimal, "RI 0-split optimum must be certified");
    assert_eq!(plan.l1_splits, 0);
    // Verified DRA WGS84 geodesic 0-split global optimum for Rhode Island (~314.72 mi).
    assert!(
        (plan.total_perim_miles() - 314.72).abs() < 0.25,
        "unexpected RI 0-split perimeter: {:.4} mi",
        plan.total_perim_miles()
    );

    let audit = graph.validate_plan(&plan.assign)?;
    assert!(audit.contiguous);
    assert!(audit.population_balanced);
    assert!(audit.max_pop_deviation <= 0.001);
    assert!(audit.rule3_strict_ok);
    assert!(audit.rule5_ok);
    assert_eq!(audit.l1_splits, 0);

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
fn ri_one_split_improves_perimeter_and_is_deterministic() -> Result<()> {
    let (graph, _) = load_ri()?;
    let cfg = SolveConfig::builder()
        .threads(2)
        .seed(42)
        .also_1split(true)
        .verbose(false)
        .build()?;

    let out1 = Solver::new(&graph, cfg.clone()).solve()?;
    let out2 = Solver::new(&graph, cfg).solve()?;

    // Bit-identical determinism across repeated runs with identical seed.
    assert_eq!(out1.primary.assign, out2.primary.assign);
    assert_eq!(
        out1.primary.total_perim_m.to_bits(),
        out2.primary.total_perim_m.to_bits()
    );

    let p1 = out1
        .one_split_comparison
        .as_ref()
        .ok_or_else(|| least_perimeter::SolverError::NoFeasiblePlan("missing 1-split".into()))?;
    assert_eq!(p1.l1_splits, 1);
    assert!(
        p1.total_perim_miles() + 15.0 < out1.primary.total_perim_miles(),
        "1-split ({:.2} mi) should save >15 mi over 0-split ({:.2} mi)",
        p1.total_perim_miles(),
        out1.primary.total_perim_miles()
    );

    let audit1 = graph.validate_plan(&p1.assign)?;
    assert!(audit1.contiguous);
    assert!(audit1.population_balanced);
    assert!(audit1.rule3_strict_ok);
    assert!(audit1.rule5_ok);
    Ok(())
}
