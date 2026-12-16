//! Solver configuration and builder API.

use crate::error::{Result, SolverError};
use std::path::PathBuf;

/// Exact conversion factor from international statute miles to meters.
pub const METERS_PER_MILE: f64 = 1_609.344;

/// Immutable configuration controlling how [`crate::Solver`] optimizes and certifies plans.
///
/// Competition rules are baked directly into v2.0.0:
/// - WGS84 ellipsoidal geodesic perimeter on DRA geometries (`dra_geod`),
/// - Pure perimeter minimization (no extra credit for fewer splits),
/// - Per-block acyclic forest Rule 4 (`splits_b <= k_b - 1`) and Rule 5 (in MCD states),
/// - Exact integer `TargetPopulation` Rule 3 (`county_pop * K / total_pop`),
/// - Donut-hole districts explicitly permitted,
/// - Whole-county population exceptions (e.g., Cobb County, GA) via `POP_EXEMPT` or `lock_whole_l1`.
///
/// Construct via [`SolveConfig::default()`] or [`SolveConfig::builder()`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent solver mode toggles map directly to CLI flags"
)]
#[derive(Clone, Debug)]
pub struct SolveConfig {
    /// Number of worker threads (`>= 1`).
    pub threads: usize,
    /// Deterministic PRNG seed controlling multi-start simulated annealing.
    pub seed: u64,
    /// Enable deeper multi-restart simulated annealing and wider candidate budgets.
    pub deep: bool,
    /// Enable high-compute multi-core search (uncapped Rule 3 trials, intra-mega-county `ReCom`,
    /// 3-district ruin-and-recreate, VTD border polish, and deeper prover budgets).
    pub ultra: bool,
    /// Optional explicit override for multi-start trial counts.
    pub trials_override: Option<usize>,
    /// Optional explicit per-plan LNS time limit in seconds.
    pub lns_seconds: Option<f64>,
    /// Optional warm-start VTD district assignment (`0..seats`) to polish and seed the pool.
    pub init_assign: Option<Vec<usize>>,
    /// If `true` and `init_assign` is provided, run multi-trajectory LNS polish only.
    pub polish_only: bool,
    /// Run exact optimality certification (sound donut-aware Dual-A* / `BitSet512` B&B).
    pub prove: bool,
    /// Optional Level-1 county/town indices locked as intact whole-county population-exempt seats
    /// (e.g., Cobb County, GA under FAQ 7), merged with any `POP_EXEMPT` trailer in `graph.txt`.
    pub lock_whole_l1: Vec<usize>,
    /// Optional path to export the deduplicated JSONL pool of discovered legal districts.
    pub dump_pool_path: Option<PathBuf>,
    /// Emit progress logs to standard output during solving.
    pub verbose: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(2, std::num::NonZeroUsize::get);
        Self {
            threads,
            seed: 42,
            deep: false,
            ultra: false,
            trials_override: None,
            lns_seconds: None,
            init_assign: None,
            polish_only: false,
            prove: false,
            lock_whole_l1: Vec::new(),
            dump_pool_path: None,
            verbose: true,
        }
    }
}

impl SolveConfig {
    /// Starts building a validated [`SolveConfig`].
    #[must_use]
    pub fn builder() -> SolveConfigBuilder {
        SolveConfigBuilder {
            inner: Self::default(),
        }
    }

    /// Validates configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidConfig`] if `threads == 0`, `trials_override == Some(0)`,
    /// or `lns_seconds` is negative or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.threads == 0 {
            return Err(SolverError::InvalidConfig(
                "threads must be at least 1".to_string(),
            ));
        }
        if self.trials_override == Some(0) {
            return Err(SolverError::InvalidConfig(
                "trials_override must be at least 1".to_string(),
            ));
        }
        if let Some(secs) = self.lns_seconds
            && (!secs.is_finite() || secs < 0.0)
        {
            return Err(SolverError::InvalidConfig(
                "lns_seconds must be a finite non-negative number".to_string(),
            ));
        }
        Ok(())
    }
}

/// Fluent builder for [`SolveConfig`].
#[derive(Clone, Debug)]
pub struct SolveConfigBuilder {
    inner: SolveConfig,
}

impl SolveConfigBuilder {
    /// Sets the worker thread count.
    #[must_use]
    pub const fn threads(mut self, threads: usize) -> Self {
        self.inner.threads = threads;
        self
    }

    /// Sets the deterministic PRNG seed.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.inner.seed = seed;
        self
    }

    /// Enables or disables deep search mode.
    #[must_use]
    pub const fn deep(mut self, deep: bool) -> Self {
        self.inner.deep = deep;
        self
    }

    /// Enables or disables ultra high-compute search mode (also enables `deep`).
    #[must_use]
    pub const fn ultra(mut self, ultra: bool) -> Self {
        self.inner.ultra = ultra;
        if ultra {
            self.inner.deep = true;
        }
        self
    }

    /// Overrides multi-start trial counts.
    #[must_use]
    pub const fn trials_override(mut self, trials: Option<usize>) -> Self {
        self.inner.trials_override = trials;
        self
    }

    /// Overrides the per-plan LNS time limit in seconds.
    #[must_use]
    pub const fn lns_seconds(mut self, secs: Option<f64>) -> Self {
        self.inner.lns_seconds = secs;
        self
    }

    /// Supplies a warm-start VTD district assignment (`0..seats`).
    #[must_use]
    pub fn init_assign(mut self, assign: Option<Vec<usize>>) -> Self {
        self.inner.init_assign = assign;
        self
    }

    /// When `true` with an `init_assign`, skips fresh construction and runs LNS polishing only.
    #[must_use]
    pub const fn polish_only(mut self, polish_only: bool) -> Self {
        self.inner.polish_only = polish_only;
        self
    }

    /// Enables or disables exact optimality proving.
    #[must_use]
    pub const fn prove(mut self, prove: bool) -> Self {
        self.inner.prove = prove;
        self
    }

    /// Locks specific Level-1 indices as intact whole-county population-exempt districts.
    #[must_use]
    pub fn lock_whole_l1(mut self, l1_ids: Vec<usize>) -> Self {
        self.inner.lock_whole_l1 = l1_ids;
        self
    }

    /// Sets an optional JSONL output path for the discovered district pool.
    #[must_use]
    pub fn dump_pool_path(mut self, path: Option<PathBuf>) -> Self {
        self.inner.dump_pool_path = path;
        self
    }

    /// Controls whether progress logs are printed to stdout.
    #[must_use]
    pub const fn verbose(mut self, verbose: bool) -> Self {
        self.inner.verbose = verbose;
        self
    }

    /// Validates and builds the final [`SolveConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidConfig`] if any field violates solver invariants.
    pub fn build(self) -> Result<SolveConfig> {
        self.inner.validate()?;
        Ok(self.inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_rejects_invalid_configs() {
        assert!(matches!(
            SolveConfig::builder().threads(0).build(),
            Err(SolverError::InvalidConfig(_))
        ));
        assert!(matches!(
            SolveConfig::builder().trials_override(Some(0)).build(),
            Err(SolverError::InvalidConfig(_))
        ));
        assert!(matches!(
            SolveConfig::builder().lns_seconds(Some(-1.0)).build(),
            Err(SolverError::InvalidConfig(_))
        ));
        assert!(matches!(
            SolveConfig::builder().lns_seconds(Some(f64::NAN)).build(),
            Err(SolverError::InvalidConfig(_))
        ));
    }

    #[test]
    fn ultra_implies_deep_and_lock_whole_l1_sets() -> Result<()> {
        let cfg = SolveConfig::builder()
            .threads(4)
            .ultra(true)
            .lock_whole_l1(vec![33])
            .build()?;
        assert!(cfg.ultra && cfg.deep);
        assert_eq!(cfg.lock_whole_l1, vec![33]);
        Ok(())
    }
}
