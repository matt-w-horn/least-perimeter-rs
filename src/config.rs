//! Solver configuration, metric selection, and builder API.

use crate::error::{Result, SolverError};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// Exact conversion factor from international statute miles to meters.
pub const METERS_PER_MILE: f64 = 1_609.344;

/// Geographic boundary-length metric used for edge and exterior perimeter weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Metric {
    /// WGS84 ellipsoidal geodesic length computed on TIGER/Line shapes.
    TigerGeod,
    /// WGS84 ellipsoidal geodesic length computed on Dave's Redistricting App shapes (default).
    #[default]
    DraGeod,
    /// Spherical haversine length computed on Dave's Redistricting App shapes.
    DraHav,
}

impl Metric {
    /// Returns the canonical CLI / serialization string for this metric.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TigerGeod => "tiger_geod",
            Self::DraGeod => "dra_geod",
            Self::DraHav => "dra_hav",
        }
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Metric {
    type Err = SolverError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "tiger_geod" => Ok(Self::TigerGeod),
            "dra_geod" => Ok(Self::DraGeod),
            "dra_hav" => Ok(Self::DraHav),
            other => Err(SolverError::InvalidMetric(other.to_string())),
        }
    }
}

/// Population denominator used to compute Rule 3 whole-county containment requirements.
///
/// Under competition Rule 3, a county with population sufficient for `m` districts must
/// completely contain at least `m` districts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Rule3Threshold {
    /// Exact ideal quota: `floor(county_pop / (total_pop / seats))`.
    #[default]
    TargetPopulation,
    /// Strict minimum-district quota: `floor(county_pop / lo_pop)`.
    ///
    /// Captures edge cases where a county's population lies within `[-0.1%, 0%)` of an integer
    /// multiple of the ideal quota (e.g., Cook County, IL 7th seat and `DeKalb` County, GA 1st seat).
    MinimumPopulation,
}

impl Rule3Threshold {
    /// Returns the canonical CLI / serialization string for this threshold mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TargetPopulation => "target",
            Self::MinimumPopulation => "min_pop",
        }
    }
}

impl fmt::Display for Rule3Threshold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Rule3Threshold {
    type Err = SolverError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "target" | "ideal" => Ok(Self::TargetPopulation),
            "min_pop" | "min" | "lo_pop" => Ok(Self::MinimumPopulation),
            other => Err(SolverError::InvalidRule3Threshold(other.to_string())),
        }
    }
}

/// Immutable configuration controlling how [`crate::Solver`] optimizes and certifies plans.
///
/// Construct via [`SolveConfig::default()`] or [`SolveConfig::builder()`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct SolveConfig {
    /// Boundary-length metric (metadata; graph weights are selected at load time).
    pub metric: Metric,
    /// Rule 3 required whole-seat denominator.
    pub rule3_threshold: Rule3Threshold,
    /// Number of worker threads (`>= 1`).
    pub threads: usize,
    /// Optional explicit upper bound on Level-1 county/town splits (`None` = competition default).
    pub max_splits: Option<usize>,
    /// For 2-seat states with a 0-split solution, also solve and return the best 1-split plan.
    pub also_1split: bool,
    /// Deterministic PRNG seed controlling multi-start simulated annealing.
    pub seed: u64,
    /// Enforce strict Rule 5 sub-unit preservation inside split counties.
    pub strict_rule5: bool,
    /// Optimize pure perimeter under the `<= K - 1` split ceiling instead of lexicographically
    /// minimizing split count first.
    pub pure_perimeter: bool,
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
    /// Run exact optimality certification (Dual-A* / Pigeonhole B&B) after heuristic search.
    pub prove: bool,
    /// Optional path to export the deduplicated JSONL pool of discovered legal districts.
    pub dump_pool_path: Option<PathBuf>,
    /// Emit progress logs to standard output during solving.
    pub verbose: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(2, std::num::NonZeroUsize::get);
        Self {
            metric: Metric::DraGeod,
            rule3_threshold: Rule3Threshold::TargetPopulation,
            threads,
            max_splits: None,
            also_1split: false,
            seed: 42,
            strict_rule5: true,
            pure_perimeter: false,
            deep: false,
            ultra: false,
            trials_override: None,
            lns_seconds: None,
            init_assign: None,
            polish_only: false,
            prove: false,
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
        if let Some(secs) = self.lns_seconds {
            if !secs.is_finite() || secs < 0.0 {
                return Err(SolverError::InvalidConfig(
                    "lns_seconds must be a finite non-negative number".to_string(),
                ));
            }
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
    /// Sets the boundary-length metric.
    #[must_use]
    pub const fn metric(mut self, metric: Metric) -> Self {
        self.inner.metric = metric;
        self
    }

    /// Sets the Rule 3 whole-county containment threshold mode.
    #[must_use]
    pub const fn rule3_threshold(mut self, threshold: Rule3Threshold) -> Self {
        self.inner.rule3_threshold = threshold;
        self
    }

    /// Sets the worker thread count.
    #[must_use]
    pub const fn threads(mut self, threads: usize) -> Self {
        self.inner.threads = threads;
        self
    }

    /// Sets an explicit cap on Level-1 county/town splits.
    #[must_use]
    pub const fn max_splits(mut self, max_splits: Option<usize>) -> Self {
        self.inner.max_splits = max_splits;
        self
    }

    /// Enables or disables solving a 1-split comparison plan for 2-seat states.
    #[must_use]
    pub const fn also_1split(mut self, also_1split: bool) -> Self {
        self.inner.also_1split = also_1split;
        self
    }

    /// Sets the deterministic PRNG seed.
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.inner.seed = seed;
        self
    }

    /// Configures strict Rule 5 sub-unit preservation.
    #[must_use]
    pub const fn strict_rule5(mut self, strict_rule5: bool) -> Self {
        self.inner.strict_rule5 = strict_rule5;
        self
    }

    /// Enables or disables pure-perimeter mode (up to `K - 1` splits).
    #[must_use]
    pub const fn pure_perimeter(mut self, pure_perimeter: bool) -> Self {
        self.inner.pure_perimeter = pure_perimeter;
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
    fn parse_metric_and_rule3_threshold() -> Result<()> {
        assert_eq!("dra_geod".parse::<Metric>()?, Metric::DraGeod);
        assert_eq!("dra_hav".parse::<Metric>()?, Metric::DraHav);
        assert_eq!("tiger_geod".parse::<Metric>()?, Metric::TigerGeod);
        assert!("unknown".parse::<Metric>().is_err());

        assert_eq!(
            "target".parse::<Rule3Threshold>()?,
            Rule3Threshold::TargetPopulation
        );
        assert_eq!(
            "min_pop".parse::<Rule3Threshold>()?,
            Rule3Threshold::MinimumPopulation
        );
        assert!("invalid".parse::<Rule3Threshold>().is_err());
        Ok(())
    }

    #[test]
    fn builder_rejects_zero_threads() {
        let res = SolveConfig::builder().threads(0).build();
        assert!(matches!(res, Err(SolverError::InvalidConfig(_))));
    }
}
