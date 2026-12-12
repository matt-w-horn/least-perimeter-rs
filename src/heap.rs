//! Canonical floating-point ordering wrappers for priority queues and deterministic sorting.
//!
//! Standard Rust `f64` does not implement [`Ord`] because of `NaN`. This module provides
//! [`OrderedF64`] and [`MinHeapEntry`] backed by [`f64::total_cmp`], guaranteeing a strict
//! total order that is consistent across [`Eq`], [`PartialEq`], [`Ord`], and [`PartialOrd`].

use std::cmp::Ordering;

/// A wrapper around `f64` providing a canonical total ordering via [`f64::total_cmp`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OrderedF64(pub f64);

impl OrderedF64 {
    /// Creates a new [`OrderedF64`] from a raw `f64`.
    #[must_use]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Returns the underlying `f64` value.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl PartialEq for OrderedF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrderedF64 {}

impl Ord for OrderedF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for OrderedF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Min-heap entry for [`std::collections::BinaryHeap`] keyed by an `f64` priority.
///
/// Smaller `priority` values pop first. When priorities tie under [`f64::total_cmp`],
/// smaller `tie_breaker` values pop first to keep searches deterministic.
#[derive(Clone, Debug)]
pub struct MinHeapEntry<T> {
    /// Primary key (smaller pops first).
    pub priority: f64,
    /// Deterministic tie-breaker when priorities are equal (smaller pops first).
    pub tie_breaker: usize,
    /// Associated payload.
    pub payload: T,
}

impl<T> MinHeapEntry<T> {
    /// Constructs a new min-heap entry with zero tie-breaker.
    #[must_use]
    pub const fn new(priority: f64, payload: T) -> Self {
        Self {
            priority,
            tie_breaker: 0,
            payload,
        }
    }

    /// Constructs a new min-heap entry with an explicit deterministic tie-breaker.
    #[must_use]
    pub const fn with_tie_breaker(priority: f64, tie_breaker: usize, payload: T) -> Self {
        Self {
            priority,
            tie_breaker,
            payload,
        }
    }
}

impl<T> PartialEq for MinHeapEntry<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T> Eq for MinHeapEntry<T> {}

impl<T> Ord for MinHeapEntry<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so BinaryHeap (a max-heap) pops the smallest priority first.
        other
            .priority
            .total_cmp(&self.priority)
            .then_with(|| other.tie_breaker.cmp(&self.tie_breaker))
    }
}

impl<T> PartialOrd for MinHeapEntry<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BinaryHeap;

    #[test]
    fn min_heap_pops_in_ascending_order_with_deterministic_ties() {
        let mut heap = BinaryHeap::new();
        heap.push(MinHeapEntry::with_tie_breaker(5.0, 2, "five-b"));
        heap.push(MinHeapEntry::with_tie_breaker(1.5, 0, "one-half"));
        heap.push(MinHeapEntry::with_tie_breaker(5.0, 1, "five-a"));
        heap.push(MinHeapEntry::with_tie_breaker(f64::INFINITY, 0, "inf"));
        heap.push(MinHeapEntry::with_tie_breaker(-2.0, 0, "neg"));

        let popped: Vec<&str> = std::iter::from_fn(|| heap.pop().map(|e| e.payload)).collect();
        assert_eq!(popped, vec!["neg", "one-half", "five-a", "five-b", "inf"]);
    }

    #[test]
    fn ordered_f64_handles_special_values_canonically() {
        let mut vals = [
            OrderedF64::new(f64::NAN),
            OrderedF64::new(1.0),
            OrderedF64::new(0.0),
            OrderedF64::new(-0.0),
            OrderedF64::new(f64::NEG_INFINITY),
        ];
        vals.sort();
        assert!(vals[0].get().is_infinite() && vals[0].get().is_sign_negative());
        assert!(vals[4].get().is_nan());
        // Consistency between Ord, PartialOrd, and Eq.
        for a in &vals {
            for b in &vals {
                assert_eq!(a.partial_cmp(b), Some(a.cmp(b)));
                assert_eq!(a == b, a.cmp(b) == Ordering::Equal);
            }
        }
    }
}
