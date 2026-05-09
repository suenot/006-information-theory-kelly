//! Entropy and information estimators.
//!
//! The estimators here use equal-width discretization. That is deliberately
//! simple: it is transparent, deterministic, fast, and a good baseline before
//! using heavier k-NN or KDE estimators in research code.

use std::collections::HashMap;

use crate::{ensure_finite_slice, ensure_non_empty, ensure_same_len, QuantError, Result};

/// Estimation method used by [`EntropyEstimator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimationMethod {
    /// Plug-in histogram estimator.
    PlugIn,
}

/// Histogram-based entropy estimator.
#[derive(Debug, Clone, Copy)]
pub struct EntropyEstimator {
    bins: usize,
    method: EstimationMethod,
    log_base: f64,
}

impl EntropyEstimator {
    /// Create an estimator that reports entropy in bits.
    pub fn new(bins: usize) -> Result<Self> {
        Self::with_log_base(bins, 2.0)
    }

    /// Create an estimator with a custom logarithm base.
    pub fn with_log_base(bins: usize, log_base: f64) -> Result<Self> {
        if bins < 2 {
            return Err(QuantError::InvalidParameter("bins must be at least 2"));
        }
        if !log_base.is_finite() || log_base <= 0.0 || (log_base - 1.0).abs() < f64::EPSILON {
            return Err(QuantError::InvalidParameter(
                "logarithm base must be positive and not equal to 1",
            ));
        }

        Ok(Self {
            bins,
            method: EstimationMethod::PlugIn,
            log_base,
        })
    }

    /// Number of bins used for discretization.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Estimation method.
    pub fn method(&self) -> EstimationMethod {
        self.method
    }

    /// Shannon entropy of a continuous sample after histogram discretization.
    ///
    /// The returned value is measured in bits for the default estimator.
    pub fn shannon_entropy(&self, data: &[f64]) -> Result<f64> {
        ensure_non_empty(data)?;
        ensure_finite_slice("data", data)?;

        let symbols = self.bin_indices(data)?;
        Ok(entropy_from_symbols(&symbols, self.log_base))
    }

    /// Shannon entropy of already-discretized symbols.
    pub fn shannon_entropy_discrete(&self, symbols: &[usize]) -> Result<f64> {
        if symbols.is_empty() {
            return Err(QuantError::EmptyInput);
        }
        Ok(entropy_from_symbols(symbols, self.log_base))
    }

    /// Mutual information between two samples after histogram discretization.
    ///
    /// `I(X;Y)` is zero when the discretized variables are independent and is
    /// positive when knowing one variable reduces uncertainty about the other.
    pub fn mutual_information(&self, x: &[f64], y: &[f64]) -> Result<f64> {
        ensure_non_empty(x)?;
        ensure_same_len(x, y)?;
        ensure_finite_slice("x", x)?;
        ensure_finite_slice("y", y)?;

        let x_bins = self.bin_indices(x)?;
        let y_bins = self.bin_indices(y)?;
        Ok(mutual_information_from_symbols(
            &x_bins,
            &y_bins,
            self.log_base,
        ))
    }

    /// Transfer entropy from `source` to `target` using one lag value.
    ///
    /// The estimate is:
    ///
    /// `TE = sum p(y_t, y_{t-lag}, x_{t-lag}) log p(y_t | y_{t-lag}, x_{t-lag}) / p(y_t | y_{t-lag})`
    ///
    /// Values near zero mean the source adds little predictive information
    /// beyond the target's own lagged state.
    pub fn transfer_entropy(&self, source: &[f64], target: &[f64], lag: usize) -> Result<f64> {
        ensure_non_empty(source)?;
        ensure_same_len(source, target)?;
        ensure_finite_slice("source", source)?;
        ensure_finite_slice("target", target)?;

        if lag == 0 {
            return Err(QuantError::InvalidParameter("lag must be positive"));
        }
        if source.len() <= lag + 1 {
            return Err(QuantError::InsufficientData(
                "need more observations than lag + 1",
            ));
        }

        let source_bins = self.bin_indices(source)?;
        let target_bins = self.bin_indices(target)?;
        let n = source.len() - lag;

        let mut count_y_next_y_past_x_past: HashMap<(usize, usize, usize), usize> = HashMap::new();
        let mut count_y_past_x_past: HashMap<(usize, usize), usize> = HashMap::new();
        let mut count_y_next_y_past: HashMap<(usize, usize), usize> = HashMap::new();
        let mut count_y_past: HashMap<usize, usize> = HashMap::new();

        for t in lag..source.len() {
            let y_next = target_bins[t];
            let y_past = target_bins[t - lag];
            let x_past = source_bins[t - lag];

            *count_y_next_y_past_x_past
                .entry((y_next, y_past, x_past))
                .or_insert(0) += 1;
            *count_y_past_x_past.entry((y_past, x_past)).or_insert(0) += 1;
            *count_y_next_y_past.entry((y_next, y_past)).or_insert(0) += 1;
            *count_y_past.entry(y_past).or_insert(0) += 1;
        }

        let inv_log_base = 1.0 / self.log_base.ln();
        let mut transfer = 0.0;

        for ((y_next, y_past, x_past), &c_xyz) in &count_y_next_y_past_x_past {
            let c_yx = *count_y_past_x_past
                .get(&(*y_past, *x_past))
                .expect("marginal exists") as f64;
            let c_yy = *count_y_next_y_past
                .get(&(*y_next, *y_past))
                .expect("marginal exists") as f64;
            let c_y = *count_y_past.get(y_past).expect("marginal exists") as f64;
            let ratio = (c_xyz as f64 * c_y) / (c_yx * c_yy);

            if ratio > 0.0 {
                transfer += (c_xyz as f64 / n as f64) * ratio.ln() * inv_log_base;
            }
        }

        Ok(transfer.max(0.0))
    }

    fn bin_indices(&self, data: &[f64]) -> Result<Vec<usize>> {
        let (min, max) = min_max(data)?;
        if (max - min).abs() < f64::EPSILON {
            return Ok(vec![0; data.len()]);
        }

        let width = (max - min) / self.bins as f64;
        let indices = data
            .iter()
            .map(|value| {
                let raw = ((*value - min) / width).floor() as usize;
                raw.min(self.bins - 1)
            })
            .collect();

        Ok(indices)
    }
}

fn min_max(data: &[f64]) -> Result<(f64, f64)> {
    ensure_non_empty(data)?;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;

    for &value in data {
        min = min.min(value);
        max = max.max(value);
    }

    Ok((min, max))
}

fn entropy_from_symbols(symbols: &[usize], log_base: f64) -> f64 {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &symbol in symbols {
        *counts.entry(symbol).or_insert(0) += 1;
    }

    let n = symbols.len() as f64;
    let inv_log_base = 1.0 / log_base.ln();
    counts
        .values()
        .map(|&count| {
            let p = count as f64 / n;
            -p * p.ln() * inv_log_base
        })
        .sum()
}

fn mutual_information_from_symbols(x: &[usize], y: &[usize], log_base: f64) -> f64 {
    let mut x_counts: HashMap<usize, usize> = HashMap::new();
    let mut y_counts: HashMap<usize, usize> = HashMap::new();
    let mut joint_counts: HashMap<(usize, usize), usize> = HashMap::new();

    for (&x_symbol, &y_symbol) in x.iter().zip(y.iter()) {
        *x_counts.entry(x_symbol).or_insert(0) += 1;
        *y_counts.entry(y_symbol).or_insert(0) += 1;
        *joint_counts.entry((x_symbol, y_symbol)).or_insert(0) += 1;
    }

    let n = x.len() as f64;
    let inv_log_base = 1.0 / log_base.ln();
    let mut mi = 0.0;

    for ((x_symbol, y_symbol), &joint_count) in &joint_counts {
        let pxy = joint_count as f64 / n;
        let px = *x_counts.get(x_symbol).expect("marginal exists") as f64 / n;
        let py = *y_counts.get(y_symbol).expect("marginal exists") as f64 / n;
        mi += pxy * (pxy / (px * py)).ln() * inv_log_base;
    }

    mi.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_entropy_is_one_bit() {
        let estimator = EntropyEstimator::new(2).unwrap();
        let data = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];

        let entropy = estimator.shannon_entropy(&data).unwrap();

        assert!((entropy - 1.0).abs() < 1e-12);
    }

    #[test]
    fn constant_entropy_is_zero() {
        let estimator = EntropyEstimator::new(8).unwrap();
        let entropy = estimator.shannon_entropy(&[42.0; 10]).unwrap();

        assert_eq!(entropy, 0.0);
    }

    #[test]
    fn mutual_information_detects_perfect_dependence() {
        let estimator = EntropyEstimator::new(4).unwrap();
        let x = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0];
        let y = [10.0, 11.0, 12.0, 13.0, 10.0, 11.0, 12.0, 13.0];

        let entropy = estimator.shannon_entropy(&x).unwrap();
        let mi = estimator.mutual_information(&x, &y).unwrap();

        assert!((mi - entropy).abs() < 1e-12);
    }

    #[test]
    fn transfer_entropy_is_positive_when_source_leads_target() {
        let estimator = EntropyEstimator::new(2).unwrap();
        let source = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let target = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];

        let te = estimator.transfer_entropy(&source, &target, 1).unwrap();

        assert!(te > 0.1);
    }
}
