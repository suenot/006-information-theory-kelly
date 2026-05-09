//! Forecast skill metrics for trading signals.

use crate::{
    ensure_finite_slice, ensure_finite_value, ensure_non_empty, ensure_same_len, QuantError, Result,
};

/// Container for forecasts and realized returns.
#[derive(Debug, Clone)]
pub struct InformationAnalysis {
    forecasts: Vec<f64>,
    returns: Vec<f64>,
}

impl InformationAnalysis {
    /// Create a new analysis object.
    pub fn new(forecasts: Vec<f64>, returns: Vec<f64>) -> Result<Self> {
        ensure_non_empty(&forecasts)?;
        ensure_same_len(&forecasts, &returns)?;
        ensure_finite_slice("forecasts", &forecasts)?;
        ensure_finite_slice("returns", &returns)?;
        if forecasts.len() < 2 {
            return Err(QuantError::InsufficientData(
                "at least two observations are required",
            ));
        }

        Ok(Self { forecasts, returns })
    }

    /// Pearson Information Coefficient.
    pub fn ic(&self) -> Result<f64> {
        pearson_correlation(&self.forecasts, &self.returns)
    }

    /// Rank IC, equal to Spearman correlation.
    pub fn rank_ic(&self) -> Result<f64> {
        spearman_correlation(&self.forecasts, &self.returns)
    }

    /// Information Ratio from the Fundamental Law of Active Management:
    /// `IR = IC * sqrt(breadth)`.
    pub fn ir(&self, breadth: f64) -> Result<f64> {
        ensure_finite_value("breadth", breadth)?;
        if breadth <= 0.0 {
            return Err(QuantError::InvalidParameter("breadth must be positive"));
        }
        Ok(self.ic()? * breadth.sqrt())
    }

    /// IC decay curve where lag 0 is contemporaneous and lag `k` compares
    /// `forecast_t` with `return_{t+k}`.
    pub fn ic_decay(&self, max_lag: usize) -> Result<Vec<f64>> {
        if max_lag >= self.forecasts.len() - 1 {
            return Err(QuantError::InvalidParameter(
                "max_lag must leave at least two paired observations",
            ));
        }

        let mut decay = Vec::with_capacity(max_lag + 1);
        for lag in 0..=max_lag {
            let left = &self.forecasts[..self.forecasts.len() - lag];
            let right = &self.returns[lag..];
            decay.push(pearson_correlation(left, right)?);
        }

        Ok(decay)
    }
}

/// Pearson correlation.
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> Result<f64> {
    ensure_non_empty(x)?;
    ensure_same_len(x, y)?;
    ensure_finite_slice("x", x)?;
    ensure_finite_slice("y", y)?;
    if x.len() < 2 {
        return Err(QuantError::InsufficientData(
            "at least two observations are required",
        ));
    }

    let mean_x = mean(x);
    let mean_y = mean(y);
    let mut covariance = 0.0;
    let mut variance_x = 0.0;
    let mut variance_y = 0.0;

    for (&x_value, &y_value) in x.iter().zip(y.iter()) {
        let dx = x_value - mean_x;
        let dy = y_value - mean_y;
        covariance += dx * dy;
        variance_x += dx * dx;
        variance_y += dy * dy;
    }

    if variance_x <= f64::EPSILON || variance_y <= f64::EPSILON {
        return Err(QuantError::InvalidParameter(
            "correlation is undefined for constant inputs",
        ));
    }

    Ok(covariance / (variance_x.sqrt() * variance_y.sqrt()))
}

/// Spearman rank correlation with average ranks for ties.
pub fn spearman_correlation(x: &[f64], y: &[f64]) -> Result<f64> {
    ensure_non_empty(x)?;
    ensure_same_len(x, y)?;
    ensure_finite_slice("x", x)?;
    ensure_finite_slice("y", y)?;

    let rank_x = average_ranks(x);
    let rank_y = average_ranks(y);
    pearson_correlation(&rank_x, &rank_y)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut ranks = vec![0.0; values.len()];
    let mut start = 0;

    while start < indexed.len() {
        let mut end = start + 1;
        while end < indexed.len() && indexed[end].1 == indexed[start].1 {
            end += 1;
        }

        let average_rank = (start + 1 + end) as f64 / 2.0;
        for index in start..end {
            ranks[indexed[index].0] = average_rank;
        }

        start = end;
    }

    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pearson_ic_detects_perfect_signal() {
        let analysis =
            InformationAnalysis::new(vec![0.01, 0.02, -0.01, 0.03], vec![0.10, 0.20, -0.10, 0.30])
                .unwrap();

        assert!((analysis.ic().unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rank_ic_is_robust_to_monotone_transform() {
        let analysis = InformationAnalysis::new(
            vec![1.0, 2.0, 3.0, 4.0],
            vec![10.0, 100.0, 1_000.0, 10_000.0],
        )
        .unwrap();

        assert!((analysis.rank_ic().unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn information_ratio_uses_breadth() {
        let analysis = InformationAnalysis::new(vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]).unwrap();

        let ir = analysis.ir(16.0).unwrap();

        assert!((ir - 4.0).abs() < 1e-12);
    }

    #[test]
    fn ic_decay_aligns_forecasts_with_future_returns() {
        let analysis =
            InformationAnalysis::new(vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![0.0, 1.0, 2.0, 3.0, 4.0])
                .unwrap();

        let decay = analysis.ic_decay(2).unwrap();

        assert_eq!(decay.len(), 3);
        assert!(decay[1] > 0.99);
    }
}
