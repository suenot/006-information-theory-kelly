//! Kelly criterion implementations.
//!
//! The continuous multi-asset Kelly allocation under Gaussian returns solves:
//!
//! `max_w w' mu - 0.5 w' Sigma w`
//!
//! with unconstrained solution `w* = Sigma^{-1} mu`.

use nalgebra::{DMatrix, DVector};

use crate::{ensure_finite_slice, ensure_finite_value, ensure_same_len, QuantError, Result};

/// Continuous Kelly model for one or more assets.
#[derive(Debug, Clone)]
pub struct KellyCriterion {
    expected_returns: DVector<f64>,
    covariance: DMatrix<f64>,
}

impl KellyCriterion {
    /// Build a Kelly model from expected arithmetic excess returns and a
    /// covariance matrix.
    pub fn new(expected_returns: Vec<f64>, covariance: DMatrix<f64>) -> Result<Self> {
        if expected_returns.is_empty() {
            return Err(QuantError::EmptyInput);
        }
        ensure_finite_slice("expected_returns", &expected_returns)?;
        if covariance.nrows() != covariance.ncols() {
            return Err(QuantError::InvalidParameter("covariance must be square"));
        }
        if covariance.nrows() != expected_returns.len() {
            return Err(QuantError::LengthMismatch {
                left: expected_returns.len(),
                right: covariance.nrows(),
            });
        }
        if covariance.iter().any(|value| !value.is_finite()) {
            return Err(QuantError::NonFiniteInput("covariance"));
        }

        Ok(Self {
            expected_returns: DVector::from_vec(expected_returns),
            covariance,
        })
    }

    /// Build a covariance matrix from volatilities and a correlation matrix.
    pub fn from_volatility_correlation(
        expected_returns: Vec<f64>,
        volatilities: Vec<f64>,
        correlation: DMatrix<f64>,
    ) -> Result<Self> {
        ensure_same_len(&expected_returns, &volatilities)?;
        ensure_finite_slice("volatilities", &volatilities)?;
        if volatilities.iter().any(|&sigma| sigma <= 0.0) {
            return Err(QuantError::InvalidParameter(
                "volatilities must be strictly positive",
            ));
        }
        if correlation.nrows() != correlation.ncols()
            || correlation.nrows() != expected_returns.len()
        {
            return Err(QuantError::InvalidParameter(
                "correlation dimensions must match assets",
            ));
        }

        let n = expected_returns.len();
        let mut covariance = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                covariance[(i, j)] = correlation[(i, j)] * volatilities[i] * volatilities[j];
            }
        }

        Self::new(expected_returns, covariance)
    }

    /// Number of assets.
    pub fn len(&self) -> usize {
        self.expected_returns.len()
    }

    /// Whether the model has zero assets. This is always false for valid models.
    pub fn is_empty(&self) -> bool {
        self.expected_returns.is_empty()
    }

    /// Expected returns vector.
    pub fn expected_returns(&self) -> &[f64] {
        self.expected_returns.as_slice()
    }

    /// Covariance matrix.
    pub fn covariance(&self) -> &DMatrix<f64> {
        &self.covariance
    }

    /// Single-asset continuous Kelly fraction `f* = mu / sigma^2`.
    pub fn single_asset(mu: f64, sigma: f64) -> Result<f64> {
        ensure_finite_value("mu", mu)?;
        ensure_finite_value("sigma", sigma)?;
        if sigma <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "sigma must be strictly positive",
            ));
        }

        Ok(mu / (sigma * sigma))
    }

    /// Discrete Kelly fraction for a binary payoff with net odds `b`.
    ///
    /// `p` is the win probability, `q = 1 - p`, and `f* = (b p - q) / b`.
    pub fn discrete_binary(p: f64, b: f64) -> Result<f64> {
        ensure_finite_value("p", p)?;
        ensure_finite_value("b", b)?;
        if !(0.0..=1.0).contains(&p) {
            return Err(QuantError::InvalidParameter("p must be in [0, 1]"));
        }
        if b <= 0.0 {
            return Err(QuantError::InvalidParameter("b must be positive"));
        }

        let q = 1.0 - p;
        Ok((b * p - q) / b)
    }

    /// Multi-asset unconstrained Kelly allocation `Sigma^{-1} mu`.
    pub fn multi_asset(&self) -> Result<Vec<f64>> {
        let solution = self
            .covariance
            .clone()
            .lu()
            .solve(&self.expected_returns)
            .ok_or(QuantError::SingularCovariance)?;

        Ok(solution.as_slice().to_vec())
    }

    /// Fractional Kelly allocation with a gross leverage cap.
    pub fn fractional(&self, fraction: f64, max_gross_leverage: f64) -> Result<Vec<f64>> {
        ensure_finite_value("fraction", fraction)?;
        ensure_finite_value("max_gross_leverage", max_gross_leverage)?;
        if !(0.0..=1.0).contains(&fraction) {
            return Err(QuantError::InvalidParameter("fraction must be in [0, 1]"));
        }
        if max_gross_leverage < 0.0 {
            return Err(QuantError::InvalidParameter(
                "max_gross_leverage must be non-negative",
            ));
        }

        let mut weights: Vec<f64> = self
            .multi_asset()?
            .into_iter()
            .map(|weight| weight * fraction)
            .collect();
        apply_gross_leverage_limit(&mut weights, max_gross_leverage);
        Ok(weights)
    }

    /// Expected log-growth approximation for a given allocation:
    ///
    /// `g(w) = w' mu - 0.5 w' Sigma w`
    pub fn growth_rate(&self, weights: &[f64]) -> Result<f64> {
        if weights.len() != self.len() {
            return Err(QuantError::LengthMismatch {
                left: weights.len(),
                right: self.len(),
            });
        }
        ensure_finite_slice("weights", weights)?;

        let w = DVector::from_column_slice(weights);
        let expected = w.dot(&self.expected_returns);
        let variance = (w.transpose() * &self.covariance * &w)[(0, 0)];
        Ok(expected - 0.5 * variance)
    }

    /// Worst-case single-asset Kelly fraction after lowering expected return
    /// and increasing volatility by conservative error bounds.
    pub fn robust_single_asset(
        mu: f64,
        sigma: f64,
        mu_error: f64,
        sigma_multiplier: f64,
    ) -> Result<f64> {
        ensure_finite_value("mu_error", mu_error)?;
        ensure_finite_value("sigma_multiplier", sigma_multiplier)?;
        if mu_error < 0.0 {
            return Err(QuantError::InvalidParameter(
                "mu_error must be non-negative",
            ));
        }
        if sigma_multiplier < 1.0 {
            return Err(QuantError::InvalidParameter(
                "sigma_multiplier must be at least 1",
            ));
        }

        Self::single_asset(mu - mu_error, sigma * sigma_multiplier)
    }
}

pub(crate) fn apply_gross_leverage_limit(weights: &mut [f64], max_gross_leverage: f64) {
    let gross: f64 = weights.iter().map(|weight| weight.abs()).sum();
    if gross > max_gross_leverage && gross > 0.0 {
        let scale = max_gross_leverage / gross;
        for weight in weights {
            *weight *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_asset_fraction_matches_formula() {
        let fraction = KellyCriterion::single_asset(0.08, 0.20).unwrap();
        assert!((fraction - 2.0).abs() < 1e-12);
    }

    #[test]
    fn binary_fraction_matches_formula() {
        let fraction = KellyCriterion::discrete_binary(0.55, 1.0).unwrap();
        assert!((fraction - 0.10).abs() < 1e-12);
    }

    #[test]
    fn multi_asset_solves_diagonal_covariance() {
        let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04, 0.09]));
        let kelly = KellyCriterion::new(vec![0.08, 0.09], covariance).unwrap();

        let weights = kelly.multi_asset().unwrap();

        assert!((weights[0] - 2.0).abs() < 1e-12);
        assert!((weights[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn fractional_allocation_respects_gross_leverage_cap() {
        let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04, 0.09]));
        let kelly = KellyCriterion::new(vec![0.08, 0.09], covariance).unwrap();

        let weights = kelly.fractional(0.5, 1.0).unwrap();
        let gross: f64 = weights.iter().map(|weight| weight.abs()).sum();

        assert!((gross - 1.0).abs() < 1e-12);
    }

    #[test]
    fn optimum_has_higher_growth_than_underbet() {
        let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04]));
        let kelly = KellyCriterion::new(vec![0.08], covariance).unwrap();
        let optimum = kelly.multi_asset().unwrap();

        let optimal_growth = kelly.growth_rate(&optimum).unwrap();
        let half_growth = kelly.growth_rate(&[optimum[0] * 0.5]).unwrap();

        assert!(optimal_growth > half_growth);
    }
}
