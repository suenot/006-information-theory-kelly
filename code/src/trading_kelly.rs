//! Practical Kelly allocation with costs and constraints.

use nalgebra::DVector;

use crate::kelly::{apply_gross_leverage_limit, KellyCriterion};
use crate::{ensure_finite_slice, ensure_finite_value, QuantError, Result};

/// Transaction cost model in basis points plus a quadratic impact term.
#[derive(Debug, Clone, Copy)]
pub struct TransactionCostModel {
    /// Linear commission/fee in basis points of turnover.
    pub linear_cost_bps: f64,
    /// Slippage in basis points of turnover.
    pub slippage_bps: f64,
    /// Quadratic impact coefficient applied to squared turnover.
    pub quadratic_impact: f64,
}

impl TransactionCostModel {
    /// Create a transaction cost model.
    pub fn new(linear_cost_bps: f64, slippage_bps: f64, quadratic_impact: f64) -> Result<Self> {
        ensure_finite_value("linear_cost_bps", linear_cost_bps)?;
        ensure_finite_value("slippage_bps", slippage_bps)?;
        ensure_finite_value("quadratic_impact", quadratic_impact)?;
        if linear_cost_bps < 0.0 || slippage_bps < 0.0 || quadratic_impact < 0.0 {
            return Err(QuantError::InvalidParameter(
                "transaction costs must be non-negative",
            ));
        }

        Ok(Self {
            linear_cost_bps,
            slippage_bps,
            quadratic_impact,
        })
    }

    /// Cost paid to move from `current` weights to `target` weights.
    pub fn cost(&self, target: &[f64], current: &[f64]) -> Result<f64> {
        if target.len() != current.len() {
            return Err(QuantError::LengthMismatch {
                left: target.len(),
                right: current.len(),
            });
        }
        ensure_finite_slice("target", target)?;
        ensure_finite_slice("current", current)?;

        let linear = (self.linear_cost_bps + self.slippage_bps) / 10_000.0;
        Ok(target
            .iter()
            .zip(current.iter())
            .map(|(&target_weight, &current_weight)| {
                let turnover = (target_weight - current_weight).abs();
                linear * turnover + self.quadratic_impact * turnover * turnover
            })
            .sum())
    }
}

impl Default for TransactionCostModel {
    fn default() -> Self {
        Self {
            linear_cost_bps: 1.0,
            slippage_bps: 2.0,
            quadratic_impact: 0.0,
        }
    }
}

/// Portfolio-level constraints for a practical Kelly allocation.
#[derive(Debug, Clone, Copy)]
pub struct RiskConstraints {
    /// Maximum sum of absolute weights.
    pub max_gross_leverage: f64,
    /// Maximum absolute sum of signed weights.
    pub max_net_leverage: f64,
    /// Maximum single-name weight.
    pub max_weight: f64,
    /// Minimum single-name weight. Negative values allow shorts.
    pub min_weight: f64,
}

impl RiskConstraints {
    /// Create constraints.
    pub fn new(
        max_gross_leverage: f64,
        max_net_leverage: f64,
        min_weight: f64,
        max_weight: f64,
    ) -> Result<Self> {
        ensure_finite_value("max_gross_leverage", max_gross_leverage)?;
        ensure_finite_value("max_net_leverage", max_net_leverage)?;
        ensure_finite_value("min_weight", min_weight)?;
        ensure_finite_value("max_weight", max_weight)?;
        if max_gross_leverage < 0.0 || max_net_leverage < 0.0 {
            return Err(QuantError::InvalidParameter(
                "leverage limits must be non-negative",
            ));
        }
        if min_weight > max_weight {
            return Err(QuantError::InvalidParameter(
                "min_weight must not exceed max_weight",
            ));
        }

        Ok(Self {
            max_gross_leverage,
            max_net_leverage,
            max_weight,
            min_weight,
        })
    }
}

impl Default for RiskConstraints {
    fn default() -> Self {
        Self {
            max_gross_leverage: 1.0,
            max_net_leverage: 1.0,
            max_weight: 0.35,
            min_weight: -0.35,
        }
    }
}

/// Kelly optimizer that accounts for transaction costs and constraints.
#[derive(Debug, Clone)]
pub struct TradingKelly {
    kelly: KellyCriterion,
    costs: TransactionCostModel,
    constraints: RiskConstraints,
    current_weights: Vec<f64>,
}

impl TradingKelly {
    /// Create an optimizer starting from a flat portfolio.
    pub fn new(
        kelly: KellyCriterion,
        costs: TransactionCostModel,
        constraints: RiskConstraints,
    ) -> Self {
        let current_weights = vec![0.0; kelly.len()];
        Self {
            kelly,
            costs,
            constraints,
            current_weights,
        }
    }

    /// Set current portfolio weights used for turnover costs.
    pub fn with_current_weights(mut self, current_weights: Vec<f64>) -> Result<Self> {
        if current_weights.len() != self.kelly.len() {
            return Err(QuantError::LengthMismatch {
                left: current_weights.len(),
                right: self.kelly.len(),
            });
        }
        ensure_finite_slice("current_weights", &current_weights)?;
        self.current_weights = current_weights;
        Ok(self)
    }

    /// Cost-aware allocation.
    ///
    /// This starts from the unconstrained Kelly solution, applies a simple
    /// no-trade band implied by linear costs and diagonal variance, then
    /// projects to box, gross, and net leverage constraints.
    pub fn optimize_with_costs(&self) -> Result<Vec<f64>> {
        let mut target = self.kelly.multi_asset()?;
        let linear_cost = (self.costs.linear_cost_bps + self.costs.slippage_bps) / 10_000.0;

        for (index, weight) in target.iter_mut().enumerate() {
            let variance = self.kelly.covariance()[(index, index)].max(1e-12);
            let band = linear_cost / variance;
            let current = self.current_weights[index];
            let delta = *weight - current;

            *weight = if delta.abs() <= band {
                current
            } else {
                current + delta.signum() * (delta.abs() - band)
            };
        }

        self.project_constraints(&mut target);
        Ok(target)
    }

    /// Objective value for a target allocation:
    /// expected log-growth minus transaction costs.
    pub fn objective(&self, target: &[f64]) -> Result<f64> {
        Ok(self.kelly.growth_rate(target)? - self.costs.cost(target, &self.current_weights)?)
    }

    /// Approximate probability that wealth reaches `ruin_level` before
    /// compounding away from it under a diffusion approximation.
    pub fn ruin_probability(&self, initial_wealth: f64, ruin_level: f64) -> Result<f64> {
        ensure_finite_value("initial_wealth", initial_wealth)?;
        ensure_finite_value("ruin_level", ruin_level)?;
        if initial_wealth <= 0.0 || ruin_level <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "wealth values must be positive",
            ));
        }
        if initial_wealth <= ruin_level {
            return Ok(1.0);
        }

        let weights = self.optimize_with_costs()?;
        let growth = self.objective(&weights)?;
        let variance = portfolio_variance(self.kelly.covariance(), &weights);
        if growth <= 0.0 {
            return Ok(1.0);
        }
        if variance <= f64::EPSILON {
            return Ok(0.0);
        }

        let log_distance = (initial_wealth / ruin_level).ln();
        Ok((-2.0 * growth * log_distance / variance)
            .exp()
            .clamp(0.0, 1.0))
    }

    /// Expected time, in model years, to reach a target cumulative return under
    /// the current cost-aware allocation.
    pub fn expected_time_to_return(&self, target_return: f64) -> Result<f64> {
        ensure_finite_value("target_return", target_return)?;
        if target_return <= 0.0 {
            return Err(QuantError::InvalidParameter(
                "target_return must be positive",
            ));
        }

        let weights = self.optimize_with_costs()?;
        let growth = self.objective(&weights)?;
        if growth <= 0.0 {
            return Ok(f64::INFINITY);
        }

        Ok((1.0 + target_return).ln() / growth)
    }

    fn project_constraints(&self, weights: &mut [f64]) {
        for weight in weights.iter_mut() {
            *weight = weight.clamp(self.constraints.min_weight, self.constraints.max_weight);
        }

        apply_gross_leverage_limit(weights, self.constraints.max_gross_leverage);

        let net: f64 = weights.iter().sum();
        if net.abs() > self.constraints.max_net_leverage && net.abs() > 0.0 {
            let scale = self.constraints.max_net_leverage / net.abs();
            for weight in weights {
                *weight *= scale;
            }
        }
    }
}

fn portfolio_variance(covariance: &nalgebra::DMatrix<f64>, weights: &[f64]) -> f64 {
    let w = DVector::from_column_slice(weights);
    (w.transpose() * covariance * w)[(0, 0)]
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector};

    use super::*;

    #[test]
    fn transaction_costs_charge_turnover() {
        let costs = TransactionCostModel::new(10.0, 0.0, 0.01).unwrap();
        let cost = costs.cost(&[0.5, -0.5], &[0.0, 0.0]).unwrap();

        assert!((cost - 0.006).abs() < 1e-12);
    }

    #[test]
    fn optimizer_respects_box_and_gross_constraints() {
        let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04, 0.04]));
        let kelly = KellyCriterion::new(vec![0.20, 0.16], covariance).unwrap();
        let constraints = RiskConstraints::new(0.75, 0.75, -0.40, 0.40).unwrap();
        let optimizer = TradingKelly::new(kelly, TransactionCostModel::default(), constraints);

        let weights = optimizer.optimize_with_costs().unwrap();
        let gross: f64 = weights.iter().map(|weight| weight.abs()).sum();

        assert!(weights.iter().all(|&weight| weight <= 0.40 + 1e-12));
        assert!(gross <= 0.75 + 1e-12);
    }

    #[test]
    fn expected_time_is_finite_for_positive_growth() {
        let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04]));
        let kelly = KellyCriterion::new(vec![0.08], covariance).unwrap();
        let constraints = RiskConstraints::new(1.0, 1.0, 0.0, 1.0).unwrap();
        let optimizer = TradingKelly::new(
            kelly,
            TransactionCostModel::new(0.0, 0.0, 0.0).unwrap(),
            constraints,
        );

        let years = optimizer.expected_time_to_return(0.10).unwrap();

        assert!(years.is_finite());
        assert!(years > 0.0);
    }
}
