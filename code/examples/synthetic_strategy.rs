//! Synthetic strategy example with forecast skill and constrained Kelly sizing.
//!
//! Run with:
//!
//! `cargo run --example synthetic_strategy`

use information_theory_kelly::{
    information_coefficient::InformationAnalysis,
    kelly::KellyCriterion,
    trading_kelly::{RiskConstraints, TradingKelly, TransactionCostModel},
};
use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

fn main() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let noise = Normal::new(0.0, 0.01).unwrap();

    let mut forecasts = Vec::with_capacity(252);
    let mut returns = Vec::with_capacity(252);
    for day in 0..252 {
        let seasonal_signal = ((day as f64) / 21.0).sin() * 0.01;
        let realized = 0.0002 + 0.6 * seasonal_signal + noise.sample(&mut rng);
        forecasts.push(seasonal_signal);
        returns.push(realized);
    }

    let analysis = InformationAnalysis::new(forecasts, returns).unwrap();
    println!("Synthetic IC: {:.4}", analysis.ic().unwrap());
    println!("Synthetic Rank IC: {:.4}", analysis.rank_ic().unwrap());

    let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04, 0.06]));
    let kelly = KellyCriterion::new(vec![0.06, 0.04], covariance).unwrap();
    let optimizer = TradingKelly::new(
        kelly,
        TransactionCostModel::new(1.0, 2.0, 0.001).unwrap(),
        RiskConstraints::new(1.0, 1.0, 0.0, 0.75).unwrap(),
    );

    println!(
        "Constrained Kelly weights: {:?}",
        optimizer.optimize_with_costs().unwrap()
    );
}
