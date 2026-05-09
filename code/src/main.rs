//! Example CLI for the chapter implementations.

use information_theory_kelly::{
    entropy::EntropyEstimator,
    information_coefficient::InformationAnalysis,
    kelly::KellyCriterion,
    trading_kelly::{RiskConstraints, TradingKelly, TransactionCostModel},
};
use nalgebra::{DMatrix, DVector};

fn main() {
    println!("=== Information Theory and Kelly Criterion ===\n");
    entropy_example();
    kelly_example();
    information_coefficient_example();
    trading_kelly_example();
}

fn entropy_example() {
    let estimator = EntropyEstimator::new(4).unwrap();
    let signal = [0.1, 0.2, 0.8, 0.9, 0.1, 0.2, 0.8, 0.9];
    let returns = [0.0, 0.1, 1.0, 1.1, 0.0, 0.1, 1.0, 1.1];

    println!("--- Entropy ---");
    println!(
        "Signal entropy: {:.4} bits",
        estimator.shannon_entropy(&signal).unwrap()
    );
    println!(
        "Mutual information(signal, returns): {:.4} bits\n",
        estimator.mutual_information(&signal, &returns).unwrap()
    );
}

fn kelly_example() {
    println!("--- Kelly Criterion ---");
    let fraction = KellyCriterion::single_asset(0.08, 0.20).unwrap();
    println!(
        "Single asset f* for mu=8%, sigma=20%: {:.2}x capital",
        fraction
    );

    let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04, 0.09]));
    let kelly = KellyCriterion::new(vec![0.08, 0.09], covariance).unwrap();
    let weights = kelly.fractional(0.5, 1.0).unwrap();
    println!("Half-Kelly portfolio with 1.0x gross cap: {:?}\n", weights);
}

fn information_coefficient_example() {
    println!("--- Information Coefficient ---");
    let analysis = InformationAnalysis::new(
        vec![0.01, 0.03, -0.02, 0.04, 0.00],
        vec![0.02, 0.04, -0.01, 0.03, 0.01],
    )
    .unwrap();

    println!("IC: {:.4}", analysis.ic().unwrap());
    println!("Rank IC: {:.4}", analysis.rank_ic().unwrap());
    println!("IR with breadth 100: {:.4}\n", analysis.ir(100.0).unwrap());
}

fn trading_kelly_example() {
    println!("--- Trading Kelly ---");
    let covariance = DMatrix::from_diagonal(&DVector::from_vec(vec![0.04, 0.06, 0.09]));
    let kelly = KellyCriterion::new(vec![0.08, 0.06, 0.04], covariance).unwrap();
    let costs = TransactionCostModel::new(1.0, 2.0, 0.001).unwrap();
    let constraints = RiskConstraints::new(1.0, 1.0, -0.25, 0.50).unwrap();
    let optimizer = TradingKelly::new(kelly, costs, constraints);

    let weights = optimizer.optimize_with_costs().unwrap();
    println!("Cost-aware constrained weights: {:?}", weights);
    println!("Objective: {:.4}", optimizer.objective(&weights).unwrap());
}
