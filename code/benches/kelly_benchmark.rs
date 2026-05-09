//! Benchmarks for Kelly allocation and information estimators.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use information_theory_kelly::{
    entropy::EntropyEstimator, information_coefficient::InformationAnalysis, kelly::KellyCriterion,
};
use nalgebra::{DMatrix, DVector};

fn benchmark_multi_asset_kelly(c: &mut Criterion) {
    let mut group = c.benchmark_group("multi_asset_kelly");

    for n in [4, 16, 64] {
        let expected_returns = vec![0.05; n];
        let covariance = DMatrix::from_diagonal(&DVector::from_element(n, 0.04));
        let model = KellyCriterion::new(expected_returns, covariance).unwrap();

        group.bench_with_input(BenchmarkId::new("solve", n), &model, |b, model| {
            b.iter(|| model.multi_asset().unwrap())
        });
    }

    group.finish();
}

fn benchmark_information_metrics(c: &mut Criterion) {
    let forecasts: Vec<f64> = (0..10_000).map(|i| ((i as f64) / 13.0).sin()).collect();
    let returns: Vec<f64> = forecasts
        .iter()
        .enumerate()
        .map(|(i, value)| 0.3 * value + ((i as f64) / 7.0).cos() * 0.01)
        .collect();
    let analysis = InformationAnalysis::new(forecasts.clone(), returns.clone()).unwrap();
    let estimator = EntropyEstimator::new(32).unwrap();

    c.bench_function("pearson_ic_10k", |b| b.iter(|| analysis.ic().unwrap()));
    c.bench_function("rank_ic_10k", |b| b.iter(|| analysis.rank_ic().unwrap()));
    c.bench_function("mutual_information_10k", |b| {
        b.iter(|| estimator.mutual_information(&forecasts, &returns).unwrap())
    });
}

criterion_group!(
    benches,
    benchmark_multi_asset_kelly,
    benchmark_information_metrics
);
criterion_main!(benches);
