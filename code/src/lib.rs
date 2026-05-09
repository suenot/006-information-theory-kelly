//! # Information Theory and Kelly Criterion for Trading
//!
//! This crate contains compact, documented implementations of the core
//! quantitative tools from Chapter 6:
//!
//! - [`entropy`] - Shannon entropy, mutual information, and transfer entropy
//! - [`kelly`] - single-asset, binary, and multi-asset Kelly allocations
//! - [`information_coefficient`] - Pearson IC, Rank IC, IR, and IC decay
//! - [`trading_kelly`] - practical Kelly sizing with costs and risk constraints
//!
//! ## Example
//!
//! ```rust
//! use information_theory_kelly::kelly::KellyCriterion;
//!
//! let fraction = KellyCriterion::single_asset(0.08, 0.20).unwrap();
//! assert!((fraction - 2.0).abs() < 1e-12);
//! ```

pub mod entropy;
pub mod information_coefficient;
pub mod kelly;
pub mod trading_kelly;

pub use entropy::{EntropyEstimator, EstimationMethod};
pub use information_coefficient::InformationAnalysis;
pub use kelly::KellyCriterion;
pub use trading_kelly::{RiskConstraints, TradingKelly, TransactionCostModel};

/// Crate-level result type.
pub type Result<T> = std::result::Result<T, QuantError>;

/// Errors returned by numerical routines when input is malformed or the
/// requested optimization is not well-defined.
#[derive(Debug, Clone, PartialEq)]
pub enum QuantError {
    EmptyInput,
    InsufficientData(&'static str),
    LengthMismatch { left: usize, right: usize },
    NonFiniteInput(&'static str),
    InvalidParameter(&'static str),
    SingularCovariance,
}

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "input must not be empty"),
            Self::InsufficientData(msg) => write!(f, "insufficient data: {msg}"),
            Self::LengthMismatch { left, right } => {
                write!(f, "length mismatch: left={left}, right={right}")
            }
            Self::NonFiniteInput(name) => write!(f, "{name} contains NaN or infinite values"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::SingularCovariance => write!(f, "covariance matrix is singular"),
        }
    }
}

impl std::error::Error for QuantError {}

pub(crate) fn ensure_non_empty(data: &[f64]) -> Result<()> {
    if data.is_empty() {
        Err(QuantError::EmptyInput)
    } else {
        Ok(())
    }
}

pub(crate) fn ensure_same_len(left: &[f64], right: &[f64]) -> Result<()> {
    if left.len() == right.len() {
        Ok(())
    } else {
        Err(QuantError::LengthMismatch {
            left: left.len(),
            right: right.len(),
        })
    }
}

pub(crate) fn ensure_finite_slice(name: &'static str, data: &[f64]) -> Result<()> {
    if data.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(QuantError::NonFiniteInput(name))
    }
}

pub(crate) fn ensure_finite_value(name: &'static str, value: f64) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(QuantError::NonFiniteInput(name))
    }
}
