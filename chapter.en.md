# Chapter 6: Information Theory and Kelly Criterion

## Introduction

The earlier chapters built the technical foundation for modern algorithmic trading:
stochastic processes, market microstructure, portfolio optimization, machine
learning for time series, and low-latency implementation. This chapter connects
those ideas through one practical question:

**How much capital should a trader allocate to an edge, and how can the trader
know whether the edge contains real information?**

Information theory gives the language for measuring uncertainty, dependence,
and predictability. Kelly Criterion gives the sizing rule for turning a
measured advantage into a capital allocation. Together they form a disciplined
framework:

1. Define the uncertain market variable.
2. Measure how much a signal reduces uncertainty about that variable.
3. Estimate the return distribution implied by the signal.
4. Size positions to maximize long-run log wealth.
5. Reduce size for estimation error, drawdown limits, costs, and capacity.

The central warning is that information and sizing cannot be separated. A weak
signal with aggressive sizing is a fast path to ruin. A strong signal with poor
sizing wastes edge. A strong signal with realistic sizing, realistic costs, and
out-of-sample validation is a trading system.

---

## Notation

We use the following notation throughout the chapter:

| Symbol | Meaning |
|--------|---------|
| $X, Y$ | Random variables |
| $p(x)$ | Probability of state $x$ |
| $H(X)$ | Shannon entropy of $X$ |
| $I(X;Y)$ | Mutual information between $X$ and $Y$ |
| $T_{X \to Y}$ | Transfer entropy from $X$ to $Y$ |
| $r_t$ | Return at time $t$ |
| $\hat r_t$ | Forecast return |
| $\mu$ | Expected excess return |
| $\sigma$ | Volatility |
| $\Sigma$ | Covariance matrix |
| $w$ | Portfolio weights |
| $f^*$ | Kelly fraction |
| $IC$ | Information Coefficient |
| $IR$ | Information Ratio |
| $BR$ | Breadth, number of independent bets |

Unless otherwise stated, returns are excess returns over the funding or
risk-free rate. That matters because Kelly sizing should compensate capital for
risk, not merely for the time value of money.

---

## 6.1 Entropy and Information in Financial Markets

### 6.1.1 Shannon Entropy

Shannon entropy measures the uncertainty of a discrete random variable:

$$
H(X) = -\sum_x p(x)\log_2 p(x).
$$

Entropy is measured in bits when the logarithm base is 2. A fair coin has one
bit of entropy:

$$
H(\text{coin}) = -2 \cdot \frac{1}{2}\log_2\frac{1}{2} = 1.
$$

A deterministic variable has zero entropy. If a market state can only be "up"
with probability 1, observing the state teaches us nothing new.

In trading, entropy can be applied to:

- signs of returns: up, flat, down;
- discretized return bins;
- volatility regimes;
- order-book imbalance states;
- trade direction sequences;
- queue position outcomes;
- model prediction classes.

The key interpretation is:

**Higher entropy means more uncertainty before observing additional
information. Lower entropy means more predictability or concentration.**

Entropy alone does not imply profitability. A low-entropy market can be
predictable but already fully priced. A high-entropy market can still contain a
small exploitable pattern. Entropy tells us about uncertainty, not edge by
itself.

### Estimating Entropy from Returns

Continuous returns must be discretized or estimated with a continuous estimator.
The simplest approach is an equal-width histogram:

1. Choose `K` bins.
2. Count observations in each bin.
3. Estimate probabilities $\hat p_i = n_i / n$.
4. Compute:

$$
\hat H(X) = -\sum_{i=1}^K \hat p_i \log_2 \hat p_i.
$$

This plug-in estimator is easy to understand and deterministic, but it has
limitations:

- too few bins hide structure;
- too many bins create sparse counts;
- small samples bias entropy downward;
- outliers can stretch bin width and reduce resolution near the center.

More advanced estimators include adaptive histograms, kernel density estimates,
and k-nearest-neighbor estimators. The Rust implementation in this repository
uses the histogram estimator because it is transparent and appropriate for a
chapter baseline.

### Financial Example: Return Sign Entropy

Suppose daily returns have signs:

| State | Probability |
|-------|-------------|
| Up | 0.50 |
| Flat | 0.05 |
| Down | 0.45 |

The entropy is:

$$
H = -0.50\log_2(0.50) - 0.05\log_2(0.05) - 0.45\log_2(0.45).
$$

If a market becomes dominated by one direction, entropy falls. If the three
states become equally likely, entropy rises. But a trader still needs to know
whether the distribution is stable and whether costs allow monetization.

### 6.1.2 Mutual Information

Mutual information measures how much knowing one variable reduces uncertainty
about another:

$$
I(X;Y) = \sum_{x,y} p(x,y)\log\frac{p(x,y)}{p(x)p(y)}.
$$

Equivalent identities:

$$
I(X;Y) = H(X) - H(X|Y)
$$

and

$$
I(X;Y) = H(Y) - H(Y|X).
$$

If $X$ and $Y$ are independent, then $p(x,y)=p(x)p(y)$ and:

$$
I(X;Y)=0.
$$

Mutual information is always non-negative. Unlike correlation, it can detect
nonlinear dependence. This is useful in markets because signals are often
nonlinear:

- extreme order imbalance can predict mean reversion, while moderate imbalance
  has no effect;
- volatility can predict absolute return but not signed return;
- funding rate can matter only beyond a threshold;
- liquidity can matter asymmetrically during stress regimes.

### Mutual Information for Feature Selection

Let $X$ be a candidate feature and $Y$ be the future return class. A feature is
more promising when $I(X;Y)$ is high. A practical workflow:

1. Define the target, such as next 5-minute return sign.
2. Discretize the target into classes.
3. Discretize each candidate feature.
4. Estimate mutual information.
5. Remove features with near-zero information.
6. Penalize redundant features that carry the same information as existing
   features.
7. Validate out of sample.

Mutual information is not a license to overfit. With many candidate features,
some will show high in-sample information by chance. The estimate must be
tested across time splits, assets, venues, and regimes.

### Conditional Mutual Information

Often we need to know whether a feature adds information after accounting for
another feature. Conditional mutual information is:

$$
I(X;Y|Z) = H(Y|Z) - H(Y|X,Z).
$$

Example: order-book imbalance may appear informative, but perhaps it only
proxies for spread. Conditional mutual information asks whether imbalance still
helps after spread is known.

This connects directly to machine learning from Chapter 4: a good feature is
not merely correlated with the target; it contributes incremental predictive
information beyond the existing feature set.

### 6.1.3 Transfer Entropy

Transfer entropy measures directed predictive information. For source process
$X$ and target process $Y$:

$$
T_{X \to Y} =
\sum p(y_{t+1}, y_t, x_t)
\log \frac{p(y_{t+1}|y_t,x_t)}{p(y_{t+1}|y_t)}.
$$

It asks:

**Does the past of $X$ improve prediction of the future of $Y$ beyond the past
of $Y$ itself?**

This is important because financial time series are autocorrelated in volatility
and liquidity. A naive dependence measure can mistake shared autocorrelation for
lead-lag structure. Transfer entropy explicitly conditions on the target's own
past.

### Market Microstructure Uses

Transfer entropy is useful for questions such as:

- Does spot lead futures?
- Does a large exchange lead smaller venues?
- Does order-flow imbalance lead mid-price changes?
- Does options market activity lead underlying volatility?
- Does ETF activity lead constituent stocks near rebalance events?

The answer depends heavily on timestamp quality. A one-millisecond clock error
can manufacture or hide lead-lag structure in fast markets. This links directly
to the low-latency and infrastructure concerns from Chapter 5.

### Estimation Risks

Transfer entropy estimates are fragile:

- the joint state space grows quickly;
- sparse bins inflate noise;
- microstructure timestamps can be misaligned;
- common drivers can create apparent directionality;
- transaction costs can erase the edge even when directionality is real.

The correct use is exploratory and confirmatory, not magical. Transfer entropy
can identify candidate lead-lag relationships. Trading still requires execution,
capacity, and risk validation.

---

## 6.2 Kelly Criterion

### 6.2.1 Discrete Single-Bet Kelly

Consider a repeated bet:

- win probability $p$;
- loss probability $q=1-p$;
- net odds $b$ on a win;
- fraction of wealth bet $f$.

If the bet wins, wealth is multiplied by $1+bf$. If it loses, wealth is
multiplied by $1-f$. Kelly maximizes expected log wealth:

$$
G(f) = p\log(1+bf) + q\log(1-f).
$$

Differentiate:

$$
\frac{dG}{df} = \frac{pb}{1+bf} - \frac{q}{1-f}.
$$

Set the derivative to zero:

$$
\frac{pb}{1+bf} = \frac{q}{1-f}.
$$

Solving gives:

$$
f^* = \frac{bp-q}{b}.
$$

If $bp \le q$, the Kelly fraction is zero or negative. In a long-only betting
context, that means do not bet. In a trading context, a negative fraction can
mean short exposure if shorting is allowed and costs are included.

### Why Log Utility?

Log utility has three important properties:

1. It maximizes asymptotic wealth growth under repeated independent bets.
2. It penalizes large losses strongly because $\log(0)=-\infty$.
3. It naturally accounts for compounding.

Arithmetic expected return can prefer strategies that eventually ruin the
trader. Log growth does not, because a path that reaches zero wealth has
negative infinite utility.

### 6.2.2 Continuous Kelly for One Asset

Assume a risky asset has excess return:

$$
dS_t/S_t = \mu dt + \sigma dW_t.
$$

Allocate fraction $f$ of wealth to the risky asset. Wealth evolves as:

$$
dV_t/V_t = f\mu dt + f\sigma dW_t.
$$

By Ito's lemma:

$$
d\log V_t = \left(f\mu - \frac{1}{2}f^2\sigma^2\right)dt
 + f\sigma dW_t.
$$

The expected log-growth rate is:

$$
g(f) = f\mu - \frac{1}{2}f^2\sigma^2.
$$

Differentiate:

$$
g'(f)=\mu-f\sigma^2.
$$

Set to zero:

$$
f^*=\frac{\mu}{\sigma^2}.
$$

This is the continuous-time one-asset Kelly rule. It says that optimal leverage
is linear in expected excess return and inverse in variance.

### Interpretation

If $\mu=8\%$ and $\sigma=20\%$, then:

$$
f^* = \frac{0.08}{0.20^2}=2.
$$

Full Kelly suggests 2x capital. That is mathematically correct under the model
and often too aggressive in practice because $\mu$ is hard to estimate. A small
error in expected return can cause a large error in leverage.

### 6.2.3 Multi-Asset Kelly

For a vector of portfolio weights $w$, expected excess returns $\mu$, and
covariance matrix $\Sigma$, the approximate expected log-growth rate is:

$$
g(w) = w^\top\mu - \frac{1}{2}w^\top\Sigma w.
$$

The first-order condition is:

$$
\nabla g(w) = \mu - \Sigma w = 0.
$$

Therefore:

$$
w^* = \Sigma^{-1}\mu.
$$

This is identical in form to an unconstrained mean-variance optimizer with risk
aversion parameter 1. The interpretation differs: the objective is growth of
log wealth, not a one-period utility proxy.

### Connection to Chapter 3

Chapter 3 introduced covariance matrices, diversification, and efficient
frontiers. Multi-asset Kelly uses the same building blocks but removes an
arbitrary risk-aversion parameter. The risk appetite is implied by log utility.

However, practical Kelly almost always reintroduces constraints:

- leverage caps;
- long-only limits;
- per-asset maximum weights;
- sector or venue limits;
- turnover limits;
- drawdown limits;
- liquidity and borrow constraints.

The theoretical solution is a starting point, not the final order list.

### 6.2.4 Fractional Kelly and Robustness

Full Kelly maximizes long-run growth if the model is correct. Trading models are
not correct. Expected returns are noisy, covariance changes, and costs are
state-dependent. Fractional Kelly scales the theoretical allocation:

$$
w_{\alpha} = \alpha w^*, \quad 0 \le \alpha \le 1.
$$

Common choices:

- $\alpha=1/2$ for Half-Kelly;
- $\alpha=1/4$ for Quarter-Kelly;
- dynamic $\alpha$ based on regime confidence.

Fractional Kelly sacrifices some theoretical growth to reduce drawdowns and
model-error sensitivity. This is often a good trade. Expected growth is fairly
flat near the optimum, while drawdown risk can rise sharply when overbetting.

### Estimation Error

Suppose the true expected return is $\mu$, but the estimate is $\hat\mu=\mu+e$.
The estimated Kelly fraction is:

$$
\hat f = \frac{\mu+e}{\sigma^2}.
$$

The error in fraction is:

$$
\hat f - f^* = \frac{e}{\sigma^2}.
$$

For low-volatility assets, even a small expected-return error can create a large
position error. This is one reason low-volatility statistical arbitrage can be
dangerous when alpha estimates are biased.

### Robust Kelly

A conservative single-asset robust version can use:

$$
f_{\text{robust}} = \frac{\hat\mu - \delta_\mu}{(\hat\sigma m_\sigma)^2},
$$

where $\delta_\mu$ is a return-estimation safety margin and $m_\sigma \ge 1$
inflates volatility. The implementation includes this form for single-asset
sizing.

---

## 6.3 Information Coefficients

### 6.3.1 Information Coefficient

The Information Coefficient is:

$$
IC = Corr(\hat r, r),
$$

where $\hat r$ is the forecast and $r$ is the realized return.

For a cross-sectional strategy, each date has forecasts for many assets and
realized returns for those assets. The daily IC is the cross-sectional
correlation. Analysts then study:

- mean IC;
- IC volatility;
- IC t-statistic;
- IC hit rate;
- IC decay over horizons;
- IC by regime, sector, venue, and liquidity bucket.

An IC of 0.03 can be valuable if breadth is high, costs are low, and capacity is
sufficient. An IC of 0.20 can be useless if it occurs in a tiny sample or cannot
be traded.

### Pearson IC

Pearson correlation is:

$$
\rho_{X,Y} =
\frac{\sum_i (x_i-\bar x)(y_i-\bar y)}
{\sqrt{\sum_i (x_i-\bar x)^2}\sqrt{\sum_i (y_i-\bar y)^2}}.
$$

It captures linear association. It is easy to interpret but sensitive to
outliers.

### 6.3.2 Rank IC

Rank IC is Spearman correlation:

$$
RankIC = Corr(rank(\hat r), rank(r)).
$$

Rank IC asks whether the model orders assets correctly. It is often more useful
for portfolio construction than raw Pearson IC because many strategies only
need to know which assets should be overweighted or underweighted.

Rank IC is also more robust to nonlinear monotonic transformations. If a model's
score is squared, scaled, or passed through a monotonic function, ranks may be
unchanged even though raw correlation changes.

### 6.3.3 Information Ratio and Breadth

The Fundamental Law of Active Management states:

$$
IR = IC \sqrt{BR}.
$$

This is a simplified but powerful idea: skill times the square root of
independent opportunities determines risk-adjusted performance.

The hard part is estimating breadth. Counting trades is not enough. Breadth
should count independent bets. If a strategy trades 500 highly correlated
altcoins based on the same BTC signal, breadth is much lower than 500.

Practical breadth adjustments:

- reduce breadth by average pairwise correlation;
- cluster assets and count clusters;
- estimate effective rank of the covariance matrix;
- measure turnover of independent signals, not raw orders;
- separate horizons when signals overlap.

### IC Decay

IC decay measures how forecast skill changes with horizon:

$$
IC(k)=Corr(\hat r_t, r_{t+k}).
$$

A fast-decaying signal may require low-latency execution and high turnover. A
slow-decaying signal can tolerate slower execution but may be more crowded.

IC decay connects Chapters 4 and 5: model skill and system latency must be
matched. A signal that decays in 50 milliseconds cannot be monetized by a system
with 500 milliseconds of end-to-end latency.

---

## 6.4 Practical Trading Applications

### 6.4.1 Optimal Sizing with Transaction Costs

The theoretical Kelly objective becomes:

$$
w^* = \arg\max_w
\left[
E\log(1+w^\top r) - \lambda TC(w, w_0)
\right],
$$

where $w_0$ is the current portfolio and $TC$ is the cost of moving from $w_0$
to $w$.

Costs include:

- commissions;
- exchange fees;
- bid/ask spread;
- slippage;
- market impact;
- borrow;
- funding;
- taxes where relevant.

The simplest cost model is linear in turnover:

$$
TC_{\text{linear}} = c \sum_i |w_i-w_{0,i}|.
$$

A market-impact term is often convex:

$$
TC_{\text{impact}} = \eta \sum_i (w_i-w_{0,i})^2.
$$

Convex costs create no-trade regions. If the improvement in expected log-growth
is smaller than the cost of rebalancing, the correct action is to do nothing.

### Rebalancing Frequency

Frequent rebalancing keeps weights close to theoretical Kelly but pays more
cost. Infrequent rebalancing saves costs but lets weights drift. The optimal
frequency depends on:

- signal half-life;
- volatility;
- transaction costs;
- tax or borrow effects;
- risk limits;
- operational latency.

A common production design uses bands: rebalance only when the target weight is
far enough from the current weight to justify the cost.

### 6.4.2 Kelly in Market Making

Market making earns spread but carries inventory risk. The Avellaneda-Stoikov
framework adjusts bid and ask quotes based on inventory and volatility. Kelly
adds a growth-optimal view of how much inventory risk is acceptable given an
edge.

Suppose order flow indicates short-term upward pressure. A market maker may:

- skew quotes upward;
- quote more aggressively on the bid;
- quote less aggressively on the ask;
- tolerate positive inventory up to a Kelly-informed cap.

The important constraint is that market-making edge is small and costs are
continuous. Full Kelly on noisy order-flow estimates is rarely appropriate.
Fractional and constrained Kelly is the practical version.

### 6.4.3 Drawdown Constraints

Kelly maximizes asymptotic growth, not investor comfort. Full Kelly can produce
severe drawdowns. Drawdown-aware sizing can use:

- fixed fractional Kelly;
- volatility targeting;
- max gross and net leverage;
- probability-of-ruin constraints;
- CVaR constraints;
- stress-test scenarios;
- regime confidence multipliers.

An approximate diffusion formula for probability of hitting a lower wealth
barrier can be used as a sanity check. It is not a substitute for pathwise
simulation, but it makes the trade-off visible.

### Dynamic Kelly

A dynamic Kelly system changes sizing as estimates change:

1. Estimate expected returns and covariance on a rolling window.
2. Estimate signal quality using out-of-sample IC.
3. Apply shrinkage to expected returns.
4. Compute unconstrained Kelly.
5. Apply fractional scaling.
6. Apply costs and constraints.
7. Simulate execution and portfolio paths.
8. Monitor realized IC, turnover, slippage, and drawdown.

This is the realistic workflow. The formula is simple; the production system is
not.

---

## 6.5 Backtesting and Validation

### What Must Be Validated

A Kelly strategy should not be validated only by final PnL. It needs separate
diagnostics:

- signal entropy and stability;
- mutual information with target;
- IC and Rank IC;
- IC decay;
- return distribution conditional on signal strength;
- turnover and costs;
- capacity;
- drawdowns;
- regime sensitivity;
- parameter stability.

### Walk-Forward Evaluation

Walk-forward validation:

1. Fit estimators on an in-sample window.
2. Compute target weights.
3. Trade the next out-of-sample window.
4. Roll the window forward.
5. Aggregate performance and diagnostics.

This prevents using future information in sizing. It also reveals whether Kelly
weights are stable or dominated by noisy changes in expected return.

### Comparing Sizing Rules

A useful backtest compares:

- equal weight;
- volatility targeting;
- risk parity;
- mean-variance optimization;
- full Kelly;
- half Kelly;
- constrained Kelly;
- cost-aware constrained Kelly.

Full Kelly should not automatically be expected to win in finite samples.
Because expected return estimates are noisy, a constrained fractional version
often produces better realized risk-adjusted performance.

### Synthetic Example

The repository includes a Rust example:

```bash
cd code
cargo run --example synthetic_strategy
```

It creates a synthetic forecast/return relationship, measures IC and Rank IC,
and computes constrained Kelly weights. Synthetic data is not proof of
profitability, but it is valuable for verifying that the implementation behaves
as expected.

---

## Rust Implementation

The `code/` crate contains:

```text
code/
├── Cargo.toml
├── benches/
│   └── kelly_benchmark.rs
├── examples/
│   └── synthetic_strategy.rs
└── src/
    ├── lib.rs
    ├── main.rs
    ├── entropy.rs
    ├── kelly.rs
    ├── information_coefficient.rs
    └── trading_kelly.rs
```

### Entropy Module

`EntropyEstimator` implements:

- `shannon_entropy`;
- `shannon_entropy_discrete`;
- `mutual_information`;
- `transfer_entropy`.

The estimator uses equal-width bins and reports bits by default.

### Kelly Module

`KellyCriterion` implements:

- single-asset continuous Kelly;
- binary discrete Kelly;
- multi-asset Kelly;
- fractional Kelly with gross leverage cap;
- expected log-growth;
- robust single-asset Kelly.

### Information Coefficient Module

`InformationAnalysis` implements:

- Pearson IC;
- Rank IC;
- Information Ratio;
- IC decay.

### Trading Kelly Module

`TradingKelly` combines:

- a Kelly model;
- transaction costs;
- current weights;
- box constraints;
- gross and net leverage constraints;
- approximate probability of ruin;
- expected time to target return.

### Running Tests

```bash
cd code
cargo test
```

The unit tests cover the main mathematical contracts: entropy of a fair binary
variable, mutual information under perfect dependence, transfer entropy when a
source leads a target, Kelly formulas, growth-rate comparisons, IC/Rank IC, IR,
IC decay, transaction costs, and constrained optimization.

---

## Practical Checklist

Before deploying a Kelly-based strategy:

1. Verify that the signal has out-of-sample IC.
2. Check Rank IC as well as Pearson IC.
3. Estimate IC decay and match it to execution latency.
4. Measure mutual information, but correct for overfitting.
5. Shrink expected returns aggressively.
6. Use fractional Kelly.
7. Include all costs.
8. Cap gross and net leverage.
9. Cap single-name exposure.
10. Run stress tests and pathwise drawdown simulations.
11. Validate walk-forward.
12. Monitor live IC and slippage.

Kelly is a sizing engine, not an alpha generator. It magnifies whatever edge
estimate it receives. If the edge estimate is wrong, Kelly will faithfully
magnify the error.

---

## Exercises

1. Estimate entropy of daily return signs for an asset and compare it across
   calm and volatile periods.
2. Compute mutual information between a volatility feature and next-day absolute
   return.
3. Compare Pearson IC and Rank IC for a signal with outliers.
4. Implement a no-trade band and measure turnover reduction.
5. Compare full Kelly, half Kelly, and volatility targeting on synthetic data.
6. Estimate IC decay at 1, 5, 15, and 60 minute horizons.
7. Add covariance shrinkage to the multi-asset Kelly implementation.
8. Replace equal-width bins with quantile bins for entropy estimation.

---

## Summary

Information theory measures whether a signal reduces uncertainty. Kelly
Criterion turns an estimated edge into a growth-optimal allocation. Information
Coefficient connects forecasts to realized returns. Transaction costs,
constraints, and estimation error convert the clean theory into a usable
trading process.

The practical answer is rarely "use full Kelly." The practical answer is:

**measure information carefully, estimate edge conservatively, size
fractionally, subtract costs, constrain risk, and validate out of sample.**

That is the bridge from elegant mathematics to a trading system that can
survive contact with real markets.
