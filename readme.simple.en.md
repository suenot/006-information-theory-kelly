# Information Theory and Kelly Criterion: Explained Simply

## What Is This Chapter About?

Trading is not only about guessing whether price goes up or down. It is about asking two practical questions:

1. **Do I really know something useful?**
2. **If I know something useful, how much capital should I risk?**

Information theory answers the first question. Kelly sizing answers the second.

Imagine you hear a weather forecast that says "70% chance of rain." The forecast is useful only if it improves your decision compared with looking out the window or using yesterday's weather. A trading signal is similar. It must reduce uncertainty about future returns.

Now imagine the forecast is genuinely useful. Should you bring a small umbrella, a heavy raincoat, or cancel the trip? Kelly Criterion is the sizing rule that turns edge into position size.

---

## Entropy: How Surprised Are We?

Entropy measures uncertainty.

If a coin is fair, every flip is uncertain. Entropy is high. If a coin always lands heads, there is no surprise. Entropy is zero.

For markets:

- A calm market with repeated small moves has lower entropy.
- A jumpy market with many possible outcomes has higher entropy.
- A signal is valuable if it reduces the entropy of future returns.

Formula:

$$H(X) = -\sum_x p(x)\log_2 p(x)$$

Simple interpretation: entropy is the average number of yes/no questions needed to identify the outcome.

---

## Mutual Information: Does One Thing Tell Us About Another?

Correlation only sees straight-line relationships. Mutual information can see broader dependence.

Example:

- A thermometer reading tells you something about whether ice cream sales will be high.
- The relationship may be nonlinear: very cold days and very rainy days both reduce sales.
- Mutual information can still detect that the thermometer carries useful information.

For trading:

- `X` can be a feature: order-flow imbalance, volatility state, funding rate, news score.
- `Y` can be next-period return.
- `I(X;Y)` tells us how much uncertainty about `Y` is removed by observing `X`.

Formula:

$$I(X;Y) = \sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}$$

If `I(X;Y) = 0`, the feature does not help. If it is positive, the feature contains information.

---

## Transfer Entropy: Who Moves First?

Transfer entropy asks whether one series helps predict another after accounting for the second series' own past.

Analogy: two people are walking through a hallway. If person B turns right only after person A turns right, A may be leading B. But if both are following signs on the wall, A is not really leading. Transfer entropy tries to separate those cases.

For markets:

- Does BTC spot lead BTC perpetual futures?
- Does the S&P 500 lead Nasdaq futures?
- Does order-flow imbalance lead mid-price movement?

This is useful, but it is easy to fool yourself. Time alignment, exchange latency, and transaction costs matter.

---

## Kelly Criterion: How Big Should the Bet Be?

Kelly Criterion maximizes long-run growth of wealth when you can repeatedly make bets with an edge.

For a simple bet:

$$f^* = \frac{bp - q}{b}$$

where:

- `f*` is the fraction of capital to bet.
- `b` is net odds.
- `p` is win probability.
- `q = 1 - p`.

If you have no edge, Kelly says bet zero. If you have a small edge, bet small. If you have a large edge and low risk, bet more.

---

## Continuous Kelly: Trading Version

For one asset with expected excess return `mu` and volatility `sigma`:

$$f^* = \frac{\mu}{\sigma^2}$$

This formula says position size grows with expected return and shrinks with variance.

Analogy: driving speed.

- A straight empty road is like high expected return with low volatility.
- A winding road in rain is like high volatility.
- Even if the destination is attractive, you should slow down when the road is dangerous.

---

## Multi-Asset Kelly: A Portfolio Rule

For many assets:

$$w^* = \Sigma^{-1}\mu$$

where:

- `w*` is the vector of portfolio weights.
- `mu` is the expected excess return vector.
- `Sigma` is the covariance matrix.

The rule likes assets with high expected return and low covariance with the rest of the portfolio.

This connects directly to mean-variance optimization from Chapter 3. The difference is the objective: Kelly directly targets log wealth growth.

---

## Why Full Kelly Is Often Too Aggressive

Full Kelly assumes your estimates are right. In trading, estimates are noisy:

- Expected returns are unstable.
- Volatility changes.
- Correlations break.
- Costs increase under stress.
- Liquidity disappears when everyone wants to exit.

That is why practitioners often use:

- **Half-Kelly**: use 50% of the theoretical position.
- **Quarter-Kelly**: use 25%.
- **Constrained Kelly**: cap leverage, single-asset weights, drawdown, turnover.

Simple analogy: if a map says a bridge can hold exactly 10 tons, you do not drive a 10-ton truck over it at full speed. You leave a safety margin.

---

## Information Coefficient: Is the Forecast Good?

The Information Coefficient is the correlation between forecasts and realized returns:

$$IC = Corr(\hat r, r)$$

If a model predicts high returns for assets that later perform well, IC is positive. If the model is backward, IC is negative. If the model has no skill, IC is near zero.

Rank IC uses ranks instead of raw values. It asks: did the model order assets correctly?

This is often more robust because a few extreme returns can distort normal correlation.

---

## Information Ratio: Small Edge, Many Bets

The Fundamental Law of Active Management is:

$$IR = IC \sqrt{BR}$$

where `BR` is breadth, the number of independent bets.

Analogy: a basketball player who is only slightly better than average can still win many games if they take many good shots. But if all shots are basically the same shot, the number of truly independent opportunities is lower than it looks.

In trading, breadth is often overestimated because assets and signals are correlated.

---

## Transaction Costs: The Edge Has to Survive Reality

A signal can look profitable before costs and fail after:

- exchange fees
- bid/ask spread
- slippage
- market impact
- borrow costs
- funding costs

Kelly sizing must be reduced when trading is expensive.

If the theoretical optimal weight changes from 10% to 10.1%, it may not be worth trading. A no-trade band avoids paying costs for tiny improvements.

---

## What the Rust Code Implements

The `code/` crate implements:

- Shannon entropy
- mutual information
- transfer entropy
- single-asset Kelly
- binary Kelly
- multi-asset Kelly
- fractional Kelly
- Pearson IC
- Rank IC
- Information Ratio
- IC decay
- transaction-cost-aware Kelly allocation
- drawdown/ruin approximation

Run:

```bash
cd code
cargo test
cargo run
cargo run --example synthetic_strategy
```

---

## The Main Lesson

Information theory asks: **is there real edge?**

Kelly asks: **how much should I risk if the edge is real?**

Good trading needs both. A large position on weak information is dangerous. Strong information with poor sizing also wastes opportunity. The practical solution is to measure information, size conservatively, subtract costs, and validate out of sample.
