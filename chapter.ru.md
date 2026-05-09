# Глава 6: Теория информации и Kelly Criterion

## Введение

Предыдущие главы построили фундамент для алгоритмического трейдинга:
стохастические процессы, микроструктура рынка, портфельная оптимизация,
машинное обучение для временных рядов и low-latency реализация. Эта глава
соединяет эти темы через один практический вопрос:

**Какую долю капитала нужно выделить под преимущество, и как понять, что это
преимущество действительно содержит информацию?**

Теория информации даёт язык для измерения неопределённости, зависимости и
предсказуемости. Kelly Criterion даёт правило sizing: как превратить измеренное
преимущество в размер позиции. Вместе они образуют дисциплинированный процесс:

1. Определить рыночную случайную величину.
2. Измерить, насколько сигнал уменьшает неопределённость этой величины.
3. Оценить распределение доходности, связанное с сигналом.
4. Выбрать позиции, максимизирующие долгосрочный рост log wealth.
5. Уменьшить размер с учётом ошибки оценки, drawdown limits, costs и capacity.

Главное предупреждение: информацию и sizing нельзя разделять. Слабый сигнал с
агрессивным размером позиции быстро приводит к потерям. Сильный сигнал с плохим
sizing теряет потенциал. Сильный сигнал с реалистичным sizing, costs и
out-of-sample проверкой становится торговой системой.

---

## Обозначения

| Символ | Значение |
|--------|----------|
| $X, Y$ | Случайные величины |
| $p(x)$ | Вероятность состояния $x$ |
| $H(X)$ | Энтропия Шеннона |
| $I(X;Y)$ | Взаимная информация |
| $T_{X \to Y}$ | Transfer entropy от $X$ к $Y$ |
| $r_t$ | Доходность в момент $t$ |
| $\hat r_t$ | Прогноз доходности |
| $\mu$ | Ожидаемая excess return |
| $\sigma$ | Волатильность |
| $\Sigma$ | Ковариационная матрица |
| $w$ | Веса портфеля |
| $f^*$ | Kelly fraction |
| $IC$ | Information Coefficient |
| $IR$ | Information Ratio |
| $BR$ | Breadth, число независимых ставок |

Если не указано иное, returns считаются excess returns сверх funding или
risk-free rate. Это важно: Kelly должен вознаграждать риск, а не просто
компенсировать стоимость денег во времени.

---

## 6.1 Энтропия и информация на финансовых рынках

### 6.1.1 Энтропия Шеннона

Энтропия Шеннона измеряет неопределённость дискретной случайной величины:

$$
H(X) = -\sum_x p(x)\log_2 p(x).
$$

При логарифме по основанию 2 энтропия измеряется в битах. Честная монета имеет
один бит энтропии:

$$
H(\text{coin}) = -2 \cdot \frac{1}{2}\log_2\frac{1}{2} = 1.
$$

Детерминированная величина имеет нулевую энтропию. Если состояние рынка всегда
"up" с вероятностью 1, наблюдение состояния не даёт новой информации.

В трейдинге энтропию можно применять к:

- знакам returns: up, flat, down;
- дискретизированным return bins;
- volatility regimes;
- состояниям order-book imbalance;
- последовательностям trade direction;
- outcomes queue position;
- классам model predictions.

Ключевая интерпретация:

**Чем выше энтропия, тем выше неопределённость до получения дополнительной
информации. Чем ниже энтропия, тем выше концентрация или предсказуемость.**

Энтропия сама по себе не означает прибыльность. Низкоэнтропийный рынок может
быть предсказуемым, но уже fully priced. Высокоэнтропийный рынок может содержать
маленький exploitable pattern. Энтропия говорит об uncertainty, а не о trading
edge сама по себе.

### Оценка энтропии по returns

Непрерывные returns нужно дискретизировать или оценивать непрерывным
оценивателем. Самый простой подход - equal-width histogram:

1. Выбрать `K` bins.
2. Посчитать наблюдения в каждом bin.
3. Оценить вероятности $\hat p_i = n_i / n$.
4. Посчитать:

$$
\hat H(X) = -\sum_{i=1}^K \hat p_i \log_2 \hat p_i.
$$

Plug-in estimator прост и прозрачен, но имеет ограничения:

- слишком мало bins скрывает структуру;
- слишком много bins создаёт sparse counts;
- маленькие samples дают bias;
- outliers растягивают ширину bins и ухудшают разрешение около центра.

Более сложные методы: adaptive histograms, kernel density estimation и
k-nearest-neighbor estimators. Rust implementation в этом репозитории использует
histogram estimator как понятный baseline для главы.

### Рыночный пример: энтропия знака доходности

Пусть signs daily returns имеют вероятности:

| Состояние | Вероятность |
|-----------|-------------|
| Up | 0.50 |
| Flat | 0.05 |
| Down | 0.45 |

Тогда:

$$
H = -0.50\log_2(0.50) - 0.05\log_2(0.05) - 0.45\log_2(0.45).
$$

Если рынок становится доминирован одним направлением, энтропия падает. Если три
состояния становятся равновероятными, энтропия растёт. Но трейдеру всё равно
нужно проверить стабильность распределения и costs.

### 6.1.2 Взаимная информация

Взаимная информация измеряет, насколько знание одной величины уменьшает
неопределённость другой:

$$
I(X;Y) = \sum_{x,y} p(x,y)\log\frac{p(x,y)}{p(x)p(y)}.
$$

Эквивалентные формы:

$$
I(X;Y) = H(X) - H(X|Y),
$$

и:

$$
I(X;Y) = H(Y) - H(Y|X).
$$

Если $X$ и $Y$ независимы, то $p(x,y)=p(x)p(y)$ и:

$$
I(X;Y)=0.
$$

Взаимная информация всегда неотрицательна. В отличие от correlation, она может
обнаруживать нелинейную зависимость. Это важно в рынках, потому что сигналы
часто нелинейны:

- экстремальный order imbalance может предсказывать mean reversion, а умеренный
  imbalance не иметь эффекта;
- volatility может предсказывать absolute return, но не signed return;
- funding rate может иметь значение только после threshold;
- liquidity может работать асимметрично в стрессовых regimes.

### Mutual information для feature selection

Пусть $X$ - candidate feature, а $Y$ - future return class. Feature тем
интереснее, чем выше $I(X;Y)$. Практический workflow:

1. Определить target, например sign next 5-minute return.
2. Дискретизировать target.
3. Дискретизировать каждую candidate feature.
4. Оценить mutual information.
5. Удалить features с near-zero information.
6. Penalize redundant features, несущие ту же информацию.
7. Проверить out of sample.

Mutual information не защищает от overfitting. При большом числе candidate
features часть из них покажет высокий in-sample score случайно. Оценку нужно
проверять по time splits, assets, venues и regimes.

### Conditional mutual information

Иногда нужно понять, добавляет ли feature информацию после учёта другой
feature. Conditional mutual information:

$$
I(X;Y|Z) = H(Y|Z) - H(Y|X,Z).
$$

Пример: order-book imbalance может выглядеть информативным, но на самом деле
быть proxy для spread. Conditional mutual information спрашивает, помогает ли
imbalance после того, как spread уже известен.

Это напрямую связано с ML из Главы 4: хорошая feature не просто коррелирует с
target, а добавляет incremental predictive information.

### 6.1.3 Transfer entropy

Transfer entropy измеряет направленную предиктивную информацию. Для source
process $X$ и target process $Y$:

$$
T_{X \to Y} =
\sum p(y_{t+1}, y_t, x_t)
\log \frac{p(y_{t+1}|y_t,x_t)}{p(y_{t+1}|y_t)}.
$$

Вопрос:

**Улучшает ли прошлое $X$ прогноз будущего $Y$ сверх прошлого самого $Y$?**

Это важно, потому что financial time series имеют autocorrelation в volatility
и liquidity. Наивная dependence measure может перепутать shared autocorrelation
с lead-lag structure. Transfer entropy condition on target's own past.

### Использование в микроструктуре

Transfer entropy полезна для вопросов:

- ведёт ли spot рынок futures;
- ведёт ли крупная биржа меньшие venues;
- ведёт ли order-flow imbalance mid-price changes;
- ведёт ли options activity underlying volatility;
- ведёт ли ETF activity constituent stocks около rebalance events.

Ответ сильно зависит от качества timestamps. Ошибка clock в одну миллисекунду
может создать или скрыть lead-lag structure в быстрых рынках. Это напрямую
связано с low-latency инфраструктурой из Главы 5.

### Риски оценки

Transfer entropy хрупка:

- joint state space быстро растёт;
- sparse bins увеличивают noise;
- timestamps могут быть misaligned;
- common drivers создают apparent directionality;
- transaction costs могут уничтожить edge.

Правильное использование: exploration и confirmation, а не магия. Transfer
entropy помогает найти candidate lead-lag relationships. Trading всё равно
требует execution, capacity и risk validation.

---

## 6.2 Kelly Criterion

### 6.2.1 Дискретный Kelly для одной ставки

Рассмотрим повторяющуюся ставку:

- вероятность выигрыша $p$;
- вероятность проигрыша $q=1-p$;
- net odds $b$;
- доля wealth в ставке $f$.

При выигрыше wealth умножается на $1+bf$. При проигрыше - на $1-f$. Kelly
максимизирует expected log wealth:

$$
G(f) = p\log(1+bf) + q\log(1-f).
$$

Производная:

$$
\frac{dG}{df} = \frac{pb}{1+bf} - \frac{q}{1-f}.
$$

Приравниваем к нулю:

$$
\frac{pb}{1+bf} = \frac{q}{1-f}.
$$

Решение:

$$
f^* = \frac{bp-q}{b}.
$$

Если $bp \le q$, Kelly fraction нулевая или отрицательная. В long-only betting
это означает не ставить. В трейдинге отрицательная доля может означать short
exposure, если shorting разрешён и costs учтены.

### Почему log utility?

Log utility имеет три свойства:

1. Максимизирует asymptotic wealth growth при повторяющихся независимых ставках.
2. Сильно штрафует большие потери, потому что $\log(0)=-\infty$.
3. Естественно учитывает compounding.

Arithmetic expected return может предпочесть стратегии, которые в конце концов
разоряют трейдера. Log growth этого не делает, потому что путь к zero wealth
имеет negative infinite utility.

### 6.2.2 Непрерывный Kelly для одного актива

Пусть risky asset имеет excess return:

$$
dS_t/S_t = \mu dt + \sigma dW_t.
$$

Выделяем долю $f$ wealth в risky asset. Тогда:

$$
dV_t/V_t = f\mu dt + f\sigma dW_t.
$$

По Ito's lemma:

$$
d\log V_t = \left(f\mu - \frac{1}{2}f^2\sigma^2\right)dt
 + f\sigma dW_t.
$$

Expected log-growth rate:

$$
g(f) = f\mu - \frac{1}{2}f^2\sigma^2.
$$

Производная:

$$
g'(f)=\mu-f\sigma^2.
$$

Отсюда:

$$
f^*=\frac{\mu}{\sigma^2}.
$$

Это continuous-time one-asset Kelly rule. Оптимальное leverage линейно растёт с
expected excess return и обратно пропорционально variance.

### Интерпретация

Если $\mu=8\%$ и $\sigma=20\%$, то:

$$
f^* = \frac{0.08}{0.20^2}=2.
$$

Full Kelly предлагает 2x capital. Математически это верно внутри модели, но в
практике часто слишком агрессивно, потому что $\mu$ трудно оценить. Маленькая
ошибка в expected return даёт большую ошибку в leverage.

### 6.2.3 Multi-Asset Kelly

Для weights $w$, expected excess returns $\mu$ и covariance matrix $\Sigma$:

$$
g(w) = w^\top\mu - \frac{1}{2}w^\top\Sigma w.
$$

First-order condition:

$$
\nabla g(w) = \mu - \Sigma w = 0.
$$

Поэтому:

$$
w^* = \Sigma^{-1}\mu.
$$

Форма совпадает с unconstrained mean-variance optimizer при risk aversion equal
to 1. Отличается интерпретация: цель - рост log wealth.

### Связь с Главой 3

Глава 3 вводила covariance matrices, diversification и efficient frontiers.
Multi-asset Kelly использует те же building blocks, но не требует произвольного
risk-aversion parameter. Risk appetite задаётся log utility.

На практике constraints почти всегда возвращаются:

- leverage caps;
- long-only limits;
- per-asset maximum weights;
- sector или venue limits;
- turnover limits;
- drawdown limits;
- liquidity и borrow constraints.

Теоретическое решение - стартовая точка, а не финальный order list.

### 6.2.4 Fractional Kelly и robustness

Full Kelly максимизирует long-run growth, если модель верна. Trading models не
бывают полностью верными. Expected returns шумны, covariance меняется, costs
зависят от состояния рынка. Fractional Kelly масштабирует allocation:

$$
w_{\alpha} = \alpha w^*, \quad 0 \le \alpha \le 1.
$$

Типичные варианты:

- $\alpha=1/2$ для Half-Kelly;
- $\alpha=1/4$ для Quarter-Kelly;
- dynamic $\alpha$ на основе regime confidence.

Fractional Kelly жертвует частью theoretical growth ради меньших drawdowns и
меньшей чувствительности к model error. Это часто хороший trade-off: expected
growth около optimum достаточно плоский, а drawdown risk быстро растёт при
overbetting.

### Ошибка оценки

Пусть истинная expected return равна $\mu$, а оценка $\hat\mu=\mu+e$. Тогда:

$$
\hat f = \frac{\mu+e}{\sigma^2}.
$$

Ошибка fraction:

$$
\hat f - f^* = \frac{e}{\sigma^2}.
$$

Для low-volatility assets даже маленькая ошибка expected return создаёт большую
ошибку position size. Поэтому low-vol statistical arbitrage опасен при biased
alpha estimates.

### Robust Kelly

Консервативная one-asset версия:

$$
f_{\text{robust}} = \frac{\hat\mu - \delta_\mu}{(\hat\sigma m_\sigma)^2},
$$

где $\delta_\mu$ - safety margin по expected return, а $m_\sigma \ge 1$ -
volatility multiplier. Реализация содержит такой вариант для single-asset
sizing.

---

## 6.3 Информационные коэффициенты

### 6.3.1 Information Coefficient

Information Coefficient:

$$
IC = Corr(\hat r, r),
$$

где $\hat r$ - forecast, а $r$ - realized return.

Для cross-sectional strategy на каждую дату есть forecasts для многих assets и
realized returns. Daily IC - cross-sectional correlation. Затем анализируют:

- mean IC;
- IC volatility;
- IC t-statistic;
- IC hit rate;
- IC decay по horizons;
- IC по regimes, sectors, venues и liquidity buckets.

IC = 0.03 может быть ценным при высокой breadth, низких costs и достаточной
capacity. IC = 0.20 может быть бесполезным, если sample маленький или сигнал
нельзя исполнить.

### Pearson IC

Pearson correlation:

$$
\rho_{X,Y} =
\frac{\sum_i (x_i-\bar x)(y_i-\bar y)}
{\sqrt{\sum_i (x_i-\bar x)^2}\sqrt{\sum_i (y_i-\bar y)^2}}.
$$

Она измеряет linear association. Её легко интерпретировать, но она чувствительна
к outliers.

### 6.3.2 Rank IC

Rank IC - это Spearman correlation:

$$
RankIC = Corr(rank(\hat r), rank(r)).
$$

Rank IC спрашивает, правильно ли модель упорядочила assets. Для portfolio
construction это часто важнее raw Pearson IC, потому что стратегии нужно знать,
какие assets overweight/underweight.

Rank IC более robust к monotonic transformations. Если score модели масштабирован
или прошёл через monotonic function, ranks могут остаться теми же.

### 6.3.3 Information Ratio и Breadth

Fundamental Law of Active Management:

$$
IR = IC \sqrt{BR}.
$$

Идея простая: skill умножается на квадратный корень числа независимых
opportunities.

Сложность - оценить breadth. Количество trades недостаточно. Breadth должен
считать independent bets. Если стратегия торгует 500 correlated altcoins по
одному BTC signal, breadth намного меньше 500.

Практические поправки:

- снижать breadth по average pairwise correlation;
- cluster assets and count clusters;
- оценивать effective rank covariance matrix;
- считать turnover independent signals, а не raw orders;
- разделять horizons, когда signals overlap.

### IC Decay

IC decay:

$$
IC(k)=Corr(\hat r_t, r_{t+k}).
$$

Быстро затухающий signal требует low-latency execution и high turnover.
Медленный signal терпит более медленное execution, но может быть crowded.

IC decay связывает Главы 4 и 5: model skill и system latency должны совпадать.
Signal, который исчезает за 50 milliseconds, нельзя монетизировать системой с
500 milliseconds end-to-end latency.

---

## 6.4 Практическое применение в трейдинге

### 6.4.1 Optimal sizing с transaction costs

Теоретическая Kelly objective становится:

$$
w^* = \arg\max_w
\left[
E\log(1+w^\top r) - \lambda TC(w, w_0)
\right],
$$

где $w_0$ - current portfolio, а $TC$ - cost перехода от $w_0$ к $w$.

Costs:

- commissions;
- exchange fees;
- bid/ask spread;
- slippage;
- market impact;
- borrow;
- funding;
- taxes where relevant.

Простая модель linear turnover:

$$
TC_{\text{linear}} = c \sum_i |w_i-w_{0,i}|.
$$

Market-impact term часто convex:

$$
TC_{\text{impact}} = \eta \sum_i (w_i-w_{0,i})^2.
$$

Convex costs создают no-trade regions. Если improvement in expected log-growth
меньше cost of rebalancing, правильное действие - не торговать.

### Rebalancing frequency

Частый rebalancing держит weights около theoretical Kelly, но платит больше
costs. Редкий rebalancing экономит costs, но weights drift. Оптимальная частота
зависит от:

- signal half-life;
- volatility;
- transaction costs;
- tax или borrow effects;
- risk limits;
- operational latency.

Production design часто использует bands: rebalance только когда target weight
достаточно далеко от current weight.

### 6.4.2 Kelly в market making

Market making получает spread, но несёт inventory risk. Avellaneda-Stoikov
adjusts bid and ask quotes based on inventory and volatility. Kelly добавляет
growth-optimal взгляд на допустимый inventory risk.

Если order flow показывает short-term upward pressure, market maker может:

- skew quotes upward;
- агрессивнее quote bid;
- менее агрессивно quote ask;
- терпеть positive inventory до Kelly-informed cap.

Важно: market-making edge маленький, а costs постоянны. Full Kelly на шумном
order-flow estimate почти никогда не подходит. Практичная версия - fractional
and constrained Kelly.

### 6.4.3 Drawdown constraints

Kelly максимизирует asymptotic growth, а не комфорт инвестора. Full Kelly может
создавать глубокие drawdowns. Drawdown-aware sizing использует:

- fixed fractional Kelly;
- volatility targeting;
- max gross and net leverage;
- probability-of-ruin constraints;
- CVaR constraints;
- stress-test scenarios;
- regime confidence multipliers.

Approximate diffusion formula для probability of hitting lower wealth barrier
можно использовать как sanity check. Это не заменяет pathwise simulation, но
делает trade-off видимым.

### Dynamic Kelly

Dynamic Kelly меняет sizing по мере изменения estimates:

1. Оценить expected returns and covariance на rolling window.
2. Оценить signal quality через out-of-sample IC.
3. Применить shrinkage к expected returns.
4. Посчитать unconstrained Kelly.
5. Применить fractional scaling.
6. Применить costs and constraints.
7. Симулировать execution and portfolio paths.
8. Мониторить realized IC, turnover, slippage and drawdown.

Формула простая; production system - нет.

---

## 6.5 Backtesting и validation

### Что проверять

Kelly strategy нельзя валидировать только по final PnL. Нужны отдельные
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

### Walk-forward evaluation

Walk-forward validation:

1. Fit estimators on in-sample window.
2. Compute target weights.
3. Trade next out-of-sample window.
4. Roll window forward.
5. Aggregate performance and diagnostics.

Это предотвращает использование future information в sizing. Также видно,
стабильны ли Kelly weights или dominated by noisy expected return changes.

### Сравнение sizing rules

Полезный backtest сравнивает:

- equal weight;
- volatility targeting;
- risk parity;
- mean-variance optimization;
- full Kelly;
- half Kelly;
- constrained Kelly;
- cost-aware constrained Kelly.

Full Kelly не обязан выигрывать в finite samples. Из-за noisy expected return
estimates constrained fractional version часто даёт лучший realized
risk-adjusted performance.

### Synthetic example

В репозитории есть Rust example:

```bash
cd code
cargo run --example synthetic_strategy
```

Он создаёт synthetic forecast/return relationship, измеряет IC и Rank IC, а
затем считает constrained Kelly weights. Synthetic data не доказывает
profitability, но проверяет корректность implementation.

---

## Rust implementation

Структура:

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

### Entropy module

`EntropyEstimator` реализует:

- `shannon_entropy`;
- `shannon_entropy_discrete`;
- `mutual_information`;
- `transfer_entropy`.

Estimator использует equal-width bins и по умолчанию возвращает bits.

### Kelly module

`KellyCriterion` реализует:

- single-asset continuous Kelly;
- binary discrete Kelly;
- multi-asset Kelly;
- fractional Kelly with gross leverage cap;
- expected log-growth;
- robust single-asset Kelly.

### Information coefficient module

`InformationAnalysis` реализует:

- Pearson IC;
- Rank IC;
- Information Ratio;
- IC decay.

### Trading Kelly module

`TradingKelly` объединяет:

- Kelly model;
- transaction costs;
- current weights;
- box constraints;
- gross and net leverage constraints;
- approximate probability of ruin;
- expected time to target return.

### Tests

Запуск:

```bash
cd code
cargo test
```

Unit tests покрывают основные математические contracts: entropy fair binary
variable, mutual information under perfect dependence, transfer entropy when
source leads target, Kelly formulas, growth-rate comparison, IC/Rank IC, IR, IC
decay, transaction costs and constrained optimization.

---

## Практический checklist

Перед deploy Kelly-based strategy:

1. Проверить out-of-sample IC.
2. Проверить Rank IC alongside Pearson IC.
3. Оценить IC decay и сопоставить с execution latency.
4. Измерить mutual information, но контролировать overfitting.
5. Агрессивно shrink expected returns.
6. Использовать fractional Kelly.
7. Учитывать все costs.
8. Ограничить gross and net leverage.
9. Ограничить single-name exposure.
10. Запустить stress tests and pathwise drawdown simulations.
11. Проверить walk-forward.
12. Мониторить live IC and slippage.

Kelly - sizing engine, а не alpha generator. Он усиливает тот edge estimate,
который получает. Если estimate ошибочный, Kelly усилит ошибку.

---

## Упражнения

1. Оцените entropy signs daily returns для актива и сравните calm/volatile
   periods.
2. Посчитайте mutual information между volatility feature и next-day absolute
   return.
3. Сравните Pearson IC and Rank IC для signal with outliers.
4. Реализуйте no-trade band and measure turnover reduction.
5. Сравните full Kelly, half Kelly and volatility targeting на synthetic data.
6. Оцените IC decay на horizons 1, 5, 15 and 60 minutes.
7. Добавьте covariance shrinkage в multi-asset Kelly implementation.
8. Замените equal-width bins на quantile bins для entropy estimation.

---

## Итог

Теория информации измеряет, снижает ли сигнал неопределённость. Kelly Criterion
превращает оценённое преимущество в growth-optimal allocation. Information
Coefficient связывает forecasts с realized returns. Transaction costs,
constraints и estimation error превращают чистую теорию в применимый trading
process.

Практический ответ редко звучит как "использовать full Kelly". Практический
ответ:

**аккуратно измерять информацию, консервативно оценивать edge, использовать
fractional sizing, вычитать costs, ограничивать risk и валидировать out of
sample.**

Так строится мост от красивой математики к торговой системе, которая способна
выжить в реальном рынке.
