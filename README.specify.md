# Глава 6: Теория информации и Kelly Criterion

## Метаданные

- **Уровень сложности**: Продвинутый
- **Предварительные требования**: Главы 1-5: стохастическое исчисление, микроструктура, портфельная оптимизация, ML, low-latency
- **Языки реализации**: Rust как основной язык, Python/Julia как естественные расширения для ML, визуализации и research
- **Расчётный объём**: 90-120 страниц эквивалента

## Цели главы

1. Понять энтропию и информацию в контексте финансовых рынков.
2. Освоить Kelly Criterion и его применение для sizing позиций.
3. Изучить информационные коэффициенты: IC, Rank IC, IR и их связь с alpha.
4. Реализовать optimal bet sizing с учётом transaction costs и constraints.
5. Создать framework для измерения информационного преимущества стратегии.

## Научная база

### Фундаментальные работы

1. Shannon C.E. (1948), "A Mathematical Theory of Communication", Bell System Technical Journal.
2. Kelly J.L. (1956), "A New Interpretation of Information Rate", Bell System Technical Journal.
3. Thorp E.O. (1962), "Beat the Dealer", первое практическое применение Kelly в gambling/trading.
4. Cover T.M., Thomas J.A. (2006), "Elements of Information Theory", Wiley, 2nd edition.

### Современные направления исследований

1. Robust and fractional Kelly under estimation error.
2. Kelly sizing with drawdown, leverage, turnover and liquidity constraints.
3. Information-theoretic feature selection for financial time series.
4. Transfer entropy and lead-lag effects in market microstructure.
5. IC decay, breadth estimation and capacity-aware alpha evaluation.

## Структура главы

### 6.1 Энтропия и информация на финансовых рынках

#### 6.1.1 Энтропия Шеннона

```text
H(X) = -sum_x p(x) log_2 p(x)
```

- Интерпретация: среднее количество информации в распределении.
- Энтропия ценовых движений: насколько предсказуем рынок?
- Связь с дискретизацией returns, order-flow states и volatility regimes.

#### 6.1.2 Взаимная информация

```text
I(X;Y) = sum_{x,y} p(x,y) log [p(x,y) / (p(x)p(y))]
```

- Измерение зависимости между фичами и целевой переменной.
- Применение к feature selection в trading.
- Отличие от корреляции: capture nonlinear dependence.

#### 6.1.3 Transfer entropy

- Направленная мера предиктивной информации.
- Применение: ведёт ли один рынок другой, например BTC spot -> perpetual futures.
- Требует аккуратной работы с лагами, sparse bins и bias.

### 6.2 Kelly Criterion

#### 6.2.1 Дискретный случай: один актив

```text
f* = (bp - q) / b
```

где `b` - odds received on win, `p` - probability of win, `q = 1 - p`.

#### 6.2.2 Непрерывный случай: GBM

```text
f* = mu / sigma^2
```

- Доля капитала в одном активе с drift `mu` и volatility `sigma`.
- Доказательство через максимизацию ожидаемой логарифмической доходности.

#### 6.2.3 Многомерный Kelly

```text
f* = Sigma^{-1} mu
```

- Оптимальные веса для портфеля.
- Связь с mean-variance optimization.

#### 6.2.4 Fractional Kelly и robustness

- Half-Kelly для снижения drawdown и чувствительности к ошибкам оценки.
- Quarter-Kelly для консервативных стратегий.
- Worst-case Kelly при uncertainty bounds на `mu` и `sigma`.

### 6.3 Информационные коэффициенты

#### 6.3.1 Information Coefficient

```text
IC = Corr(forecasted returns, actual returns)
```

- Измерение предсказательной силы сигнала.
- IC около 0.03-0.05 может быть значимым при большой breadth и хорошем исполнении.

#### 6.3.2 Rank IC

- Spearman correlation между ranks forecast и realized returns.
- Менее чувствителен к выбросам.

#### 6.3.3 Information Ratio

```text
IR = IC * sqrt(BR)
```

где `BR` - breadth, количество независимых ставок.

### 6.4 Практическое применение в трейдинге

#### 6.4.1 Optimal bet sizing с transaction costs

```text
w* = argmax_w [E log(1 + w*r) - lambda * TC(w)]
```

- Учёт комиссий, slippage, market impact.
- Rebalancing frequency vs growth rate trade-off.

#### 6.4.2 Kelly в market making

- Интеграция с Avellaneda-Stoikov.
- Optimal inventory skew с учётом информации о flow.

#### 6.4.3 Drawdown constraints

- Probability of ruin при разных Kelly fractions.
- CVaR constraints на allocation.
- Dynamic Kelly при regime changes.

### 6.5 Backtesting и валидация

- Синтетические и реальные price/return data.
- Сравнение Kelly, equal-weight и risk parity.
- Out-of-sample валидация IC.
- Walk-forward stability весов.

## Формат выходных файлов

```text
.
├── chapter.en.md
├── chapter.ru.md
├── readme.simple.en.md
├── readme.simple.ru.md
├── README.specify.md
└── code/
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

## Критерии приёмки

1. **Текст**: полное покрытие всех разделов выше.
2. **Двуязычность**: полные версии на русском и английском, simple-версии на обоих языках.
3. **Код**: Rust crate с Cargo.toml, benchmark, examples и документацией.
4. **Математика**: формулы в LaTeX, строгие определения и доказательные наброски.
5. **Аналогии**: simple-версии содержат аналогии из реальной жизни.
6. **Тесты**: unit tests для всех математических функций.
7. **Примеры**: работающие примеры с синтетическими данными.
8. **Связи**: отсылки к главам 1-5, где уместно.
