
# Northgate AI Stock Predictor
## Week 1 Completion Report

**Author:** Poonam Sunil Lonkar

### Data collection and validation

- Market observations: 47,804
- Macroeconomic observations: 5,757
- Financial news records: 19,848
- Trading-session-aligned news: 19,817
- Modelling observations: 22,490
- Engineered features: 58
- Missing feature values: 0
- Statistical outliers flagged: 2,241
- Flagged records with corporate actions: 31

### Statistical findings

- Stationary return series: 10/10
- Non-normal return series: 10/10
- AAPL excess kurtosis: 6.445
- Realized volatility–VIX correlation: 0.795

### Chronological modelling splits

- Training observations: 15,760
- Validation observations: 3,340
- Testing observations: 3,390

### Methodology

The pipeline uses adjusted closing prices, an exchange trading calendar,
initial-release macroeconomic data, trading-session-aligned news,
technical indicators and one-day and five-day forecasting targets.

Targets crossing chronological partition boundaries are purged.
Exploratory modelling analyses use training-period observations.

### Limitations

News coverage is uneven across stocks, particularly Caterpillar.
Statistical outliers are retained rather than automatically deleted.
Corporate-action flags have been checked, but individual earnings
events have not been exhaustively verified.

### Automated validation

[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m                                                                 [100%][0m
[32m[32m[1m8 passed[0m[32m in 18.04s[0m[0m

### Conclusion

Week 1 data foundation, feature engineering, exploratory analysis
and automated integrity tests are completed.

Next milestone: Financial mathematics and classical machine learning.
