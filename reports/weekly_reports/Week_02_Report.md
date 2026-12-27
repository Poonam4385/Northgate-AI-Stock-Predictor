
# Northgate AI Stock Predictor
## Week 2 Completion Report

**Author:** Poonam Sunil Lonkar

### Completed deliverables

- From-scratch financial mathematics and risk calculations.
- Library verification and manual gradient descent comparison.
- Four classical ML architectures.
- Eight trained model configurations across two horizons.
- Five-fold purged time-series cross-validation.
- Naive random-walk and directional benchmark comparisons.
- Validation-based model selection.
- Permutation feature importance.
- Empirical prediction intervals and test coverage analysis.

### Validation-selected models and test findings

- 1-day: Random Forest; test MAE = 1.6702; naive MAE = 1.6613; directional accuracy = 50.07%; interval coverage = 94.46%.
- 5-day: Ridge; test MAE = 4.2709; naive MAE = 3.7657; directional accuracy = 47.36%; interval coverage = 92.29%.

### Scientific interpretation

The classical ML models did not outperform the naive predictor
on held-out price MAE. High price R-squared values do not establish
reliable return forecasting skill. The results are retained
without optimizing against the held-out test period.

### Automated tests

[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m.[0m[32m                                                                 [100%][0m
[32m[32m[1m8 passed[0m[32m in 3.97s[0m[0m

### Next milestone

Deep learning architectures and financial news sentiment analysis
will investigate whether sequential and textual information
improve forecasting performance.
