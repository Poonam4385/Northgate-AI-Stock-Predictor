# Northgate AI Stock Predictor — Week 4 Report

## Portfolio Optimization
- Markowitz optimization and Ledoit-Wolf covariance.
- 20,000 Monte Carlo simulations.
- Maximum allocation of 30% per stock.
- Historical and forecast return blending.

## Backtesting
- Out-of-sample sessions: 280
- Monthly rebalancing with transaction costs.

## Performance Results
              Annual_Return_%  Annual_Volatility_%  Sharpe  Sortino  Max_Drawdown_%
Max_Sharpe            10.6054              18.3820  0.4260   0.6566        -14.2203
Min_Variance           1.5364              11.1414 -0.1597  -0.2239         -9.5330
Equal_Weight          27.7340              13.9196  1.5469   2.3824        -10.2628
Benchmark             17.9880              13.9206  0.9762   1.4598        -10.2766

Sharpe improvement over equal weight: -1.1208
- Optimized portfolio outperformance was not achieved.

## Recommendation Engine
- Historical recommendation records: 20
- Explainable forecast, sentiment and risk scoring.
- Allocation drift monitoring.

## Deployment
- Seven-section interactive Streamlit dashboard.
- Adjustable forecasting and risk parameters.
- Historical signal CSV export.

## Automated Validation
................................                                         [100%]
32 passed in 11.45s


Week 4 technical implementation: COMPLETED.