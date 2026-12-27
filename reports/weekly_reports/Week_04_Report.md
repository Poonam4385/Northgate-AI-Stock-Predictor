# Northgate AI Stock Predictor — Week 4 Report

## Portfolio Optimization
- Markowitz optimization and Ledoit-Wolf covariance.
- 20,000 Monte Carlo simulations.
- Long-only allocations with a 30% asset cap.

## Portfolio Backtest
- Out-of-sample sessions: 280
- Monthly rebalancing and transaction costs.

              Annual_Return_%  Annual_Volatility_%  Sharpe  Sortino  Max_Drawdown_%
Max_Sharpe            10.6054              18.3820  0.4260   0.6566        -14.2203
Min_Variance           1.5364              11.1414 -0.1597  -0.2239         -9.5330
Equal_Weight          27.7340              13.9196  1.5469   2.3824        -10.2628
Benchmark             17.9880              13.9206  0.9762   1.4598        -10.2766

Sharpe improvement over equal weight: -1.1208

## Recommendation and Rebalancing Engine
- Recommendation records: 20
- Explicit INCREASE, REDUCE and HOLD rebalancing actions.
- Historical recommendation hit-rate compared with buy-and-hold.

 Horizon  Recommendation_Hit_Rate_%  Buy_Hold_Matched_Hit_Rate_%  Improvement_pp
       1                    45.3782                      53.3613         -7.9832
       5                    49.4786                      56.8946         -7.4160

## Dashboard
- Seven interactive sections.
- Market mood gauge and portfolio allocation pie chart.
- Recommendation hit-rate and risk analytics.

## Validation
.................................                                        [100%]
33 passed in 14.69s


Week 4 technical implementation: COMPLETED.