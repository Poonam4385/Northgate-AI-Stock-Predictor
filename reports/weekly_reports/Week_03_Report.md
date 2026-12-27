# Northgate AI Stock Predictor — Week 3 Report

## Deep Learning
- LSTM, GRU, BiLSTM and Transformer implemented.
- Early stopping and gradient clipping applied.
- Chronological evaluation on matched samples.

## Financial Sentiment
- FinBERT and VADER implemented.
- Scored news records: 19,817
- Daily sentiment records: 25,160
- Additional sentiment features: 12

## Sentiment Ablation Study
- Random Forest: 1-day horizon.
- Transformer: 5-day horizon.
- Models selected using validation performance.
- Identical evaluation samples verified.

## Test Results

        Model  Horizon  MAE_Improvement_%  Return_MAE_Improvement_%  Direction_Improvement_pp
Random Forest        1            -0.1015                   -0.0903                    0.0000
  Transformer        5             1.3079                    1.7029                    6.8571

## Limitations
- Uneven historical news coverage.
- Truncated article text for FinBERT.
- Missing news distinguished from neutral sentiment.
- High price R2 does not guarantee return predictability.

## Automated Verification
........                                                                 [100%]
8 passed in 1.33s


Week 3 technical implementation: COMPLETED.