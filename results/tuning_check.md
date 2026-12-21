# Tuning check at n = 200 and all (validation data only)

Written by `python -m src.check_tuning`. All features, 10 seeds. Each seed's validation split is cut into two halves by mix design; the test split is never used. Run time: 4.5 minutes with 10 worker processes.

## Validation RMSE (MPa)

Mean over seeds of the RMSE on the half not used for selecting the setting, averaged over the two halves. Last column: seeds in which the RMSE with all rows is lower than with 200.

| Model | Tuning | n = 200 | n = all | All rows better in |
|---|---|---|---|---|
| HF-only NN | Validation split, as in the first run (select on one half, score on the other) | 6.79 | 6.84 | 4/10 |
| HF-only NN | Cross-validation inside the training rows, as now (score on each half) | 7.01 | 6.49 | 9/10 |
| MF NN, no physics | Validation split, as in the first run (select on one half, score on the other) | 6.85 | 6.89 | 4/10 |
| MF NN, no physics | Cross-validation inside the training rows, as now (score on each half) | 6.71 | 6.44 | 8/10 |

## Weight decay chosen with all rows (seeds)

By the first run's procedure on the whole validation split (the choice the first run made) and by cross-validation (the choice the current results make).

| Model | Tuning | 0.0001 | 0.001 | 0.01 |
|---|---|---|---|---|
| HF-only NN | Validation split (first run) | 7 | 2 | 1 |
| HF-only NN | Cross-validation (now) | 3 | 0 | 7 |
| MF NN, no physics | Validation split (first run) | 5 | 3 | 2 |
| MF NN, no physics | Cross-validation (now) | 4 | 2 | 4 |
