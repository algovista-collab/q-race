# Stage 1, leave-one-family-out

Source: `data/qrd_v1/train`. 3111 test cases (circuit x regime), 312 circuits, regimes A, A-drift, B, B-drift, C, C-drift, D, D-drift, E, E-drift, 6 folds. Regret in decades of MSE (0 = the case's best arm); every pick is made by a model that never saw the circuit.

| Policy | Mean regret [95% CI] | Median | Top-1 | Gain vs B1 |
|---|---|---|---|---|
| Stage 1: LightGBM ensemble (B6) | 0.572 [0.546, 0.601] | 0.502 | 11% | +0.213 |
| B3 physics rule | 0.662 [0.625, 0.701] | 0.592 | 7% | +0.123 |
| Best fixed arm (chosen on training folds) | 0.985 [0.940, 1.028] | 0.987 | 3% | -0.200 |
| B1 IBM default | 0.785 [0.734, 0.836] | 0.696 | 6% | +0.000 |

**Stage 1 minus best fixed arm**, per circuit: -0.412 [-0.451, -0.373] decades, Wilcoxon p = 1.29e-42 (n = 312). Stage 1 beats the best fixed arm (CI of the difference below 0).

**Uncertainty**: 32% of true values lie within mu +- sigma (target 68%); after rescaling sigma by about 4.00 (factor fitted on the other folds): 67%. Residuals: arm-to-arm part (each case's mean removed).

**Does sigma follow the error?** Spearman(sigma, |error|) overall 0.04; within one case (arms of one circuit) -0.14 on average. Share of the squared error that is a shift shared by all arms of a case: 38%.

**Before vs after the sigma changes** (before: `docs/cp2/stage1/stage1_lofo_predictions.parquet`)

| | before | after |
|---|---|---|
| Stage 1 mean regret | 0.602 | 0.572 |
| Spearman(sigma, |error|), overall | 0.161 | 0.037 |
| Spearman within a case | -0.036 | -0.142 |
| sigma factor (arm-to-arm) | 9.173 | 3.997 |

Bootstrap: 10000 circuit-level resamples.
