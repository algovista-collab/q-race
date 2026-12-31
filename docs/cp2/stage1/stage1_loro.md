# Stage 1, leave-one-regime-out

Source: `data/qrd_v1`. 3111 test cases (circuit x regime), 312 circuits, regimes A, A-drift, B, B-drift, C, C-drift, D, D-drift, E, E-drift, 25 folds. Regret in decades of MSE (0 = the case's best arm); every pick is made by a model that never saw the circuit.

| Policy | Mean regret [95% CI] | Median | Top-1 | Gain vs B1 |
|---|---|---|---|---|
| Stage 1: LightGBM ensemble (B6) | 0.539 [0.517, 0.564] | 0.477 | 12% | +0.246 |
| Ridge regression | 0.880 [0.846, 0.915] | 0.825 | 5% | -0.095 |
| Random forest | 0.520 [0.496, 0.546] | 0.458 | 12% | +0.265 |
| B3 physics rule | 0.662 [0.626, 0.700] | 0.592 | 7% | +0.123 |
| Best fixed arm (chosen on training folds) | 0.771 [0.737, 0.803] | 0.742 | 7% | +0.015 |
| B1 IBM default | 0.785 [0.733, 0.835] | 0.696 | 6% | +0.000 |

**Stage 1 minus best fixed arm**, per circuit: -0.230 [-0.266, -0.194] decades, Wilcoxon p = 9.48e-25 (n = 312). Stage 1 beats the best fixed arm (CI of the difference below 0).

**Uncertainty**: 9% of true values lie within mu +- sigma (target 68%); after rescaling sigma by about 10.93 (factor fitted on the other folds): 68%.

Bootstrap: 10000 circuit-level resamples.
