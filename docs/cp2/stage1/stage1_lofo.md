# Stage 1, leave-one-family-out

Source: `data/qrd_v1`. 3111 test cases (circuit x regime), 312 circuits, regimes A, A-drift, B, B-drift, C, C-drift, D, D-drift, E, E-drift, 6 folds. Regret in decades of MSE (0 = the case's best arm); every pick is made by a model that never saw the circuit.

| Policy | Mean regret [95% CI] | Median | Top-1 | Gain vs B1 |
|---|---|---|---|---|
| Stage 1: LightGBM ensemble (B6) | 0.602 [0.570, 0.637] | 0.508 | 10% | +0.183 |
| Ridge regression | 1.029 [0.981, 1.074] | 1.050 | 3% | -0.243 |
| Random forest | 0.643 [0.608, 0.681] | 0.554 | 10% | +0.142 |
| B3 physics rule | 0.662 [0.626, 0.700] | 0.592 | 7% | +0.123 |
| Best fixed arm (chosen on training folds) | 0.985 [0.941, 1.027] | 0.987 | 3% | -0.200 |
| B1 IBM default | 0.785 [0.733, 0.835] | 0.696 | 6% | +0.000 |

**Stage 1 minus best fixed arm**, per circuit: -0.382 [-0.420, -0.343] decades, Wilcoxon p = 1.9e-39 (n = 312). Stage 1 beats the best fixed arm (CI of the difference below 0).

**Uncertainty**: 7% of true values lie within mu +- sigma (target 68%); after rescaling sigma by about 11.20 (factor fitted on the other folds): 68%.

Bootstrap: 10000 circuit-level resamples.
