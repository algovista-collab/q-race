# D2.5 Stage 2 and Stage 3 (training data, before the freeze)

Hardware rows: 1152 (48 circuits, ibm_kingston). Twin rows: 0. Replay circuits: 24 (0 with ISA twins, 24 Clifford with pseudo-replicates, 50 each).

## Stage 2 (leave one circuit out)

| | sim only (B6) | Stage 1 + 2 |
|---|---|---|
| mean gap y_hw − μ | +0.452 | +0.000 |
| RMSE | 0.601 | 0.377 |
| regret of the predicted best arm | 0.514 | 0.457 |

B1 regret on the same circuits: 0.554. Hardware sigma factor: 13.3; ridge penalty α = 100.

Ridge weights (standardized inputs): mu_sim -0.101, f_mitig_M1 +0.036, f_mitig_M2 +0.018, f_supp_S1 +0.037, f_supp_S2 -0.003, f_supp_S3 +0.032, f_esp +0.050, f_idle_fraction -0.002, intercept +0.452

## Stage 3 replay: mean gain over B1 at equal QPU time (decades, higher is better)

| β \ b | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 0.083 | 0.083 | 0.083 | 0.083 |
| 0.5 | 0.083 | 0.131 | 0.174 | 0.200 |
| 1 | 0.083 | 0.087 | 0.110 | 0.171 |
| 1.5 | 0.083 | 0.092 | 0.072 | 0.155 |
| 2 | 0.083 | 0.077 | 0.069 | 0.169 |
| 3 | 0.083 | 0.105 | 0.111 | 0.165 |

## Mean regret (decades, lower is better)

| β \ b | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 0.430 | 0.430 | 0.430 | 0.430 |
| 0.5 | 0.430 | 0.338 | 0.285 | 0.256 |
| 1 | 0.430 | 0.382 | 0.341 | 0.270 |
| 1.5 | 0.430 | 0.376 | 0.377 | 0.282 |
| 2 | 0.430 | 0.391 | 0.380 | 0.269 |
| 3 | 0.430 | 0.364 | 0.338 | 0.273 |

## Mean probes used

| β \ b | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.5 | 0.000 | 1.000 | 1.814 | 2.559 |
| 1 | 0.000 | 1.000 | 1.974 | 2.921 |
| 1.5 | 0.000 | 1.000 | 1.997 | 2.998 |
| 2 | 0.000 | 1.000 | 2.000 | 3.000 |
| 3 | 0.000 | 1.000 | 2.000 | 3.000 |

**Chosen by §5.3: β = 0.5, b = 3** — gain +0.200 [+0.056, +0.346], regret 0.256, 2.56 probes per circuit.

Notes. Clifford probes are pseudo-replicates drawn from the same measured estimate that scores the final arm, so their benefit is slightly optimistic. 
**Preliminary:** no ISA-twin rows yet; this replay uses the Clifford circuits only. Re-run after the twin run before choosing β and b for the freeze.
