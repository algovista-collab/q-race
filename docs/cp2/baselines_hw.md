# Baselines B0-B5 (hardware)

Source: `qpu/results/train/P1-oracle1-20261204T152125Z-1092fd.parquet`. 16 circuits with all 24 arms. Regret in decades of MSE (0 = the circuit's best arm).

| Baseline | Pick | Mean regret [95% CI] | Median | Picks the oracle |
|---|---|---|---|---|
| B0 Raw | `L-std\|S0\|M0` | 1.227 [0.927, 1.559] | 1.152 | 0% |
| B1 IBM default | `L-std\|S0\|M1` | 0.751 [0.528, 1.009] | 0.666 | 0% |
| B2 Maximum mitigation | `L-na\|S3\|M2` | 0.672 [0.497, 0.857] | 0.604 | 0% |
| B3 Physics rule | per circuit (4 distinct arms) | 0.679 [0.467, 0.929] | 0.671 | 12% |
| B4 Device-level calibration | not yet run | | | |
| B5 Random (expected) | uniform over 24 arms | 0.908 [0.735, 1.129] | 0.869 | 4% |

Bootstrap: 10000 circuit-level resamples. B5 is the expected regret of a random arm.

B3 picks:

- `L-std|S1|M1`: 7
- `L-na|S1|M1`: 3
- `L-na|S3|M2`: 3
- `L-std|S3|M2`: 3
