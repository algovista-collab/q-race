# Baselines B0-B5 (hardware)

Source: `qpu/results/train/P2-oracle2-20261222T145031Z-e409d7.parquet`. 32 circuits with all 24 arms. Regret in decades of MSE (0 = the circuit's best arm).

| Baseline | Pick | Mean regret [95% CI] | Median | Picks the oracle |
|---|---|---|---|---|
| B0 Raw | `L-std\|S0\|M0` | 1.065 [0.893, 1.240] | 1.043 | 0% |
| B1 IBM default | `L-std\|S0\|M1` | 0.548 [0.408, 0.688] | 0.561 | 19% |
| B2 Maximum mitigation | `L-na\|S3\|M2` | 0.692 [0.503, 0.887] | 0.611 | 3% |
| B3 Physics rule | per circuit (4 distinct arms) | 0.647 [0.524, 0.769] | 0.652 | 0% |
| B4 Device-level calibration | `L-std\|S1\|M2` | 0.583 [0.432, 0.740] | 0.488 | 9% |
| B5 Random (expected) | uniform over 24 arms | 0.810 [0.705, 0.922] | 0.815 | 4% |

Bootstrap: 10000 circuit-level resamples. B5 is the expected regret of a random arm.

B3 picks:

- `L-std|S1|M1`: 22
- `L-na|S3|M2`: 7
- `L-std|S3|M2`: 2
- `L-na|S1|M1`: 1
