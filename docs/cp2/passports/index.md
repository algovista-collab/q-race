# Reliability Passports (D2.8), 48 training oracle circuits

Predictions: stage2_loco_predictions.parquet (Stage 1 + 2, leave one circuit out). y = log10 MSE, lower is better. Regret = measured y of the recommended arm minus the best measured arm.

| Circuit | Recommended | Predicted y ± σ | Default y (pred.) | Top drivers | Measured regret |
|---|---|---|---|---|---|
| F1-ghz-n04-s0000 | `L-na S0 M1` | -3.11 ± 0.29 | -3.06 | readout loss, mean readout error | 0.57 |
| F1-ghz-n10-s0003 | `L-na S2 M2` | -2.77 ± 0.43 | -2.53 | obs weight mean, obs weight max | 0.02 |
| F1-ghz-n12-s0004 | `L-na S2 M2` | -2.74 ± 0.15 | -2.32 | obs weight mean, obs weight max | 0.00 |
| F1-graph-n06-s0064 | `L-std S0 M2` | -2.65 ± 0.36 | -2.22 | obs weight mean, shots per circuit | 1.66 |
| F1-graph-n08-s0011 | `L-na S2 M2` | -2.55 ± 0.27 | -1.89 | obs weight mean, obs weight max | 0.54 |
| F1-graph-n08-s0029 | `L-na S2 M2` | -2.65 ± 0.38 | -2.07 | obs weight mean, shots per circuit | 0.55 |
| F1-graph-n08-s0047 | `L-std S2 M2` | -2.54 ± 0.22 | -1.88 | obs weight mean, shots per circuit | 0.32 |
| F1-graph-n10-s0048 | `L-na S2 M2` | -2.62 ± 0.32 | -2.21 | obs weight mean, shots per circuit | 0.43 |
| F1-graph-n12-s0013 | `L-na S2 M2` | -2.42 ± 0.16 | -1.48 | obs weight mean, obs weight max | 0.08 |
| F2-clifford-n04-d6-s0018 | `L-na S2 M2` | -3.02 ± 0.71 | -2.64 | shots per circuit, readout loss | 0.09 |
| F2-clifford-n08-d2-s0002 | `L-na S0 M1` | -3.14 ± 0.36 | -3.10 | readout loss, mean readout error | 0.73 |
| F2-clifford-n08-d2-s0038 | `L-std S0 M1` | -3.02 ± 0.45 | -3.02 | clifford fraction, DD windows | 0.07 |
| F2-clifford-n08-d4-s0011 | `L-na S2 M2` | -2.88 ± 0.20 | -2.65 | shots per circuit, obs weight mean | 0.60 |
| F2-clifford-n08-d8-s0065 | `L-na S2 M2` | -2.64 ± 0.20 | -2.00 | obs weight mean, obs weight max | 0.34 |
| F2-clifford-n10-d2-s0075 | `L-na S2 M2` | -2.86 ± 0.33 | -2.73 | obs weight mean, duration | 0.73 |
| F2-clifford-n10-d4-s0012 | `L-na S2 M2` | -2.76 ± 0.26 | -2.55 | obs weight mean, lightcone 2q mean | 0.50 |
| F2-clifford-n12-d2-s0040 | `L-na S2 M2` | -2.94 ± 0.46 | -2.85 | shots per circuit, obs weight mean | 0.70 |
| F2-clifford-n12-d8-s0067 | `L-na S2 M2` | -2.58 ± 0.45 | -1.81 | obs weight mean, obs weight max | 0.73 |
| F3-mirror-n04-d2-s0000 | `L-na S2 M2` | -3.24 ± 0.59 | -2.88 | shots per circuit, readout loss | 0.27 |
| F3-mirror-n04-d4-s0036 | `L-na S2 M2` | -3.09 ± 0.59 | -2.50 | shots per circuit, readout loss | 0.72 |
| F3-mirror-n04-d8-s0045 | `L-na S2 M2` | -2.88 ± 0.40 | -2.03 | shots per circuit, obs weight mean | 0.65 |
| F3-mirror-n06-d8-s0019 | `L-na S2 M2` | -2.73 ± 0.24 | -1.69 | obs weight max, obs weight mean | 0.42 |
| F3-mirror-n10-d4-s0012 | `L-na S2 M2` | -2.89 ± 0.81 | -1.93 | obs weight mean, obs weight max | 0.00 |
| F3-mirror-n12-d4-s0067 | `L-na S2 M2` | -2.90 ± 0.34 | -1.83 | obs weight mean, obs weight max | 1.64 |
| F4-qaoa-p1-n04-s0000 | `L-std S0 M1` | -2.56 ± 0.44 | -2.56 | clifford fraction, DD windows | 0.24 |
| F4-qaoa-p1-n04-s0042 | `L-std S0 M1` | -2.55 ± 0.19 | -2.55 | clifford fraction, DD windows | 0.91 |
| F4-qaoa-p1-n10-s0003 | `L-std S0 M1` | -2.52 ± 0.29 | -2.52 | clifford fraction, DD windows | 0.16 |
| F4-qaoa-p1-n12-s0004 | `L-na S0 M1` | -2.35 ± 0.50 | -2.35 | n 1q, idle decay | 0.09 |
| F4-qaoa-p1-n12-s0074 | `L-std S0 M1` | -2.51 ± 0.51 | -2.51 | clifford fraction, DD windows | 0.09 |
| F4-qaoa-p2-n04-s0049 | `L-na S2 M2` | -2.58 ± 0.55 | -1.99 | duration, obs weight max | 0.78 |
| F4-qaoa-p2-n06-s0036 | `L-na S0 M0` | -2.92 ± 1.64 | -2.60 | lightcone 2q mean, obs weight mean | 1.27 |
| F4-qaoa-p2-n08-s0065 | `L-std S2 M2` | -2.37 ± 0.55 | -2.08 | obs weight max, depth | 0.14 |
| F4-qaoa-p2-n10-s0010 | `L-na S0 M1` | -2.44 ± 0.88 | -2.35 | clifford fraction, depth | 0.13 |
| F5-hea-r1-n08-s0065 | `L-std S2 M1` | -2.93 ± 0.10 | -2.92 | max readout error, obs weight mean | 0.36 |
| F5-hea-r1-n10-s0024 | `L-na S2 M1` | -2.95 ± 0.28 | -2.92 | readout loss, max readout error | 0.69 |
| F5-hea-r1-n12-s0004 | `L-na S2 M1` | -2.95 ± 0.16 | -2.92 | readout loss, max readout error | 0.23 |
| F5-hea-r2-n04-s0007 | `L-na S2 M1` | -3.00 ± 0.16 | -2.90 | readout loss, mean readout error | 0.63 |
| F5-hea-r2-n04-s0028 | `L-na S2 M1` | -3.01 ± 0.19 | -2.96 | readout loss, mean readout error | 0.44 |
| F5-hea-r2-n06-s0008 | `L-na S2 M0` | -2.97 ± 0.08 | -2.90 | obs weight mean, readout loss | 0.57 |
| F5-hea-r2-n12-s0011 | `L-na S2 M0` | -3.02 ± 0.23 | -2.92 | obs weight mean, readout loss | 0.18 |
| F5-hea-r3-n04-s0014 | `L-na S2 M0` | -2.99 ± 0.23 | -2.88 | obs weight mean, readout loss | 0.40 |
| F5-hea-r3-n10-s0017 | `L-na S2 M0` | -3.04 ± 0.28 | -3.04 | obs weight mean, readout loss | 0.60 |
| F6-twin-hea-r1-n06-s0048 | `L-std S0 M1` | -3.03 ± 0.49 | -3.03 | clifford fraction, DD windows | 0.51 |
| F6-twin-hea-r1-n08-s0005 | `L-std S0 M1` | -2.98 ± 0.18 | -2.98 | clifford fraction, DD windows | 0.36 |
| F6-twin-hea-r1-n10-s0052 | `L-na S0 M1` | -2.94 ± 0.34 | -2.92 | readout loss, t1 mean | 0.34 |
| F6-twin-hea-r1-n12-s0054 | `L-std S0 M1` | -2.91 ± 0.28 | -2.91 | clifford fraction, DD windows | 0.00 |
| F6-twin-hea-r3-n12-s0040 | `L-std S0 M1` | -2.81 ± 0.23 | -2.81 | clifford fraction, DD windows | 0.00 |
| F6-twin-qaoa-p1-n10-s0006 | `L-na S2 M2` | -2.53 ± 0.29 | -2.32 | obs weight mean, shots per circuit | 0.45 |

Mean measured regret of the recommended arm: 0.457 decades (48 circuits).
