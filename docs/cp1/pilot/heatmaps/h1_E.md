# H1 early signal (simulation, regime E)

Source: `data/qrd_pilot` (IIT Jodhpur HPC, 30 Nov 2026). Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 67 |
| Distinct oracle-best arms | 23 |
| Best fixed arm | `L-na|S0|M1` |
| Mean regret of the best fixed arm [95% CI] | 0.635 [0.507, 0.730] |
| Circuits where the best fixed arm is the oracle | 15% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.645 [0.535, 0.758] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.298 [0.212, 0.373] |

Oracle-best arm counts:

- `L-na|S0|M1`: 10
- `L-std|S0|M2`: 7
- `L-std|S2|M2`: 5
- `L-na|S2|M1`: 4
- `L-na|S3|M2`: 4
- `L-na|S1|M2`: 4
- `L-na|S0|M2`: 3
- `L-std|S1|M2`: 3
- `L-std|S1|M1`: 3
- `L-std|S0|M1`: 3
- `L-na|S0|M0`: 3
- `L-na|S2|M2`: 2
- `L-na|S1|M1`: 2
- `L-std|S2|M0`: 2
- `L-na|S1|M0`: 2
- `L-std|S2|M1`: 2
- `L-na|S3|M1`: 2
- `L-std|S3|M2`: 1
- `L-std|S0|M0`: 1
- `L-std|S1|M0`: 1
- `L-na|S2|M0`: 1
- `L-std|S3|M1`: 1
- `L-na|S3|M0`: 1

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
