# H1 early signal (simulation, regime D-drift)

Source: `data/qrd_pilot` (IIT Jodhpur HPC, 30 Nov 2026). Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 67 |
| Distinct oracle-best arms | 19 |
| Best fixed arm | `L-na|S1|M1` |
| Mean regret of the best fixed arm [95% CI] | 0.666 [0.533, 0.797] |
| Circuits where the best fixed arm is the oracle | 13% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.759 [0.625, 0.897] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.367 [0.284, 0.450] |

Oracle-best arm counts:

- `L-na|S1|M1`: 9
- `L-na|S0|M1`: 7
- `L-std|S0|M1`: 7
- `L-na|S3|M2`: 6
- `L-std|S3|M2`: 5
- `L-std|S2|M2`: 5
- `L-std|S0|M2`: 4
- `L-na|S0|M2`: 3
- `L-std|S1|M1`: 3
- `L-na|S2|M1`: 3
- `L-na|S3|M1`: 3
- `L-na|S1|M2`: 2
- `L-std|S0|M0`: 2
- `L-std|S2|M0`: 2
- `L-std|S3|M0`: 2
- `L-na|S2|M2`: 1
- `L-std|S1|M2`: 1
- `L-na|S0|M0`: 1
- `L-std|S3|M1`: 1

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
