# H1 early signal (simulation, regime A-drift)

Source: `/scratch/data/m25iqt013/qrace/data/qrd_v1`. Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 311 |
| Distinct oracle-best arms | 24 |
| Best fixed arm | `L-na|S0|M1` |
| Mean regret of the best fixed arm [95% CI] | 0.729 [0.668, 0.758] |
| Circuits where the best fixed arm is the oracle | 7% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.763 [0.702, 0.825] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.334 [0.294, 0.369] |

Oracle-best arm counts:

- `L-std|S2|M2`: 27
- `L-na|S3|M2`: 25
- `L-na|S0|M2`: 24
- `L-std|S0|M2`: 23
- `L-na|S2|M2`: 22
- `L-na|S0|M1`: 22
- `L-std|S0|M1`: 17
- `L-std|S1|M2`: 17
- `L-std|S3|M2`: 15
- `L-na|S1|M2`: 15
- `L-std|S1|M1`: 14
- `L-std|S2|M1`: 12
- `L-na|S3|M1`: 10
- `L-std|S3|M1`: 10
- `L-na|S3|M0`: 9
- `L-na|S0|M0`: 8
- `L-na|S2|M1`: 7
- `L-na|S1|M1`: 7
- `L-na|S2|M0`: 6
- `L-std|S0|M0`: 6
- `L-std|S2|M0`: 4
- `L-std|S1|M0`: 4
- `L-std|S3|M0`: 4
- `L-na|S1|M0`: 3

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
