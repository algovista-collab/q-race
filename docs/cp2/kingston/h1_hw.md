# H1 early signal (hardware)

Source: `qpu/results/train/P2-oracle2-20261222T145031Z-e409d7.parquet`. Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 32 |
| Distinct oracle-best arms | 13 |
| Best fixed arm | `L-std|S2|M2` |
| Mean regret of the best fixed arm [95% CI] | 0.441 [0.283, 0.552] |
| Circuits where the best fixed arm is the oracle | 16% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.548 [0.408, 0.688] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.324 [0.240, 0.409] |

Oracle-best arm counts:

- `L-std|S0|M1`: 6
- `L-std|S2|M2`: 5
- `L-std|S0|M2`: 5
- `L-na|S0|M2`: 3
- `L-std|S1|M2`: 3
- `L-na|S0|M1`: 3
- `L-std|S3|M2`: 1
- `L-na|S2|M2`: 1
- `L-na|S1|M2`: 1
- `L-na|S3|M2`: 1
- `L-na|S1|M1`: 1
- `L-na|S2|M1`: 1
- `L-std|S2|M1`: 1

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
