# H1 early signal (simulation, regime A)

Source: `/scratch/data/m25iqt013/qrace/data/qrd_v1`. Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 311 |
| Distinct oracle-best arms | 24 |
| Best fixed arm | `L-std|S2|M2` |
| Mean regret of the best fixed arm [95% CI] | 0.736 [0.671, 0.759] |
| Circuits where the best fixed arm is the oracle | 5% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.766 [0.703, 0.832] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.364 [0.326, 0.411] |

Oracle-best arm counts:

- `L-na|S2|M2`: 32
- `L-std|S3|M2`: 26
- `L-std|S1|M1`: 24
- `L-std|S0|M2`: 23
- `L-na|S0|M1`: 19
- `L-na|S1|M2`: 18
- `L-na|S0|M2`: 18
- `L-std|S0|M1`: 16
- `L-na|S3|M2`: 15
- `L-std|S2|M2`: 15
- `L-std|S1|M2`: 14
- `L-na|S1|M1`: 13
- `L-std|S3|M1`: 9
- `L-na|S0|M0`: 9
- `L-std|S2|M1`: 8
- `L-std|S0|M0`: 8
- `L-std|S2|M0`: 7
- `L-na|S1|M0`: 7
- `L-std|S3|M0`: 6
- `L-na|S3|M1`: 6
- `L-std|S1|M0`: 6
- `L-na|S2|M1`: 5
- `L-na|S2|M0`: 4
- `L-na|S3|M0`: 3

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
