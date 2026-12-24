# H1 early signal (simulation, regime B-drift)

Source: `/scratch/data/m25iqt013/qrace/data/qrd_v1`. Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 312 |
| Distinct oracle-best arms | 23 |
| Best fixed arm | `L-std|S3|M2` |
| Mean regret of the best fixed arm [95% CI] | 0.630 [0.568, 0.667] |
| Circuits where the best fixed arm is the oracle | 10% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.891 [0.836, 0.948] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.415 [0.383, 0.461] |

Oracle-best arm counts:

- `L-na|S3|M2`: 55
- `L-std|S2|M2`: 38
- `L-std|S3|M2`: 32
- `L-na|S2|M2`: 30
- `L-na|S3|M1`: 19
- `L-na|S2|M1`: 18
- `L-std|S3|M1`: 15
- `L-std|S2|M1`: 15
- `L-na|S3|M0`: 13
- `L-std|S2|M0`: 13
- `L-na|S1|M1`: 11
- `L-std|S1|M2`: 8
- `L-na|S0|M1`: 8
- `L-na|S2|M0`: 8
- `L-std|S1|M1`: 7
- `L-std|S3|M0`: 6
- `L-std|S0|M1`: 5
- `L-na|S1|M2`: 3
- `L-std|S1|M0`: 3
- `L-std|S0|M0`: 2
- `L-std|S0|M2`: 1
- `L-na|S0|M2`: 1
- `L-na|S0|M0`: 1

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
