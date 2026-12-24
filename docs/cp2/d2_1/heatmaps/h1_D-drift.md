# H1 early signal (simulation, regime D-drift)

Source: `/scratch/data/m25iqt013/qrace/data/qrd_v1`. Regret is in decades of MSE (log10), relative to each circuit's best arm.

| Quantity | Value |
|---|---|
| Circuits with all 24 arms | 310 |
| Distinct oracle-best arms | 24 |
| Best fixed arm | `L-na|S2|M2` |
| Mean regret of the best fixed arm [95% CI] | 0.695 [0.639, 0.734] |
| Circuits where the best fixed arm is the oracle | 9% |
| Mean regret of IBM default B1 (`L-std|S0|M1`) [95% CI] | 0.876 [0.806, 0.948] |
| Shot-noise check: cross-fitted regret of the best fixed arm [95% CI] | 0.379 [0.339, 0.426] |

Oracle-best arm counts:

- `L-na|S3|M2`: 33
- `L-std|S3|M2`: 29
- `L-na|S2|M2`: 27
- `L-std|S0|M2`: 25
- `L-na|S0|M2`: 23
- `L-na|S0|M1`: 21
- `L-std|S0|M1`: 20
- `L-na|S1|M1`: 16
- `L-std|S2|M2`: 14
- `L-na|S1|M2`: 14
- `L-std|S1|M2`: 13
- `L-na|S3|M1`: 11
- `L-na|S2|M1`: 10
- `L-std|S1|M1`: 9
- `L-std|S0|M0`: 9
- `L-na|S0|M0`: 8
- `L-std|S2|M0`: 5
- `L-std|S2|M1`: 5
- `L-std|S3|M1`: 5
- `L-std|S1|M0`: 4
- `L-na|S1|M0`: 3
- `L-na|S3|M0`: 2
- `L-na|S2|M0`: 2
- `L-std|S3|M0`: 2

The plain regret is positive even without real differences between arms (the best of 24 noisy values is biased low); the cross-fitted regret, which picks arms on one pseudo-replicate and scores them on another, is the shot-noise-aware number.

The cross-fitted regret's CI excludes 0: an early H1 signal beyond shot noise.

Bootstrap: 10000 circuit-level resamples, best fixed arm re-selected in each resample. These are preliminary numbers, not a pre-registered test.
