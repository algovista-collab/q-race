# D1.5 pilot simulation dataset: results (IIT Jodhpur HPC, 29–30 Nov 2026)

**Simulation, not hardware.** These numbers come from noisy simulation (regimes A–E and drift
variants, `qrace.noise`). They are an early signal and a sanity check of the pipeline, not a test of H1;
the pre-registered test uses the hardware oracle (D1.6 / D2.2).

## Run

| Item | Value |
|---|---|
| Dataset check | `qrace-data validate`: **OK: 16,080 rows, 67 circuits, 10 noise variants** (all 670 tasks whose layouts fit 14 active qubits, × 24 arms) ([validate.txt](validate.txt)) |
| Seconds per row (1 HPC core, 1 thread) | **109.4 s** on average; ≈ 2 s at 4–6 qubits, 100–300 s at 12 qubits, hours per 24-row task at 14 qubits ([summary.md](summary.md)) |
| Compute | ≈ 486 CPU-hours (shard logs; work done before a restart is not counted) |
| Active-qubit limit | 14 (16 would have cost ≈ 1,900 CPU-hours). Layouts wider than 14 active qubits after transpilation are hardware-only: 75 skipped layouts in [run_info.json](run_info.json); one 14-qubit QAOA circuit needed 16 active qubits and is absent |
| Provenance | `git_sha = cp1-update-2026-11-29` (`QRACE_GIT_SHA`), 5 run ids (initial array, restart, helpers, shard 0); 0 duplicate (circuit, arm, regime) rows |
| Code version | Produced before two changes merged on 30 Nov: (1) L-na now ranks layouts by ESP × idle decay (`layout_score`); on 32 pilot circuits up to 12 qubits this picks a different L-na layout for 11, with a score gain of ≤ 3 %. (2) Features now come from Arpitha's D1.4 extractor (37 features); the pilot rows store an earlier 42-feature set. (1) affects only L-na rows. The pilot remains valid as the pipeline check, cost measurement and early H1 signal. The full dataset (D2.1) uses the current code. |
| How it was run | [`slurm/iitj/`](../../../slurm/iitj/README_IITJ.md): offline environment, 40 workers (`03w`) + 19 helpers (`03h`), `04_finalize.sh` |

The Parquet files (≈ 13 MB) are kept outside git and archived with the release (D3.4).

## Early H1 signal per noise variant

Regret in decades of MSE relative to each circuit's best arm; 95 % bootstrap CIs (10,000 circuit
resamples; cross-fit 200). The **cross-fitted regret** chooses the best fixed arm on one pseudo-replicate
and scores it on another, so it is not inflated by shot noise (PREREGISTRATION.md §H1).

| Variant | Circuits | Distinct best arms (of 24) | Best fixed arm | Regret of best fixed arm | Regret of IBM default B1 (`L-std\|S0\|M1`) | Cross-fitted regret | CI excludes 0 |
|---|---|---|---|---|---|---|---|
| A | 67 | 22 | `L-std\|S1\|M1` | 0.70 [0.55, 0.82] | 0.70 [0.57, 0.84] | **0.32 [0.23, 0.41]** | yes |
| A-drift | 67 | 22 | `L-na\|S0\|M1` | 0.66 [0.53, 0.79] | 0.72 [0.60, 0.85] | **0.26 [0.17, 0.36]** | yes |
| B | 67 | 17 | `L-na\|S2\|M1` | 0.73 [0.59, 0.83] | 0.89 [0.76, 1.01] | **0.44 [0.36, 0.52]** | yes |
| B-drift | 67 | 17 | `L-na\|S2\|M1` | 0.66 [0.53, 0.77] | 0.85 [0.73, 0.97] | **0.37 [0.31, 0.46]** | yes |
| C | 67 | 18 | `L-na\|S0\|M1` | 0.52 [0.42, 0.61] | 0.61 [0.50, 0.72] | **0.23 [0.16, 0.31]** | yes |
| C-drift | 67 | 21 | `L-na\|S0\|M1` | 0.54 [0.44, 0.63] | 0.60 [0.49, 0.71] | **0.21 [0.13, 0.30]** | yes |
| D | 67 | 22 | `L-na\|S0\|M1` | 0.70 [0.57, 0.82] | 0.77 [0.63, 0.90] | **0.35 [0.26, 0.44]** | yes |
| D-drift | 67 | 19 | `L-na\|S1\|M1` | 0.67 [0.53, 0.80] | 0.76 [0.63, 0.90] | **0.37 [0.28, 0.45]** | yes |
| E | 67 | 23 | `L-na\|S0\|M1` | 0.63 [0.51, 0.73] | 0.65 [0.53, 0.76] | **0.30 [0.21, 0.37]** | yes |
| E-drift | 67 | 21 | `L-na\|S0\|M1` | 0.61 [0.50, 0.71] | 0.66 [0.54, 0.79] | **0.29 [0.22, 0.38]** | yes |

**Reading.** In every noise variant the best arm differs between circuits (17–23 distinct winners
out of 24 arms), and no fixed arm comes close to the per-circuit oracle: the shot-noise-corrected
regret of the best fixed arm is 0.21–0.44 decades (a factor 1.6–2.8 in MSE) and its CI excludes 0 in
all ten variants. The coherent-error regime B shows the largest gap (0.44) and the largest loss for
IBM's default B1 (0.89). This is the pattern H1 predicts; whether it holds on hardware is what D1.6/D1.7
test.

Figures: [`heatmaps/heatmap_<variant>.png`](heatmaps/) (PDF alongside); numbers: `heatmaps/h1_<variant>.md|json`;
per-cell values: `heatmaps/heatmap_<variant>_y.csv`.

## Finding for the lead: exponential ZNE (M2) is unstable (resolved 4 Dec 2026)

| Mitigation | Rows with a non-finite estimate | Rows capped at MSE = 4 (y = log10 4) |
|---|---|---|
| M0 (none) | 0 % | 0 % |
| M1 (TREX) | 0 % | 0 % |
| **M2 (TREX + ZNE, exponential fit)** | **20.3 %** | **36.4 %** |

The exponential extrapolator diverges or lands outside the physical range on observables whose
noisy values are close to 0. When it works, an M2 arm is often the per-circuit best (stars in the M2
columns); when it fails, it is the worst. This confirms the 28 Nov sample finding at scale and makes the
open decision (c) in the CHANGES file urgent: **decide before the QPU oracle batch (notebook step 8)**
whether to keep the pre-specified exponential extrapolator or use the fallback
`("exponential", "linear")` in `arms.py` (Arpitha's file; one line plus a test). Arms must not change
after hardware oracle data exist. The QPU pilot (step 6) includes one M2 arm per layout and can run first.

**Resolved (4 Dec 2026).** M2 now uses `("exponential", "linear")`: the Estimator uses the linear fit when the
exponential fit fails. Confirmed by the lead; locked by `tests/test_arms.py::test_zne_uses_exponential_with_linear_fallback`.
The 20.3 % / 36.4 % unstable M2 rows above come from this pilot, which ran with exponential only; D1.6 and the
D2.1 dataset use the fallback. Check on GHZ-4 (`F1-ghz-n04-s0000`, regime A, all 8 M2 arms): exponential only
5/8 at the error cap; with the fallback 0/8 (y from −2.80 to −4.98), and the 3 fits that already worked are unchanged.

## Comparison with hardware (D1.7, 4 Dec 2026)

| | Circuits | Distinct best arms | Cross-fitted regret | Regret of B1 |
|---|---|---|---|---|
| Simulation, regime A (this pilot) | 67 | 22 | 0.32 [0.23, 0.41] | 0.70 [0.57, 0.84] |
| **IBM hardware (`ibm_marrakesh`)** | 16 | 10 | **0.31 [0.18, 0.44]** | 0.75 [0.53, 1.01] |

Hardware details: [`../h1_hw.md`](../h1_hw.md), [`../heatmap_hw.png`](../heatmap_hw.png). The hardware set has only
16 circuits and one run per arm: an early signal, not the pre-registered test (48 circuits, Phase 2).

## Reproduce

```
qrace-data validate data/qrd_pilot
qrace-data summary data/qrd_pilot
qrace-eval heatmap --data data/qrd_pilot --regime B --out docs/cp1/pilot/heatmaps --crossfit 200
```