# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `qrace.baselines` and `qrace-eval baselines`: baselines B0-B5, each one's pick and regret for every
  circuit; B3 physics rule (predicted bias^2 + variance from ESP, idle and readout features); B4 from a
  separate calibration run (`--b4-data`) or from calibration circuits inside simulated data (`--b4-circuits`) (D2.3).
- `qrace.models` and `qrace-eval stage1`: Stage-1 model (LightGBM ensemble, 5 seeds; mu = mean, sigma =
  spread), leave-one-family-out / leave-one-regime-out / grouped k-fold evaluation with circuits grouped
  (F6 twins with their source, identical structures), comparison with ridge, random forest, B3, the best
  fixed arm and B1, bootstrap CIs, Wilcoxon test against the best fixed arm, uncertainty calibration curve (D2.4).
- Optional extra `ml` (`lightgbm`, `scikit-learn`), included in `all`; `requirements.lock` regenerated
  (only new packages added, existing pins unchanged).

## [0.2.0] - 2026-12-21 (code for D2.1)

### Added
- `qrace.features` (Arpitha): feature extractor v1, 37 features (arm, circuit, timing, hardware, physics) (D1.4).
- L-na now ranks candidate layouts by `layout_score` = ESP × exp(−idle decay with T2) (Arpitha, D1.3).
- `qrace.noise`: noise regimes A–E with drift variants; `RegimeSimulator` pads idle windows so that every
  arm is charged the same idle noise (D1.5).
- `qrace.data`: QRD row contract (schema 1.0), validation, Parquet storage, sealed held-out split (D1.5).
- `qrace.pipeline` and the `qrace-data` CLI: simulation dataset pipeline with per-task checkpoints;
  `slurm/qrd_pilot.sbatch` for the HPC pilot (D1.5); `slurm/iitj/` offline install and batch files for
  the IIT Jodhpur HPC; `QRACE_GIT_SHA` sets the provenance stamp when the code has no `.git` folder.
- `notebooks/QRACE_D1.6_D1.7_QPU.ipynb`: the Phase-1 QPU pilot, oracle batch and heatmap in one notebook (D1.6, D1.7).
- `qrace.probes`: observables and exact ideal values for ISA-twin probes (D1.3, D1.6).
- `qrace.qpu` and the `qrace-qpu` CLI: manifests, lead approval (SHA-256), dry run, submission,
  collection, calibration snapshots, QPU-minutes log (D1.6).
- `qrace.eval` and the `qrace-eval` CLI: oracle table, H1 statistics with bootstrap CIs, regret heatmap (D1.7).
- `docs/RELATED_WORK.md` (table v1), `PREREGISTRATION.md` (draft v0), `DATA_CARD.md` (draft) (D1.8).
- Optional extras `data`, `plot`, `all`; lint job, coverage, package build check; release workflow.

### Changed
- `requirements.lock` regenerated with the new extras (existing pins unchanged).
- `rustworkx` declared as a direct dependency (imported by `qrace.run`).

## [0.1.0] - 2026-11-26

### Added
- Repository, CI, pinned environment (D1.1); benchmark suite F1–F8 with Clifford twins and exact ideal
  values (D1.2); the 24 arms, equal-cost shot plan, layouts L-std / L-na and ISA twins (D1.3).
