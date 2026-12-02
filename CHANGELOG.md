# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased] - Checkpoint 1 additions (28 Nov 2026; to be released as 0.2.0)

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
