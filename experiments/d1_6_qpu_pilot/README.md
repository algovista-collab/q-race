# D1.6: QPU pilot and first oracle batch

Follow `qpu/README.md` step by step. Record here: backend, dates, manifest IDs, job IDs (or the path of `submission.json`), measured QPU seconds per evaluation, and the CP1 decision-gate outcome.

## Run record (4 Dec 2026)

- **Backend:** `ibm_marrakesh` (156 qubits, fractional gates off), Arpitha's account (Open Plan, 180-min offer)
- **Pilot:** `P1-pilot-20261204T150240Z-df7b27`, 10 circuits × 8 arms = 80 evaluations, 24 jobs, all DONE; snapshot `ibm_marrakesh-20261204T150641+0000-4044664b`
- **Measured cost:** 202.0 QPU s / 80 = **2.52 s per evaluation** (planning value 1.5 s)
- **Decision gate:** oracle estimate 16.16 min + 3.37 min used > 12-min Phase-1 cap → notebook stopped. The lead approved raising the Phase-1 cap to 20 min (Discord, 4 Dec). The gated manifest `P1-oracle1-20261204T151318Z-7619c5` was never approved or submitted.
- **Oracle batch:** `P1-oracle1-20261204T152125Z-1092fd`, 16 circuits × 24 arms = 384 evaluations, 72 jobs, all DONE; snapshot `ibm_marrakesh-20261204T152138+0000-60654f00`
- **QPU used in total:** 17.97 min (pilot 3.37, oracle ≈ 14.6)
- **Job IDs:** `qpu/runs/<manifest_id>/submission.json`; rows: `qpu/results/train/`; log: `qpu/QPU_LOG.csv`
- **Result (D1.7):** [`docs/cp1/h1_hw.md`](../../docs/cp1/h1_hw.md), [`docs/cp1/heatmap_hw.png`](../../docs/cp1/heatmap_hw.png)