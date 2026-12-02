# QPU runs: runbook for D1.6 (Phase 1) and later phases

Everything that touched a QPU lives here and is **never deleted**: manifests, approvals, submissions,
calibration snapshots, the QPU log and the hardware rows.

```
qpu/
├── manifests/P1/        reviewed and approved manifests (JSON)
├── runs/<manifest_id>/  submission.json: job IDs, per-circuit features, snapshot ID
├── snapshots/           calibration snapshot taken at every submission
├── results/             hardware QRD rows (Parquet, regime = "hw")
└── QPU_LOG.csv          every job: QPU seconds used, minutes used in total, minutes left
```

## Rules (Project Guide §10, enforced by `qrace-qpu`)

* Arpitha submits from her IBM Quantum account, **only after Sumit has approved the manifest**.
  `qrace-qpu submit` refuses unapproved manifests and manifests changed after approval.
* **Never** put the IBM Quantum API key in code, notebooks, Discord, GitHub or a chat with an AI tool.
  Save it once on your own machine with `QiskitRuntimeService.save_account(...)`.
* Every job first runs on a fake backend (`qrace-qpu dry-run`).
* Fractional gates off (`use_fractional_gates=False`, done by the CLI).
* Held-out families F7/F8 cannot be submitted before the freeze tag exists.
* Phase-1 budget: 12 minutes (planned 11.6). The QPU log is checked at every meeting.
* Phase-1 QPU use falls in QAMP's trial period: it runs only with Arpitha's agreement.

## Phase 1 step by step (target: heatmap ready for the 12 Dec rehearsal, CP1 talk on 16 Dec)

**Easiest route:** `notebooks/QRACE_D1.6_D1.7_QPU.ipynb` runs the steps below in order (it calls the same
`qrace.qpu` functions); Arpitha types only her API key and instance CRN, Sumit types APPROVE twice.

| Step | Who | Command | Result |
|---|---|---|---|
| 1. Write the two manifests | M | `qrace-qpu plan --backend <ibm_name>` | `manifests/P1/P1-pilot-*.json` (10 circuits × 8 arms = 80 evaluations, est. 2.0 min) and `P1-oracle1-*.json` (16 × 24 = 384, est. 9.6 min) |
| 2. Open a pull request with the manifests | M | git | Sumit reviews circuits, arms, jobs, minutes |
| 3. Approve the pilot manifest | L | `qrace-qpu approve qpu/manifests/P1/P1-pilot-....json --reviewer "Sumit Tapas Chongder"` | review block with SHA-256 |
| 4. Dry run | M | `qrace-qpu dry-run <pilot manifest>` | same code on `FakeMarrakesh`, no QPU time |
| 5. Submit the pilot | M | `qrace-qpu submit <pilot manifest> --backend <ibm_name> --confirm` | `runs/<id>/submission.json`, snapshot |
| 6. Collect | M | `qrace-qpu collect qpu/runs/<id>` then `qrace-qpu status` | `results/*.parquet`, QPU log |
| 7. Measure cost per evaluation | M+L | seconds = sum of `usage_seconds` in the log / 80 | decide: keep T0, rescale the plan if > 1.5 s |
| 8. Rebuild the oracle manifest with the measured cost | M | `qrace-qpu plan --backend <ibm_name> --seconds-per-eval <measured>` | new oracle manifest (re-approve, steps 2–6) |
| 9. Heatmap and H1 numbers (D1.7) | M | `qrace-eval heatmap --data qpu/results --regime hw --out docs/cp1` | `docs/cp1/heatmap_hw.png/.pdf`, `h1_hw.md` |

If step 7 shows more than 1.5 s per evaluation, the CP1 decision gate applies (Deliverables v1.4 §1):
the lead rescales the Phase 2–3 budget before more QPU time is spent.

## Equal cost on hardware

Jobs are grouped by (arm, number of measurement bases), because the Estimator applies one set of
options per job and the equal-cost shot plan depends on the number of bases. TREX calibration runs once
per job and is shared by the circuits in it; `shots_total` apportions it. Jobs go out in a seeded random
order, so arms are interleaved and calibration drift affects them alike.
