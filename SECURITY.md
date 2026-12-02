# Security and credentials

* IBM Quantum API keys are personal. Save yours once with
  `QiskitRuntimeService.save_account(...)` on your own machine; Q-RACE reads it from there.
* Never paste a key into code, notebooks, issues, pull requests, Discord or a chat with an AI tool.
  `.env` and `qiskit-ibm.json` are git-ignored.
* If a key is exposed, revoke it immediately on quantum.cloud.ibm.com and create a new one; then tell
  the lead so the QPU log can be checked for unexpected usage.
* Report other security issues privately to the maintainers, not in a public issue.
