# Contributing to Q-RACE

1. Work on a branch; open a pull request to `main`.
2. Every change comes with tests (`pytest -q`) and passes lint (`ruff check src tests`).
3. CI must be green and one review is required before merging (the lead reviews every PR).
4. Changes that alter results (arms, shot plan, noise regimes, features, data schema) are recorded in
   `CHANGELOG.md` and, if they affect the plan, in the Project Guide change box.
5. Never commit credentials (IBM Quantum API keys, `.env`, `qiskit-ibm.json`) or large generated data
   (`data/`, `*.qpy`). Hardware results and their provenance go under `qpu/` and are never deleted.
6. Dependencies: add them to `pyproject.toml` and regenerate the lock with
   `uv pip compile pyproject.toml --extra dev --extra data --extra plot --universal --python-version 3.11 -o requirements.lock`.
   Never use `pip freeze`.

Releases: bump `version` in `pyproject.toml`, `src/qrace/__init__.py`, `CITATION.cff` and `tests/test_import.py`,
update `CHANGELOG.md`, tag `vX.Y.Z`; the release workflow builds and attaches the wheel and sdist.

All contributors follow the IBM Quantum Community Code of Conduct.
