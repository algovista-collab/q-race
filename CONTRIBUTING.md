# Contributing to qrace

Thank you for helping. This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Set up

```bash
git clone https://github.com/algovista-collab/q-race
cd q-race
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock
pip install -e . --no-deps
pytest -q
```

## Making a change

1. Open an issue first for anything larger than a small fix, so we can agree on the approach.
2. Create a branch from `main`: `git switch -c short-description`.
3. Write the code **and its tests**. Every module has tests in `tests/`; a change without a test will not be merged.
4. Run the checks locally:
   ```bash
   pytest -q
   ruff check --select E9,F src tests
   ```
5. Open a pull request and fill in the template. CI must be green.

## Rules that keep the research sound

- **Equal cost.** Every arm must use the same shot budget (`qrace.arms.shot_plan`). Do not add shots to one arm.
- **Seeds.** Anything random (transpiler, simulator, circuit generation) takes an explicit seed.
- **Held-out families.** Code must never read F7/F8 simulation rows for training or tuning before the freeze.
- **Native gates only.** Circuits run with fractional gates off (`cz, rz, sx, x`); `run.check_native` enforces this.
- **Secrets.** Never commit an IBM Quantum token, `qiskit-ibm.json`, `.env` or HPC passwords.

## Style

- Python 3.11+, type hints, line length 120.
- A docstring for every module, class and public function, saying what it does and why.
- Feature names start with `f_` (data contract).

## Reporting bugs

Use the bug report form under *Issues*. Include your OS, Python version, `pip freeze | grep qiskit` and a minimal script that shows the problem.
