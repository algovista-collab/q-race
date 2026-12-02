# HPC job scripts

| Script | Deliverable | What it runs |
|---|---|---|
| `qrd_pilot.sbatch` | D1.5 | pilot simulation dataset: 104 training circuits × 10 noise variants × 24 arms, 200 array shards |

Set up once on the login node (same pinned versions as laptops and CI):

```bash
python3.12 -m venv $HOME/venvs/qrace && source $HOME/venvs/qrace/bin/activate
pip install -r requirements.lock && pip install -e . --no-deps && pytest -q
```

Before the full run, time one shard: `qrace-data run --suite pilot --variants all --shard 0 --num-shards 200 --out data/qrd_try`
and read `seconds_per_row` in `data/qrd_try/logs/`. Record it in `LOG.md` (D1.5 "done when").
