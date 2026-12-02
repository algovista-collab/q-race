# D1.7: first hardware heatmap

`qrace-eval heatmap --data qpu/results --regime hw --out docs/cp1`

Outputs: `docs/cp1/heatmap_hw.png` and `.pdf` (figure), `heatmap_hw_y.csv` (table), `h1_hw.json` / `h1_hw.md`
(best fixed arm, its mean regret with a bootstrap CI, IBM-default regret, distinct winners).
