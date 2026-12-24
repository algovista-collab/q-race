# Paper

Every figure is produced by a script from stored data; no figure is edited by hand.

* `OUTLINE.md`: paper skeleton (D2.8): outline, methods draft, figure plan, CRediT draft.
* `figures/make_figures.py`: figures 1–4. Run from the repository root:
  `python paper/figures/make_figures.py` (add `--qrd <QRD v1 directory>` to rebuild
  `docs/cp2/sim_vs_hw/sim_vs_hw_y.csv` from the D2.1 training rows; the sealed rows are never read).
  Each figure is written as PNG and PDF, with a JSON file holding the numbers quoted in the text.

Planned figures: Project Guide §14.2 (8 figures); status in `OUTLINE.md`.
