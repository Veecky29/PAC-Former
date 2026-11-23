# pacformer_analysis

Reproduce (CPU, about 20 min, of which Traffic verification takes about 8 min):

    python3 make_analysis_figs.py all      # or: verify | stats | figs | plm | att | wts

Inputs are under `src/`:

- `PAC-Former/`: git clone of github.com/Veecky29/PAC-Former, checked out at 9efe642.
- `PACFormer-models/`: the release 20261118 checkpoints.
- `code/PACFormer/data/benchmark/*.csv`: the datasets, with checksums checked by `prepare_data.py`.

Outputs:

- `figures/*.png` (600 dpi), `figures/*.pdf` and `figures/*.svg`
- `tables/*.csv` and `tables/*.json`
