# Data

All datasets needed to reproduce the results are shipped in this repository.
No download or external account is required.

## Files

| File | Rows | Description |
|---|---|---|
| `logbb_570_final.csv` | 570 | **The published dataset.** Columns: `compound`, `SMILES`, `logBB`, `split`, `source_index`. Split = `train` / `val` / `test` = 398 / 86 / 86; no missing values. |
| `PETBD_v20240912_selected.csv` | 1056 | Source dump as received from PETBD (`compound`, `SMILES`, `logBB`). Many rows have no experimental logBB. Read by `main.py` / `preprocess.py` via `config.DATA_PATH`. |

## How the curated dataset was produced

`logbb_570_final.csv` is a quality-controlled derivative of the 1056-record
source dump, produced by the cleaning rules in `preprocess.py`. It can be
rebuilt from the three split descriptor matrices with:

```bash
python export_final_dataset.py
```

The `SMILES` column matches `output/{train,val,test}_combined.csv` row by row.

## Descriptor matrices (shipped as input data)

Every model and validation script runs on the 1671-column descriptor matrices
in `output/`, which contain the 54 literature-defined `LIT_*` descriptors plus
calculated descriptors. They are **inputs**, not results, and cannot be rebuilt
from the shipped code alone:

| File | Rows |
|---|---|
| `output/train_combined.csv` | 398 |
| `output/val_combined.csv` | 86 |
| `output/test_combined.csv` | 86 |
| `output/data_with_descriptors_combined.csv` | 570 (full matrix) |

## Licence note

The source code is MIT licensed (see `LICENSE`). The dataset is a curated
derivative of **PETBD**; please cite the original PETBD publication when reusing
it. If you redistribute the raw 1056-record dump, confirm the source licence first.
