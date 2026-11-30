# 0. Prepare profiles

This module holds the single-cell profiles that the later modules read. It has no notebooks at the moment.

## Results

All results are in `results/`. The quality-control module (`1.quality-control`) reads `single-cell-profiles/`.

| Path | Content |
|---|---|
| `single-cell-profiles/<plate>.parquet` | One row per cell, one column per CellProfiler feature, for each of the three plates (1h, 4h and 24h). Each file is a link to the per-plate table that the workflow wrote for the current dataset: `../../data/sc-profiles/PALS-screen-profiles/<plate>/`. |
| `single-cell-profiles/<plate>_missing-values.csv` | The number of missing values in each column of the plate's parquet file, from the parquet metadata. |
| `v2-single-cell-profiles/` | The same tables from an earlier segmentation run (v2), kept for the comparison in `_report/`. No notebook reads them. |

`../../main.sh` makes these links and the missing-value tables for the dataset it is given, and saves the dataset name and path in `results/dataset.tsv`. They must be in `results/single-cell-profiles/` before the quality-control notebooks run.

## Run

```bash
sbatch _run.sbatch
```

The job runs every notebook of this module in order on Slurm. Logs go to `logs/`.
