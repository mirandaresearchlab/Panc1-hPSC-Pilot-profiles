# 1. Quality control

Before we compare treatments, we check that the images and the single-cell profiles are reliable. A blurred image or a wrong cell outline gives wrong features, and no later step can repair it.

| Notebook | What it does |
|---|---|
| `01.dataset-qc-report.ipynb` | A report on the whole dataset: are the nucleus and cell outlines good enough? It grades data completeness, lighting, cell outlines and features PASS, WARN or FAIL, in one scorecard. Cell counts on the plate, replicate agreement and the TGFβ1 positive control are tested on the QCed profiles in `3.EDA`. |
| `02.qc.ipynb` | Checks every image and every cell, and adds two pass/fail columns: `Metadata_image_qc` (blurred or over-exposed images) and `Metadata_profile_qc` (bad cell outlines, found with coSMicQC). It then joins the 3 plates into one QC profile. |

The two notebooks are independent and can run in either order.

## Main findings

- **The outlines are usable after QC, but not clean** (notebook 01). The segmentation (Cellpose-SAM) separates touching nuclei well: only 2–6% of objects are merged nuclei. But 8–17% of objects are likely pieces of a cut nucleus, and 8.5–19% hold too little DNA (DNA spots, blebs, pieces of nuclei). The check for cut nuclei fails in all 6 groups, so the rerun rule asks for a new segmentation run.
- **Image QC:** 192 of 10,253 fields of view fail (blurred or over-exposed). A field of view is one position in a well, imaged in 5 channels (5 image files). They hold 1.8% of cells. Most are over-exposed Mito images of CL1 at 24h.
- **Profile QC, tuned per cell line** (notebook 02, sections 12–13). The limits of the coSMicQC paper do not suit these data: debris lowers the averages, and condition 3 then fails most healthy G2 cells. The tuned rule:
  - a debris rule: fail objects under 20 pixels across, or with less than 0.6 × (CL1) or 0.5 × (CL2) the G1 DNA.
  - coSMicQC on the other objects: condition 1 at z > 1.5, condition 2 at z < −2.0, condition 3 at z > 1.5, for both cell lines.
- 20–25% of CL1 objects and 14–17% of CL2 objects fail profile QC, about half of them debris. The rule keeps 92–97% of the healthy G1 and G2 cells, and removes 93–100% of the merged nuclei.
- 71–80% of CL1 cells and 83–85% of CL2 cells pass both checks.

## Input

- Single-cell profiles: `../0.prepare-profiles/results/single-cell-profiles/`. Each plate has a `<plate>.parquet` file, which both notebooks read, and a `<plate>_missing-values.csv` file, which notebook 01 reads.
- Plate layout: `../../data/metadata/` (`platemap.csv`, `ligands.csv`)
- The segmentation masks, through `../../data/sc-profiles/PALS-screen-profiles/`, and the raw images in `../../../../project-data/PALS-screen-data/`, for the example pictures.

## Results

All results are in `results/`.

| Path | Made by | Content |
|---|---|---|
| `qc_Panc1_hPSC_sc-profiles.parquet` | 02 | **The QC profile:** all 3 plates in one table, one row per cell, with all features. It adds the cell line, time point, treatment and both QC columns with their reasons. Keep the cells where `Metadata_image_qc` and `Metadata_profile_qc` are both `pass`. This is the input for preprocessing. |
| `quality-scorecard.csv` | 01 | The value and grade of each dataset check, per plate and cell line. |
| `profile-qc_limit-scan.csv` | 02 | The scan of the profile QC limits on the DMSO wells (section 12): share of G1, G2 and too-much-DNA objects that fail, for each setting. |
| `cache/` | 01 | Saved results of slow steps (a sample of 100 cells per well, and the segmentation measurements on 72 control images). Delete this folder to compute them again. |

## Run

```bash
sbatch _run.sbatch                     # both notebooks, in order
sbatch _run.sbatch 02.qc.ipynb         # one notebook
```

Notebook 01 needs about 200 GB of memory the first time it runs, so use Slurm, not the login node. Notebook 02 takes about 3 minutes. Logs go to `logs/`.
