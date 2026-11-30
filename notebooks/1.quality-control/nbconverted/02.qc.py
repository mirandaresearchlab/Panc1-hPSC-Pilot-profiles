#!/usr/bin/env python
# coding: utf-8

# # Quality control of images and single cells
# 
# **Question:** which images and which cells are good enough to keep for the analysis?
# 
# **Answer: 71–80% of CL1 cells and 83–85% of CL2 cells pass both checks. The limits of the coSMicQC paper do not suit these data, so we tuned the profile QC rule per cell line (section 12). The tuned rule removes debris and merged nuclei, and keeps the healthy G1 and G2 cells.**
# 
# - **Image QC:** 192 of 10,253 images are blurred or over-exposed. They hold 1.8% of all cells. Most are over-exposed Mito images of CL1 at 24h.
# - **Profile QC:** 20–25% of CL1 cells and 14–17% of CL2 cells fail. About half of them are debris: objects too small, or with too little DNA, to be one nucleus (7–15% of all objects). The rest are merged nuclei and irregular outlines.
# - **Healthy cells kept:** the tuned rule fails 4–8% of the G1 cells and 3–8% of the G2 cells. With the limits of the paper, condition 3 failed 69–93% of the G2 cells.
# 
# This notebook checks the data at two levels, and adds one pass/fail column for each level:
# 
# | Level | What can go wrong | Column |
# |---|---|---|
# | **Image** | The image is blurred, or over-exposed (pixels at the camera's maximum) | `Metadata_image_qc` |
# | **Profile** (single cell) | The segmentation drew a wrong outline, for example two nuclei in one cell | `Metadata_profile_qc` |
# 
# At the end, the notebook joins the 3 plates into one table, the **QC profile**, with all features and both QC columns. It removes no cell from the table. Keep the cells where both columns are `pass`.
# 
# The notebook has three parts: A. image QC (sections 2–4), B. profile QC (sections 5–12), C. the QC profile (section 13).
# 
# | Term | Meaning |
# |---|---|
# | Site, image | One field of view in a well (9 per well), imaged in 5 channels. In this notebook, an "image" means this set of 5 channel images. Each plate has 3,420 of them (17,100 image files). |
# | Object | One nucleus, with its cell, as the segmentation found it. Ideally, one object is one cell. |
# | MAD | Median absolute deviation: a measure of spread that a few extreme values do not move. |
# | z-score | How far a value lies from the group average, in standard deviations. |
# | G1, G2 | Cells with one set of DNA (G1), and cells that copied their DNA, with two sets (G2). |
# | CL1, CL2 | The two cell lines, in columns 1–12 and 13–24. |
# 
# ## Setup
# 
# Run with `_run.sbatch` (about 3 minutes).

# In[1]:


import os
import pathlib
import shutil

n_threads = 8
os.environ["POLARS_MAX_THREADS"] = str(n_threads)
os.environ["OMP_NUM_THREADS"] = str(n_threads)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import duckdb
import polars as pl
import seaborn as sns
from cosmicqc import analyze
from PIL import Image
from scipy import ndimage as ndi


# In[2]:


seed = 0

profiles_dir = pathlib.Path("../0.prepare-profiles/results/single-cell-profiles").resolve(strict=True)
metadata_dir = pathlib.Path("../../data/metadata").resolve(strict=True)
cellprofiler_dir = pathlib.Path("../../data/sc-profiles/PALS-screen-profiles").resolve(strict=True)
images_dir = pathlib.Path("../../../../project-data/PALS-screen-data").resolve(strict=True)

# the QC profile: all plates in one table, with the QC columns added
results_dir = pathlib.Path("results").resolve()
results_dir.mkdir(parents=True, exist_ok=True)
qc_profile_path = results_dir / "qc_Panc1_hPSC_sc-profiles.parquet"

# DuckDB writes the QC profile without holding it in memory; data that does not fit spills to tmp_dir
duckdb_memory_limit = "64GB"
tmp_dir = pathlib.Path("tmp").resolve()

# image QC: a channel is blurred if its focus measure is more than 5 MADs below the other images of its
# plate and cell line, and over-exposed if more than 1% of its pixels are at the camera's maximum
channels = ["DNA", "RNA", "AGP", "ER", "Mito"]
channel_wavelength = {"DNA": 405, "RNA": 488, "AGP": 561, "Mito": 638, "ER": 730}
blur_limit = -5
saturation_limit = 1

# the 4 measurements, with the names CellProfiler uses in our tables
mass_displacement = "Nuclei_Intensity_MassDisplacement_CorrDNA"
nucleus_dna = "Nuclei_Intensity_IntegratedIntensity_CorrDNA"
nucleus_solidity = "Nuclei_AreaShape_Solidity"
cell_dna = "Cells_Intensity_IntegratedIntensity_CorrDNA"

# the rules of the paper: a positive limit marks high values, a negative limit marks low values
conditions = {
    "under_segmented_nuclei": {mass_displacement: 0.05, nucleus_dna: 1.5},
    "poorly_segmented_nuclei": {nucleus_solidity: -1.6},
    "under_segmented_cells": {cell_dna: 0.5},
}

# the same rules with the numbers printed in panel A of Figure 2
conditions_panel_a = {
    "under_segmented_nuclei": {mass_displacement: 0.05, nucleus_dna: 1.15},
    "poorly_segmented_nuclei": {nucleus_solidity: -1.16},
    "under_segmented_cells": {cell_dna: 0.5},
}

condition_names = list(conditions)

# the profile QC rule, tuned per cell line on the DMSO wells (section 12):
# 1. the debris rule removes objects that are too small, or hold too little DNA, to be one nucleus
debris_rules = {
    "CL1": {"min_diameter_px": 20, "min_dna_vs_first_peak": 0.6},
    "CL2": {"min_diameter_px": 20, "min_dna_vs_first_peak": 0.5},
}
# 2. coSMicQC then runs on the other objects (z-scores per plate and cell line), with these limits
tuned_conditions = {
    "CL1": {
        "under_segmented_nuclei": {mass_displacement: 0.05, nucleus_dna: 1.5},
        "poorly_segmented_nuclei": {nucleus_solidity: -2.0},
        "under_segmented_cells": {cell_dna: 1.5},
    },
    "CL2": {
        "under_segmented_nuclei": {mass_displacement: 0.05, nucleus_dna: 1.5},
        "poorly_segmented_nuclei": {nucleus_solidity: -2.0},
        "under_segmented_cells": {cell_dna: 1.5},
    },
}
# the reason for a failed profile, in plain words
condition_reasons = {
    "debris": "small object or too little DNA",
    "under_segmented_nuclei": "merged nuclei",
    "poorly_segmented_nuclei": "irregular nucleus outline",
    "under_segmented_cells": "cell outline holds other nuclei",
}
condition_titles = {
    "under_segmented_nuclei": "1. Under-segmented nuclei",
    "poorly_segmented_nuclei": "2. Poorly segmented nuclei",
    "under_segmented_cells": "3. Under-segmented cells",
}

# fixed order and colors: the same as in notebook 01
plate_order = ["1h", "4h", "24h"]
line_order = ["CL1", "CL2"]
line_colors = {"CL1": "#6250d6", "CL2": "#eda100"}
plate_colors = {"1h": "#2a78d6", "4h": "#eb6834", "24h": "#1baf7a"}
limit_color = "#e34948"
guide_color = "#52514e"



def in_time_order(table):
    """Sort a table by cell line, then by plate in time order."""
    order = pl.col("plate").replace_strict({time: i for i, time in enumerate(plate_order)}, return_dtype=pl.Int64)
    return table.sort("cell_line", order)


# figure style for print: figure sizes are the size on paper (7.2 in = full page width), text is 6-9 pt
sns.set_theme(style="ticks")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6.5, "legend.title_fontsize": 7, "figure.titlesize": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
})
pl.Config.set_tbl_rows(40)
pl.Config.set_tbl_cols(-1)
pl.Config.set_fmt_str_lengths(50)


# ## 1. Load the profiles
# 
# **Pass if:** every cell has a well label and the 4 measurements that coSMicQC uses.

# In[3]:


plate_files = {path.stem.split("_")[3]: path for path in sorted(profiles_dir.glob("*.parquet"))}
plate_names = {time: plate_files[time].stem for time in plate_order}

columns = [
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Site",
    "Metadata_Acquisition",
    "Metadata_ObjectNumber",
    "Nuclei_AreaShape_Area",
    "Nuclei_Location_Center_X",
    "Nuclei_Location_Center_Y",
    mass_displacement,
    nucleus_dna,
    nucleus_solidity,
    cell_dna,
]

platemap = pl.read_csv(metadata_dir / "platemap.csv", infer_schema_length=0).select(
    pl.col("Well").alias("Metadata_Well"),
    pl.col("Compound ID").alias("compound"),
)
ligands = (
    pl.read_csv(metadata_dir / "ligands.csv", infer_schema_length=0)
    .select(pl.col("destination well").alias("well"), pl.col("Treatment").alias("ligand"))
    .filter(pl.col("well").is_not_null())
    .with_columns((pl.col("well").str.slice(0, 1) + pl.col("well").str.slice(1).str.zfill(2)).alias("Metadata_Well"))
    .drop("well")
)
wells = (
    platemap.join(ligands, on="Metadata_Well", how="left")
    .with_columns(
        pl.col("Metadata_Well").str.slice(0, 1).alias("row"),
        pl.col("Metadata_Well").str.slice(1).cast(pl.Int64).alias("column"),
    )
    .with_columns(
        # the design is mirrored: columns 1-12 are CL1, columns 13-24 are CL2
        pl.when(pl.col("column") <= 12).then(pl.lit("CL1")).otherwise(pl.lit("CL2")).alias("cell_line"),
        (pl.col("row").is_in(["A", "P"]) | pl.col("column").is_in([1, 24])).alias("edge"),
        pl.when(pl.col("compound") != "DMSO")
        .then(pl.lit("compound"))
        .when(pl.col("ligand").is_not_null())
        .then(pl.lit("ligand"))
        .otherwise(pl.lit("control"))
        .alias("well_type"),
        pl.when(pl.col("compound") != "DMSO")
        .then(pl.col("compound"))
        .when(pl.col("ligand").is_not_null())
        .then(pl.col("ligand"))
        .otherwise(pl.lit("DMSO"))
        .alias("treatment"),
    )
    .select("Metadata_Well", "cell_line", "edge", "well_type", "treatment")
)

cells = (
    pl.concat(
        [
            pl.scan_parquet(plate_files[time]).select(columns).with_columns(pl.lit(time).alias("plate")).collect()
            for time in plate_order
        ]
    )
    .join(wells, on="Metadata_Well", how="left")
    .with_row_index("row_id")
)

measurements = [mass_displacement, nucleus_dna, nucleus_solidity, cell_dna]
checks = cells.select(
    *[pl.col(name).is_null().sum().alias(f"null {name}") for name in measurements],
    *[pl.col(name).is_nan().sum().alias(f"nan {name}") for name in measurements],
    pl.col("cell_line").is_null().sum().alias("cells without a well"),
)
if sum(checks.row(0)):
    raise ValueError(f"Missing values: {checks.to_dicts()[0]}")
key = ["plate", "Metadata_Acquisition", "Metadata_ObjectNumber"]
if cells.select(key).is_duplicated().any():
    raise ValueError("Each row must be one cell: plate, image and object number must be unique")

print(f"{cells.height:,} cells, no missing values in the 4 measurements")
in_time_order(cells.group_by("plate", "cell_line").agg(pl.len().alias("cells"), pl.col("Metadata_Well").n_unique().alias("wells")))


# **Result: PASS.** The data hold 3,589,150 cells, none with missing values, and 190 wells per plate and cell line.

# # Part A: image QC
# 
# ## 2. Are the images sharp?
# 
# A blurred image changes texture and granularity features, and it can look like a treatment effect. CellProfiler measured the focus of every image and channel. We call a channel **blurred** if its focus is more than 5 MADs below the other images of the same plate and cell line.

# In[4]:


def robust_z(column, by):
    """Distance from the group median, in units of the group's spread (MAD)."""
    median = pl.col(column).median().over(by)
    mad = (pl.col(column) - median).abs().median().over(by) * 1.4826
    return (pl.col(column) - median) / mad


# one row per image: its quality measurements are the same for every cell in it
quality_columns = [f"Image_ImageQuality_{measure}_{ch}" for measure in ("PowerLogLogSlope", "MaxIntensity", "PercentMaximal") for ch in channels]
sites = (
    pl.concat(
        [
            pl.scan_parquet(plate_files[time])
            .select("Metadata_Well", "Metadata_Acquisition", *quality_columns)
            .unique("Metadata_Acquisition")
            .with_columns(pl.lit(time).alias("plate"))
            .collect()
            for time in plate_order
        ]
    )
    .join(wells.select("Metadata_Well", "cell_line"), on="Metadata_Well", how="left")
    # a fixed row order, so that the random examples below are the same in every run
    .sort("plate", "Metadata_Acquisition")
)
sites = sites.with_columns(
    *[(robust_z(f"Image_ImageQuality_PowerLogLogSlope_{ch}", ["plate", "cell_line"]) < blur_limit).alias(f"blurred_{ch}") for ch in channels]
)
focus = pl.concat(
    [sites.select("plate", pl.lit(ch).alias("channel"), pl.col(f"Image_ImageQuality_PowerLogLogSlope_{ch}").alias("focus")) for ch in channels]
)
fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.0), sharey=True, layout="constrained")
for ax, ch in zip(axes, channels):
    sns.boxplot(
        data=focus.filter(pl.col("channel") == ch).to_pandas(), x="plate", y="focus", hue="plate",
        order=plate_order, palette=plate_colors, ax=ax, fliersize=0.5, linewidth=0.6, legend=False,
    )
    ax.set(title=ch, xlabel="")
axes[0].set_ylabel("Focus measure\n(lower = more blurred)")
plt.show()

# blurred images: in total, and per channel
in_time_order(
    sites.group_by("plate", "cell_line").agg(
        pl.len().alias("images"),
        pl.any_horizontal([f"blurred_{ch}" for ch in channels]).sum().alias("blurred"),
        *[pl.col(f"blurred_{ch}").sum().alias(ch) for ch in channels],
    )
)


# **Result: 64 of 10,253 images are blurred (0–1.6% per plate and cell line).**
# 
# - Most blurred images are in CL2 at 24h (27) and CL1 at 1h (17), and most of them are in the DNA, RNA or AGP channel.
# - Apart from these images, the focus is similar across plates.
# - The examples in section 4 show that the focus measure also catches images with a large out-of-focus object or debris. A few flagged images look sharp at this zoom.

# ## 3. Are the images over-exposed?
# 
# A pixel at the camera's maximum cannot get any brighter, so real differences in brightness are lost. We call a channel **over-exposed** if more than 1% of its pixels are at the maximum.

# In[5]:


# PercentMaximal counts pixels at the image's own maximum, so it only means saturation
# when that maximum is close to the top of the camera range
sites = sites.with_columns(
    *[
        ((pl.col(f"Image_ImageQuality_MaxIntensity_{ch}") >= 0.99) & (pl.col(f"Image_ImageQuality_PercentMaximal_{ch}") > saturation_limit)).alias(f"saturated_{ch}")
        for ch in channels
    ]
)
# over-exposed images: in total, and per channel
in_time_order(
    sites.group_by("plate", "cell_line").agg(
        pl.len().alias("images"),
        pl.any_horizontal([f"saturated_{ch}" for ch in channels]).sum().alias("over-exposed"),
        *[pl.col(f"saturated_{ch}").sum().alias(ch) for ch in channels],
    )
)


# **Result: 145 images are over-exposed.**
# 
# - 108 of them are Mito images of CL1 at 24h (6.3% of those images), where dense clumps of cells are very bright. All other groups have at most 17.
# - Over-exposure in one channel mostly affects the brightness features of that channel. `Metadata_image_qc_reason` names the channel, so a later analysis can choose to keep these images.

# ## 4. Image QC result
# 
# An image **fails** if any channel is blurred or over-exposed. All cells in that image then get `fail` in `Metadata_image_qc`, and `Metadata_image_qc_reason` gives the reason.
# 
# The examples show the middle of each image. Red marks pixels at the camera's maximum. The two tables after the examples count the failed images and cells.

# In[6]:


def channel_list(prefix):
    """The channels where a flag is set, for example "DNA, Mito"; empty if none."""
    return pl.concat_str([pl.when(pl.col(f"{prefix}_{ch}")).then(pl.lit(ch)) for ch in channels], separator=", ", ignore_nulls=True)


sites = sites.with_columns(channel_list("blurred").alias("blurred_channels"), channel_list("saturated").alias("saturated_channels"))
sites = sites.with_columns(
    pl.concat_str(
        [
            pl.when(pl.col("blurred_channels") != "").then(pl.format("blurred ({})", "blurred_channels")),
            pl.when(pl.col("saturated_channels") != "").then(pl.format("over-exposed ({})", "saturated_channels")),
        ],
        separator="; ",
        ignore_nulls=True,
    ).alias("image_qc_reason")
).with_columns(pl.when(pl.col("image_qc_reason") == "").then(pl.lit("pass")).otherwise(pl.lit("fail")).alias("image_qc"))

cells = cells.join(sites.select("plate", "Metadata_Acquisition", "image_qc", "image_qc_reason"), on=["plate", "Metadata_Acquisition"], how="left")
if cells["image_qc"].null_count():
    raise ValueError("Some cells have no image QC result")

failure_type = (
    pl.when((pl.col("blurred_channels") != "") & (pl.col("saturated_channels") != ""))
    .then(pl.lit("blurred and over-exposed"))
    .when(pl.col("blurred_channels") != "")
    .then(pl.lit("blurred"))
    .otherwise(pl.lit("over-exposed"))
)


def read_tiff(path):
    """Read one TIFF file as an array."""
    return np.array(Image.open(path)).astype(float)


def show_images(title, examples, crop=600):
    """Show the middle of each example image; red marks pixels at the camera's maximum."""
    if examples.is_empty():
        print(f"{title}: no images")
        return
    fig, axes = plt.subplots(1, len(examples), figsize=(1.8 * len(examples), 2.1))
    for ax, example in zip(np.atleast_1d(axes), examples.iter_rows(named=True)):
        channel = example["channel"]
        image = read_tiff(images_dir / plate_names[example["plate"]] / f"{example['Metadata_Acquisition']}_Fluorescence_{channel_wavelength[channel]}_nm_Ex.tiff")
        y, x = (np.array(image.shape) - crop) // 2
        window = image[y : y + crop, x : x + crop]
        low, high = np.percentile(window, [1, 99.8])
        rgb = np.dstack([np.clip((window - low) / (high - low), 0, 1)] * 3)
        rgb[window >= 0.99 * 65535] = (1, 0, 0)
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(f"{example['plate']} {example['cell_line']}, {channel}\n{example['Metadata_Acquisition']}", fontsize=5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.show()


blurred = sites.filter(pl.col("blurred_channels") != "").sample(n=min(4, (sites["blurred_channels"] != "").sum()), seed=seed)
blurred = blurred.with_columns(pl.col("blurred_channels").str.split(", ").list.first().alias("channel"))
sharp = pl.concat(
    [
        sites.filter((pl.col("image_qc") == "pass") & (pl.col("plate") == row["plate"]) & (pl.col("cell_line") == row["cell_line"]))
        .sample(n=1, seed=seed + i)
        .with_columns(pl.lit(row["channel"]).alias("channel"))
        for i, row in enumerate(blurred.iter_rows(named=True))
    ]
)
over_exposed = sites.filter(pl.col("saturated_channels") != "").sample(n=min(4, (sites["saturated_channels"] != "").sum()), seed=seed)
over_exposed = over_exposed.with_columns(pl.col("saturated_channels").str.split(", ").list.first().alias("channel"))

show_images("Failed: blurred", blurred)
show_images("Passed: a sharp image of the same plate, cell line and channel", sharp)
show_images("Failed: over-exposed (red = pixels at the camera's maximum)", over_exposed)


# In[7]:


# images and cells that fail image QC, per plate and cell line
in_time_order(
    cells.group_by("plate", "cell_line").agg(
        pl.col("Metadata_Acquisition").n_unique().alias("images"),
        pl.col("Metadata_Acquisition").filter(pl.col("image_qc") == "fail").n_unique().alias("failed images"),
        pl.len().alias("cells"),
        (pl.col("image_qc") == "fail").sum().alias("cells in failed images"),
        (100 * (pl.col("image_qc") == "fail").mean()).round(2).alias("% of cells"),
    )
)


# In[8]:


# why the images fail
sites.filter(pl.col("image_qc") == "fail").group_by(failure_type.alias("failed images")).len().sort("len", descending=True)


# **Result: 192 images fail (128 over-exposed, 47 blurred, 17 both). They hold 64,552 cells, 1.8% of all cells.**
# 
# - CL1 at 24h loses the most: 5.7% of its cells, nearly all because of over-exposed Mito images. All other groups lose 0.4–1.6%.
# - **Blurred examples:** a large out-of-focus object, softly blurred nuclei, and a bright streak of debris across the image. One example looks sharp at this zoom, so the blur check also removes a few good images.
# - **Over-exposed examples:** bright clumps of cells with large saturated areas in the Mito channel, and the debris streak in the DNA channel.

# # Part B: profile QC
# 
# ## 5. Run coSMicQC
# 
# coSMicQC flags a cell when a measurement lies far from the average of its plate and cell line. We use the rules from Figure 2 of the coSMicQC paper ([bioRxiv](https://www.biorxiv.org/content/10.1101/2025.10.14.682427v2)):
# 
# | Condition | Looks for | Flag if |
# |---|---|---|
# | 1. Under-segmented nuclei | Two or more nuclei in one outline | DNA off-center (z > 0.05) **and** high nucleus DNA (z > 1.5) |
# | 2. Poorly segmented nuclei | Debris, or a nucleus cut in pieces | Rough nucleus outline (solidity z < -1.6) |
# | 3. Under-segmented cells | One cell outline that holds other nuclei | High DNA in the whole cell (z > 0.5) |
# 
# - We compute the z-scores per plate and cell line, because the two lines have different normal shapes. Section 11 compares this choice with z-scores over the whole plate.
# - Panel A of Figure 2 prints 1.15 and -1.16. The paper text and the authors' code use 1.5 and -1.6, so we use those.
# - coSMicQC checks the outlines of all cells, including the cells in failed images.
# 
# The code below marks each cell with one True/False column per condition, with the limits of the paper. Sections 6–11 test whether these marks are right. Section 12 tunes the limits per cell line, and section 13 sets the final rule.

# In[9]:


def flag_cells(table, rules, group_columns):
    """Run coSMicQC on each group of cells, and add one True/False column per condition."""
    results = []
    for _, group in table.group_by(group_columns, maintain_order=True):
        labeled = analyze.label_outliers(df=group.select(measurements).to_pandas(), feature_thresholds=rules)
        labeled = pd.DataFrame(labeled)
        if len(labeled) != group.height:
            raise ValueError("coSMicQC returned a different number of cells")
        marks = {name: labeled[f"Metadata_cqc_{name}_is_outlier"].to_numpy() for name in rules}
        results.append(group.select("row_id").with_columns(pl.Series(name, values) for name, values in marks.items()))
    marked = table.join(pl.concat(results), on="row_id", how="left")
    return marked.with_columns(pl.any_horizontal(list(rules)).alias("failed_qc"))


cells = flag_cells(cells, conditions, ["plate", "cell_line"])
print(cells.select(*condition_names, "failed_qc").mean().with_columns(pl.all() * 100).to_dicts()[0])


# ## 6. How many cells fail?
# 
# In the coSMicQC paper, 4–38% of cells failed. We also expect more failures in crowded wells.

# In[10]:


rates = in_time_order(
    cells.group_by("plate", "cell_line").agg(pl.len().alias("cells"), *[(pl.col(name).mean() * 100).round(1) for name in [*condition_names, "failed_qc"]])
)
overlap = (
    cells.with_columns(pl.sum_horizontal(condition_names).alias("n_failed"))
    .group_by("cell_line", "n_failed")
    .len()
    .with_columns((100 * pl.col("len") / pl.col("len").sum().over("cell_line")).round(1).alias("percent"))
    .sort("cell_line", "n_failed")
)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True, layout="constrained")
width = 0.38
for ax, name in zip(axes, condition_names):
    for offset, line in zip((-width / 2, width / 2), line_order):
        values = [rates.filter((pl.col("plate") == time) & (pl.col("cell_line") == line))[name].item() for time in plate_order]
        ax.bar(np.arange(3) + offset, values, width * 0.92, color=line_colors[line], label=line)
    ax.set(title=condition_titles[name], xticks=range(3), xticklabels=plate_order, xlabel="Plate")
axes[0].set_ylabel("Cells that fail (%)")
axes[0].legend(title="Cell line")
plt.show()
rates


# In[11]:


# how many of the 3 conditions each cell fails
overlap


# **Result: in the expected range.** 25.9–31.2% of cells fail at least one condition. Condition 3 flags the most cells (20.8–26.1%). Condition 1 flags 2.0–3.6%, and condition 2 flags 6.5–8.1%.

# ## 7. Where do the DNA limits sit?
# 
# Conditions 1 and 3 flag high DNA. A healthy G2 cell has twice the DNA of a G1 cell. So a limit below 2 times the G1 peak flags healthy cells.
# 
# **Pass if:** the condition 1 limit lies above 2 times the G1 peak.

# In[12]:


def first_peak(values):
    """Position of the tallest peak of the DNA signal, on a log2 scale (the same as notebook 01)."""
    counts, bin_edges = np.histogram(values, bins=120, range=(5, 12))
    smooth = ndi.gaussian_filter1d(counts.astype(float), 1.5)
    return bin_edges[np.argmax(smooth)] + (bin_edges[1] - bin_edges[0]) / 2


rows = []
for time in plate_order:
    for line in line_order:
        group = cells.filter((pl.col("plate") == time) & (pl.col("cell_line") == line))
        peak = 2 ** first_peak(np.log2(group[nucleus_dna].to_numpy()))
        cell_peak = 2 ** first_peak(np.log2(group[cell_dna].to_numpy()))
        rows.append(
            {
                "plate": time,
                "cell_line": line,
                "first_peak": peak,
                "first_peak_cell": cell_peak,
                "average_dna": group[nucleus_dna].mean(),
                "average_vs_first_peak": group[nucleus_dna].mean() / peak,
                "condition_1_limit_vs_first_peak": (group[nucleus_dna].mean() + 1.5 * group[nucleus_dna].std(ddof=0)) / peak,
                "condition_3_limit_vs_first_peak": (group[cell_dna].mean() + 0.5 * group[cell_dna].std(ddof=0)) / cell_peak,
            }
        )
peaks = pl.DataFrame(rows)

cells = cells.join(peaks.select("plate", "cell_line", "first_peak"), on=["plate", "cell_line"]).with_columns(
    (pl.col(nucleus_dna) / pl.col("first_peak")).alias("dna_vs_first_peak")
)

# what each DNA peak most likely holds, at its position on the log2 scale
dna_peaks = {0: "G1", 1: "G2", np.log2(3): "3×", 2: "4×"}


def label_dna_peaks(ax):
    """Mark the expected DNA peaks, and the region of pieces and debris, at the top of a panel."""
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    for position, label in dna_peaks.items():
        ax.axvline(position, color=guide_color, ls=":", lw=0.6)
        ax.text(position, 0.98, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.5, color=guide_color)
    ax.text(-1.8, 0.98, "pieces,\ndebris", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.5, color=guide_color)


bins = np.arange(-3, 3.2, 0.05)
peaks.select("plate", "cell_line", pl.col("^.*vs_first_peak$").round(2))


# **Result: PASS for condition 1, FAIL for condition 3 in both cell lines.**
# 
# - The condition 1 limit lies at 2.5–2.7 times the G1 peak in CL1, and at 2.4–2.5 times in CL2. Both are above the G2 peak.
# - The condition 3 limit lies at 1.70–1.81 times the G1 peak in CL1, and at 1.58–1.65 times in CL2. Both are below the G2 peak, so condition 3 flags healthy G2 cells.
# - The limits are low because the small objects with too little DNA lower the average of each plate and cell line.

# ## 8. Which DNA groups fail?
# 
# A good rule flags the objects outside the two peaks, and keeps the peaks.
# 
# | DNA group (× G1 peak) | Likely content |
# |---|---|
# | Too little (below 0.7) | Pieces of nuclei, debris |
# | First peak (0.8–1.25) | Healthy G1 cells |
# | Second peak (1.6–2.5) | Healthy G2 cells |
# | Too much (above 2.8) | Merged nuclei |

# In[13]:


cells = cells.with_columns(
    pl.when(pl.col("dna_vs_first_peak") < 0.7)
    .then(pl.lit("1 too little"))
    .when(pl.col("dna_vs_first_peak").is_between(0.8, 1.25))
    .then(pl.lit("2 first peak"))
    .when(pl.col("dna_vs_first_peak").is_between(1.6, 2.5))
    .then(pl.lit("3 second peak"))
    .when(pl.col("dna_vs_first_peak") > 2.8)
    .then(pl.lit("4 too much"))
    .otherwise(pl.lit("between groups"))
    .alias("dna_group")
)
dna_groups = in_time_order(
    cells.filter(pl.col("dna_group") != "between groups")
    .group_by("cell_line", "plate", "dna_group")
    .agg((100 * pl.col("failed_qc").mean()).round(1).alias("failed"))
    .pivot(on="dna_group", index=["cell_line", "plate"], values="failed", sort_columns=True)
)
# share of cells that fail QC (%), per DNA group
dna_groups


# In[14]:


shares = in_time_order(
    cells.group_by("cell_line", "plate", "dna_group")
    .len()
    .with_columns((100 * pl.col("len") / pl.col("len").sum().over("cell_line", "plate")).round(1).alias("percent"))
    .pivot(on="dna_group", index=["cell_line", "plate"], values="percent", sort_columns=True)
)
# share of all cells in each DNA group (%)
shares


# In[15]:


# which condition fails the cells of the second peak?
second_peak = in_time_order(
    cells.filter(pl.col("dna_group") == "3 second peak")
    .group_by("cell_line", "plate")
    .agg(pl.len().alias("cells"), *[(pl.col(name).mean() * 100).round(1) for name in condition_names])
)
# cells in the second peak: share that fail each condition (%)
second_peak


# In[16]:


# which condition fails the objects with too much DNA (likely merged nuclei)?
too_much = in_time_order(
    cells.filter(pl.col("dna_group") == "4 too much")
    .group_by("cell_line", "plate")
    .agg(pl.len().alias("cells"), *[(pl.col(name).mean() * 100).round(1) for name in condition_names])
)
# cells with too much DNA: share that fail each condition (%)
too_much


# **Result: FAIL for G2 cells in both cell lines.**
# 
# - Too much DNA: 4.3–6.0% of CL1 objects and 2.3–2.8% of CL2 objects. All of them fail.
# - First peak: 5.6–11.8% fail.
# - Second peak: 71.1–89.1% fail in CL1, and 85.3–93.9% in CL2.
# - **Condition 3 causes the G2 failures.** It fails 69.1–88.1% of CL1 G2 cells and 84.4–93.3% of CL2 G2 cells.
# - Too little DNA: only 3.0–9.5% fail. So the QC keeps most small objects.

# ## 9. Do flagged cells look wrong?
# 
# The figure shows eight random control cells per group. Yellow = nucleus outline, magenta = cell outline.

# In[17]:


def plate_masks(time):
    """Folder with the masks of one plate."""
    plate = plate_names[time]
    run_dir = pathlib.Path((cellprofiler_dir / plate / "DONE").read_text().strip())
    return run_dir / "masks" / plate


def edge_of(mask):
    """Pixels on the edge of one object."""
    return mask & ~ndi.binary_erosion(mask, iterations=1, border_value=1)


def show_examples(groups, n_columns=8, half=80):
    """Draw random cells from each named group: one row per group."""
    fig, axes = plt.subplots(len(groups), n_columns, figsize=(7.2, 1.0 * len(groups)))
    for row, (title, selection) in enumerate(groups.items()):
        # a fixed row order, so that the random examples are the same in every run
        picks = selection.sort("plate", "Metadata_Acquisition", "Metadata_ObjectNumber").sample(n=min(n_columns, selection.height), seed=seed)
        for column in range(n_columns):
            ax = axes[row, column]
            ax.axis("off")
            if column == 0:
                ax.text(0, 1.04, f"{title} ({selection.height:,} cells)", transform=ax.transAxes, fontsize=6.5, fontweight="bold")
            if column >= picks.height:
                continue
            cell = picks.row(column, named=True)
            time, site, number = cell["plate"], cell["Metadata_Acquisition"], cell["Metadata_ObjectNumber"]
            dna = read_tiff(images_dir / plate_names[time] / f"{site}_Fluorescence_405_nm_Ex.tiff")
            nuclei = read_tiff(plate_masks(time) / f"{site}_Nuclei.tiff")
            whole_cells = read_tiff(plate_masks(time) / f"{site}_Cells.tiff")
            y = int(np.clip(cell["Nuclei_Location_Center_Y"], half, dna.shape[0] - half))
            x = int(np.clip(cell["Nuclei_Location_Center_X"], half, dna.shape[1] - half))
            window = (slice(y - half, y + half), slice(x - half, x + half))
            low, high = np.percentile(dna[window], [1, 99.8])
            gray = np.clip((dna[window] - low) / (high - low), 0, 1)
            rgb = np.dstack([gray] * 3)
            rgb[edge_of(whole_cells[window] == number)] = (1, 0.1, 0.9)
            rgb[edge_of(nuclei[window] == number)] = (1, 0.85, 0)
            ax.imshow(rgb)
    # fixed spacing: tight_layout shrinks the images to fit the long row titles
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.9, wspace=0.06, hspace=0.3)
    plt.show()


control = cells.filter(pl.col("well_type") == "control")
only_one = pl.sum_horizontal(condition_names) == 1
show_examples(
    {
        "Passed QC": control.filter(~pl.col("failed_qc")),
        "Failed condition 1, DNA in the second peak": control.filter(pl.col("under_segmented_nuclei") & (pl.col("dna_group") == "3 second peak")),
        "Failed condition 1, too much DNA": control.filter(pl.col("under_segmented_nuclei") & (pl.col("dna_group") == "4 too much")),
        "Failed condition 2 only": control.filter(pl.col("poorly_segmented_nuclei") & only_one),
        "Failed condition 3 only": control.filter(pl.col("under_segmented_cells") & only_one),
    }
)


# **Result: condition 2 looks right. Condition 3 does not. Condition 1 finds bright single nuclei more than merged nuclei.**
# 
# - **Condition 1, too much DNA:** mostly single large or very bright nuclei. Few clumps of nuclei are left, because the segmentation separates touching nuclei.
# - **Condition 2 only:** mostly two touching nuclei in one outline, or a small ragged object. Correct.
# - **Condition 3 only:** mostly single normal nuclei, so false alarms.
# - **Passed QC:** mostly one nucleus per cell, but some passed objects are very small.

# ## 10. Do the DNA peaks survive QC?
# 
# **Pass if:** removing the failed cells removes the objects outside the peaks, and keeps both peaks.
# 
# The table counts the objects with too little DNA and the objects in the second peak, before and after QC with all 3 conditions. Section 12 draws the DNA curves, next to the final rule.

# In[18]:


in_time_order(cells.group_by("cell_line", "plate").agg(
    (100 * (pl.col("dna_vs_first_peak") < 0.7).mean()).round(1).alias("too_little_dna_before"),
    (100 * (pl.col("dna_vs_first_peak") < 0.7).filter(~pl.col("failed_qc")).mean()).round(1).alias("too_little_dna_after"),
    (100 * pl.col("dna_vs_first_peak").is_between(1.6, 2.5).mean()).round(1).alias("second_peak_before"),
    (100 * pl.col("dna_vs_first_peak").is_between(1.6, 2.5).filter(~pl.col("failed_qc")).mean()).round(1).alias("second_peak_after"),
))


# **Result: FAIL for both cell lines.**
# 
# - The G2 peak almost disappears: from 19–25% of objects to 1.5–9.9%.
# - The share of objects with too little DNA rises after QC (from 9–19% to 12–25%), because QC removes other objects and keeps these.

# ## 11. Do our choices change the result?
# 
# We repeat the analysis with the panel A limits (1.15 and -1.16), and with z-scores over the whole plate.

# In[19]:


versions = {
    "1.5 and -1.6, per cell line": None,
    "1.15 and -1.16, per cell line": flag_cells(cells.select(columns + ["row_id", "plate", "cell_line"]), conditions_panel_a, ["plate", "cell_line"]),
    "1.5 and -1.6, whole plate": flag_cells(cells.select(columns + ["row_id", "plate", "cell_line"]), conditions, ["plate"]),
}
extra = cells.select("row_id", "dna_group")
rows = []
for version, table in versions.items():
    table = cells if table is None else table.join(extra, on="row_id")
    summary = table.group_by("cell_line").agg(
        *[(pl.col(name).mean() * 100).round(1) for name in [*condition_names, "failed_qc"]],
        (100 * pl.col("failed_qc").filter(pl.col("dna_group") == "1 too little").mean()).round(1).alias("too_little_dna_failed"),
        (100 * pl.col("failed_qc").filter(pl.col("dna_group") == "3 second peak").mean()).round(1).alias("second_peak_failed"),
    )
    rows.append(summary.with_columns(pl.lit(version).alias("version")))
pl.concat(rows).select("version", pl.exclude("version")).sort("cell_line", "version")


# **Result: the choice of z-scores matters for CL1, not for CL2.** With z-scores per cell line, 78–79% of the CL1 G2 cells fail with both sets of limits. With z-scores over the whole plate, 13% fail. In CL2, 89–100% of the G2 cells fail with all three choices.

# ## 12. Tune the rule per cell line
# 
# Sections 7–11 show two problems with the limits of the paper:
# 
# - 9–19% of the objects are small objects with too little DNA (debris, pieces of nuclei). The conditions remove few of them.
# - These objects lower the average DNA of each plate and cell line. So the z-score limits move down, and condition 3 flags healthy G2 cells.
# 
# We fix both in two steps, and choose the limits on the **DMSO wells** only:
# 
# 1. **Debris rule:** remove objects under 20 pixels across, or with less DNA than a set share of the G1 peak.
# 2. **coSMicQC on the other objects:** compute the z-scores without the debris, and choose the limits of conditions 2 and 3.
# 
# The DNA groups of section 8 are the internal control. G1 and G2 objects are healthy and should pass. Objects above 2.8 times the G1 peak are most likely merged nuclei and should fail.
# 
# **Pass if:** under 5% of the G1 and G2 objects fail, and most objects with too much DNA fail.

# In[20]:


# 1. debris rule: how many objects each limit removes, and how many G1 and G2 objects it hits
diameter = 2 * (pl.col("Nuclei_AreaShape_Area") / np.pi).sqrt()
debris_scan = []
for line in line_order:
    group = cells.filter(pl.col("cell_line") == line)
    for min_dna in (0.5, 0.6, 0.7):
        flag = group.select(((diameter < 20) | (pl.col("dna_vs_first_peak") < min_dna)).alias("flag"), "dna_group")
        debris_scan.append({
            "cell_line": line, "rule": f"under 20 px or under {min_dna}x G1 DNA",
            "objects removed (%)": round(100 * flag["flag"].mean(), 1),
            "G1 objects removed (%)": round(100 * flag.filter(pl.col("dna_group") == "2 first peak")["flag"].mean(), 2),
            "G2 objects removed (%)": round(100 * flag.filter(pl.col("dna_group") == "3 second peak")["flag"].mean(), 2),
        })
pl.DataFrame(debris_scan)


# In[21]:


# 2. the limits of conditions 2 and 3, on the objects that the debris rule keeps (DMSO wells)
def zscore(column):
    """z-score within each plate and cell line, as coSMicQC computes it (population SD)."""
    return (pl.col(column) - pl.col(column).mean().over("plate", "cell_line")) / pl.col(column).std(ddof=0).over("plate", "cell_line")


debris_expr = pl.lit(False)
for line, rule in debris_rules.items():
    debris_expr = pl.when(pl.col("cell_line") == line).then(
        (diameter < rule["min_diameter_px"]) | (pl.col("dna_vs_first_peak") < rule["min_dna_vs_first_peak"])
    ).otherwise(debris_expr)
cells = cells.with_columns(debris_expr.alias("debris"))
kept = cells.filter(~pl.col("debris")).with_columns(
    zscore(mass_displacement).alias("z_mass"), zscore(nucleus_dna).alias("z_dna"),
    zscore(nucleus_solidity).alias("z_solidity"), zscore(cell_dna).alias("z_cell_dna"),
)
kept_dmso = kept.filter(pl.col("well_type") == "control")

limit_scan = []
for solidity_limit in (-1.6, -2.0, -2.5, -3.0):
    for cell_dna_limit in (0.5, 1.0, 1.5, 2.0, None):
        fail = ((pl.col("z_mass") > 0.05) & (pl.col("z_dna") > 1.5)) | (pl.col("z_solidity") < solidity_limit)
        if cell_dna_limit is not None:
            fail = fail | (pl.col("z_cell_dna") > cell_dna_limit)
        for line in line_order:
            group = kept_dmso.filter(pl.col("cell_line") == line).with_columns(fail.alias("fail"))
            share = lambda name: round(100 * group.filter(pl.col("dna_group") == name)["fail"].mean(), 1)  # noqa: E731
            limit_scan.append({
                "cell_line": line, "condition 2 (solidity z <)": solidity_limit,
                "condition 3 (cell DNA z >)": "off" if cell_dna_limit is None else str(cell_dna_limit),
                "fail (%)": round(100 * group["fail"].mean(), 1),
                "G1 fail (%)": share("2 first peak"), "G2 fail (%)": share("3 second peak"),
                "too much DNA fail (%)": share("4 too much"),
            })
limit_scan = pl.DataFrame(limit_scan)
limit_scan.write_csv(results_dir / "profile-qc_limit-scan.csv")
# the 3 best settings per cell line that keep G1 and G2 failures under 5% (the full scan is in the CSV)
(
    limit_scan.filter((pl.col("G1 fail (%)") < 5) & (pl.col("G2 fail (%)") < 5))
    .sort("cell_line", "too much DNA fail (%)", descending=[False, True])
    .group_by("cell_line", maintain_order=True)
    .head(3)
)


# The DNA groups cannot judge condition 2 alone: two touching G1 nuclei in one outline hold as much DNA as one G2 nucleus. So we also look at the cells. The figure shows random DMSO objects in five rows. The first row shows the objects of the debris rule. The next three rows show bands of the solidity z-score. The last row shows the CL1 objects that condition 3 no longer flags.

# In[22]:


kept_control = kept_dmso
show_examples({
    "debris rule": cells.filter(pl.col("debris") & (pl.col("well_type") == "control")),
    "solidity z -2.0 to -1.6 (pass)": kept_control.filter(pl.col("z_solidity").is_between(-2.0, -1.6)),
    "solidity z -2.5 to -2.0 (fail)": kept_control.filter(pl.col("z_solidity").is_between(-2.5, -2.0)),
    "solidity z below -2.5 (fail)": kept_control.filter(pl.col("z_solidity") < -2.5),
    "CL1, cell DNA z 0.5 to 1.5 (pass)": kept_control.filter((pl.col("cell_line") == "CL1") & pl.col("z_cell_dna").is_between(0.5, 1.5)),
})


# **Result: PASS, with one trade-off in CL1.**
# 
# - **Debris rule:** the rule "under 20 pixels or under 0.6 × G1 DNA" removes 13% of CL1 objects and 9% of CL2 objects in the DMSO wells. It removes no G1 or G2 object. In the images, the removed CL1 objects are small pieces next to other nuclei, so we use 0.6 for CL1. In CL2, many objects between 0.5 and 0.6 × G1 look like whole, dim nuclei, so we use 0.5 for CL2 (8% of CL2 objects).
# - **Condition 3:** we compute the z-scores without the debris, and set condition 2 at z < −2.0. Then a condition 3 limit of z > 1.5 fails 4.5–6% of the G1 and G2 objects in the DMSO wells. It catches 96% (CL1) and 99.8% (CL2) of the objects with too much DNA. Without condition 3, only 57–68% of them fail. The CL1 cells that z > 1.5 no longer flags look like single normal nuclei.
# - **Condition 2:** the solidity z-score flags G1 and G2 objects at about the same rate, so the DNA groups cannot choose its limit. In the images, objects between −2.0 and −1.6 are mostly normal bean- or kidney-shaped nuclei. Below −2.0, notched, cut and merged outlines become common. So we use z < −2.0 for both cell lines.
# - **Trade-off:** with z < −2.0, CL1 fails about 6% of its G2 objects, a little over the 5% goal. A limit of −2.5 would meet the goal, but it would also keep many of the notched and merged outlines in the images.
# - The table above shows the 3 best settings per cell line with under 5% G1 and G2 failures. The full scan is in `results/profile-qc_limit-scan.csv`.

# ## 13. The profile QC rule
# 
# The rule has two parts, set in the settings at the top:
# 
# | Part | CL1 | CL2 |
# |---|---|---|
# | Debris rule: fail if the nucleus is under 20 pixels across, or holds less DNA than | 0.6 × G1 peak | 0.5 × G1 peak |
# | Condition 1 (merged nuclei): DNA off-center (z > 0.05) and high nucleus DNA | z > 1.5 | z > 1.5 |
# | Condition 2 (irregular nucleus outline): low solidity | z < −2.0 | z < −2.0 |
# | Condition 3 (cell outline holds other nuclei): high DNA in the whole cell | z > 1.5 | z > 1.5 |
# 
# coSMicQC computes the z-scores per plate and cell line, on the objects that the debris rule keeps. A cell **fails** if the debris rule or any condition flags it. It then gets `fail` in `Metadata_profile_qc`, and `Metadata_profile_qc_reason` gives the reasons.
# 
# **Pass if:** the rule removes the debris and most objects with too much DNA, keeps the G1 and G2 peaks in both cell lines, and fails treated cells at a rate close to DMSO.
# 
# **Reading the DNA plot:**
# 
# - Grey: all objects.
# - Dashed red: the objects that pass the 3 conditions with the limits of the paper (section 10).
# - Solid: the objects that pass the tuned rule of the cell line.
# - G1 and G2 mark one and two DNA sets. 3× is most likely a G1 and a G2 nucleus merged into one outline. 4× is two G2 nuclei merged, or one polyploid nucleus.
# - Objects below 0.7 times G1 are pieces of nuclei or debris.
# 
# After the DNA plot, a table compares the failure rate of each treatment with DMSO, and a figure shows example cells.

# In[23]:


# coSMicQC with the tuned limits, on the objects that the debris rule keeps (debris would lower the averages)
tuned = []
for line, rules in tuned_conditions.items():
    subset = cells.filter((pl.col("cell_line") == line) & ~pl.col("debris")).select(columns + ["row_id", "plate", "cell_line"])
    flagged = flag_cells(subset, rules, ["plate", "cell_line"])
    tuned.append(flagged.select("row_id", *[pl.col(name).alias(f"tuned_{name}") for name in condition_names]))
cells = cells.join(pl.concat(tuned), on="row_id", how="left").with_columns(pl.col("^tuned_.*$").fill_null(False))
cells = cells.with_columns((pl.col("debris") | pl.any_horizontal([f"tuned_{name}" for name in condition_names])).alias("remove"))
cells = cells.with_columns(
    pl.when(pl.col("remove")).then(pl.lit("fail")).otherwise(pl.lit("pass")).alias("profile_qc"),
    pl.concat_str(
        [pl.when(pl.col("debris")).then(pl.lit(condition_reasons["debris"]))]
        + [pl.when(pl.col(f"tuned_{name}")).then(pl.lit(condition_reasons[name])) for name in condition_names],
        separator="; ",
        ignore_nulls=True,
    ).alias("profile_qc_reason"),
)

dna_group_names = ["1 too little", "2 first peak", "3 second peak", "4 too much"]
removed = in_time_order(
    cells.group_by("cell_line", "plate").agg(
        pl.len().alias("cells"),
        (100 * pl.col("debris").mean()).round(1).alias("debris"),
        (100 * pl.col("remove").mean()).round(1).alias("removed"),
        *[(100 * pl.col("remove").filter(pl.col("dna_group") == group).mean()).round(1).alias(f"removed, {group[2:]}") for group in dna_group_names],
    )
)

# DNA content of all objects, of the objects that pass the paper limits (section 10), and of the objects that pass the tuned rule
fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.8), sharex=True, layout="constrained")
for row, line in enumerate(line_order):
    for column, time in enumerate(plate_order):
        ax = axes[row, column]
        group = cells.filter((pl.col("plate") == time) & (pl.col("cell_line") == line))
        ax.hist(np.log2(group["dna_vs_first_peak"].to_numpy()), bins=bins, histtype="step", lw=0.8, color=guide_color)
        ax.hist(np.log2(group.filter(~pl.col("failed_qc"))["dna_vs_first_peak"].to_numpy()), bins=bins, histtype="step", lw=0.9, ls="--", color=limit_color)
        ax.hist(np.log2(group.filter(~pl.col("remove"))["dna_vs_first_peak"].to_numpy()), bins=bins, histtype="step", lw=1.1, color=line_colors[line])
        label_dna_peaks(ax)
        ax.set_title(f"{line}, {time}")
        ax.set_yticks([])
for ax in axes[1]:
    ax.set_xlabel("Total DNA, log2, relative to the first peak")
for ax in axes[:, 0]:
    ax.set_ylabel("Number of objects")
fig.legend(
    handles=[plt.Line2D([], [], color=guide_color, lw=0.8, label="all objects"),
             plt.Line2D([], [], color=limit_color, lw=0.9, ls="--", label="pass the paper limits"),
             *[plt.Line2D([], [], color=line_colors[l], lw=1.1, label=f"pass the tuned {l} rule") for l in line_order]],
    loc="lower center", bbox_to_anchor=(0.5, -0.07), ncols=4,
)
plt.show()

# cells marked for removal (%)
removed


# In[24]:


# compare each treatment with the control wells of the same plate and cell line
by_treatment = (
    cells.group_by("plate", "cell_line", "treatment", "well_type")
    .agg(pl.len().alias("cells"), (100 * pl.col("remove").mean()).alias("removed"))
    .filter(pl.col("cells") >= 500)
)
control_removed = by_treatment.filter(pl.col("well_type") == "control").select("plate", "cell_line", pl.col("removed").alias("control_removed"))
shift = (
    by_treatment.filter(pl.col("well_type") != "control")
    .join(control_removed, on=["plate", "cell_line"])
    .with_columns((pl.col("removed") - pl.col("control_removed")).alias("difference"))
)
print(f"difference from DMSO (points): median {shift['difference'].abs().median():.1f}, largest {shift['difference'].abs().max():.1f}")
shift.sort(pl.col("difference").abs(), descending=True).head(6).select("plate", "cell_line", "treatment", "cells", pl.col("removed").round(1), pl.col("control_removed").round(1), pl.col("difference").round(1))


# In[25]:


# example cells for each cell line: random control cells that pass or fail profile QC
control = cells.filter(pl.col("well_type") == "control")
show_examples({
    f"{line}: {qc}": control.filter((pl.col("cell_line") == line) & (pl.col("profile_qc") == qc))
    for line in line_order for qc in ["pass", "fail"]
})


# **Result: PASS.**
# 
# - The tuned rule fails 19.6–24.9% of CL1 objects and 14.2–17.0% of CL2 objects. The debris rule alone removes 10.3–15.4% (CL1) and 6.6–8.9% (CL2).
# - **Debris removed:** 84–85% of the CL1 objects and 70–74% of the CL2 objects with less than 0.7 × G1 DNA.
# - **Merged nuclei removed:** 93–98% of the CL1 objects and 99.6–100% of the CL2 objects with too much DNA.
# - **Healthy cells kept:** the rule fails 4.2–5.0% (CL1) and 3.9–7.6% (CL2) of the G1 objects. It fails 5.2–6.8% (CL1) and 2.7–7.5% (CL2) of the G2 objects. Both peaks stay in the DNA plot, and the 3× and 4× bumps and the debris tail are gone.
# - **Example cells:** passed cells hold one nucleus each. Failed cells are small pieces, irregular or notched nuclei, and touching or merged nuclei.
# - Treated cells fail at a rate close to DMSO (median difference 0.6 points). The exceptions are CBK600005 (32.7% against 12.9%) and CBK200566 (20.5% against 12.9%) at 24h in CL2. These treatments may make more small objects, for example pieces of dying nuclei. Check these wells before filtering.

# # Part C: the QC profile
# 
# ## 14. Save the QC profile
# 
# We join the 3 plates into one table, `results/qc_Panc1_hPSC_sc-profiles.parquet`. It keeps every cell and every column of the profiles, and adds these columns at the front:
# 
# | Column | Content |
# |---|---|
# | `Metadata_cell_line`, `Metadata_time_point` | CL1 or CL2, and 1h, 4h or 24h |
# | `Metadata_treatment`, `Metadata_well_type` | The compound or ligand (DMSO for controls), and compound, ligand or control |
# | `Metadata_image_qc`, `Metadata_image_qc_reason` | `pass` or `fail`, and the reason (Part A) |
# | `Metadata_profile_qc`, `Metadata_profile_qc_reason` | `pass` or `fail`, and the reason (Part B) |
# 
# **Pass if:** the QC profile has one row per cell of the 3 plates, and every cell has both QC results.

# In[26]:


keys = ["Metadata_Plate", "Metadata_Acquisition", "Metadata_ObjectNumber"]
qc_columns = cells.select(
    *keys,
    pl.col("cell_line").alias("Metadata_cell_line"),
    pl.col("plate").alias("Metadata_time_point"),
    pl.col("treatment").alias("Metadata_treatment"),
    pl.col("well_type").alias("Metadata_well_type"),
    pl.col("image_qc").alias("Metadata_image_qc"),
    pl.col("image_qc_reason").alias("Metadata_image_qc_reason"),
    pl.col("profile_qc").alias("Metadata_profile_qc"),
    pl.col("profile_qc_reason").alias("Metadata_profile_qc_reason"),
)
if qc_columns.select(keys).is_duplicated().any():
    raise ValueError("Plate, image and object number must identify one cell")
new_columns = [name for name in qc_columns.columns if name not in keys]
profile_paths = "[" + ", ".join(f"'{plate_files[time]}'" for time in plate_order) + "]"

# write to a .partial file first, so an interrupted run never leaves a file that looks finished
partial = qc_profile_path.with_name(qc_profile_path.name + ".partial")
partial.unlink(missing_ok=True)
tmp_dir.mkdir(parents=True, exist_ok=True)
with duckdb.connect() as con:
    con.execute(f"SET memory_limit = '{duckdb_memory_limit}'")
    con.execute(f"SET threads = {n_threads}")
    con.execute(f"SET temp_directory = '{tmp_dir}'")
    con.execute("SET enable_progress_bar = false")
    con.register("qc", qc_columns.to_arrow())
    con.execute(f"""
        COPY (
            SELECT {", ".join(f"qc.{name}" for name in new_columns)}, profiles.*
            FROM read_parquet({profile_paths}) AS profiles
            JOIN qc USING ({", ".join(keys)})
        )
        TO '{partial}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 10000)
    """)
partial.replace(qc_profile_path)
shutil.rmtree(tmp_dir, ignore_errors=True)

# check the file: one row per cell, all columns, and a QC result for every cell
schema = pl.scan_parquet(qc_profile_path).collect_schema()
n_columns = len(pl.scan_parquet(plate_files["1h"]).collect_schema())
qc_summary = (
    pl.scan_parquet(qc_profile_path)
    .group_by("Metadata_cell_line", "Metadata_time_point", "Metadata_image_qc", "Metadata_profile_qc")
    .len()
    .collect()
)
if qc_summary["len"].sum() != cells.height or len(schema) != n_columns + len(new_columns):
    raise ValueError("The QC profile does not have one row per cell and all columns")
if qc_summary.select(pl.col("Metadata_image_qc", "Metadata_profile_qc").null_count()).sum_horizontal().item():
    raise ValueError("Some cells have no QC result")

print(f"{qc_profile_path.name}: {qc_summary['len'].sum():,} cells, {len(schema):,} columns, {qc_profile_path.stat().st_size / 2**30:.1f} GiB")
(
    qc_summary.group_by("Metadata_cell_line", "Metadata_time_point")
    .agg(
        pl.col("len").sum().alias("cells"),
        (100 * pl.col("len").filter(pl.col("Metadata_image_qc") == "fail").sum() / pl.col("len").sum()).round(2).alias("% fail image QC"),
        (100 * pl.col("len").filter(pl.col("Metadata_profile_qc") == "fail").sum() / pl.col("len").sum()).round(1).alias("% fail profile QC"),
        (100 * pl.col("len").filter((pl.col("Metadata_image_qc") == "pass") & (pl.col("Metadata_profile_qc") == "pass")).sum() / pl.col("len").sum()).round(1).alias("% pass both"),
    )
    .with_columns(pl.col("Metadata_time_point").replace_strict({time: i for i, time in enumerate(plate_order)}, return_dtype=pl.Int64).alias("order"))
    .sort("Metadata_cell_line", "order")
    .drop("order")
)


# **Result: PASS.**
# 
# - The QC profile holds all 3,589,150 cells and 4,058 columns (72.8 GiB): the 4,050 columns of the profiles plus 8 new columns.
# - Every cell has both QC results. 70.9–79.5% of CL1 cells and 82.5–84.6% of CL2 cells pass both checks.

# ## Summary
# 
# - **Data:** 3,589,150 single objects from 3 plates (1h, 4h and 24h) and 2 cell lines.
# - **Image QC:** an image fails if a channel is blurred (focus more than 5 MADs below its plate and cell line) or over-exposed (over 1% of pixels at the camera's maximum). 192 images fail, and they hold 1.8% of cells.
# - **Profile QC, tuned per cell line on the DMSO wells (sections 12–13):**
#   - Debris rule: an object fails if its nucleus is under 20 pixels across, or holds less than 0.6 × (CL1) or 0.5 × (CL2) the G1 DNA.
#   - coSMicQC on the other objects, for both cell lines: condition 1 at z > 1.5 (as in the paper), condition 2 at z < −2.0, and condition 3 at z > 1.5.
#   - 14–25% of objects fail, about half of them debris. The rule keeps 92–97% of the healthy G1 and G2 cells, and removes 93–100% of the merged nuclei.
# - **Output:** `results/qc_Panc1_hPSC_sc-profiles.parquet`, one table for all plates. Keep the cells where `Metadata_image_qc` and `Metadata_profile_qc` are both `pass` (71–85% of cells), then preprocess.
# - **Caveats:**
#   - The blur check removes a few sharp images.
#   - We tuned the limits on this dataset, with the DNA groups as the control. We set condition 2 from the images, because DNA cannot show a shape error.
#   - The debris rule also removes some small whole nuclei, mostly in CL1.
# - **Still open:** check the CBK600005 and CBK200566 wells at 24h in CL2, where more objects fail than in DMSO.
