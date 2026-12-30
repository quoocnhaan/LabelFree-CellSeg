---
license: cc-by-nc-4.0
task_categories:
  - image-segmentation
tags:
  - cell-segmentation
  - microscopy
  - phase-contrast
  - instance-segmentation
  - cellpose
  - bioimaging
  - label-free
size_categories:
  - 1K<n<10K
pretty_name: LabelFree-CellSeg (v0)
---

# LabelFree-CellSeg (v0)

**LabelFree-CellSeg (v0)** is a cleaned, single-class, non-overlapping label-free cell instance segmentation dataset combining **Glioma C6 v1.2** with the cleanly labelled subset of **LIVECell**.

It exists to provide a consistent, high-precision phase-contrast microscopy training and evaluation set for fine-tuning **Cellpose** (`cpsam_v2`, Cellpose v4.3) and COCO-compatible instance segmentation models. Glioma C6 alone contains only 75 images (30 training), whereas raw LIVECell contains annotation defects that conflict with dense whole-field cell segmentation—including 118 images annotated twice within a split, 30 images duplicated across `train` and `val`, duplicate ("twin") polygons drawn on the same cell, nearly empty images, and large unlabelled cell clumps deliberately left blank by annotators. LabelFree-CellSeg combines both sources under one unified labelling rule using deterministic whole-image filtering, without redrawing any outlines or adding any model-generated pseudo-labels.

## Summary

- **Scope:** Unstained (label-free) 2D phase-contrast microscopy only.
- **Task:** Single-class cell instance segmentation (`cell`).
- **Version:** `v0`.
- **Total size:** **1,775 images**, **527,741 cell instances** (~689 MB on disk) across **9 cell lines** (`C6`, `A172`, `BT-474`, `BV-2`, `Huh7`, `MCF7`, `SH-SY5Y`, `SK-OV-3`, `SkBr3`).
- **Cleaning principle:** Remove defective LIVECell images whole using deterministic, model-free rules. **No outlines were redrawn, no manual relabelling was performed, and no labels were added by a model.**
- **Format:** Native-resolution 8-bit greyscale TIFFs (`<id>.tif`) paired with non-overlapping 16-bit unsigned integer label masks (`<id>_masks.tif`, `0` = background, `1..N` = cells), pixel-exact COCO JSONs per split (`annotations/instances_<split>.json`), per-image `metadata.csv`, `filter_report.json`, and the reproducible builder script (`scripts/build_dataset.py`).
- **Licence:** **CC BY-NC 4.0** (non-commercial only, with attribution to both source datasets).

---

## Sources

LabelFree-CellSeg (v0) is derived exclusively from two publicly available **CC BY-NC 4.0** datasets:

1. **Glioma C6 v1.2** (75 images, 12,028 cell instances retained)
   - **Zenodo record (v1.2):** Ilyukhin et al. (2025), *Glioma C6 dataset for cell segmentation* (v1.2), Zenodo — https://zenodo.org/records/17352019 (version DOI: `10.5281/zenodo.17352019`; concept DOI for all versions: `10.5281/zenodo.15012665`, superseding v1.0 record `15012666`).
   - **Paper:** Malashin et al. (2026), *Glioma C6: a novel dataset for training and benchmarking cell segmentation*, *Machine Vision and Applications*, 37(6), Article 140 — https://doi.org/10.1007/s00138-026-01898-7 (preprint: https://arxiv.org/abs/2511.07286).
   - **Imaging:** Rat C6 glioma cells (ATCC CCL-107), BestScope BS-2092 phase-contrast microscope, 10x and 20x objectives, `2592 x 1944` px.
   - **Licence:** CC BY-NC 4.0.

2. **LIVECell** (1,700 images, 515,713 cell instances retained out of 5,387 raw JSON records / 5,239 unique images / 1,662,447 raw annotations)
   - **Paper:** Edlund et al. (2021), *LIVECell—A large-scale dataset for label-free live cell segmentation*, *Nature Methods*, 18(9), 1038–1045 — https://doi.org/10.1038/s41592-021-01249-6.
   - **Repository:** https://github.com/sartorius-research/LIVECell
   - **Imaging:** Eight human/mouse cell lines (`A172`, `BT-474`, `BV-2`, `Huh7`, `MCF7`, `SH-SY5Y`, `SK-OV-3`, `SkBr3`), Sartorius Incucyte S3 phase-contrast microscopy, 10x objective, `704 x 520` px (`1.243 µm/px`).
   - **Licence:** CC BY-NC 4.0.

---

## Licence and Non-Commercial Notice

Both upstream datasets — **Glioma C6 v1.2** (`CC BY-NC 4.0`) and **LIVECell** (`CC BY-NC 4.0`) — are released under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** licence (https://creativecommons.org/licenses/by-nc/4.0/).

Accordingly, **LabelFree-CellSeg (v0)** is distributed under **CC BY-NC 4.0** for **non-commercial use only**, with attribution to both the Glioma C6 authors and the LIVECell (Sartorius) authors. Because the LIVECell licence terms explicitly state that non-commercial restrictions extend to models trained on the dataset, any model weights trained or fine-tuned on LabelFree-CellSeg must also be treated as **non-commercial**.

---

## What Was Changed

All transformations are deterministic and reproducible via `scripts/build_dataset.py`. **No cell boundaries were redrawn, no manual relabelling was done, and no labels were added or modified by a model.**

### 1. Unified Labelling Rule and Format Conversion
- **Single class (`cell`, `category_id = 1`):**
  - In Glioma C6 `spec`, `cellA` and `cellB` are merged into a single class `cell`, and all **7,833 `soma`** (nucleus/cell body) annotations are dropped so cells are not double-labelled.
  - In Glioma C6 `gen` (`cell`) and LIVECell (`cell`), existing cell annotations are kept as `cell`.
- **8-bit greyscale at native resolution:**
  - Glioma C6 RGB TIFFs (`2592 x 1944`) are converted to 8-bit greyscale (`PIL.Image.convert("L")`).
  - LIVECell 8-bit greyscale TIFFs (`704 x 520`) are kept at their native pixel values and resolution.
  - Images are not resized on disk; each image's `median_diameter` is stored in `metadata.csv` so training loaders can rescale on the fly.
- **Non-overlapping `uint16` masks (smaller cell wins):**
  - Polygons are rasterised and painted from largest rasterised area to smallest (deterministic tie-break by original annotation ID), assigning overlapping pixels to the smaller cell, then relabelled contiguously `1..N`.
  - Across all 75 Glioma C6 images, 0 cells were lost to full coverage. Across all 1,700 kept LIVECell images, 1 cell was fully covered by smaller overlapping cells.
- **Pixel-exact COCO JSONs:**
  - One COCO JSON per split (`annotations/instances_{train,val,test,test_hard}.json`) is built directly from the saved `uint16` masks using compressed RLE (`iscrowd = 0`), guaranteeing 100% pixel agreement between TIFF masks and COCO annotations.

### 2. Per-Image LIVECell Quality Filters
Every LIVECell image is evaluated individually and retained **only** if it passes all five deterministic rules:

1. **No within-split repeated images:** Drop every image whose `file_name` appears more than once in its official split (118 unique images / 236 records: 65 in `train`, 1 in `val`, 52 in `test` — annotated twice with conflicting annotations).
2. **No cross-split leaks:** Drop every image appearing in more than one official split (30 unique images / 60 records appearing in both `train` and `val`).
3. **Minimum cell count (`>= 20`):** Drop images with fewer than 20 non-empty cell annotations.
4. **Duplicate ("twin") polygon cap (`<= 1%`):** Detect annotation pairs in the same image with rasterised mask `IoU > 0.5` (in deterministic annotation-ID order, marking the redundant second polygon as a twin). Drop the entire image if `twins / raw_cells > 0.01`. For kept images with `<= 1%` twins, delete only those redundant twin polygons (112 twin polygons removed across 1,700 kept images).
5. **Unlabelled cell-like area (`<= 2.0%`):**
   - Rescale the greyscale image so its median labelled cell diameter equals 30 px (`INTER_AREA` when downscaling, `INTER_CUBIC` when upscaling), compute Gaussian local standard deviation (`sigma = 5`), mask pixels with `sd > threshold` lying `> 6` px outside labelled foreground, apply morphological opening with an `11 x 11` elliptical kernel, and retain connected components with area `>= 0.5 * pi * 15^2`.
   - `unlabelled_pct = 100 * unlabelled_area / (unlabelled_area + labelled_area)`.
   - Per-line texture thresholds `t = sqrt(noise * ins)` are calibrated **exclusively on clean LIVECell `train` images** (`>= 20` labels, excluding repeats/leaks) so `val` and `test` never influence thresholds:

| Cell line | Train images used | `noise` (p20 of p3) | `ins` (median in-cell SD) | Threshold `t` |
|---|---:|---:|---:|---:|
| A172 | 386 | 0.7862 | 6.8357 | 2.3183 |
| BT-474 | 428 | 0.8478 | 11.9926 | 3.1886 |
| BV-2 | 384 | 0.7630 | 28.6073 | 4.6721 |
| Huh7 | 297 | 0.6352 | 6.5552 | 2.0406 |
| MCF7 | 469 | 0.9396 | 16.9198 | 3.9872 |
| SH-SY5Y | 448 | 0.8669 | 10.5103 | 3.0185 |
| SK-OV-3 | 226 | 0.7262 | 4.5379 | 1.8153 |
| SkBr3 | 449 | 0.8161 | 16.5159 | 3.6713 |

### 3. Official Splits Preserved
- **`train`**: Glioma C6 `spec/train` + filtered LIVECell `train`.
- **`val`**: Glioma C6 `spec/valid` + filtered LIVECell `val`.
- **`test`**: Glioma C6 `spec/test` + filtered LIVECell `test`.
- **`test_hard`**: Glioma C6 `gen` (30 images at 10x and 20x under varied imaging/seeding conditions).

Zero cross-split leaks were verified by filename, original source filename, and image pixel MD5 hash.

---

## Dataset Counts

### Counts by Split and Source

| Split | Glioma C6 images | Glioma C6 cells | LIVECell images | LIVECell cells | Total images | Total cells |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 30 | 5,387 | 988 | 309,302 | **1,018** | **314,689** |
| `val` | 4 | 738 | 170 | 52,568 | **174** | **53,306** |
| `test` | 11 | 2,035 | 542 | 153,843 | **553** | **155,878** |
| `test_hard` | 30 | 3,868 | 0 | 0 | **30** | **3,868** |
| **Total** | **75** | **12,028** | **1,700** | **515,713** | **1,775** | **527,741** |

### Counts by Cell Line

| Line | Source | `train` imgs (cells) | `val` imgs (cells) | `test` imgs (cells) | `test_hard` imgs (cells) | Total imgs | Total cells | Median image diam (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **C6** | `glioma_c6` | 30 (5,387) | 4 (738) | 11 (2,035) | 30 (3,868) | **75** | **12,028** | 81.29 |
| **A172** | `livecell` | 303 (75,172) | 57 (14,899) | 121 (30,259) | 0 (0) | **481** | **120,330** | 35.31 |
| **SkBr3** | `livecell` | 311 (118,403) | 50 (20,480) | 90 (35,429) | 0 (0) | **451** | **174,312** | 20.19 |
| **SK-OV-3** | `livecell` | 153 (24,918) | 25 (3,495) | 202 (31,701) | 0 (0) | **380** | **60,114** | 43.80 |
| **MCF7** | `livecell` | 88 (37,787) | 15 (6,338) | 48 (22,070) | 0 (0) | **151** | **66,195** | 18.95 |
| **SH-SY5Y** | `livecell` | 69 (34,568) | 9 (3,959) | 51 (28,202) | 0 (0) | **129** | **66,729** | 19.71 |
| **BV-2** | `livecell` | 60 (18,066) | 14 (3,397) | 24 (5,785) | 0 (0) | **98** | **27,248** | 14.77 |
| **Huh7** | `livecell` | 3 (238) | 0 (0) | 6 (397) | 0 (0) | **9** | **635** | 38.96 |
| **BT-474** | `livecell` | 1 (150) | 0 (0) | 0 (0) | 0 (0) | **1** | **150** | 31.29 |
| **Total** | | **1,018 (314,689)** | **174 (53,306)** | **553 (155,878)** | **30 (3,868)** | **1,775** | **527,741** | — |

Glioma C6 median image diameters by imaging subset:
- `C6 spec 10x` (`train`/`val`/`test`, 45 images, 8,160 cells): **79.32 px** (range 72.6–96.5 px).
- `C6 gen 10x` (`test_hard`, 10 images, 1,638 cells): **61.43 px** (range 46.5–69.2 px).
- `C6 gen 20x` (`test_hard`, 20 images, 2,230 cells): **105.62 px** (range 96.9–114.6 px).

### Dropped LIVECell Images and Cells by Reason

Starting from **5,387** raw LIVECell JSON image records (**5,239** unique image files; **1,662,447** raw annotations):

| Filter stage / reason | Dropped JSON records | Dropped unique images | Dropped raw cells |
|---|---:|---:|---:|
| Repeated image within split (`count > 1`) | 236 | 118 | 26,147 |
| Cross-split `train`/`val` leak | 60 | 30 | 3,510 |
| Too few labels (`< 20` cells) | 9 | 9 | 22 |
| Too many twin cells (`> 1%` with mask IoU `> 0.5`) | 181 | 181 | 80,346 |
| Unlabelled cell-like area `> 2.0%` | 3,201 | 3,201 | 1,036,596 |
| **Total dropped whole images** | **3,687** | **3,539** | **1,146,621** |
| Twins deleted inside kept images (`<= 1%`/image) | — | — | 112 |
| Fully covered by smaller cell during flattening | — | — | 1 |
| **Retained in LabelFree-CellSeg (v0)** | **1,700** | **1,700** | **515,713** |

Per-line breakdown of dropped LIVECell JSON records:

| Line | Raw records | Repeated | Train/val leak | Few (`<20`) | Twins (`>1%`) | Gap (`>2%`) | Kept images | Twins deleted in kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A172 | 608 | 0 | 0 | 2 | 16 | 109 | 481 | 14 |
| BT-474 | 672 | 0 | 0 | 1 | 6 | 664 | 1 | 0 |
| BV-2 | 608 | 0 | 0 | 4 | 18 | 488 | 98 | 3 |
| Huh7 | 672 | 110 | 34 | 0 | 14 | 505 | 9 | 0 |
| MCF7 | 735 | 0 | 0 | 0 | 12 | 572 | 151 | 11 |
| SH-SY5Y | 704 | 0 | 0 | 1 | 19 | 555 | 129 | 18 |
| SK-OV-3 | 684 | 126 | 26 | 0 | 58 | 94 | 380 | 14 |
| SkBr3 | 704 | 0 | 0 | 1 | 38 | 214 | 451 | 52 |
| **Total** | **5,387** | **236** | **60** | **9** | **181** | **3,201** | **1,700** | **112** |

---

## File Layout

```text
LabelFree-CellSeg/
├── README.md
├── metadata.csv
├── filter_report.json
├── scripts/
│   └── build_dataset.py
├── annotations/
│   ├── instances_train.json
│   ├── instances_val.json
│   ├── instances_test.json
│   └── instances_test_hard.json
├── train/
│   ├── c6__spec_24h_10x_01.tif
│   ├── c6__spec_24h_10x_01_masks.tif
│   ├── lc__A172_Phase_A7_1_00d12h00m_2.tif
│   ├── lc__A172_Phase_A7_1_00d12h00m_2_masks.tif
│   └── ...
├── val/
├── test/
└── test_hard/
```

- **Images (`<id>.tif`):** 8-bit unsigned greyscale TIFF (`zlib` compressed), native resolution (`2592 x 1944` for Glioma C6, `704 x 520` for LIVECell).
- **Masks (`<id>_masks.tif`):** 16-bit unsigned integer TIFF (`zlib` compressed), same `(H, W)` as its image, `0` = background, `1..N` = contiguous non-overlapping cell instance IDs.
- **COCO JSONs:** Standard COCO instance segmentation format with single category `{"id": 1, "name": "cell", "supercategory": "cell"}`, compressed RLE masks (`iscrowd = 0`), `file_name` relative to the dataset root (e.g. `train/c6__spec_24h_10x_01.tif`), plus extra per-image fields (`source`, `line`, `split`, `original_file_name`, `cell_count`, `median_diameter`).
- **`metadata.csv` columns:** `source,line,split,file,width,height,cell_count,median_diameter,original_file_name`.

---

## Quick Start (Python Loading Example)

Install `huggingface_hub`, `tifffile`, `imagecodecs`, and `numpy`:

```python
from huggingface_hub import hf_hub_download
import numpy as np
import tifffile

repo_id = "quoocnhaan/LabelFree-CellSeg"

img_path = hf_hub_download(
    repo_id=repo_id,
    filename="train/c6__spec_24h_10x_01.tif",
    repo_type="dataset",
)
mask_path = hf_hub_download(
    repo_id=repo_id,
    filename="train/c6__spec_24h_10x_01_masks.tif",
    repo_type="dataset",
)

image = tifffile.imread(img_path)   # uint8, shape (H, W)
mask = tifffile.imread(mask_path)   # uint16, shape (H, W), 0 = background, 1..N = cells

n_cells = int(mask.max())
print(f"Image: {image.shape} {image.dtype} | Mask: {mask.shape} {mask.dtype} | Cells: {n_cells}")
assert image.shape == mask.shape and image.dtype == np.uint8 and mask.dtype == np.uint16
```

---

## Limitations

1. **`Huh7` and `BT-474` are almost absent, and dense sheets of cells are under-represented:** Because the `<= 2.0%` unlabelled-area rule removes densely confluent LIVECell images with blank unlabelled clumps aggressively, `BT-474` has only 1 image (`train`) and `Huh7` has only 9 images (`3 train`, `6 test`, `0 val`), and dense cell sheets across all LIVECell lines are under-represented relative to sparser fields of view.
2. **Small Glioma C6 training set with coarse polygon outlines:** Glioma C6 contributes only **30 training images** (4 `val`, 11 `test`, 30 `test_hard`), and its manual polygon outlines are relatively coarse (published inter-annotator agreement on C6 is AP50 ~0.71–0.81 and AP75 ~0.14–0.35), which caps high-IoU precision and requires source-balanced sampling (e.g. `train_probs` in Cellpose) during joint training.
3. **Filtered LIVECell test scores will look better than real use:** The filtered LIVECell `test` split contains only near-fully-labelled images (`<= 2.0%` unlabelled area), and LIVECell is part of **Cellpose-SAM's training data** (~5% sampling share). LIVECell test scores therefore overstate real-world generalisation and should be interpreted mainly as retention / anti-forgetting checks; use Glioma C6 `test` and `test_hard` to measure out-of-distribution adaptation.
4. **Unknown physical pixel size for Glioma C6:** Neither the Glioma C6 paper nor its TIFF headers record the camera pixel pitch or µm/px calibration (unlike LIVECell's documented `1.243 µm/px`). Do not report physical measurements in microns for C6 without confirming calibration with the original authors.
5. **Automatic filter checked by eye on ~20 images:** The LIVECell quality filter is fully automatic and was spot-checked visually on approximately 20 images (spanning kept and dropped examples across cell lines), not exhaustively audited image by image across all 1,700 kept or 3,539 dropped images.
6. **Large resolution and cell-diameter gap across sources:** C6 images are `2592 x 1944` with median cell diameters of ~61–106 px, whereas LIVECell images are `704 x 520` with median cell diameters of ~15–44 px, and the two microscopes produce distinct phase-contrast optics (strong bright halos on BestScope BS-2092 vs. higher-frequency internal texture on Incucyte S3). Because LabelFree-CellSeg stores native resolutions, training pipelines (such as Cellpose v4.3, which defaults to `rescale=False`) should rescale by `median_diameter` from `metadata.csv`.
7. **Non-overlapping mask projection:** Converting overlapping source polygons into single-channel `uint16` masks (smaller cell wins) slightly truncates the larger cell where two cells overlap in 2D projection; this is inherent to single-channel label masks required by Cellpose.
8. **Non-commercial licence:** Both upstream datasets are CC BY-NC 4.0, which prohibits commercial use of this dataset and of model weights trained on it.

---

## Citation

If you use **LabelFree-CellSeg (v0)** in your work, please cite **both** upstream source datasets (**LIVECell** and **Glioma C6** — paper and Zenodo record) as well as **LabelFree-CellSeg**:

```bibtex
@article{edlund2021livecell,
  author    = {Edlund, Christoffer and Jackson, Timothy R. and Khalid, Nabeel and Bevan, Nicola and Dale, Timothy and Dengel, Andreas and Ahmed, Sheraz and Trygg, Johan and Sj{\"o}gren, Rickard},
  title     = {{LIVECell}---A large-scale dataset for label-free live cell segmentation},
  journal   = {Nature Methods},
  year      = {2021},
  month     = sep,
  volume    = {18},
  number    = {9},
  pages     = {1038--1045},
  issn      = {1548-7105},
  doi       = {10.1038/s41592-021-01249-6},
  url       = {https://doi.org/10.1038/s41592-021-01249-6}
}

@article{malashin2026gliomac6,
  author    = {Malashin, Roman and Pashkevich, Svetlana and Ilyukhin, Daniil and Volkov, Arseniy and Yachnaya, Valeria and Denisov, Andrey and Mikhalkova, Maria},
  title     = {Glioma {C6}: a novel dataset for training and benchmarking cell segmentation},
  journal   = {Machine Vision and Applications},
  year      = {2026},
  month     = aug,
  volume    = {37},
  number    = {6},
  pages     = {140},
  issn      = {1432-1769},
  doi       = {10.1007/s00138-026-01898-7},
  url       = {https://doi.org/10.1007/s00138-026-01898-7},
  note      = {Preprint: arXiv:2511.07286}
}

@dataset{ilyukhin2025gliomac6data,
  author    = {Ilyukhin, Daniil and Malashin, Roman and Pashkevich, Svetlana and Volkov, Arseniy and Yachnaya, Valeria and Denisov, Andrey and Mikhalkova, Maria},
  title     = {Glioma {C6} dataset for cell segmentation},
  year      = {2025},
  month     = oct,
  publisher = {Zenodo},
  version   = {v1.2},
  doi       = {10.5281/zenodo.17352019},
  url       = {https://doi.org/10.5281/zenodo.17352019}
}

@dataset{quoocnhaan2026labelfreecellseg,
  author    = {quoocnhaan},
  title     = {{LabelFree-CellSeg} (v0)},
  year      = {2026},
  publisher = {Hugging Face},
  version   = {v0},
  url       = {https://huggingface.co/datasets/quoocnhaan/LabelFree-CellSeg}
}
```
