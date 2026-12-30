<div align="center">

# LabelFree-CellSeg

**Cell instance segmentation for unstained microscopy images, with a fine-tuned Cellpose-SAM**

[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Weights and data: CC BY-NC 4.0](https://img.shields.io/badge/weights%20%26%20data-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB.svg)
![Cellpose 4.3](https://img.shields.io/badge/Cellpose-4.3-6f42c1.svg)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20weights-best.pt-FFD21E.svg)](https://huggingface.co/quoocnhaan/LabelFree-CellSeg)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-1%2C775%20images-FFD21E.svg)](https://huggingface.co/datasets/quoocnhaan/LabelFree-CellSeg)

**Glioma C6 test AP50 0.47 → 0.74** after fine-tuning · **LIVECell kept at 0.77**

<img src="results/examples/c6_test_10x.jpg" alt="Glioma C6 cells: raw image, true cells, pretrained model and fine-tuned model">

<sub>A Glioma C6 test image at 10x. From left: raw image, true cells, pretrained <code>cpsam_v2</code> (AP50 0.303, 110 cells found),
this model (AP50 0.601, 197 found of 200 true).<br>
Image: <a href="https://zenodo.org/records/17352019">Glioma C6</a> (Ilyukhin et al.), <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>, cropped, with masks drawn on top.</sub>

</div>

LabelFree-CellSeg finds and outlines every cell in label-free (unstained) microscopy images. It has two parts:

- **A model:** Cellpose `cpsam_v2` (Cellpose 4.3) fine-tuned on phase-contrast images of nine cell lines.
- **A dataset:** 1,775 images with 527,741 outlined cells, built from Glioma C6 and the cleanly labelled part of
  LIVECell. The script that builds it is included.

## Examples

Each picture shows the raw image, the true cells, the pretrained `cpsam_v2` (titled S0) and this model (S2). Scores are for the
whole image. All are test images; the first one is at the top of this page.

![LIVECell A172 cells with the true, pretrained and fine-tuned masks](results/examples/livecell_test_a172.jpg)
<sub>**LIVECell, A172 cells, 10x:** AP50 0.760 → 0.797. Over the whole LIVECell test set, the score stays about the same.
Image: [LIVECell](https://github.com/sartorius-research/LIVECell) (Edlund et al., Sartorius), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), with masks drawn on top.</sub>

![Glioma C6 cells at 20x with the true, pretrained and fine-tuned masks](results/examples/c6_test_hard_20x.jpg)
<sub>**Glioma C6, 20x:** AP50 0.748 → 0.589. A case where the model gets worse: it finds 116 cells where there are 89, because
some large cells are split. Image: [Glioma C6](https://zenodo.org/records/17352019) (Ilyukhin et al.), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), cropped, with masks drawn on top.</sub>

![Brightfield cells at 63x with the true, pretrained and fine-tuned masks](results/examples/revvity25_brightfield.jpg)
<sub>**Revvity-25, brightfield 63x:** AP50 0.652 → 0.615. The model was not trained on this kind of image.
Image: [Revvity-25](https://huggingface.co/datasets/YaroslavPrytula/Revvity-25) (Prytula et al.), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), with masks drawn on top.</sub>

## Results

AP50 is the Cellpose average precision at IoU 0.5: `TP / (TP + FP + FN)`, where a predicted cell is correct (TP) if it
overlaps a true cell with IoU of at least 0.5. F1 is measured at the same IoU, and AP50-95 is the mean AP over IoU 0.50
to 0.95. Scores are averaged over images, and cells that touch the image border are ignored.

"Before" is the pretrained `cpsam_v2`; "after" is this model.

| Test set | Images | Cells | AP50 before | AP50 after | F1 before | F1 after | AP50-95 before | AP50-95 after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Glioma C6 test** (10x) | 11 | 1,701 | 0.470 | **0.736** | 0.633 | **0.846** | 0.210 | **0.350** |
| **Glioma C6 test_hard** (10x + 20x) | 30 | 3,120 | 0.638 | **0.701** | 0.769 | **0.822** | 0.314 | **0.348** |
| **LIVECell test** (10x) | 542 | 129,127 | 0.770 | **0.772** | 0.860 | **0.863** | 0.472 | 0.472 |
| **Revvity-25** (brightfield 63x, not in training) | 55 | 548 | **0.636** | 0.559 | **0.760** | 0.706 | **0.354** | 0.269 |

For comparison, two people outlining the same C6 images agree with each other at about AP50 0.71 to 0.81
([Malashin et al.](https://doi.org/10.1007/s00138-026-01898-7)).

<sub>Each model ran at its own image scale: C6 0.375x before and 0.5x after, LIVECell 1.5x before and 1.0x after,
Revvity-25 0.25x for both. The C6 and LIVECell "before" scales are the ones that scored best on the validation set.</sub>

### Glioma C6 test_hard by magnification

The gain comes from the 10x images. At 20x the cells are larger than the ones seen in training, and the score drops slightly.

| Magnification | Images | Cells | AP50 before | AP50 after | F1 before | F1 after | AP50-95 before | AP50-95 after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10x | 10 | 1,426 | 0.465 | **0.678** | 0.630 | **0.806** | 0.186 | **0.284** |
| 20x | 20 | 1,694 | **0.725** | 0.713 | **0.838** | 0.830 | 0.379 | **0.380** |

### LIVECell test by cell line

| Cell line | Images | Cells | AP50 before | AP50 after | F1 before | F1 after | AP50-95 before | AP50-95 after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A172 | 121 | 24,323 | **0.660** | 0.657 | **0.790** | 0.788 | **0.355** | 0.353 |
| BV-2 | 24 | 5,412 | 0.935 | **0.939** | 0.965 | **0.968** | 0.567 | **0.612** |
| Huh7 | 6 | 321 | 0.712 | **0.724** | 0.827 | **0.837** | **0.461** | 0.460 |
| MCF7 | 48 | 19,452 | 0.743 | **0.758** | 0.846 | **0.858** | **0.422** | 0.408 |
| SH-SY5Y | 51 | 24,586 | 0.479 | **0.492** | 0.641 | **0.653** | 0.201 | **0.208** |
| SK-OV-3 | 202 | 23,780 | **0.833** | 0.832 | 0.907 | 0.907 | **0.541** | 0.536 |
| SkBr3 | 90 | 31,253 | 0.914 | **0.920** | 0.955 | **0.958** | 0.633 | **0.635** |

## Installation

Needs Python 3.11 or 3.12. Install the PyTorch build for your GPU first from
[pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/quoocnhaan/LabelFree-CellSeg.git
cd LabelFree-CellSeg
pip install -r requirements.txt
```

## Download the weights

The weights (`best.pt`, 1.2 GB) are on Hugging Face:
[quoocnhaan/LabelFree-CellSeg](https://huggingface.co/quoocnhaan/LabelFree-CellSeg) (non-commercial use only; see
[License](#license)). The code below downloads them by itself at first run. To fetch them ahead of time:

```bash
hf download quoocnhaan/LabelFree-CellSeg best.pt
```

## Usage

### Inference

```python
import tifffile, torch
from cellpose import models
from huggingface_hub import hf_hub_download

weights = hf_hub_download("quoocnhaan/LabelFree-CellSeg", "best.pt")
model = models.CellposeModel(
    gpu=torch.cuda.is_available(),
    pretrained_model=weights,
    use_bfloat16=False,
)

img = tifffile.imread("image.tif")
masks, flows, styles = model.eval(img)   # label mask: 0 = background, 1..N = cells
print(masks.max(), "cells")
```

### Large cells: resize first

The model works best when cells are about 15 to 45 px wide, as in training. If yours are larger, shrink the image, then
scale the mask back up. Glioma C6 cells at 10x are about 80 px wide, so they were used at 0.5x:

```python
import cv2

scale = 0.5
small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
masks, flows, styles = model.eval(small)
masks = cv2.resize(masks, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
```

## Dataset

The dataset joins [Glioma C6 v1.2](https://zenodo.org/records/17352019) with the unstained phase-contrast images of
[LIVECell](https://github.com/sartorius-research/LIVECell). Many LIVECell images have repeated or missing labels, so
those images are dropped whole. No outline was redrawn or added.

![Five dataset images and their masks: Glioma C6 at 10x and 20x, and LIVECell A172, SK-OV-3 and SkBr3](results/examples/dataset_samples.jpg)
<sub>Raw images (top) and their label masks (bottom); Ø is the median cell diameter. Images: [Glioma C6](https://zenodo.org/records/17352019) (Ilyukhin et al.) and [LIVECell](https://github.com/sartorius-research/LIVECell) (Edlund et al., Sartorius), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), with masks
drawn on top.</sub>

| Split | Glioma C6 images | LIVECell images | Total images | Cells |
|---|---:|---:|---:|---:|
| `train` | 30 | 988 | 1,018 | 314,689 |
| `val` | 4 | 170 | 174 | 53,306 |
| `test` | 11 | 542 | 553 | 155,878 |
| `test_hard` | 30 | 0 | 30 | 3,868 |
| **Total** | **75** | **1,700** | **1,775** | **527,741** |

| Cell line | C6 | A172 | SkBr3 | SK-OV-3 | MCF7 | SH-SY5Y | BV-2 | Huh7 | BT-474 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Images | 75 | 481 | 451 | 380 | 151 | 129 | 98 | 9 | 1 |

Images are 8-bit greyscale TIFFs with 16-bit label masks, plus COCO JSON files. Download the finished dataset from
[Hugging Face](https://huggingface.co/datasets/quoocnhaan/LabelFree-CellSeg):

```bash
hf download quoocnhaan/LabelFree-CellSeg --repo-type dataset --local-dir data/labelfree_cellseg_v0
```

The filter rules, full counts and file format are in [DATASET.md](DATASET.md).

### Rebuild it from the sources

1. Put **Glioma C6 v1.2** ([Zenodo](https://zenodo.org/records/17352019)) in `data/glioma_c6/dataset/` (`spec/` and
   `gen/`).
2. Put **LIVECell** ([GitHub](https://github.com/sartorius-research/LIVECell)) in `data/livecell/`: the
   `livecell_coco_{train,val,test}.json` files in `annotations/`, and the `livecell_train_val_images/` and
   `livecell_test_images/` folders in `images/`.
3. Run:

```bash
python build_dataset.py --c6-root data/glioma_c6/dataset --livecell-root data/livecell --out-dir data/labelfree_cellseg_v0
```

## Training and evaluation

Both scripts need a CUDA GPU, use every GPU they find, and download the data and weights they need:

```bash
python train_cellpose.py s2_train    # fine-tune cpsam_v2; output in runs/
python eval_cellpose.py              # score the pretrained and the released model; output in runs/final_eval/
```

| Setting | Value |
|---|---|
| Base model | Cellpose `cpsam_v2` (Cellpose 4.3), all layers trained |
| Optimizer | AdamW, learning rate 1e-5, weight decay 0.1 |
| Schedule | 30,000 steps (30 epochs of 1,000): warm-up for 1,000, constant to 15,000, then cosine decay to 1e-6 |
| Batch | 2 crops of 256x256 px (one per GPU, on two GPUs) |
| Sampling | 50% Glioma C6, 50% LIVECell |
| Image scale | Glioma C6 0.5x, LIVECell 1.0x |
| Augmentation | Cellpose random rotation, flip and scaling |
| Precision | fp16 |
| Released checkpoint | epoch 15, the best validation AP50 (0.782) |

![Loss and validation AP50 for each of the 30 epochs](results/curves.png)
<sub>Left: train and validation loss. Right: validation AP50. The dotted line marks epoch 15, the released checkpoint.</sub>

## Project structure

```text
LabelFree-CellSeg/
├── build_dataset.py     Glioma C6 + LIVECell -> filtered dataset
├── train_cellpose.py    fine-tunes cpsam_v2
├── eval_cellpose.py     scores the pretrained and the fine-tuned model on the test sets
├── DATASET.md           dataset card: filter rules, counts, format
├── results/             curves and example pictures
└── requirements.txt
```

## Limitations

- **Phase contrast only:** on brightfield 63x images (Revvity-25), which it was not trained on, the model is worse than
  the pretrained one: AP50 0.636 → 0.559. Use the original `cpsam_v2` for that kind of image.
- **Very large cells can be split:** this happens on some 20x Glioma C6 images, where cells are still about 53 px wide
  after the 0.5x resize. Resizing to 0.375x would bring them to the training size and will likely help, but this has not
  been tested.
- **Small C6 test set:** 11 images, so the C6 score is less certain than the LIVECell one.
- **LIVECell scores are optimistic:** LIVECell was part of the training data of Cellpose-SAM, and the filtered test set
  keeps only well-labelled images.
- **Two cell lines are nearly absent:** Huh7 has 9 images and BT-474 has 1.

## Citation

If you use this model or dataset, please cite Cellpose-SAM and both source datasets:

```bibtex
@article{pachitariu2025cellposesam,
  author  = {Pachitariu, Marius and Rariden, Michael and Stringer, Carsen},
  title   = {Cellpose-SAM: superhuman generalization for cellular segmentation},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.04.28.651001}
}

@article{edlund2021livecell,
  author  = {Edlund, Christoffer and Jackson, Timothy R. and Khalid, Nabeel and Bevan, Nicola and Dale, Timothy and Dengel, Andreas and Ahmed, Sheraz and Trygg, Johan and Sj{\"o}gren, Rickard},
  title   = {{LIVECell}---A large-scale dataset for label-free live cell segmentation},
  journal = {Nature Methods},
  year    = {2021},
  volume  = {18},
  number  = {9},
  pages   = {1038--1045},
  doi     = {10.1038/s41592-021-01249-6}
}

@article{malashin2026gliomac6,
  author  = {Malashin, Roman and Pashkevich, Svetlana and Ilyukhin, Daniil and Volkov, Arseniy and Yachnaya, Valeria and Denisov, Andrey and Mikhalkova, Maria},
  title   = {Glioma {C6}: a novel dataset for training and benchmarking cell segmentation},
  journal = {Machine Vision and Applications},
  year    = {2026},
  volume  = {37},
  number  = {6},
  pages   = {140},
  doi     = {10.1007/s00138-026-01898-7}
}

@dataset{ilyukhin2025gliomac6data,
  author    = {Ilyukhin, Daniil and Malashin, Roman and Pashkevich, Svetlana and Volkov, Arseniy and Yachnaya, Valeria and Denisov, Andrey and Mikhalkova, Maria},
  title     = {Glioma {C6} dataset for cell segmentation},
  year      = {2025},
  publisher = {Zenodo},
  version   = {v1.2},
  doi       = {10.5281/zenodo.17352019}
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

## License

- **Code:** [MIT License](LICENSE).
- **Weights and dataset:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only, as
  required by LIVECell and Glioma C6.
- **Pictures in `results/`:** the microscopy images come from LIVECell, Glioma C6 and Revvity-25, all CC BY-NC 4.0, so
  the pictures made from them have the same licence.
