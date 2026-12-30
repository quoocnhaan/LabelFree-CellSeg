# LabelFree-CellSeg

Fine-tuned Cellpose (`cpsam_v2`, v4.3) and deterministic dataset builder for label-free phase-contrast cell instance segmentation.

- **Model weights:** [huggingface.co/quoocnhaan/LabelFree-CellSeg](https://huggingface.co/quoocnhaan/LabelFree-CellSeg)
- **Dataset:** [huggingface.co/datasets/quoocnhaan/LabelFree-CellSeg](https://huggingface.co/datasets/quoocnhaan/LabelFree-CellSeg)

## Results

Cellpose AP at IoU 0.5 (cells touching the image border excluded):

| Test set | Images | Pretrained `cpsam_v2` (AP50) | Fine-tuned (AP50) |
|---|---:|---:|---:|
| Glioma C6 test | 11 | 0.4698 | **0.7356** |
| Glioma C6 test_hard (10x + 20x) | 30 | 0.6385 | **0.7012** |
| LIVECell test | 542 | 0.7698 | **0.7724** |
| Revvity-25 (unseen brightfield 63x) | 55 | **0.6363** | 0.5586 |

Weakness: trained only on 10x phase-contrast images, so it scores lower than pretrained `cpsam_v2` on unseen brightfield 63x images (Revvity-25).

## Install

Requires Python 3.11 or 3.12. Install the PyTorch build for your GPU first from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/quoocnhaan/LabelFree-CellSeg.git
cd LabelFree-CellSeg
pip install -r requirements.txt
```

## Inference

Downloads `best.pt` from Hugging Face and runs on GPU when available (falls back to CPU):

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
masks, flows, styles = model.eval(img)   # uint16 label mask: 0 = background, 1..N = cells
```

For large high-resolution images where cells are ~80 px wide (like Glioma C6), resize the image to ~0.5x before `model.eval` so cells are ~30–40 px wide, then resize `masks` back with nearest-neighbour interpolation.

## Rebuild the dataset

Download the two upstream datasets locally:

1. **Glioma C6 v1.2** ([Zenodo](https://zenodo.org/records/17352019)) into `data/glioma_c6/dataset/` (`spec/` and `gen/`).
2. **LIVECell** ([GitHub](https://github.com/sartorius-research/LIVECell)) into `data/livecell/` (`annotations/` and `images/`).

Then run:

```bash
python build_dataset.py --c6-root data/glioma_c6/dataset --livecell-root data/livecell --out-dir data/labelfree_cellseg_v0
```

See [DATASET.md](DATASET.md) for the filter rules, counts, and format details.

## Train and evaluate

Both scripts download the public dataset from Hugging Face automatically and run on one or more CUDA GPUs:

```bash
python train_cellpose.py s2_train
python eval_cellpose.py
```

## License

- **Code:** [MIT License](LICENSE).
- **Model weights and dataset:** **CC BY-NC 4.0** (non-commercial use only, inherited from LIVECell and Glioma C6).

## Citations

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
