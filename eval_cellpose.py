"""Final held-out test evaluation (single GPU or multi-GPU DDP).

Evaluates BOTH:
  - S0: untouched pretrained cpsam_v2 (using best val scales from S0)
  - S2: fine-tuned checkpoint (`best.pt` from public HF repo quoocnhaan/LabelFree-CellSeg)

Datasets scored (ignoring cells touching the image border, as in the C6 paper):
  1. C6 test (11 images)
  2. C6 test_hard (30 images, plus 10x / 20x breakdown)
  3. LIVECell test (542 images) + per cell line
  4. Unseen label-free test set: Revvity-25 (`YaroslavPrytula/Revvity-25`, valid split, 55 images, CC BY-NC 4.0)

Metrics:
  - AP at IoU 0.5: TP / (TP + FP + FN)
  - F1 at IoU 0.5: 2*TP / (2*TP + FP + FN)
  - AP averaged over IoU 0.50..0.95 (step 0.05)

Also saves 3 example side-by-side comparison PNGs (Raw | Ground Truth | S0 | S2).
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------- Configuration ----------------
DATASET_REPO = "quoocnhaan/LabelFree-CellSeg"
MODEL_REPO = os.environ.get("HF_MODEL_REPO", "quoocnhaan/LabelFree-CellSeg")
MODEL_FILE = os.environ.get("HF_MODEL_FILE", "best.pt")
HF_UPLOAD_REPO = os.environ.get("HF_UPLOAD_REPO", "")
REVVITY_REPO = "YaroslavPrytula/Revvity-25"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "labelfree-cellseg")
RUN_NAME = "S2_main"

S0_C6_SCALE = 0.375  # best C6 scale on val in S0 (AP50=0.4891 vs 0.4567 at 0.5x)
S0_LC_SCALE = 1.5    # best LIVECell scale on val in S0 (AP50=0.7782 vs 0.7700 at 1.0x)
S2_C6_SCALE = 0.5
S2_LC_SCALE = 1.0
REVVITY_SCALE = 0.25  # Revvity-25 median cell diameter ~160 px -> 0.25x gives ~40 px matching training scale
EVAL_TILE_BATCH = 16

KAGGLE_WORK = Path("/kaggle/working")
IS_KAGGLE = KAGGLE_WORK.exists()
OUT_ROOT = KAGGLE_WORK if IS_KAGGLE else Path(__file__).resolve().parent / "runs" / "final_eval"
TMP_ROOT = Path("/tmp/cellseg_eval") if IS_KAGGLE else OUT_ROOT / "tmp"
DATA_DIR = TMP_ROOT / "labelfree_cellseg_v0"
REVVITY_DIR = TMP_ROOT / "revvity25"
WEIGHTS_DIR = TMP_ROOT / "weights"


def load_keys() -> None:
    keys: Dict[str, str] = {}
    here = Path(__file__).resolve().parent
    candidates = [
        *sorted(Path("/kaggle/input").glob("**/keys.env")),
        *sorted(Path("/kaggle/input").glob("**/*.env")),
        here / ".env",
        here.parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            val = v.split("#", 1)[0].strip().strip('"').strip("'")
            keys.setdefault(k.strip(), val)
    for std, alias in (("HF_TOKEN", "HUGGINGFACE_KEY"), ("WANDB_API_KEY", "WANDB_KEY")):
        value = os.environ.get(std) or keys.get(std) or keys.get(alias)
        if value:
            os.environ[std] = value


def ensure_dependencies() -> None:
    pkgs = [
        "cellpose==4.3",
        "wandb",
        "huggingface_hub",
        "tifffile",
        "imagecodecs",
        "fastremap",
        "pycocotools",
        "matplotlib",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def resize_image(img, scale: float):
    import cv2

    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, (nw, nh), interpolation=interp)


def resize_mask(mask, target_hw: Tuple[int, int]):
    import cv2
    import numpy as np

    th, tw = target_hw
    if mask.shape[0] == th and mask.shape[1] == tw:
        return mask
    if mask.dtype == np.uint16:
        return cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
    max_id = int(mask.max()) if mask.size else 0
    if max_id < 65535:
        out = cv2.resize(mask.astype(np.uint16), (tw, th), interpolation=cv2.INTER_NEAREST)
        return out.astype(mask.dtype, copy=False)
    out = cv2.resize(mask.astype(np.float32), (tw, th), interpolation=cv2.INTER_NEAREST)
    return np.rint(out).astype(np.int32)


def remove_edge_masks(mask):
    import numpy as np

    if mask.size == 0:
        return np.zeros_like(mask, dtype=np.int32)
    max_val = int(mask.max())
    if max_val == 0:
        return np.zeros(mask.shape, dtype=np.int32)
    border = np.unique(np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]]))
    border = border[border > 0]
    out = mask.astype(np.int32, copy=True)
    if border.size > 0:
        keep_lut = np.ones(max_val + 1, dtype=bool)
        keep_lut[0] = False
        keep_lut[border] = False
        out = np.where(keep_lut[out], out, 0)
    uniq = np.unique(out)
    uniq = uniq[uniq > 0]
    if uniq.size == 0:
        return np.zeros(mask.shape, dtype=np.int32)
    relabel = np.zeros(int(uniq[-1]) + 1, dtype=np.int32)
    relabel[uniq] = np.arange(1, uniq.size + 1, dtype=np.int32)
    return relabel[out]


def score_image(gt_mask, pred_mask, ignore_border: bool = True) -> Dict[str, float]:
    import numpy as np
    from cellpose import metrics

    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    gt = remove_edge_masks(gt_mask) if ignore_border else gt_mask.astype(np.int32, copy=False)
    pr = remove_edge_masks(pred_mask) if ignore_border else pred_mask.astype(np.int32, copy=False)
    n_gt, n_pr = int(gt.max()), int(pr.max())
    if n_gt == 0 and n_pr == 0:
        return {"ap50": 1.0, "f1_50": 1.0, "ap50_95": 1.0, "tp50": 0.0, "fp50": 0.0, "fn50": 0.0, "n_gt": 0, "n_pred": 0}
    if n_gt == 0 or n_pr == 0:
        return {"ap50": 0.0, "f1_50": 0.0, "ap50_95": 0.0, "tp50": 0.0, "fp50": float(n_pr), "fn50": float(n_gt), "n_gt": n_gt, "n_pred": n_pr}
    ap, tp, fp, fn = metrics.average_precision(gt, pr, threshold=thresholds)
    ap50, tp50, fp50, fn50 = float(ap[0]), float(tp[0]), float(fp[0]), float(fn[0])
    f1_den = 2.0 * tp50 + fp50 + fn50
    return {
        "ap50": ap50,
        "f1_50": float(2.0 * tp50 / f1_den) if f1_den > 0 else 0.0,
        "ap50_95": float(np.mean(ap)),
        "tp50": tp50,
        "fp50": fp50,
        "fn50": fn50,
        "n_gt": n_gt,
        "n_pred": n_pr,
    }


def aggregate_scores(per_image: List[Dict[str, float]]) -> Dict[str, float]:
    import numpy as np

    if not per_image:
        return {"n_images": 0, "n_gt_cells": 0, "n_pred_cells": 0, "ap50": float("nan"), "f1_50": float("nan"), "ap50_95": float("nan")}
    return {
        "n_images": len(per_image),
        "n_gt_cells": int(sum(x["n_gt"] for x in per_image)),
        "n_pred_cells": int(sum(x["n_pred"] for x in per_image)),
        "ap50": float(np.mean([x["ap50"] for x in per_image])),
        "f1_50": float(np.mean([x["f1_50"] for x in per_image])),
        "ap50_95": float(np.mean([x["ap50_95"] for x in per_image])),
    }


def predict_image(model, img_u8, scale: float = 1.0, batch_size: int = EVAL_TILE_BATCH):
    import numpy as np
    import torch

    orig_hw = img_u8.shape[:2]
    inp = resize_image(img_u8, scale)
    dev_type = model.device.type if hasattr(model, "device") else "cuda"
    model.net.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.float16, enabled=(dev_type == "cuda")):
        masks, _, _ = model.eval(
            inp,
            batch_size=batch_size,
            normalize=True,
            diameter=None,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            min_size=15,
            bsize=256,
            augment=False,
            tile_overlap=0.1,
            compute_masks=True,
        )
    if masks.shape[:2] != orig_hw:
        masks = resize_mask(masks, orig_hw)
    return masks.astype(np.int32, copy=False)


def rasterize_coco_non_overlapping(coco, img_id: int, height: int, width: int):
    import numpy as np

    anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
    items = []
    for a in anns:
        m = coco.annToMask(a).astype(bool)
        area = int(m.sum())
        if area > 0:
            items.append((area, int(a["id"]), m))
    items.sort(key=lambda x: (-x[0], x[1]))
    canvas = np.zeros((height, width), dtype=np.int32)
    for idx, (_, _, m) in enumerate(items, start=1):
        canvas[m] = idx
    uniq = np.unique(canvas)
    uniq = uniq[uniq > 0]
    if uniq.size == 0:
        return np.zeros((height, width), dtype=np.uint16)
    lut = np.zeros(int(uniq[-1]) + 1, dtype=np.uint16)
    lut[uniq] = np.arange(1, uniq.size + 1, dtype=np.uint16)
    return lut[canvas]


def prepare_all_eval_items() -> List[Dict]:
    """Build lightweight metadata list (images/masks loaded on demand to keep RAM low)."""
    from pycocotools.coco import COCO

    items: List[Dict] = []
    with (DATA_DIR / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] not in ("test", "test_hard"):
                continue
            rel = r["file"].replace("\\", "/")
            img_path = DATA_DIR / rel
            mask_path = img_path.with_name(img_path.stem + "_masks" + img_path.suffix)
            subset = ""
            if r["split"] == "test_hard":
                subset = "20x" if "20x" in r["original_file_name"].lower() else "10x"
            items.append(
                {
                    "name": img_path.name,
                    "img_path": str(img_path),
                    "mask_path": str(mask_path),
                    "source": r["source"],
                    "line": r["line"],
                    "split": r["split"],
                    "subset": subset,
                    "kind": "tif",
                }
            )

    coco = COCO(str(REVVITY_DIR / "annotations" / "valid.json"))
    for img_id in sorted(coco.imgs.keys()):
        info = coco.imgs[img_id]
        items.append(
            {
                "name": info["file_name"],
                "img_path": str(REVVITY_DIR / "images" / info["file_name"]),
                "img_id": int(img_id),
                "source": "revvity25",
                "line": "Revvity-25",
                "split": "unseen_revvity25",
                "subset": "",
                "kind": "revvity",
            }
        )
    return items


def load_item_arrays(item: Dict, revvity_coco=None):
    import numpy as np
    import tifffile
    from PIL import Image

    if item["kind"] == "tif":
        return tifffile.imread(item["img_path"]), tifffile.imread(item["mask_path"])
    img_u8 = np.array(Image.open(item["img_path"]).convert("L"), dtype=np.uint8)
    h, w = img_u8.shape[:2]
    gt = rasterize_coco_non_overlapping(revvity_coco, item["img_id"], h, w)
    return img_u8, gt


def draw_mask_overlay(img_u8, mask, seed: int = 0):
    import numpy as np

    p1, p99 = np.percentile(img_u8, (1, 99))
    norm = np.clip((img_u8.astype(np.float32) - p1) / max(1.0, p99 - p1), 0.0, 1.0)
    base = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1).astype(np.float32)

    m = mask.astype(np.int32, copy=False)
    uniq = np.unique(m)
    uniq = uniq[uniq > 0]
    if uniq.size == 0:
        return rgb.astype(np.uint8)
    lut = np.zeros(int(uniq[-1]) + 1, dtype=np.int32)
    lut[uniq] = np.arange(1, uniq.size + 1, dtype=np.int32)
    m = lut[m]
    rng = np.random.default_rng(seed)
    colors = rng.integers(60, 255, size=(int(uniq.size) + 1, 3), dtype=np.int32).astype(np.float32)
    colors[0] = 0.0
    fg = m > 0
    rgb[fg] = 0.55 * rgb[fg] + 0.45 * colors[m[fg]]
    edge = np.zeros(m.shape, dtype=bool)
    edge[:-1, :] |= m[:-1, :] != m[1:, :]
    edge[1:, :] |= m[:-1, :] != m[1:, :]
    edge[:, :-1] |= m[:, :-1] != m[:, 1:]
    edge[:, 1:] |= m[:, :-1] != m[:, 1:]
    edge &= fg
    rgb[edge] = np.minimum(255.0, colors[m[edge]] * 1.15)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def save_example_figure(out_path: Path, title: str, img_u8, gt, pred_s0, pred_s2, sc_s0, sc_s2, crop_box=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    gt_clean = remove_edge_masks(gt)
    s0_clean = remove_edge_masks(pred_s0)
    s2_clean = remove_edge_masks(pred_s2)
    if crop_box is not None:
        y0, y1, x0, x1 = crop_box
        im_v, gt_v, s0_v, s2_v = img_u8[y0:y1, x0:x1], gt_clean[y0:y1, x0:x1], s0_clean[y0:y1, x0:x1], s2_clean[y0:y1, x0:x1]
    else:
        im_v, gt_v, s0_v, s2_v = img_u8, gt_clean, s0_clean, s2_clean

    p1, p99 = np.percentile(im_v, (1, 99))
    raw_disp = np.clip((im_v.astype(np.float32) - p1) / max(1.0, p99 - p1), 0.0, 1.0)
    ov_gt = draw_mask_overlay(im_v, gt_v, seed=1)
    ov_s0 = draw_mask_overlay(im_v, s0_v, seed=2)
    ov_s2 = draw_mask_overlay(im_v, s2_v, seed=3)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.2), dpi=150)
    panels = [
        (raw_disp, "Raw Image", True),
        (ov_gt, f"Ground Truth ({sc_s0['n_gt']} non-border cells)", False),
        (ov_s0, f"S0 Untouched cpsam_v2\nAP50={sc_s0['ap50']:.3f} | F1={sc_s0['f1_50']:.3f} ({sc_s0['n_pred']} pred)", False),
        (ov_s2, f"S2 Fine-Tuned\nAP50={sc_s2['ap50']:.3f} | F1={sc_s2['f1_50']:.3f} ({sc_s2['n_pred']} pred)", False),
    ]
    for ax, (arr, ptitle, is_gray) in zip(axes, panels):
        ax.imshow(arr, cmap="gray") if is_gray else ax.imshow(arr)
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval] saved example figure -> {out_path}", flush=True)


def summarize_groups(scores: List[Dict]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for s in scores:
        if s["split"] == "test" and s["source"] == "glioma_c6":
            groups["C6_test"].append(s)
            groups["line:C6_test"].append(s)
        elif s["split"] == "test_hard":
            groups["C6_test_hard"].append(s)
            if s["subset"]:
                groups[f"C6_test_hard_{s['subset']}"].append(s)
        elif s["split"] == "test" and s["source"] == "livecell":
            groups["LIVECell_test"].append(s)
            groups[f"line:{s['line']}"].append(s)
        elif s["split"] == "unseen_revvity25":
            groups["Unseen_Revvity25"].append(s)
    return {k: aggregate_scores(v) for k, v in groups.items()}


def format_markdown_table(s0_agg: Dict[str, Dict], s2_agg: Dict[str, Dict]) -> str:
    order = ["C6_test", "C6_test_hard", "C6_test_hard_10x", "C6_test_hard_20x", "LIVECell_test", "Unseen_Revvity25"]
    line_keys = sorted(k for k in s0_agg.keys() if k.startswith("line:"))
    keys = [k for k in order if k in s0_agg] + line_keys
    lines = [
        "| Set / Cell line | Images | GT cells (non-border) | S0 AP50 | S2 AP50 | Delta AP50 | S0 F1@50 | S2 F1@50 | S0 AP50-95 | S2 AP50-95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        a0, a2 = s0_agg[k], s2_agg[k]
        lines.append(
            f"| {k} | {a0['n_images']} | {a0['n_gt_cells']} | "
            f"{a0['ap50']:.4f} | {a2['ap50']:.4f} | {a2['ap50'] - a0['ap50']:+.4f} | "
            f"{a0['f1_50']:.4f} | {a2['f1_50']:.4f} | "
            f"{a0['ap50_95']:.4f} | {a2['ap50_95']:.4f} |"
        )
    return "\n".join(lines)


def run_eval(rank: int, world: int, local_rank: int, device) -> None:
    import numpy as np
    import torch
    import torch.distributed as dist
    from cellpose.models import CellposeModel
    from huggingface_hub import HfApi
    from pycocotools.coco import COCO

    main_proc = rank == 0
    items = prepare_all_eval_items()
    revvity_coco = COCO(str(REVVITY_DIR / "annotations" / "valid.json"))

    c6_test_names = [it["name"] for it in items if it["split"] == "test" and it["source"] == "glioma_c6"]
    c6_hard_names = [it["name"] for it in items if it["split"] == "test_hard"]
    lc_a172_names = [it["name"] for it in items if it["split"] == "test" and it["line"] == "A172"]
    ex_names = [
        c6_test_names[len(c6_test_names) // 2],
        c6_hard_names[len(c6_hard_names) // 2],
        lc_a172_names[len(lc_a172_names) // 2],
    ]
    ex_set = set(ex_names)
    pred_cache_dir = TMP_ROOT / "example_preds"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)

    def _eval_split(model, tag: str, scale_fn) -> List[Dict]:
        t0 = time.time()
        loc: List[Dict] = []
        mine = list(range(rank, len(items), world))
        for k_i, idx in enumerate(mine):
            it = items[idx]
            img_u8, gt = load_item_arrays(it, revvity_coco)
            sc_val = scale_fn(it)
            pred = predict_image(model, img_u8, scale=sc_val, batch_size=EVAL_TILE_BATCH)
            m = score_image(gt, pred, ignore_border=True)
            m.update({"name": it["name"], "source": it["source"], "line": it["line"], "split": it["split"], "subset": it["subset"], "scale": sc_val})
            loc.append(m)
            if it["name"] in ex_set:
                np.save(pred_cache_dir / f"{tag}__{it['name']}.npy", pred.astype(np.int32))
            if main_proc and ((k_i + 1) % 50 == 0 or (k_i + 1) == len(mine)):
                print(f"[eval:{tag}] rank 0 scored {k_i + 1}/{len(mine)} in {time.time() - t0:.1f}s", flush=True)
        if world > 1:
            gath: List[List[Dict]] = [None] * world  # type: ignore
            dist.all_gather_object(gath, loc)
            return [x for sub in gath for x in sub]
        return loc

    # ---- S0 ----
    if main_proc:
        print(f"[eval] scoring S0 (untouched cpsam_v2) across {world} GPUs on {len(items)} images...", flush=True)
    m_s0 = CellposeModel(gpu=True, pretrained_model="cpsam_v2", device=device, use_bfloat16=False)
    s0_scores = _eval_split(
        m_s0, "s0",
        lambda it: S0_C6_SCALE if it["source"] == "glioma_c6" else (S0_LC_SCALE if it["source"] == "livecell" else REVVITY_SCALE),
    )
    del m_s0
    torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()

    # ---- S2 ----
    s2_path = WEIGHTS_DIR / MODEL_FILE
    if main_proc:
        print(f"[eval] scoring S2 ({s2_path}) across {world} GPUs on {len(items)} images...", flush=True)
    m_s2 = CellposeModel(gpu=True, pretrained_model=str(s2_path), device=device, use_bfloat16=False)
    s2_scores = _eval_split(
        m_s2, "s2",
        lambda it: S2_C6_SCALE if it["source"] == "glioma_c6" else (S2_LC_SCALE if it["source"] == "livecell" else REVVITY_SCALE),
    )
    del m_s2
    torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()

    if not main_proc:
        return

    s0_agg = summarize_groups(s0_scores)
    s2_agg = summarize_groups(s2_scores)
    table_md = format_markdown_table(s0_agg, s2_agg)
    print("\n=== FINAL HELD-OUT TEST RESULTS (S0 vs S2, border cells excluded) ===\n", flush=True)
    print(table_md, flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ex_dir = OUT_ROOT / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)

    item_by_name = {it["name"]: it for it in items}
    s0_by_name = {s["name"]: s for s in s0_scores}
    s2_by_name = {s["name"]: s for s in s2_scores}
    fig_specs = [
        (ex_names[0], "example_1_c6_test.png", "Example 1: Glioma C6 test (center 1024x1024 crop; full-image scores shown)"),
        (ex_names[1], "example_2_c6_test_hard.png", "Example 2: Glioma C6 test_hard (center 1024x1024 crop; full-image scores shown)"),
        (ex_names[2], "example_3_livecell_test_a172.png", "Example 3: LIVECell test A172 (full 704x520 image)"),
    ]
    saved_figs = []
    for name, fname, label in fig_specs:
        it = item_by_name[name]
        img_u8, gt = load_item_arrays(it, revvity_coco)
        p0 = np.load(pred_cache_dir / f"s0__{name}.npy")
        p2 = np.load(pred_cache_dir / f"s2__{name}.npy")
        h, w = img_u8.shape[:2]
        crop = (h // 2 - 512, h // 2 + 512, w // 2 - 512, w // 2 + 512) if (h > 1100 and w > 1100) else None
        fpath = ex_dir / fname
        save_example_figure(fpath, f"{label} -- {name}", img_u8, gt, p0, p2, s0_by_name[name], s2_by_name[name], crop_box=crop)
        saved_figs.append(str(fpath))

    payload = {
        "scales": {
            "s0_c6": S0_C6_SCALE, "s0_livecell": S0_LC_SCALE,
            "s2_c6": S2_C6_SCALE, "s2_livecell": S2_LC_SCALE,
            "revvity25": REVVITY_SCALE,
        },
        "s0_summary": s0_agg,
        "s2_summary": s2_agg,
        "markdown_table": table_md,
        "example_images": [Path(p).name for p in saved_figs],
        "s0_per_image": s0_scores,
        "s2_per_image": s2_scores,
    }
    res_json = OUT_ROOT / "final_test_results.json"
    res_md = OUT_ROOT / "final_test_table.md"
    res_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    res_md.write_text(table_md, encoding="utf-8")

    if os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb.login(key=os.environ["WANDB_API_KEY"])
        wandb.init(project=WANDB_PROJECT, name=f"{RUN_NAME}_final_test", config=payload["scales"])
        for k, a0 in s0_agg.items():
            a2 = s2_agg[k]
            wandb.summary[f"test_s0/{k}_ap50"] = a0["ap50"]
            wandb.summary[f"test_s2/{k}_ap50"] = a2["ap50"]
            wandb.summary[f"test_s0/{k}_f1_50"] = a0["f1_50"]
            wandb.summary[f"test_s2/{k}_f1_50"] = a2["f1_50"]
            wandb.summary[f"test_s0/{k}_ap50_95"] = a0["ap50_95"]
            wandb.summary[f"test_s2/{k}_ap50_95"] = a2["ap50_95"]
        wandb.log({"examples": [wandb.Image(p, caption=Path(p).name) for p in saved_figs]})
        wandb.finish()

    if HF_UPLOAD_REPO and os.environ.get("HF_TOKEN"):
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(res_json), path_in_repo=f"{RUN_NAME}/final_test_results.json", repo_id=HF_UPLOAD_REPO, commit_message="final test results")
        api.upload_file(path_or_fileobj=str(res_md), path_in_repo=f"{RUN_NAME}/final_test_table.md", repo_id=HF_UPLOAD_REPO, commit_message="final test table")
        for p in saved_figs:
            api.upload_file(path_or_fileobj=p, path_in_repo=f"{RUN_NAME}/examples/{Path(p).name}", repo_id=HF_UPLOAD_REPO, commit_message=f"example {Path(p).name}")
    print("[eval] ALL DONE!", flush=True)


def main() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    load_keys()
    child = "LOCAL_RANK" in os.environ
    if not child:
        if IS_KAGGLE:
            ensure_dependencies()
        import torch
        from cellpose.models import cache_model_path
        from huggingface_hub import hf_hub_download, snapshot_download

        n_gpu = torch.cuda.device_count()
        print(f"[eval-boot] n_gpu={n_gpu} names={[torch.cuda.get_device_name(i) for i in range(n_gpu)]}", flush=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=DATASET_REPO, repo_type="dataset", local_dir=str(DATA_DIR),
            allow_patterns=["metadata.csv", "test/*", "test_hard/*"], max_workers=8,
        )
        REVVITY_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=REVVITY_REPO, repo_type="dataset", local_dir=str(REVVITY_DIR),
            allow_patterns=["annotations/valid.json", "images/*.png", "LICENSE.txt", "README.md"], max_workers=8,
        )
        cache_model_path("cpsam_v2")
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=MODEL_REPO, filename=MODEL_FILE,
            token=os.environ.get("HF_TOKEN"), local_dir=str(WEIGHTS_DIR),
        )
        if n_gpu > 1:
            env = {**os.environ, "USE_LIBUV": "0"}
            r = subprocess.run(
                [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpu}", "--standalone", str(Path(__file__).resolve())],
                env=env,
            )
            sys.exit(r.returncode)

    import torch
    import torch.distributed as dist

    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    try:
        run_eval(rank, world, local_rank, device)
    finally:
        if ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
