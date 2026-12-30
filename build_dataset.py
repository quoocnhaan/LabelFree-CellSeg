"""Build the clean, non-overlapping LabelFree-CellSeg (v0) instance segmentation dataset.

Combines Glioma C6 v1.2 (all official splits, with `gen` as `test_hard`) and
strictly filtered LIVECell (official train/val/test splits) under one unified
single-class ("cell") labelling rule with zero relabelling or model-generated
pseudo-labels.

Outputs under `--out-dir` (default: data/labelfree_cellseg_v0):
  - train/, val/, test/, test_hard/:
      8-bit greyscale TIFFs (`<id>.tif`) and non-overlapping uint16 label masks
      (`<id>_masks.tif`, 0 = background, 1..N = cells) at native resolution.
  - annotations/instances_{train,val,test,test_hard}.json:
      COCO instance segmentation JSONs built directly from the uint16 masks
      using pixel-exact compressed RLE (`iscrowd=0`, single class `"cell"`).
  - metadata.csv:
      Per-image metadata (source, line, split, file, width, height, cell_count,
      median_diameter, original_file_name).
  - filter_report.json:
      Exact counts of kept/dropped images and cells by split, source, line, and
      rejection reason, plus train-calibrated texture thresholds.

Usage (single-command rebuild):
    python cellseg/build_dataset.py \
        --c6-root data/glioma_c6/dataset \
        --livecell-root data/livecell \
        --out-dir data/labelfree_cellseg_v0
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import orjson
import tifffile
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from scipy import ndimage

cv2.setNumThreads(1)

C6_KEEP_CATEGORIES = {"cellA", "cellB", "cell"}
C6_DROP_CATEGORIES = {"soma"}

C6_SPLITS = [
    ("train", "spec/train/anno_train.json", "spec/train/images"),
    ("val", "spec/valid/anno_valid.json", "spec/valid/images"),
    ("test", "spec/test/anno_test.json", "spec/test/images"),
    ("test_hard", "gen/anno_gen.json", "gen/images"),
]

LC_LINE_DISPLAY = {
    "A172": "A172",
    "BT474": "BT-474",
    "BV2": "BV-2",
    "Huh7": "Huh7",
    "MCF7": "MCF7",
    "SHSY5Y": "SH-SY5Y",
    "SKOV3": "SK-OV-3",
    "SkBr3": "SkBr3",
}

MIN_CELLS_PER_IMAGE = 20
TWIN_IOU_THRESHOLD = 0.5
MAX_TWIN_FRACTION = 0.01
MAX_UNLABELLED_PCT = 2.0


def rasterise_annotations_bbox(
    annotations: list[tuple[int, list[list[float]]]],
    height: int,
    width: int,
) -> list[tuple[int, int, int, int, np.ndarray, int, int]]:
    """Rasterise COCO polygon lists into tight bounding-box binary masks.

    Each item in `annotations` is `(ann_id, segmentation_polygons)`.
    Returns list of `(x0, y0, x1, y1, bin_mask_u8, area, ann_id)` sorted by `ann_id`.
    """
    rendered: list[tuple[int, int, int, int, np.ndarray, int, int]] = []
    for ann_id, seg in sorted(annotations, key=lambda x: x[0]):
        if not isinstance(seg, list) or not seg:
            continue
        valid = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in seg if len(p) >= 6]
        if not valid:
            continue
        all_pts = np.concatenate(valid, axis=0)
        x0 = max(int(math.floor(float(all_pts[:, 0].min()))), 0)
        y0 = max(int(math.floor(float(all_pts[:, 1].min()))), 0)
        x1 = min(int(math.ceil(float(all_pts[:, 0].max()))) + 1, width)
        y1 = min(int(math.ceil(float(all_pts[:, 1].max()))) + 1, height)
        if x1 <= x0 or y1 <= y0:
            continue
        local = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        origin = np.array([x0, y0], dtype=np.float32)
        shifted = [np.round(p - origin).astype(np.int32) for p in valid]
        cv2.fillPoly(local, shifted, 1)
        area = int(local.sum())
        if area > 0:
            rendered.append((x0, y0, x1, y1, local, area, ann_id))
    return rendered


def find_and_remove_twins(
    masks: list[tuple[int, int, int, int, np.ndarray, int, int]],
    iou_thresh: float = TWIN_IOU_THRESHOLD,
) -> tuple[list[tuple[int, int, int, int, np.ndarray, int, int]], int]:
    """Identify duplicate annotations of the same cell (mask IoU > iou_thresh).

    Iterates in deterministic annotation-ID order; keeps the first annotation
    and removes the redundant twin(s). Returns `(kept_masks, n_twins_removed)`.
    """
    n = len(masks)
    if n <= 1:
        return masks, 0

    areas = np.array([m[5] for m in masks], dtype=np.float64)
    boxes = np.array([m[:4] for m in masks], dtype=np.int32)
    kill = np.zeros(n, dtype=bool)

    for i in range(n):
        if kill[i]:
            continue
        iw = np.minimum(boxes[i, 2], boxes[i + 1 :, 2]) - np.maximum(boxes[i, 0], boxes[i + 1 :, 0])
        ih = np.minimum(boxes[i, 3], boxes[i + 1 :, 3]) - np.maximum(boxes[i, 1], boxes[i + 1 :, 1])
        # Necessary condition for I / (Ai + Aj - I) > 0.5: I > (Ai + Aj) / 3
        cand = (iw > 0) & (ih > 0) & (~kill[i + 1 :]) & (iw * ih > (areas[i] + areas[i + 1 :]) / 3.0)
        for rel_j in np.flatnonzero(cand):
            j = i + 1 + int(rel_j)
            xa = max(int(boxes[i, 0]), int(boxes[j, 0]))
            ya = max(int(boxes[i, 1]), int(boxes[j, 1]))
            xb = min(int(boxes[i, 2]), int(boxes[j, 2]))
            yb = min(int(boxes[i, 3]), int(boxes[j, 3]))
            inter = int(
                (
                    masks[i][4][ya - boxes[i, 1] : yb - boxes[i, 1], xa - boxes[i, 0] : xb - boxes[i, 0]]
                    & masks[j][4][ya - boxes[j, 1] : yb - boxes[j, 1], xa - boxes[j, 0] : xb - boxes[j, 0]]
                ).sum()
            )
            union = areas[i] + areas[j] - inter
            if union > 0 and (inter / union) > iou_thresh:
                kill[j] = True

    kept = [m for m, k in zip(masks, kill) if not k]
    return kept, int(kill.sum())


def flatten_non_overlapping(
    masks: list[tuple[int, int, int, int, np.ndarray, int, int]],
    height: int,
    width: int,
) -> tuple[np.ndarray, int]:
    """Flatten masks into a non-overlapping uint16 label image (0=bg, 1..N=cells).

    Paints largest-to-smallest (tie-breaking by original annotation ID) so that
    every overlapping pixel is assigned to the smaller cell. Relabels surviving
    instances contiguously to 1..N.

    Returns `(label_mask_u16, n_fully_covered)`.
    """
    if not masks:
        return np.zeros((height, width), dtype=np.uint16), 0

    ordered = sorted(masks, key=lambda m: (-m[5], m[6]))
    raw = np.zeros((height, width), dtype=np.uint32)
    for lid, (x0, y0, x1, y1, local, _, _) in enumerate(ordered, start=1):
        roi = raw[y0:y1, x0:x1]
        roi[local > 0] = lid

    unique_ids = np.unique(raw)
    unique_ids = unique_ids[unique_ids > 0]
    n_final = int(len(unique_ids))
    if n_final >= 65535:
        raise ValueError(f"Too many cells ({n_final}) for uint16 label mask")
    if n_final == 0:
        return np.zeros((height, width), dtype=np.uint16), len(ordered)

    remap = np.zeros(int(raw.max()) + 1, dtype=np.uint16)
    remap[unique_ids] = np.arange(1, n_final + 1, dtype=np.uint16)
    mask = remap[raw]
    n_fully_covered = len(ordered) - n_final
    return mask, n_fully_covered


def mask_diameters(mask: np.ndarray) -> np.ndarray:
    """Equivalent circular diameters 2 * sqrt(area / pi) for labels 1..N."""
    if int(mask.max()) == 0:
        return np.array([], dtype=np.float64)
    counts = np.bincount(mask.ravel())[1:]
    counts = counts[counts > 0]
    return 2.0 * np.sqrt(counts.astype(np.float64) / math.pi)


def compute_unlabelled_area_pct(
    gray: np.ndarray,
    masks: list[tuple[int, int, int, int, np.ndarray, int, int]],
    texture_threshold: float,
) -> float:
    """Compute unlabelled cell-like area (%) using the standardised 30 px local-SD method."""
    if not masks:
        return 100.0
    h, w = gray.shape
    fg_orig = np.zeros((h, w), dtype=np.uint8)
    areas = np.empty(len(masks), dtype=np.float64)
    for idx, (x0, y0, x1, y1, local, area, _) in enumerate(masks):
        fg_orig[y0:y1, x0:x1] |= local
        areas[idx] = area

    med_d = float(np.median(2.0 * np.sqrt(areas / math.pi)))
    s = 30.0 / max(med_d, 1.0)
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=interp).astype(np.float32)
    fg = cv2.resize(fg_orig, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)

    mu = cv2.GaussianBlur(g, (0, 0), 5)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), 5) - mu * mu, 0.0))
    far = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 5)

    cand = ((sd > texture_threshold) & (far > 6)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(cand)
    comp_areas = stats[1:, 4]
    u_sum = float(comp_areas[comp_areas >= 0.5 * math.pi * 225.0].sum())
    fg_sum = float(fg.sum())
    if (u_sum + fg_sum) <= 0:
        return 100.0
    return 100.0 * u_sum / (u_sum + fg_sum)


def encode_mask_to_coco_rles(mask: np.ndarray) -> list[dict[str, Any]]:
    """Convert uint16 label mask (1..N) into pixel-exact COCO RLE dicts (bbox, area, rle)."""
    h, w = mask.shape
    max_id = int(mask.max())
    if max_id == 0:
        return []

    slices = ndimage.find_objects(mask)
    buf = np.zeros((h, w), dtype=np.uint8, order="F")
    out: list[dict[str, Any]] = []

    for label_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = mask[ys, xs] == label_id
        buf[ys, xs] = sub
        rle = mask_utils.encode(buf)
        buf[ys, xs] = 0

        rle_counts = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
        area = int(sub.sum())
        bbox = [
            float(xs.start),
            float(ys.start),
            float(xs.stop - xs.start),
            float(ys.stop - ys.start),
        ]
        out.append(
            {
                "segmentation": {"size": [h, w], "counts": rle_counts},
                "area": area,
                "bbox": bbox,
                "iscrowd": 0,
            }
        )
    return out


def calibrate_livecell_thresholds(
    train_tasks: list[tuple[str, Path, str, list[tuple[int, list[list[float]]]], list[float]]],
    workers: int,
) -> dict[str, dict[str, float]]:
    """Calibrate per-line local-SD texture thresholds on clean LIVECell train images."""

    def _measure(task):
        _, img_path, raw_line, anns, areas = task
        if len(anns) < MIN_CELLS_PER_IMAGE:
            return None
        im = tifffile.imread(img_path)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        d = float(np.median(2.0 * np.sqrt(np.maximum(np.asarray(areas, dtype=np.float64), 1.0) / math.pi)))
        s = 30.0 / max(d, 1.0)
        interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
        g = cv2.resize(im, None, fx=s, fy=s, interpolation=interp).astype(np.float32)
        fg = np.zeros(g.shape, dtype=np.uint8)
        for _, seg in anns:
            pts = [np.round(np.asarray(p, dtype=np.float32).reshape(-1, 2) * s).astype(np.int32) for p in seg if len(p) >= 6]
            if pts:
                cv2.fillPoly(fg, pts, 1)
        fg_b = fg > 0
        if not fg_b.any():
            return None
        mu = cv2.GaussianBlur(g, (0, 0), 5)
        sd = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), 5) - mu * mu, 0.0))
        return (raw_line, float(np.percentile(sd, 3)), float(np.median(sd[fg_b])))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = [r for r in ex.map(_measure, train_tasks) if r is not None]

    by_line: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for raw_line, p3, med in rows:
        by_line[raw_line].append((p3, med))

    thresholds: dict[str, dict[str, float]] = {}
    for raw_line in sorted(by_line):
        vals = by_line[raw_line]
        noise = float(np.percentile([v[0] for v in vals], 20))
        ins = float(np.median([v[1] for v in vals]))
        t = math.sqrt(noise * ins)
        thresholds[raw_line] = {
            "n_train_images": len(vals),
            "noise_p20_of_p3": round(noise, 4),
            "in_label_median_sd": round(ins, 4),
            "threshold": round(t, 6),
        }
    return thresholds


def build_c6_split(
    c6_root: Path,
    out_dir: Path,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Process all 4 Glioma C6 splits (train, val, test, test_hard)."""
    tasks = []
    c6_stats: dict[str, Any] = {
        "splits": {},
        "soma_dropped_total": 0,
        "fully_covered_total": 0,
    }

    for split_name, anno_rel, img_rel in C6_SPLITS:
        anno_path = c6_root / anno_rel
        img_dir = c6_root / img_rel
        d = json.loads(anno_path.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        unknown = set(cats.values()) - C6_KEEP_CATEGORIES - C6_DROP_CATEGORIES
        if unknown:
            raise ValueError(f"Unexpected C6 categories in {anno_path}: {unknown}")

        keep_ids = {cid for cid, name in cats.items() if name in C6_KEEP_CATEGORIES}
        soma_ids = {cid for cid, name in cats.items() if name in C6_DROP_CATEGORIES}

        anns_by_img: dict[int, list[tuple[int, list[list[float]]]]] = collections.defaultdict(list)
        n_soma = 0
        for a in d["annotations"]:
            if a["category_id"] in keep_ids:
                anns_by_img[a["image_id"]].append((int(a["id"]), a["segmentation"]))
            elif a["category_id"] in soma_ids:
                n_soma += 1
        c6_stats["soma_dropped_total"] += n_soma
        c6_stats["splits"][split_name] = {"images": len(d["images"]), "soma_dropped": n_soma}

        for img_info in sorted(d["images"], key=lambda x: x["file_name"]):
            tasks.append((split_name, img_dir / img_info["file_name"], img_info, anns_by_img[img_info["id"]]))

    def _process_one(task):
        split_name, src_img, img_info, img_anns = task
        fname = img_info["file_name"]
        gray = np.asarray(Image.open(src_img).convert("L"), dtype=np.uint8)
        h, w = gray.shape
        if h != int(img_info["height"]) or w != int(img_info["width"]):
            raise ValueError(f"C6 size mismatch for {fname}: {(h, w)} vs {(img_info['height'], img_info['width'])}")

        rendered = rasterise_annotations_bbox(img_anns, h, w)
        mask, n_fully_covered = flatten_non_overlapping(rendered, h, w)
        diams = mask_diameters(mask)
        n_cells = int(len(diams))
        med_diam = round(float(np.median(diams)), 2) if n_cells > 0 else 0.0

        stem = f"c6__{Path(fname).stem}"
        rel_file = f"{split_name}/{stem}.tif"
        out_img = out_dir / split_name / f"{stem}.tif"
        out_mask = out_dir / split_name / f"{stem}_masks.tif"
        tifffile.imwrite(out_img, gray, compression="zlib")
        tifffile.imwrite(out_mask, mask, compression="zlib")

        coco_anns = encode_mask_to_coco_rles(mask)
        return {
            "source": "glioma_c6",
            "line": "C6",
            "split": split_name,
            "file": rel_file,
            "width": w,
            "height": h,
            "cell_count": n_cells,
            "median_diameter": med_diam,
            "original_file_name": fname,
            "fully_covered": n_fully_covered,
            "coco_anns": coco_anns,
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_one, tasks))

    c6_stats["fully_covered_total"] = sum(r["fully_covered"] for r in results)
    return results, c6_stats


def build_livecell_splits(
    livecell_root: Path,
    out_dir: Path,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter and convert LIVECell official train, val, and test splits."""
    ann_dir = livecell_root / "annotations"
    img_dir = livecell_root / "images"

    split_json: dict[str, tuple[list[dict[str, Any]], dict[int, list[tuple[int, list[list[float]]]]], dict[int, list[float]]]] = {}
    split_fnames: dict[str, set[str]] = {}
    split_dups: dict[str, set[str]] = {}

    raw_totals = {
        "records_by_split": {},
        "unique_files_by_split": {},
        "raw_annotations_by_split": {},
    }

    for s in ("train", "val", "test"):
        d = orjson.loads((ann_dir / f"livecell_coco_{s}.json").read_bytes())
        imgs = d["images"]
        anns = d["annotations"]
        anns_list = list(anns.values()) if isinstance(anns, dict) else anns
        by_img: dict[int, list[tuple[int, list[list[float]]]]] = collections.defaultdict(list)
        by_img_area: dict[int, list[float]] = collections.defaultdict(list)
        for a in anns_list:
            by_img[int(a["image_id"])].append((int(a["id"]), a["segmentation"]))
            by_img_area[int(a["image_id"])].append(float(a["area"]))
        fname_counts = collections.Counter(i["file_name"] for i in imgs)
        split_dups[s] = {k for k, v in fname_counts.items() if v > 1}
        split_fnames[s] = set(fname_counts.keys())
        split_json[s] = (imgs, by_img, by_img_area)

        raw_totals["records_by_split"][s] = len(imgs)
        raw_totals["unique_files_by_split"][s] = len(fname_counts)
        raw_totals["raw_annotations_by_split"][s] = len(anns_list)

    # Cross-split leaks (e.g., 30 images in both train and val)
    cross_split_leaks = (
        (split_fnames["train"] & split_fnames["val"])
        | (split_fnames["train"] & split_fnames["test"])
        | (split_fnames["val"] & split_fnames["test"])
    )

    dropped_records: dict[str, int] = collections.Counter()
    dropped_unique_images: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
    dropped_cells: dict[str, int] = collections.Counter()
    dropped_by_line_reason: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    dropped_by_split_reason: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())

    train_calib_tasks = []
    eval_tasks = []

    for s in ("train", "val", "test"):
        imgs, by_img, by_img_area = split_json[s]
        sub_dir = img_dir / ("livecell_test_images" if s == "test" else "livecell_train_val_images")
        for img_info in sorted(imgs, key=lambda x: (x["file_name"], int(x["id"]))):
            fname = img_info["file_name"]
            raw_line = fname.split("_")[0]
            disp_line = LC_LINE_DISPLAY.get(raw_line, raw_line)
            img_anns = by_img[int(img_info["id"])]
            n_anns = len(img_anns)

            if fname in split_dups[s]:
                reason = "repeated_image"
                dropped_records[reason] += 1
                dropped_unique_images[reason].add((s, fname))
                dropped_cells[reason] += n_anns
                dropped_by_line_reason[disp_line][reason] += 1
                dropped_by_split_reason[s][reason] += 1
                continue
            if fname in cross_split_leaks:
                reason = "train_val_leak"
                dropped_records[reason] += 1
                dropped_unique_images[reason].add((s, fname))
                dropped_cells[reason] += n_anns
                dropped_by_line_reason[disp_line][reason] += 1
                dropped_by_split_reason[s][reason] += 1
                continue

            img_path = sub_dir / fname
            if not img_path.exists():
                raise FileNotFoundError(f"Missing LIVECell image: {img_path}")

            if s == "train":
                train_calib_tasks.append((s, img_path, raw_line, img_anns, by_img_area[int(img_info["id"])]))
            eval_tasks.append((s, img_path, img_info, raw_line, disp_line, img_anns))

    print(f"Calibrating per-line texture thresholds on {len(train_calib_tasks)} clean LIVECell train images...", flush=True)
    t_cal = time.time()
    thresholds = calibrate_livecell_thresholds(train_calib_tasks, workers=workers)
    print(f"Calibrated thresholds in {time.time() - t_cal:.1f}s:", flush=True)
    for raw_line, info in thresholds.items():
        print(f"  {LC_LINE_DISPLAY[raw_line]:8s}: t={info['threshold']:.4f} (n={info['n_train_images']})", flush=True)

    def _eval_and_build(task):
        s, img_path, img_info, raw_line, disp_line, img_anns = task
        fname = img_info["file_name"]
        im = tifffile.imread(img_path)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        gray = np.asarray(im, dtype=np.uint8)
        h, w = gray.shape
        if h != int(img_info["height"]) or w != int(img_info["width"]):
            raise ValueError(f"LIVECell size mismatch for {fname}: {(h, w)} vs {(img_info['height'], img_info['width'])}")

        rendered = rasterise_annotations_bbox(img_anns, h, w)
        n_raw = len(rendered)
        if n_raw < MIN_CELLS_PER_IMAGE:
            return {"status": "drop", "reason": "few_cells", "split": s, "line": disp_line, "file": fname, "n_raw_anns": len(img_anns)}

        kept_masks, n_twins = find_and_remove_twins(rendered, iou_thresh=TWIN_IOU_THRESHOLD)
        if (n_twins / n_raw) > MAX_TWIN_FRACTION:
            return {"status": "drop", "reason": "too_many_twins", "split": s, "line": disp_line, "file": fname, "n_raw_anns": len(img_anns)}

        gap_pct = compute_unlabelled_area_pct(gray, kept_masks, thresholds[raw_line]["threshold"])
        if gap_pct > MAX_UNLABELLED_PCT:
            return {"status": "drop", "reason": "unlabelled_area_gt_2pct", "split": s, "line": disp_line, "file": fname, "n_raw_anns": len(img_anns)}

        mask, n_fully_covered = flatten_non_overlapping(kept_masks, h, w)
        diams = mask_diameters(mask)
        n_cells = int(len(diams))
        if n_cells < MIN_CELLS_PER_IMAGE:
            return {"status": "drop", "reason": "few_cells_after_flatten", "split": s, "line": disp_line, "file": fname, "n_raw_anns": len(img_anns)}

        med_diam = round(float(np.median(diams)), 2)
        stem = f"lc__{Path(fname).stem}"
        rel_file = f"{s}/{stem}.tif"
        tifffile.imwrite(out_dir / s / f"{stem}.tif", gray, compression="zlib")
        tifffile.imwrite(out_dir / s / f"{stem}_masks.tif", mask, compression="zlib")

        coco_anns = encode_mask_to_coco_rles(mask)
        return {
            "status": "keep",
            "source": "livecell",
            "line": disp_line,
            "split": s,
            "file": rel_file,
            "width": w,
            "height": h,
            "cell_count": n_cells,
            "median_diameter": med_diam,
            "original_file_name": fname,
            "twins_deleted": n_twins,
            "fully_covered": n_fully_covered,
            "gap_pct": round(gap_pct, 3),
            "n_raw_anns": len(img_anns),
            "coco_anns": coco_anns,
        }

    print(f"Filtering and building {len(eval_tasks)} clean-split LIVECell candidates...", flush=True)
    t_ev = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        outcomes = list(ex.map(_eval_and_build, eval_tasks))
    print(f"Processed LIVECell candidates in {time.time() - t_ev:.1f}s", flush=True)

    kept_results: list[dict[str, Any]] = []
    twins_deleted_in_kept = 0
    fully_covered_in_kept = 0
    degenerate_polys_in_kept = 0
    twins_by_line = collections.Counter()

    for res in outcomes:
        if res["status"] == "drop":
            reason = res["reason"]
            dropped_records[reason] += 1
            dropped_unique_images[reason].add((res["split"], res["file"]))
            dropped_cells[reason] += res["n_raw_anns"]
            dropped_by_line_reason[res["line"]][reason] += 1
            dropped_by_split_reason[res["split"]][reason] += 1
        else:
            kept_results.append(res)
            twins_deleted_in_kept += res["twins_deleted"]
            fully_covered_in_kept += res["fully_covered"]
            twins_by_line[res["line"]] += res["twins_deleted"]
            degenerate_polys_in_kept += res["n_raw_anns"] - res["twins_deleted"] - res["fully_covered"] - res["cell_count"]

    lc_report = {
        "raw_totals": raw_totals,
        "thresholds_calibrated_on_train": {
            LC_LINE_DISPLAY[k]: v for k, v in thresholds.items()
        },
        "dropped_records_by_reason": dict(sorted(dropped_records.items())),
        "dropped_unique_split_images_by_reason": {
            k: len(v) for k, v in sorted(dropped_unique_images.items())
        },
        "dropped_cells_by_reason": dict(sorted(dropped_cells.items())),
        "dropped_records_by_line_and_reason": {
            line: dict(sorted(cnt.items())) for line, cnt in sorted(dropped_by_line_reason.items())
        },
        "dropped_records_by_split_and_reason": {
            s: dict(sorted(cnt.items())) for s, cnt in sorted(dropped_by_split_reason.items())
        },
        "kept_images_total": len(kept_results),
        "kept_cells_total": sum(r["cell_count"] for r in kept_results),
        "twins_deleted_in_kept_images": twins_deleted_in_kept,
        "twins_deleted_by_line": dict(sorted(twins_by_line.items())),
        "fully_covered_in_kept_images": fully_covered_in_kept,
        "degenerate_polys_in_kept_images": degenerate_polys_in_kept,
    }
    return kept_results, lc_report


def write_coco_and_metadata(
    all_records: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Write deterministic COCO JSONs (one per split) and metadata.csv."""
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic order: split order, then file path
    split_order = {"train": 0, "val": 1, "test": 2, "test_hard": 3}
    all_records.sort(key=lambda r: (split_order[r["split"]], r["file"]))

    # Write metadata.csv
    fieldnames = [
        "source",
        "line",
        "split",
        "file",
        "width",
        "height",
        "cell_count",
        "median_diameter",
        "original_file_name",
    ]
    csv_path = out_dir / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_records:
            writer.writerow({k: r[k] for k in fieldnames})

    # Write one COCO JSON per split
    coco_summary: dict[str, Any] = {}
    for split_name in ("train", "val", "test", "test_hard"):
        split_recs = [r for r in all_records if r["split"] == split_name]
        images_json = []
        anns_json = []
        next_ann_id = 1

        for img_id, r in enumerate(split_recs, start=1):
            images_json.append(
                {
                    "id": img_id,
                    "file_name": r["file"],
                    "width": r["width"],
                    "height": r["height"],
                    "license": 1,
                    "source": r["source"],
                    "line": r["line"],
                    "split": r["split"],
                    "original_file_name": r["original_file_name"],
                    "cell_count": r["cell_count"],
                    "median_diameter": r["median_diameter"],
                }
            )
            for a in r["coco_anns"]:
                anns_json.append(
                    {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "segmentation": a["segmentation"],
                        "area": a["area"],
                        "bbox": a["bbox"],
                        "iscrowd": 0,
                    }
                )
                next_ann_id += 1

        coco_payload = {
            "info": {
                "description": f"LabelFree-CellSeg (v0, {split_name} split): Glioma C6 v1.2 + quality-filtered LIVECell",
                "version": "v0",
                "year": 2026,
                "contributor": "Derived from Glioma C6 v1.2 (Zenodo 17352019) and LIVECell (Edlund et al., Nature Methods 2021)",
            },
            "licenses": [
                {
                    "id": 1,
                    "name": "CC BY-NC 4.0",
                    "url": "https://creativecommons.org/licenses/by-nc/4.0/",
                }
            ],
            "categories": [{"id": 1, "name": "cell", "supercategory": "cell"}],
            "images": images_json,
            "annotations": anns_json,
        }
        out_json = ann_dir / f"instances_{split_name}.json"
        out_json.write_bytes(orjson.dumps(coco_payload))
        coco_summary[split_name] = {
            "json": str(out_json),
            "images": len(images_json),
            "annotations": len(anns_json),
        }

    return coco_summary


def summarize_dataset(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact summary tables by split, source, and line."""
    by_split: dict[str, dict[str, Any]] = {}
    by_source_split: dict[str, dict[str, dict[str, int]]] = collections.defaultdict(lambda: collections.defaultdict(lambda: {"images": 0, "cells": 0}))
    by_line_split: dict[str, dict[str, dict[str, int]]] = collections.defaultdict(lambda: collections.defaultdict(lambda: {"images": 0, "cells": 0}))
    diams_by_line: dict[str, list[float]] = collections.defaultdict(list)

    for s in ("train", "val", "test", "test_hard"):
        sub = [r for r in all_records if r["split"] == s]
        by_split[s] = {
            "images": len(sub),
            "cells": sum(r["cell_count"] for r in sub),
        }

    for r in all_records:
        by_source_split[r["source"]][r["split"]]["images"] += 1
        by_source_split[r["source"]][r["split"]]["cells"] += r["cell_count"]
        by_line_split[r["line"]][r["split"]]["images"] += 1
        by_line_split[r["line"]][r["split"]]["cells"] += r["cell_count"]
        diams_by_line[r["line"]].append(r["median_diameter"])

    return {
        "total_images": len(all_records),
        "total_cells": sum(r["cell_count"] for r in all_records),
        "by_split": by_split,
        "by_source_split": {k: dict(v) for k, v in sorted(by_source_split.items())},
        "by_line_split": {k: dict(v) for k, v in sorted(by_line_split.items())},
        "median_image_diameter_by_line": {
            k: round(float(np.median(v)), 2) for k, v in sorted(diams_by_line.items())
        },
    }


def verify_dataset(out_dir: Path, workers: int) -> dict[str, Any]:
    """Run exhaustive integrity checks on images, masks, splits, metadata.csv, and COCO JSONs."""
    print("\nRunning dataset verification checks...", flush=True)
    t0 = time.time()

    meta_path = out_dir / "metadata.csv"
    with meta_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 1. Check split uniqueness (filenames, original filenames, and image pixel hashes)
    seen_files: dict[str, str] = {}
    seen_orig: dict[tuple[str, str], str] = {}
    for r in rows:
        rel = r["file"]
        split = r["split"]
        orig_key = (r["source"], r["original_file_name"])
        if rel in seen_files:
            raise AssertionError(f"Duplicate output file in metadata: {rel}")
        seen_files[rel] = split
        if orig_key in seen_orig:
            raise AssertionError(f"Leak: {orig_key} appears in both {seen_orig[orig_key]} and {split}")
        seen_orig[orig_key] = split

    # Check disk files match metadata 1-to-1
    disk_images = set()
    disk_masks = set()
    for s in ("train", "val", "test", "test_hard"):
        sdir = out_dir / s
        for p in sdir.glob("*.tif"):
            rel = f"{s}/{p.name}"
            if p.name.endswith("_masks.tif"):
                disk_masks.add(rel)
            else:
                disk_images.add(rel)

    expected_images = {r["file"] for r in rows}
    expected_masks = {r["file"].replace(".tif", "_masks.tif") for r in rows}
    assert disk_images == expected_images, f"Image mismatch: {len(disk_images)} disk vs {len(expected_images)} metadata"
    assert disk_masks == expected_masks, f"Mask mismatch: {len(disk_masks)} disk vs {len(expected_masks)} metadata"

    # 2. Verify every single image & mask file on disk + compute image MD5 hashes
    def _check_pair(r: dict[str, str]):
        img_p = out_dir / r["file"]
        msk_p = out_dir / r["file"].replace(".tif", "_masks.tif")
        im = tifffile.imread(img_p)
        mk = tifffile.imread(msk_p)
        w, h = int(r["width"]), int(r["height"])
        expected_n = int(r["cell_count"])

        assert im.ndim == 2 and im.dtype == np.uint8, f"Bad image format {img_p}: {im.shape} {im.dtype}"
        assert mk.ndim == 2 and mk.dtype == np.uint16, f"Bad mask format {msk_p}: {mk.shape} {mk.dtype}"
        assert im.shape == (h, w), f"Image shape mismatch {img_p}: {im.shape} vs {(h, w)}"
        assert mk.shape == (h, w), f"Mask shape mismatch {msk_p}: {mk.shape} vs {(h, w)}"

        uniq = np.unique(mk)
        assert uniq[0] == 0 or expected_n == len(uniq), f"Unexpected background in {msk_p}"
        fg_ids = uniq[uniq > 0]
        assert len(fg_ids) == expected_n, f"Cell count mismatch {msk_p}: {len(fg_ids)} vs {expected_n}"
        assert np.array_equal(fg_ids, np.arange(1, expected_n + 1, dtype=np.uint16)), f"Non-contiguous IDs in {msk_p}"
        md5 = hashlib.md5(im.tobytes()).hexdigest()
        return (r["split"], r["file"], md5, int((mk > 0).sum()))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        pair_results = list(ex.map(_check_pair, rows))

    md5_by_split: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    fg_pixels_by_file: dict[str, int] = {}
    for s, rel, md5, fg_px in pair_results:
        md5_by_split[md5].append((s, rel))
        fg_pixels_by_file[rel] = fg_px

    cross_split_pixel_dups = [
        (md5, items) for md5, items in md5_by_split.items() if len({s for s, _ in items}) > 1
    ]
    same_split_pixel_dups = [
        (md5, items) for md5, items in md5_by_split.items() if len(items) > 1 and len({s for s, _ in items}) == 1
    ]
    assert not cross_split_pixel_dups, f"Cross-split identical pixel content found: {cross_split_pixel_dups[:5]}"

    # 3. Verify every COCO JSON loads cleanly with pycocotools and matches masks exactly
    coco_checks: dict[str, Any] = {}
    rng = np.random.default_rng(123)
    for s in ("train", "val", "test", "test_hard"):
        jpath = out_dir / "annotations" / f"instances_{s}.json"
        coco = COCO(str(jpath))
        split_rows = [r for r in rows if r["split"] == s]
        assert len(coco.imgs) == len(split_rows), f"COCO {s} image count mismatch"
        assert len(coco.cats) == 1 and list(coco.cats.values())[0]["name"] == "cell", f"COCO {s} bad categories"
        expected_anns = sum(int(r["cell_count"]) for r in split_rows)
        assert len(coco.anns) == expected_anns, f"COCO {s} ann count mismatch: {len(coco.anns)} vs {expected_anns}"

        # Check every image's total RLE area equals mask foreground pixel count (proves no overlap/drift)
        for img_id, info in coco.imgs.items():
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
            assert len(anns) == info["cell_count"], f"COCO {s} cell count mismatch for {info['file_name']}"
            rle_area_sum = sum(int(a["area"]) for a in anns)
            assert rle_area_sum == fg_pixels_by_file[info["file_name"]], (
                f"RLE area sum != uint16 foreground pixels for {info['file_name']}"
            )

        # Full pixel-by-pixel decode round-trip check on all C6 images + up to 5 random LIVECell images per split
        img_ids_all = list(coco.imgs.keys())
        c6_ids = [i for i in img_ids_all if coco.imgs[i]["source"] == "glioma_c6"]
        lc_ids = [i for i in img_ids_all if coco.imgs[i]["source"] == "livecell"]
        sample_lc = rng.choice(lc_ids, size=min(5, len(lc_ids)), replace=False).tolist() if lc_ids else []
        check_ids = c6_ids + sample_lc

        for img_id in check_ids:
            info = coco.imgs[img_id]
            mk = tifffile.imread(out_dir / info["file_name"].replace(".tif", "_masks.tif"))
            anns = coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
            reconstructed = np.zeros_like(mk, dtype=np.uint16)
            overlap_px = 0
            for k, a in enumerate(anns, start=1):
                m = coco.annToMask(a)
                overlap_px += int(((reconstructed > 0) & (m > 0)).sum())
                reconstructed[m > 0] = k
            assert overlap_px == 0, f"COCO RLE overlap detected in {info['file_name']}"
            assert np.array_equal(reconstructed, mk), f"COCO RLE != uint16 mask in {info['file_name']}"

        coco_checks[s] = {
            "images": len(coco.imgs),
            "annotations": len(coco.anns),
            "pixel_exact_verified_images": len(check_ids),
            "pycocotools_loaded": True,
        }

    result = {
        "passed": True,
        "elapsed_sec": round(time.time() - t0, 1),
        "total_images_verified": len(rows),
        "total_cells_verified": sum(int(r["cell_count"]) for r in rows),
        "cross_split_filename_leaks": 0,
        "cross_split_pixel_md5_leaks": len(cross_split_pixel_dups),
        "same_split_pixel_md5_dups": len(same_split_pixel_dups),
        "coco_checks": coco_checks,
    }
    print(f"ALL VERIFICATION CHECKS PASSED in {result['elapsed_sec']}s!", flush=True)
    return result


def generate_contact_sheet(
    out_dir: Path,
    save_path: Path,
    seed: int = 42,
    n_samples: int = 12,
) -> list[str]:
    """Render a 12-image contact sheet (raw greyscale + uint16 mask overlay side-by-side)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (out_dir / "metadata.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    rng = np.random.default_rng(seed)

    # Stratified random sample: 3 random Glioma C6 (covering train/test/test_hard) + 9 random LIVECell across lines
    c6_rows = [r for r in rows if r["source"] == "glioma_c6"]
    lc_rows = [r for r in rows if r["source"] == "livecell"]

    chosen: list[dict[str, str]] = []
    # Pick 3 C6: 1 from train/val, 1 from test, 1 from test_hard (randomly within each)
    for sp_group in ({"train", "val"}, {"test"}, {"test_hard"}):
        pool = [r for r in c6_rows if r["split"] in sp_group]
        if pool:
            chosen.append(pool[int(rng.integers(len(pool)))])

    # Pick 9 LIVECell: 1 random per top-6 lines (A172, SK-OV-3, SkBr3, MCF7, SH-SY5Y, BV-2) + 3 extra random from remaining pool
    lc_lines_priority = ["A172", "SK-OV-3", "SkBr3", "MCF7", "SH-SY5Y", "BV-2"]
    chosen_files = {r["file"] for r in chosen}
    for line in lc_lines_priority:
        pool = [r for r in lc_rows if r["line"] == line and r["file"] not in chosen_files]
        if pool:
            pick = pool[int(rng.integers(len(pool)))]
            chosen.append(pick)
            chosen_files.add(pick["file"])

    remaining_needed = n_samples - len(chosen)
    if remaining_needed > 0:
        pool = [r for r in lc_rows if r["file"] not in chosen_files]
        idxs = rng.choice(len(pool), size=min(remaining_needed, len(pool)), replace=False)
        for idx in idxs:
            chosen.append(pool[int(idx)])

    n_rows = 6
    fig, axes = plt.subplots(n_rows, 4, figsize=(20, 3.3 * n_rows), dpi=150)

    for idx, r in enumerate(chosen[:n_samples]):
        row_i = idx // 2
        col_base = (idx % 2) * 2
        im = tifffile.imread(out_dir / r["file"])
        mk = tifffile.imread(out_dir / r["file"].replace(".tif", "_masks.tif"))

        # Downsample large C6 images only for figure rendering speed/crispness
        if im.shape[1] > 1024:
            scale = 704.0 / im.shape[1]
            im_disp = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            mk_disp = cv2.resize(mk, (im_disp.shape[1], im_disp.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            im_disp, mk_disp = im, mk

        p1, p99 = np.percentile(im_disp, [1, 99])
        norm = np.clip((im_disp.astype(np.float32) - p1) / max(p99 - p1, 1.0), 0.0, 1.0)
        rgb = np.stack([norm, norm, norm], axis=-1)

        n_max = int(mk_disp.max())
        colors = np.zeros((n_max + 1, 3), dtype=np.float32)
        if n_max > 0:
            colors[1:] = rng.uniform(0.2, 1.0, size=(n_max, 3))
        fg = mk_disp > 0
        ov = rgb.copy()
        ov[fg] = 0.60 * rgb[fg] + 0.40 * colors[mk_disp[fg]]
        edges = np.zeros_like(fg)
        edges[1:, :] |= mk_disp[1:, :] != mk_disp[:-1, :]
        edges[:, 1:] |= mk_disp[:, 1:] != mk_disp[:, :-1]
        ov[edges] = [1.0, 1.0, 0.0]

        ax_raw = axes[row_i, col_base]
        ax_ov = axes[row_i, col_base + 1]
        ax_raw.imshow(norm, cmap="gray")
        ax_raw.set_title(
            f"{r['line']} ({r['split']}) — {r['original_file_name']}\n{r['width']}x{r['height']}",
            fontsize=8.5,
        )
        ax_raw.axis("off")

        ax_ov.imshow(ov)
        ax_ov.set_title(
            f"Masks: N={r['cell_count']} cells, med diam={r['median_diameter']} px",
            fontsize=8.5,
        )
        ax_ov.axis("off")

    fig.suptitle("LabelFree-CellSeg (v0) — 12 Sample Images (Raw Greyscale & Non-Overlapping uint16 Masks)", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved contact sheet ({len(chosen)} images) to {save_path}", flush=True)
    return [r["file"] for r in chosen[:n_samples]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the LabelFree-CellSeg (v0) cell instance segmentation dataset.")
    parser.add_argument("--c6-root", type=Path, default=Path("data/glioma_c6/dataset"), help="Unpacked Glioma C6 dataset root.")
    parser.add_argument("--livecell-root", type=Path, default=Path("data/livecell"), help="Unpacked LIVECell dataset root.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/labelfree_cellseg_v0"), help="Output dataset directory.")
    parser.add_argument("--workers", type=int, default=12, help="Number of worker threads.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for contact sheet sampling.")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Optional path to save 12-image contact sheet PNG.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip post-build verification checks.")
    args = parser.parse_args()

    t_start = time.time()

    # Clean output subdirectories for reproducible rebuilds
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "val", "test", "test_hard", "annotations"):
        p = args.out_dir / sub
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    print(f"Building LabelFree-CellSeg (v0) into {args.out_dir}...", flush=True)
    print("1/4 Processing Glioma C6 v1.2...", flush=True)
    c6_records, c6_report = build_c6_split(args.c6_root, args.out_dir, workers=args.workers)
    print(f"  Glioma C6: {len(c6_records)} images, {sum(r['cell_count'] for r in c6_records)} cells", flush=True)

    print("2/4 Filtering and processing LIVECell...", flush=True)
    lc_records, lc_report = build_livecell_splits(args.livecell_root, args.out_dir, workers=args.workers)
    print(f"  LIVECell kept: {len(lc_records)} images, {sum(r['cell_count'] for r in lc_records)} cells", flush=True)

    print("3/4 Writing COCO JSONs and metadata.csv...", flush=True)
    all_records = c6_records + lc_records
    coco_summary = write_coco_and_metadata(all_records, args.out_dir)
    dataset_summary = summarize_dataset(all_records)

    verify_report = None
    if not args.skip_verify:
        verify_report = verify_dataset(args.out_dir, workers=args.workers)

    contact_samples = None
    if args.contact_sheet is not None:
        print("4/4 Rendering contact sheet...", flush=True)
        contact_samples = generate_contact_sheet(args.out_dir, args.contact_sheet, seed=args.seed)

    full_report = {
        "build_time_sec": round(time.time() - t_start, 1),
        "dataset_summary": dataset_summary,
        "glioma_c6": c6_report,
        "livecell": lc_report,
        "coco_outputs": coco_summary,
        "verification": verify_report,
        "contact_sheet_samples": contact_samples,
    }
    report_path = args.out_dir / "filter_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nBuild complete in {full_report['build_time_sec']}s. Report saved to {report_path}", flush=True)

    # Print compact table
    print("\n=== LabelFree-CellSeg (v0) Final Dataset Summary ===")
    print(f"Total: {dataset_summary['total_images']} images, {dataset_summary['total_cells']:,} cells")
    for s in ("train", "val", "test", "test_hard"):
        st = dataset_summary["by_split"][s]
        print(f"  {s:10s}: {st['images']:5d} images, {st['cells']:7,d} cells")
    print("\nBy line:")
    for line, sp_map in dataset_summary["by_line_split"].items():
        tr = sp_map.get("train", {"images": 0, "cells": 0})
        va = sp_map.get("val", {"images": 0, "cells": 0})
        te = sp_map.get("test", {"images": 0, "cells": 0})
        th = sp_map.get("test_hard", {"images": 0, "cells": 0})
        tot_i = tr["images"] + va["images"] + te["images"] + th["images"]
        tot_c = tr["cells"] + va["cells"] + te["cells"] + th["cells"]
        md = dataset_summary["median_image_diameter_by_line"][line]
        print(
            f"  {line:8s}: {tot_i:4d} imgs ({tr['images']:3d}/{va['images']:2d}/{te['images']:3d}/{th['images']:2d}) | "
            f"{tot_c:7,d} cells | med_diam={md:5.1f} px"
        )


if __name__ == "__main__":
    main()
