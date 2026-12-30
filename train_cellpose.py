"""Fine-tune Cellpose (cpsam_v2, v4.3) on LabelFree-CellSeg (single GPU or multi-GPU DDP).

Downloads the public dataset quoocnhaan/LabelFree-CellSeg and pretrained cpsam_v2 weights,
then trains on one GPU or relaunches via `torchrun` when multiple GPUs are available.

Modes (CLI arg or DEFAULT_MODE):
  - s2_train: Main 30,000-step fine-tuning run (30 epochs x 1,000 optimizer steps/epoch,
              50/50 C6/LIVECell per step, C6 resized 0.5x, LIVECell 1.0x, AdamW lr=1e-5 wd=0.1).
  - s0_s1:    Pretrained cpsam_v2 validation scale search (S0) + 200-step smoke test (S1).
"""

from __future__ import annotations

import csv
import datetime
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

# ---------------- Configuration ----------------
DEFAULT_MODE = "s2_train"  # overridden by CLI arg

DATASET_REPO = "quoocnhaan/LabelFree-CellSeg"
MODEL_REPO = os.environ.get("HF_MODEL_REPO", "")  # optional HF repo for checkpoint backup/resume
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "labelfree-cellseg")
RUN_NAME = "S2_main"

C6_SCALE = 0.5
LC_SCALE = 1.0
S0_C6_SCALES = [0.375, 0.5, 0.75, 1.0]
S0_LC_SCALES = [0.75, 1.0, 1.5]

LR = 1e-5
WEIGHT_DECAY = 0.1
EPOCHS = 30
STEPS_PER_EPOCH = 1000  # 30 * 1,000 = 30,000 optimizer steps across both T4 GPUs
WARMUP_STEPS = 1000
SMOKE_STEPS = 200
EVAL_TILE_BATCH = 16
SEED = 42
SAFE_MAX_SESSION_SEC = int(10.5 * 3600)  # cleanly exit before Kaggle's 12h limit

KAGGLE_WORK = Path("/kaggle/working")
IS_KAGGLE = KAGGLE_WORK.exists()
OUT_ROOT = KAGGLE_WORK if IS_KAGGLE else Path(__file__).resolve().parent / "runs"
TMP_ROOT = Path("/tmp/cellseg") if IS_KAGGLE else OUT_ROOT / "tmp"
DATA_DIR = TMP_ROOT / "data" / "labelfree_cellseg_v0"
FLOW_CACHE_DIR = TMP_ROOT / "flows_cache"
CK_ROOT = TMP_ROOT / "ck"


def load_keys() -> None:
    """Load optional HF_TOKEN and WANDB_API_KEY from environment or .env. Never prints keys."""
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
    """Install required packages once on Kaggle parent process without replacing PyTorch."""
    pkgs = [
        "cellpose==4.3",
        "wandb",
        "huggingface_hub",
        "tifffile",
        "imagecodecs",
        "fastremap",
        "pycocotools",
    ]
    print(f"[setup] installing packages: {pkgs}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs],
        check=True,
    )


def download_dataset_once() -> Path:
    """Download public LabelFree-CellSeg dataset from Hugging Face into DATA_DIR."""
    from huggingface_hub import snapshot_download

    if (DATA_DIR / "metadata.csv").exists() and all(
        (DATA_DIR / s).exists() for s in ("train", "val")
    ):
        return DATA_DIR
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[setup] downloading {DATASET_REPO} -> {DATA_DIR} ...", flush=True)
    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        allow_patterns=["metadata.csv", "train/*", "val/*"],
        max_workers=8,
    )
    print(f"[setup] dataset ready in {time.time() - t0:.1f}s", flush=True)
    return DATA_DIR


def load_metadata(data_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with (data_dir / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rel = r["file"].replace("\\", "/")
            img_path = data_dir / rel
            mask_path = img_path.with_name(img_path.stem + "_masks" + img_path.suffix)
            r["img_path"] = str(img_path)
            r["mask_path"] = str(mask_path)
            rows.append(r)
    return rows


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
    border = np.unique(
        np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    )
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
        return {
            "ap50": 1.0, "f1_50": 1.0, "ap50_95": 1.0,
            "tp50": 0.0, "fp50": 0.0, "fn50": 0.0, "n_gt": 0, "n_pred": 0,
        }
    if n_gt == 0 or n_pr == 0:
        return {
            "ap50": 0.0, "f1_50": 0.0, "ap50_95": 0.0,
            "tp50": 0.0, "fp50": float(n_pr), "fn50": float(n_gt), "n_gt": n_gt, "n_pred": n_pr,
        }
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
        return {
            "n_images": 0, "n_gt_cells": 0, "n_pred_cells": 0,
            "ap50": float("nan"), "f1_50": float("nan"), "ap50_95": float("nan"),
        }
    return {
        "n_images": len(per_image),
        "n_gt_cells": int(sum(x["n_gt"] for x in per_image)),
        "n_pred_cells": int(sum(x["n_pred"] for x in per_image)),
        "ap50": float(np.mean([x["ap50"] for x in per_image])),
        "f1_50": float(np.mean([x["f1_50"] for x in per_image])),
        "ap50_95": float(np.mean([x["ap50_95"] for x in per_image])),
    }


def predict_image(model, img_u8, scale: float = 1.0, batch_size: int = EVAL_TILE_BATCH, use_fp16: bool = True):
    import numpy as np
    import torch

    orig_hw = img_u8.shape[:2]
    inp = resize_image(img_u8, scale)
    dev_type = model.device.type if hasattr(model, "device") else "cuda"
    model.net.eval()
    with torch.no_grad(), torch.amp.autocast(
        device_type=dev_type, dtype=torch.float16, enabled=(use_fp16 and dev_type == "cuda")
    ):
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


def normalize_2d_for_cellpose(img_u8):
    import numpy as np
    from cellpose.models import normalize_default
    from cellpose.transforms import normalize_img

    params = {**normalize_default, "normalize": True}
    arr = img_u8.astype(np.float32)
    normed = normalize_img(arr[None, ...], **params, axis=0)
    return np.ascontiguousarray(normed[0], dtype=np.float32)


def make_3ch(img_1ch):
    import numpy as np

    z = np.zeros_like(img_1ch)
    return np.stack((img_1ch, z, z), axis=0)


def flow_cache_paths(row: Dict[str, str], c6_scale: float) -> Tuple[Path, Path, float]:
    scale = c6_scale if row["source"] == "glioma_c6" else LC_SCALE
    stem = Path(row["img_path"]).stem
    tag = f"{row['split']}__{stem}__s{scale:.3f}"
    return (
        FLOW_CACHE_DIR / f"{tag}__img.npy",
        FLOW_CACHE_DIR / f"{tag}__flow.npy",
        scale,
    )


def precompute_flows_ddp(rows: List[Dict[str, str]], c6_scale: float, device, rank: int, world: int) -> None:
    """Compute normalized images + Cellpose flows on GPU in parallel across ranks, saved as float16 .npy on disk."""
    import fastremap
    import numpy as np
    import tifffile
    import torch.distributed as dist
    from cellpose import dynamics

    FLOW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mine = list(range(rank, len(rows), world))
    t0 = time.time()
    newly = 0
    for idx_i, i in enumerate(mine):
        r = rows[i]
        img_f, flow_f, scale = flow_cache_paths(r, c6_scale)
        if img_f.exists() and flow_f.exists():
            continue
        img_u8 = tifffile.imread(r["img_path"])
        img_s = resize_image(img_u8, scale)
        img_norm = normalize_2d_for_cellpose(img_s)

        mask = tifffile.imread(r["mask_path"])
        mask_s = resize_mask(mask, img_s.shape[:2])
        mask_s = fastremap.renumber(mask_s.astype(np.int32), in_place=True)[0]
        # Reuse Cellpose's labels_to_flows on GPU (channel 0=mask, 1=cellprob, 2=dY, 3=dX)
        flow_4ch = dynamics.labels_to_flows([mask_s], device=device)[0]
        flow_3ch = flow_4ch[1:].astype(np.float16)

        # Atomic save so interrupted writes never corrupt cache
        tmp_img = img_f.with_suffix(".tmp.npy")
        tmp_flow = flow_f.with_suffix(".tmp.npy")
        np.save(tmp_img, img_norm.astype(np.float16))
        np.save(tmp_flow, flow_3ch)
        tmp_img.replace(img_f)
        tmp_flow.replace(flow_f)
        newly += 1
        if rank == 0 and ((idx_i + 1) % 100 == 0 or (idx_i + 1) == len(mine)):
            print(
                f"[flows] rank 0 prepared {idx_i + 1}/{len(mine)} ({newly} new) in {time.time() - t0:.1f}s",
                flush=True,
            )
    if world > 1:
        dist.barrier()
    if rank == 0:
        print(f"[flows] all {len(rows)} train/val flows cached on disk in {time.time() - t0:.1f}s", flush=True)


class CachedFlowDataset:
    """Disk-backed dataset streaming float16 cached images/flows from /tmp on demand (low RAM)."""

    def __init__(self, rows: List[Dict[str, str]], c6_scale: float):
        self.rows = rows
        self.c6_scale = c6_scale

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        import numpy as np

        r = self.rows[idx]
        img_f, flow_f, _ = flow_cache_paths(r, self.c6_scale)
        img_1ch = np.load(img_f).astype(np.float32)
        flow_3ch = np.load(flow_f).astype(np.float32)
        is_c6 = 1 if r["source"] == "glioma_c6" else 0
        return img_1ch, flow_3ch, is_c6


def _collate_one(batch):
    return batch[0]


class DistributedWeightedPairSampler:
    """DistributedSampler-compatible 50/50 C6/LIVECell sampler.

    For world_size=2, every optimizer step pairs 1 C6 image and 1 LIVECell image across the two GPUs
    (with random rank assignment per step so both GPUs see both sources equally).
    Deterministic from (seed, epoch) for exact resume.
    """

    def __init__(
        self,
        c6_indices: List[int],
        lc_indices: List[int],
        steps_per_epoch: int,
        world_size: int,
        rank: int,
        seed: int = 42,
    ):
        self.c6_indices = list(c6_indices)
        self.lc_indices = list(lc_indices)
        self.steps_per_epoch = int(steps_per_epoch)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[int]:
        import torch

        g = torch.Generator()
        g.manual_seed(self.seed + 100003 * self.epoch)
        n_total = self.steps_per_epoch * self.world_size
        n_half = (n_total + 1) // 2

        c6_draws = torch.randint(0, len(self.c6_indices), (n_half,), generator=g).tolist()
        lc_draws = torch.randint(0, len(self.lc_indices), (n_half,), generator=g).tolist()
        swaps = torch.randint(0, 2, (n_half,), generator=g).tolist()

        seq: List[int] = []
        for a, b, sw in zip(c6_draws, lc_draws, swaps):
            ia, ib = self.c6_indices[a], self.lc_indices[b]
            if sw:
                seq.append(ib)
                seq.append(ia)
            else:
                seq.append(ia)
                seq.append(ib)
        seq = seq[:n_total]
        mine = seq[self.rank :: self.world_size]
        return iter(mine)


def lr_for_step(step: int, total_steps: int, base_lr: float, warmup_steps: int = 1000) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    hold_end = total_steps // 2
    if step < hold_end:
        return base_lr
    progress = min(1.0, max(0.0, float(step - hold_end) / float(max(1, total_steps - hold_end))))
    min_lr = base_lr * 0.1
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def upload_with_retry(api, local_path: Path, repo_path: str, commit_message: str, attempts: int = 3) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=repo_path,
                repo_id=MODEL_REPO,
                commit_message=commit_message,
            )
            return True
        except Exception as e:
            print(
                f"[hf] upload {repo_path} failed ({type(e).__name__}: {str(e)[-200:]}), try {attempt}/{attempts}",
                flush=True,
            )
            time.sleep(10 * attempt)
    return False


def prune_repo(api) -> None:
    """Squash repo history and permanently delete unreferenced LFS files (drone/train_seg.py)."""
    try:
        api.super_squash_history(
            repo_id=MODEL_REPO,
            commit_message="squash history: keep current files only",
        )
        cur = {
            f.lfs.sha256
            for f in api.list_repo_tree(MODEL_REPO, recursive=True)
            if getattr(f, "lfs", None)
        }
        old = [x for x in api.list_lfs_files(MODEL_REPO) if x.file_oid not in cur]
        if old:
            api.permanently_delete_lfs_files(MODEL_REPO, old)
            print(f"[hf] pruned {len(old)} old LFS file(s) from {MODEL_REPO}", flush=True)
    except Exception as e:
        print(f"[hf] prune repo failed ({type(e).__name__}: {str(e)[-200:]})", flush=True)


def evaluate_val_ddp(
    model,
    val_rows: List[Dict[str, str]],
    c6_scale: float,
    lc_scale: float,
    rank: int,
    world: int,
    use_fp16: bool = True,
) -> Dict[str, float]:
    """Run full-image val inference split across all GPUs, gathering per-image scores to rank 0."""
    import tifffile
    import torch.distributed as dist

    t0 = time.time()
    local_results: List[Tuple[str, Dict[str, float]]] = []
    for i in range(rank, len(val_rows), world):
        r = val_rows[i]
        scale = c6_scale if r["source"] == "glioma_c6" else lc_scale
        img_u8 = tifffile.imread(r["img_path"])
        gt = tifffile.imread(r["mask_path"])
        pred = predict_image(model, img_u8, scale=scale, batch_size=EVAL_TILE_BATCH, use_fp16=use_fp16)
        sc = score_image(gt, pred, ignore_border=True)
        local_results.append((r["source"], sc))

    if world > 1:
        gathered: List[List[Tuple[str, Dict[str, float]]]] = [None] * world  # type: ignore
        dist.all_gather_object(gathered, local_results)
        all_results = [item for sub in gathered for item in sub]
    else:
        all_results = local_results

    per_all = [sc for _, sc in all_results]
    per_c6 = [sc for src, sc in all_results if src == "glioma_c6"]
    per_lc = [sc for src, sc in all_results if src == "livecell"]

    agg_all = aggregate_scores(per_all)
    agg_c6 = aggregate_scores(per_c6)
    agg_lc = aggregate_scores(per_lc)
    return {
        "val/ap50": agg_all["ap50"],
        "val/f1_50": agg_all["f1_50"],
        "val/ap50_95": agg_all["ap50_95"],
        "val/ap50_c6": agg_c6["ap50"],
        "val/f1_50_c6": agg_c6["f1_50"],
        "val/ap50_95_c6": agg_c6["ap50_95"],
        "val/ap50_livecell": agg_lc["ap50"],
        "val/f1_50_livecell": agg_lc["f1_50"],
        "val/ap50_95_livecell": agg_lc["ap50_95"],
        "val/ap50_macro_source": 0.5 * (agg_c6["ap50"] + agg_lc["ap50"]),
        "val/c6_pred_cells": agg_c6["n_pred_cells"],
        "val/c6_gt_cells": agg_c6["n_gt_cells"],
        "val/lc_pred_cells": agg_lc["n_pred_cells"],
        "val/lc_gt_cells": agg_lc["n_gt_cells"],
        "time/val_eval_s": time.time() - t0,
    }


def compute_val_loss_ddp(
    net,
    val_rows: List[Dict[str, str]],
    c6_scale: float,
    device,
    rank: int,
    world: int,
    c6_crops: int = 64,
    lc_crops: int = 170,
) -> Dict[str, float]:
    """Deterministic validation flow+cellprob loss for C6 and LIVECell separately, split across GPUs."""
    import numpy as np
    import torch
    import torch.distributed as dist
    from cellpose.train import _loss_fn_seg
    from cellpose.transforms import random_rotate_and_resize

    c6_rows = [r for r in val_rows if r["source"] == "glioma_c6"]
    lc_rows = [r for r in val_rows if r["source"] == "livecell"]

    rng_state = np.random.get_state()
    net.eval()

    def _subset_loss(sub_rows: List[Dict[str, str]], n_samples: int, seed_offset: int) -> Tuple[float, int]:
        if not sub_rows or n_samples <= 0:
            return 0.0, 0
        # Preload only the tiny subset needed on demand via disk cache
        loss_sum = 0.0
        cnt = 0
        with torch.no_grad():
            for k in range(rank, n_samples, world):
                np.random.seed(2026 + seed_offset + k)
                r = sub_rows[k % len(sub_rows)]
                img_f, flow_f, _ = flow_cache_paths(r, c6_scale)
                img_3ch = make_3ch(np.load(img_f).astype(np.float32))
                flow_3ch = np.load(flow_f).astype(np.float32)
                X, lbl = random_rotate_and_resize(
                    [img_3ch], lbls=[flow_3ch], rescale=np.ones(1, np.float32),
                    bsize=256, scale_range=0.5, device=device,
                )[:2]
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    y = net(X)[0]
                loss = _loss_fn_seg(lbl.float(), y.float(), device)
                loss_sum += float(loss.item())
                cnt += 1
        return loss_sum, cnt

    c6_s, c6_n = _subset_loss(c6_rows, c6_crops, 0)
    lc_s, lc_n = _subset_loss(lc_rows, lc_crops, 10000)
    np.random.set_state(rng_state)
    net.train()

    if world > 1:
        t = torch.tensor([c6_s, c6_n, lc_s, lc_n], dtype=torch.float64, device=device)
        dist.all_reduce(t)
        c6_s, c6_n, lc_s, lc_n = t.tolist()

    l_c6 = c6_s / max(1.0, c6_n)
    l_lc = lc_s / max(1.0, lc_n)
    return {
        "val/loss_c6": l_c6,
        "val/loss_livecell": l_lc,
        "val/loss": 0.5 * (l_c6 + l_lc),
    }


def run_s0_and_s1(rank: int, world: int, local_rank: int, device) -> None:
    """Run S0 (val scale search) and S1 (200-step DDP smoke test + timing projection) on Kaggle T4 x2."""
    import numpy as np
    import tifffile
    import torch
    import torch.distributed as dist
    import wandb
    from cellpose.models import CellposeModel
    from cellpose.train import _loss_fn_seg
    from cellpose.transforms import random_rotate_and_resize
    from huggingface_hub import HfApi

    main_proc = rank == 0
    gpu_name = torch.cuda.get_device_name(local_rank)
    all_rows = load_metadata(DATA_DIR)
    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    c6_val = [r for r in val_rows if r["source"] == "glioma_c6"]
    lc_val = [r for r in val_rows if r["source"] == "livecell"]

    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    use_hf = bool(MODEL_REPO and os.environ.get("HF_TOKEN"))
    wb_s0 = None

    # ---------------- S0: untouched cpsam_v2 val scale search ----------------
    model = CellposeModel(gpu=True, pretrained_model="cpsam_v2", device=device, use_bfloat16=False)
    if main_proc:
        print(f"[S0] loaded untouched cpsam_v2 on {world}x {gpu_name}", flush=True)
        if use_wandb:
            wandb.login(key=os.environ["WANDB_API_KEY"])
            wb_s0 = wandb.init(
                project=WANDB_PROJECT,
                name="S0_val_scale_search_t4x2",
                config={
                    "stage": "S0",
                    "model": "cpsam_v2",
                    "gpus": f"{world}x {gpu_name}",
                    "c6_scales": S0_C6_SCALES,
                    "lc_scales": S0_LC_SCALES,
                },
            )
        # Quick fp16 vs fp32 parity check on C6 val at 0.5x
        t_fp32 = time.time()
        sc_fp32 = [
            score_image(
                tifffile.imread(r["mask_path"]),
                predict_image(model, tifffile.imread(r["img_path"]), scale=0.5, use_fp16=False),
            )["ap50"]
            for r in c6_val
        ]
        dt_fp32 = time.time() - t_fp32
        t_fp16 = time.time()
        sc_fp16 = [
            score_image(
                tifffile.imread(r["mask_path"]),
                predict_image(model, tifffile.imread(r["img_path"]), scale=0.5, use_fp16=True),
            )["ap50"]
            for r in c6_val
        ]
        dt_fp16 = time.time() - t_fp16
        print(
            f"[S0] T4 precision check (4 C6 val @ 0.5x): "
            f"fp32 AP50={np.mean(sc_fp32):.4f} ({dt_fp32:.1f}s) vs "
            f"fp16 AP50={np.mean(sc_fp16):.4f} ({dt_fp16:.1f}s)",
            flush=True,
        )
    if world > 1:
        dist.barrier()

    def _score_subset_ddp(sub_rows: List[Dict[str, str]], scale: float) -> Tuple[Dict[str, float], float]:
        t0 = time.time()
        loc = []
        for i in range(rank, len(sub_rows), world):
            r = sub_rows[i]
            img = tifffile.imread(r["img_path"])
            gt = tifffile.imread(r["mask_path"])
            pred = predict_image(model, img, scale=scale, batch_size=EVAL_TILE_BATCH, use_fp16=True)
            loc.append(score_image(gt, pred, ignore_border=True))
        if world > 1:
            gath: List[List[Dict[str, float]]] = [None] * world  # type: ignore
            dist.all_gather_object(gath, loc)
            merged = [x for sub in gath for x in sub]
        else:
            merged = loc
        return aggregate_scores(merged), time.time() - t0

    c6_results = {}
    for sc in S0_C6_SCALES:
        agg, dt = _score_subset_ddp(c6_val, sc)
        agg["elapsed_s"] = round(dt, 2)
        c6_results[str(sc)] = agg
        if main_proc:
            print(
                f"[S0] C6 val scale={sc:.3f}: AP50={agg['ap50']:.4f} F1@50={agg['f1_50']:.4f} "
                f"AP50-95={agg['ap50_95']:.4f} cells={agg['n_pred_cells']}/{agg['n_gt_cells']} ({dt:.1f}s)",
                flush=True,
            )
            if use_wandb:
                wandb.log({"s0_c6/scale": sc, "s0_c6/ap50": agg["ap50"], "s0_c6/f1_50": agg["f1_50"], "s0_c6/ap50_95": agg["ap50_95"]})

    lc_results = {}
    for sc in S0_LC_SCALES:
        agg, dt = _score_subset_ddp(lc_val, sc)
        agg["elapsed_s"] = round(dt, 2)
        lc_results[str(sc)] = agg
        if main_proc:
            print(
                f"[S0] LIVECell val scale={sc:.3f}: AP50={agg['ap50']:.4f} F1@50={agg['f1_50']:.4f} "
                f"AP50-95={agg['ap50_95']:.4f} cells={agg['n_pred_cells']}/{agg['n_gt_cells']} ({dt:.1f}s)",
                flush=True,
            )
            if use_wandb:
                wandb.log({"s0_lc/scale": sc, "s0_lc/ap50": agg["ap50"], "s0_lc/f1_50": agg["f1_50"], "s0_lc/ap50_95": agg["ap50_95"]})

    if main_proc:
        best_c6_scale = float(max(c6_results.items(), key=lambda kv: kv[1]["ap50"])[0])
        best_lc_scale = float(max(lc_results.items(), key=lambda kv: kv[1]["ap50"])[0])
        comb_ap50 = (
            c6_results[str(best_c6_scale)]["ap50"] * len(c6_val)
            + lc_results[str(best_lc_scale)]["ap50"] * len(lc_val)
        ) / len(val_rows)
        s0_summary = {
            "gpu": f"{world}x {gpu_name}",
            "c6_val_by_scale": c6_results,
            "livecell_val_by_scale": lc_results,
            "best_c6_scale": best_c6_scale,
            "best_lc_scale": best_lc_scale,
            "best_c6_val_ap50": c6_results[str(best_c6_scale)]["ap50"],
            "best_lc_val_ap50": lc_results[str(best_lc_scale)]["ap50"],
            "best_combined_val_ap50": comb_ap50,
            "val_eval_time_s_at_train_scale": round(
                c6_results["0.5"]["elapsed_s"] + lc_results["1.0"]["elapsed_s"], 1
            ),
            "wandb_url": wb_s0.url if wb_s0 is not None else "",
        }
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / "s0_val.json").write_text(json.dumps(s0_summary, indent=2), encoding="utf-8")
        print(
            f"[S0] BEST on val -> C6 scale={best_c6_scale} (AP50={s0_summary['best_c6_val_ap50']:.4f}), "
            f"LIVECell scale={best_lc_scale} (AP50={s0_summary['best_lc_val_ap50']:.4f}), "
            f"Combined AP50={comb_ap50:.4f}",
            flush=True,
        )
        if use_wandb:
            wandb.summary.update(
                {
                    "best_c6_scale": best_c6_scale,
                    "best_lc_scale": best_lc_scale,
                    "best_c6_val_ap50": s0_summary["best_c6_val_ap50"],
                    "best_lc_val_ap50": s0_summary["best_lc_val_ap50"],
                    "best_combined_val_ap50": comb_ap50,
                }
            )
            wandb.finish()

        if use_hf:
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(MODEL_REPO, private=True, exist_ok=True)
            assert api.model_info(MODEL_REPO).private, "HF model repo must be private!"
            upload_with_retry(api, OUT_ROOT / "s0_val.json", "S0_val/s0_val.json", "S0 val scale search")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()

    # ---------------- S1: 200-step DDP smoke test on both T4s ----------------
    c6_tr = [r for r in train_rows if r["source"] == "glioma_c6"]
    lc_tr = [r for r in train_rows if r["source"] == "livecell"]
    smoke_rows = c6_tr + lc_tr[:80]
    precompute_flows_ddp(smoke_rows, C6_SCALE, device, rank, world)

    c6_ids = [i for i, r in enumerate(smoke_rows) if r["source"] == "glioma_c6"]
    lc_ids = [i for i, r in enumerate(smoke_rows) if r["source"] == "livecell"]

    torch.cuda.reset_peak_memory_stats(device)
    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)

    model = CellposeModel(gpu=True, pretrained_model="cpsam_v2", device=device, use_bfloat16=False)
    net = model.net
    ddp_net = (
        torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[local_rank], find_unused_parameters=True
        )
        if world > 1
        else net
    )
    opt = torch.optim.AdamW(ddp_net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    sampler = DistributedWeightedPairSampler(
        c6_ids, lc_ids, steps_per_epoch=SMOKE_STEPS, world_size=world, rank=rank, seed=SEED
    )
    sampler.set_epoch(0)
    step_indices = list(iter(sampler))

    wb_s1 = None
    if main_proc and use_wandb:
        wb_s1 = wandb.init(
            project=WANDB_PROJECT,
            name="S1_smoke_ddp_t4x2",
            config={
                "stage": "S1_smoke",
                "gpus": f"{world}x {gpu_name}",
                "per_gpu_batch": 1,
                "global_batch": world,
                "smoke_steps": SMOKE_STEPS,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "fp16_autocast": True,
            },
        )

    ddp_net.train()
    losses: List[float] = []
    t0 = time.time()
    for step_i, ds_idx in enumerate(step_indices):
        r = smoke_rows[ds_idx]
        img_f, flow_f, _ = flow_cache_paths(r, C6_SCALE)
        img_3ch = make_3ch(np.load(img_f).astype(np.float32))
        flow_3ch = np.load(flow_f).astype(np.float32)

        X, lbl = random_rotate_and_resize(
            [img_3ch], lbls=[flow_3ch], rescale=np.ones(1, np.float32),
            bsize=256, scale_range=0.5, device=device,
        )[:2]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            y = ddp_net(X)[0]
        loss = _loss_fn_seg(lbl.float(), y.float(), device)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ddp_net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        lv = float(loss.item())
        if world > 1:
            t_l = torch.tensor([lv], dtype=torch.float64, device=device)
            dist.all_reduce(t_l)
            lv = float(t_l.item() / world)
        losses.append(lv)
        if main_proc and (step_i + 1) % 20 == 0:
            avg20 = float(np.mean(losses[-20:]))
            print(f"[S1] step {step_i + 1:03d}/{SMOKE_STEPS} loss_avg20={avg20:.4f}", flush=True)
            if use_wandb:
                wandb.log({"smoke/loss": avg20, "step": step_i + 1})

    torch.cuda.synchronize(device)
    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    if world > 1:
        t_mem = torch.tensor([peak_gb], dtype=torch.float64, device=device)
        dist.all_reduce(t_mem, op=dist.ReduceOp.MAX)
        peak_gb = float(t_mem.item())

    if main_proc:
        sec_per_step = elapsed / SMOKE_STEPS
        loss_first20 = float(np.mean(losses[:20]))
        loss_last20 = float(np.mean(losses[-20:]))
        val_s = s0_summary["val_eval_time_s_at_train_scale"]
        proj_train_h = (EPOCHS * STEPS_PER_EPOCH * sec_per_step) / 3600.0
        # 30 epochs * (val_s + ~15s val_loss + ~75s HF upload+prune)
        proj_overhead_h = (EPOCHS * (val_s + 90.0)) / 3600.0
        proj_total_h = proj_train_h + proj_overhead_h
        s1_summary = {
            "gpu": f"{world}x {gpu_name}",
            "smoke_steps": SMOKE_STEPS,
            "per_gpu_batch": 1,
            "global_batch": world,
            "elapsed_s": round(elapsed, 2),
            "sec_per_optimizer_step": round(sec_per_step, 4),
            "peak_vram_gb_per_gpu": round(peak_gb, 2),
            "loss_first20": round(loss_first20, 4),
            "loss_last20": round(loss_last20, 4),
            "loss_dropped": bool(loss_last20 < loss_first20),
            "est_val_s_per_epoch": val_s,
            "proj_30k_train_hours": round(proj_train_h, 2),
            "proj_30k_overhead_hours": round(proj_overhead_h, 2),
            "proj_30k_total_hours": round(proj_total_h, 2),
            "wandb_url": wb_s1.url if wb_s1 is not None else "",
        }
        (OUT_ROOT / "s1_smoke.json").write_text(json.dumps(s1_summary, indent=2), encoding="utf-8")
        print(
            f"[S1] DONE: {sec_per_step:.4f} s/step | peak VRAM={peak_gb:.2f} GB/GPU | "
            f"loss {loss_first20:.4f} -> {loss_last20:.4f} (dropped={s1_summary['loss_dropped']}) | "
            f"projected S2 (30k steps): {proj_train_h:.2f}h train + {proj_overhead_h:.2f}h val/upload = "
            f"{proj_total_h:.2f}h total",
            flush=True,
        )
        if use_wandb:
            wandb.summary.update(s1_summary)
            wandb.finish()
        if use_hf:
            api = HfApi(token=os.environ["HF_TOKEN"])
            upload_with_retry(api, OUT_ROOT / "s1_smoke.json", "S1_smoke/s1_smoke.json", "S1 200-step smoke test")


def run_s2_train(rank: int, world: int, local_rank: int, device, t_session_start: float) -> None:
    """S2: Main 30,000-step DDP fine-tuning run on Kaggle T4 x2."""
    import numpy as np
    import torch
    import torch.distributed as dist
    import wandb
    from cellpose.models import CellposeModel
    from cellpose.train import _loss_fn_seg
    from cellpose.transforms import random_rotate_and_resize
    from huggingface_hub import HfApi, hf_hub_download

    main_proc = rank == 0
    gpu_name = torch.cuda.get_device_name(local_rank)
    token = os.environ.get("HF_TOKEN")
    use_hf = bool(MODEL_REPO and token)
    api = HfApi(token=token) if use_hf else None
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))

    all_rows = load_metadata(DATA_DIR)
    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    train_c6_ids = [i for i, r in enumerate(train_rows) if r["source"] == "glioma_c6"]
    train_lc_ids = [i for i, r in enumerate(train_rows) if r["source"] == "livecell"]

    if main_proc:
        if use_hf:
            api.create_repo(MODEL_REPO, private=True, exist_ok=True)
            assert api.model_info(MODEL_REPO).private, "HF model repo must be private!"
        print(
            f"[S2] {world}x {gpu_name} | train: {len(train_c6_ids)} C6 + {len(train_lc_ids)} LIVECell | "
            f"val: {sum(r['source']=='glioma_c6' for r in val_rows)} C6 + "
            f"{sum(r['source']=='livecell' for r in val_rows)} LIVECell",
            flush=True,
        )

    # Precompute all train + val flows to disk (float16 .npy, ~2.8 GB total on /tmp, low RAM!)
    precompute_flows_ddp(train_rows + val_rows, C6_SCALE, device, rank, world)

    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)

    model = CellposeModel(gpu=True, pretrained_model="cpsam_v2", device=device, use_bfloat16=False)
    net = model.net
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    run_dir = CK_ROOT / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_ap50 = -1.0
    best_epoch = 0
    history: List[Dict] = []

    # Check local run_dir or HF for last.pt on rank 0 once, then broadcast path
    resume_file_str = ""
    if main_proc:
        if (run_dir / "last.pt").exists():
            resume_file_str = str(run_dir / "last.pt")
        elif use_hf:
            repo_files = set(api.list_repo_files(MODEL_REPO))
            if f"{RUN_NAME}/last.pt" in repo_files:
                print(f"[S2] found {RUN_NAME}/last.pt on HF -> downloading to resume...", flush=True)
                dl = hf_hub_download(
                    repo_id=MODEL_REPO,
                    filename=f"{RUN_NAME}/last.pt",
                    token=token,
                    local_dir=str(run_dir / "resume_dl"),
                )
                resume_file_str = str(dl)
    if world > 1:
        obj = [resume_file_str]
        dist.broadcast_object_list(obj, src=0)
        resume_file_str = obj[0]

    if resume_file_str:
        ck = torch.load(resume_file_str, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"])
        global_step = int(ck["step"])
        best_ap50 = float(ck["best_ap50"])
        best_epoch = int(ck["best_epoch"])
        history = list(ck.get("history", []))
        if main_proc:
            print(
                f"[S2] RESUMED from epoch {start_epoch} (step {global_step}), "
                f"best val/ap50={best_ap50:.4f} at epoch {best_epoch}",
                flush=True,
            )
        del ck
        gc.collect()

    ddp_net = (
        torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[local_rank], find_unused_parameters=True
        )
        if world > 1
        else net
    )

    total_steps = EPOCHS * STEPS_PER_EPOCH
    sampler = DistributedWeightedPairSampler(
        train_c6_ids, train_lc_ids, steps_per_epoch=STEPS_PER_EPOCH,
        world_size=world, rank=rank, seed=SEED,
    )

    cfg = {
        "stage": "S2_main",
        "run_name": RUN_NAME,
        "model": "cpsam_v2",
        "cellpose_version": "4.3",
        "gpus": f"{world}x {gpu_name}",
        "per_gpu_batch": 1,
        "global_batch": world,
        "epochs": EPOCHS,
        "steps_per_epoch": STEPS_PER_EPOCH,
        "total_steps": total_steps,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": WARMUP_STEPS,
        "c6_scale": C6_SCALE,
        "lc_scale": LC_SCALE,
        "sampling": "50% C6 / 50% LIVECell per optimizer step (DistributedWeightedPairSampler)",
        "precision": "fp16 autocast + GradScaler (T4)",
        "bsize": 256,
        "scale_range": 0.5,
        "seed": SEED,
    }

    wb_url = ""
    if main_proc and use_wandb:
        wandb.login(key=os.environ["WANDB_API_KEY"])
        wb_run = wandb.init(
            project=WANDB_PROJECT,
            name=f"{RUN_NAME}_ddp",
            id=f"{RUN_NAME}-ddp-v1",
            resume="allow",
            config=cfg,
        )
        wb_url = str(wb_run.url)
        print(f"[S2] W&B run URL: {wb_url}", flush=True)
        (OUT_ROOT / "wandb_url.txt").write_text(wb_url, encoding="utf-8")

    ds = CachedFlowDataset(train_rows, C6_SCALE)

    for epoch in range(start_epoch, EPOCHS):
        t_ep = time.time()
        sampler.set_epoch(epoch)
        # Re-seed per-epoch augmentation deterministically per rank so resumes are reproducible
        np.random.seed(SEED + epoch * 997 + rank * 31)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=1,
            sampler=sampler,
            num_workers=2,
            prefetch_factor=2,
            collate_fn=_collate_one,
        )

        ddp_net.train()
        loss_c6_sum, n_c6 = 0.0, 0
        loss_lc_sum, n_lc = 0.0, 0
        loss_all_sum, n_all = 0.0, 0

        for img_1ch, flow_3ch, is_c6 in loader:
            lr_now = lr_for_step(global_step, total_steps, LR, WARMUP_STEPS)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            img_3ch = make_3ch(img_1ch)
            X, lbl = random_rotate_and_resize(
                [img_3ch], lbls=[flow_3ch], rescale=np.ones(1, np.float32),
                bsize=256, scale_range=0.5, device=device,
            )[:2]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                y = ddp_net(X)[0]
            loss = _loss_fn_seg(lbl.float(), y.float(), device)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ddp_net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            lv = float(loss.item())
            loss_all_sum += lv
            n_all += 1
            if is_c6:
                loss_c6_sum += lv
                n_c6 += 1
            else:
                loss_lc_sum += lv
                n_lc += 1
            global_step += 1

        train_time = time.time() - t_ep
        if world > 1:
            tl = torch.tensor(
                [loss_all_sum, n_all, loss_c6_sum, n_c6, loss_lc_sum, n_lc],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(tl)
            loss_all_sum, n_all, loss_c6_sum, n_c6, loss_lc_sum, n_lc = tl.tolist()

        tr_loss = loss_all_sum / max(1.0, n_all)
        tr_loss_c6 = loss_c6_sum / max(1.0, n_c6)
        tr_loss_lc = loss_lc_sum / max(1.0, n_lc)

        # Validation loss + full 174-image val AP@0.5 split across both GPUs
        t_val = time.time()
        vloss = compute_val_loss_ddp(net, val_rows, C6_SCALE, device, rank, world)
        veval = evaluate_val_ddp(model, val_rows, C6_SCALE, LC_SCALE, rank, world, use_fp16=True)
        val_time = time.time() - t_val

        stop_now = 0
        if main_proc:
            ep_num = epoch + 1
            c6_loss_gap = vloss["val/loss_c6"] - tr_loss_c6
            rec = {
                "epoch": ep_num,
                "step": global_step,
                "lr": opt.param_groups[0]["lr"],
                "train/loss": tr_loss,
                "train/loss_c6": tr_loss_c6,
                "train/loss_livecell": tr_loss_lc,
                **vloss,
                "val/c6_loss_gap": c6_loss_gap,
                **veval,
                "time/train_s": train_time,
                "time/val_total_s": val_time,
            }
            is_best = rec["val/ap50"] > best_ap50
            if is_best:
                best_ap50 = rec["val/ap50"]
                best_epoch = ep_num
            rec["best/val_ap50"] = best_ap50
            rec["best/epoch"] = best_epoch
            history.append(rec)

            if use_wandb:
                wandb.log(rec, step=ep_num)

            alerts = []
            if len(history) >= 5:
                c6_start = history[0]["val/ap50_c6"]
                lc_peak = max(h["val/ap50_livecell"] for h in history)
                if (rec["val/ap50_c6"] - c6_start) > 0.03 and (lc_peak - rec["val/ap50_livecell"]) > 0.025:
                    alerts.append(
                        f"ALERT_DRIFT: C6_val={rec['val/ap50_c6']:.4f} rising while "
                        f"LIVECell_val={rec['val/ap50_livecell']:.4f} dropped from peak {lc_peak:.4f}"
                    )
            if c6_loss_gap > 0.35:
                alerts.append(
                    f"ALERT_C6_OVERFIT: val_loss_c6={vloss['val/loss_c6']:.4f} vs "
                    f"train_loss_c6={tr_loss_c6:.4f} (gap={c6_loss_gap:.4f})"
                )

            print(
                f"[S2] ep {ep_num:02d}/{EPOCHS} (step {global_step}) "
                f"tr={tr_loss:.4f} (c6={tr_loss_c6:.4f}, lc={tr_loss_lc:.4f}) | "
                f"va_loss=(c6={vloss['val/loss_c6']:.4f}, lc={vloss['val/loss_livecell']:.4f}, gap={c6_loss_gap:+.4f}) | "
                f"val AP50={rec['val/ap50']:.4f} (c6={rec['val/ap50_c6']:.4f}, lc={rec['val/ap50_livecell']:.4f}, "
                f"macro={rec['val/ap50_macro_source']:.4f}) | "
                f"t={train_time:.0f}s+{val_time:.0f}s{' *BEST*' if is_best else ''}",
                flush=True,
            )
            for a in alerts:
                print(f"[S2] >>> {a}", flush=True)

            # Save best.pt (Cellpose-compatible pure float32 state_dict) and last.pt (full resume state)
            t_up = time.time()
            if is_best:
                best_tmp = run_dir / "best.pt.tmp"
                torch.save(net.state_dict(), best_tmp)
                best_tmp.replace(run_dir / "best.pt")
                best_meta = {
                    "epoch": best_epoch,
                    "step": global_step,
                    "val_ap50": best_ap50,
                    "val_ap50_c6": rec["val/ap50_c6"],
                    "val_ap50_livecell": rec["val/ap50_livecell"],
                    "val_ap50_macro_source": rec["val/ap50_macro_source"],
                    "val_f1_50": rec["val/f1_50"],
                    "val_ap50_95": rec["val/ap50_95"],
                    "cfg": cfg,
                    "wandb_url": wb_url,
                }
                (run_dir / "best_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
                (OUT_ROOT / "best_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")

            last_tmp = run_dir / "last.pt.tmp"
            torch.save(
                {
                    "model": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": ep_num,
                    "step": global_step,
                    "sampler_epoch": ep_num,
                    "best_ap50": best_ap50,
                    "best_epoch": best_epoch,
                    "history": history,
                    "cfg": cfg,
                },
                last_tmp,
            )
            last_tmp.replace(run_dir / "last.pt")
            hist_txt = json.dumps(history, indent=2)
            (run_dir / "history.json").write_text(hist_txt, encoding="utf-8")
            (OUT_ROOT / "history.json").write_text(hist_txt, encoding="utf-8")

            # Optional upload to private HF model repo
            if use_hf:
                if is_best:
                    upload_with_retry(
                        api, run_dir / "best.pt", f"{RUN_NAME}/best.pt",
                        f"{RUN_NAME} epoch {ep_num}: best.pt (val/ap50={best_ap50:.4f})",
                    )
                    upload_with_retry(
                        api, run_dir / "best_meta.json", f"{RUN_NAME}/best_meta.json",
                        f"{RUN_NAME} epoch {ep_num}: best_meta.json",
                    )
                upload_with_retry(
                    api, run_dir / "last.pt", f"{RUN_NAME}/last.pt",
                    f"{RUN_NAME} epoch {ep_num}: last.pt",
                )
                upload_with_retry(
                    api, run_dir / "history.json", f"{RUN_NAME}/history.json",
                    f"{RUN_NAME} epoch {ep_num}: history.json",
                )
                prune_repo(api)
            up_time = time.time() - t_up
            elapsed_sess = time.time() - t_session_start
            print(
                f"[S2] ep {ep_num:02d} HF upload+prune={up_time:.1f}s | session_elapsed={elapsed_sess/3600:.2f}h",
                flush=True,
            )
            if ep_num < EPOCHS and elapsed_sess > SAFE_MAX_SESSION_SEC:
                print(
                    f"[S2] SAFE_TIME_STOP after epoch {ep_num}/{EPOCHS} ({elapsed_sess/3600:.2f}h); "
                    f"push kernel again to resume from HF {RUN_NAME}/last.pt",
                    flush=True,
                )
                stop_now = 1

        if world > 1:
            t_stop = torch.tensor([stop_now], dtype=torch.int32, device=device)
            dist.broadcast(t_stop, src=0)
            stop_now = int(t_stop.item())
            dist.barrier()

        if stop_now:
            break

    if main_proc:
        best_rec = max(history, key=lambda h: h["val/ap50"]) if history else {}
        status = {
            "completed_epochs": len(history),
            "target_epochs": EPOCHS,
            "finished": len(history) >= EPOCHS,
            "best_epoch": best_rec.get("epoch"),
            "best_step": best_rec.get("step"),
            "best_val_ap50": best_rec.get("val/ap50"),
            "best_val_ap50_c6": best_rec.get("val/ap50_c6"),
            "best_val_ap50_livecell": best_rec.get("val/ap50_livecell"),
            "session_minutes": round((time.time() - t_session_start) / 60.0, 2),
            "wandb_url": wb_url,
            "gpu": f"{world}x {gpu_name}",
        }
        (OUT_ROOT / "s2_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"[S2] SESSION END: {json.dumps(status)}", flush=True)
        if use_wandb:
            wandb.summary.update(
                {
                    "best/epoch": status["best_epoch"],
                    "best/val_ap50": status["best_val_ap50"],
                    "best/val_ap50_c6": status["best_val_ap50_c6"],
                    "best/val_ap50_livecell": status["best_val_ap50_livecell"],
                }
            )
            wandb.finish()


def main() -> None:
    t_session_start = time.time()
    argv = [a for a in sys.argv[1:] if not a.startswith("-")]
    mode = argv[0] if argv else DEFAULT_MODE
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    load_keys()

    child = "LOCAL_RANK" in os.environ
    if not child:
        if IS_KAGGLE:
            ensure_dependencies()
        import torch
        from cellpose.models import cache_model_path

        n_gpu = torch.cuda.device_count()
        print(
            f"[boot] mode={mode} torch={torch.__version__} cuda={torch.cuda.is_available()} "
            f"n_gpu={n_gpu} names={[torch.cuda.get_device_name(i) for i in range(n_gpu)]}",
            flush=True,
        )
        if n_gpu == 0:
            raise SystemExit("No CUDA GPU detected!")
        # Verify never P100
        for i in range(n_gpu):
            if "P100" in torch.cuda.get_device_name(i).upper():
                raise SystemExit("Refusing to run on P100 (PyTorch cu128 unsupported); use NvidiaTeslaT4!")
        # Download dataset and cpsam_v2 weights ONCE in parent so DDP ranks don't race
        download_dataset_once()
        cache_model_path("cpsam_v2")
        disk_tmp = shutil.disk_usage("/tmp" if IS_KAGGLE else str(OUT_ROOT))
        print(f"[boot] /tmp free={disk_tmp.free / (1024**3):.1f} GB", flush=True)

        if n_gpu > 1:
            print(f"[boot] launching torchrun DDP across {n_gpu} GPUs...", flush=True)
            env = {**os.environ, "USE_LIBUV": "0"}
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    f"--nproc_per_node={n_gpu}",
                    "--standalone",
                    str(Path(__file__).resolve()),
                    mode,
                ],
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
        if mode == "s0_s1":
            run_s0_and_s1(rank, world, local_rank, device)
        elif mode == "s2_train":
            run_s2_train(rank, world, local_rank, device, t_session_start)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    finally:
        if ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
