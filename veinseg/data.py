"""Dataset indexing, leakage-safe splitting, preprocessing and augmentation.

Two dataset adapters:
  * "cca"  - Mendeley "Common Carotid Artery Ultrasound Images" (Momot 2022, CC BY 4.0).
             Public direct download. Binary mask = carotid ARTERY lumen (0/255).
  * "musv" - Mus-V (Geng et al., MICCAI 2024, CC BY-NC 4.0). Images are NOT on Kaggle
             (Kaggle only hosts datasets_info.xlsx); the authors distribute them on request.
             The expected layout below is taken from a third-party guide and is checked at
             load time; nothing is assumed silently.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- I/O
def read_gray(path) -> np.ndarray:
    """Read any image as uint8 single-channel. Ultrasound B-mode is intensity-only,
    so RGB/RGBA exports (often with colour overlays/tints) are converted to grey."""
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if a.ndim == 3:
        if a.shape[2] == 4:
            a = a[..., :3]
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if a.dtype != np.uint8:  # e.g. 16-bit exports
        a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return a


def read_label(path) -> np.ndarray:
    """Read a label map WITHOUT any interpolation or colour conversion."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        chans = [m[..., k] for k in range(m.shape[2])]
        if all(np.array_equal(chans[0], c) for c in chans[1:3]):
            m = chans[0]
        else:
            raise ValueError(
                f"{path}: colour-coded mask (channels differ). Add an explicit "
                "colour->class mapping instead of guessing.")
    return m


# ---------------------------------------------------------------------- indexing
def index_cca(root) -> pd.DataFrame:
    """One row per image. group = recording id (filename prefix before '_slice_').
    Subject ids are NOT provided by the dataset (11 subjects, 38 recordings)."""
    root = Path(root)
    imgs = sorted(p for p in root.rglob("*.png") if p.parent.name == "US images")
    rows = []
    for p in imgs:
        m = p.parent.parent / "Expert mask images" / p.name
        if not m.exists():
            continue
        mt = re.match(r"(.+)_slice_(\d+)$", p.stem)
        group, frame = (mt.group(1), int(mt.group(2))) if mt else (p.stem, 0)
        rows.append(dict(image_path=str(p), mask_path=str(m), group=group, frame=frame))
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No 'US images'/'Expert mask images' pairs under {root}")
    print(f"[cca] {len(df)} pairs, {df.group.nunique()} recordings, "
          f"{len(imgs) - len(df)} images without mask")
    return df


def index_musv(root) -> pd.DataFrame:
    """Expected (per third-party guide, verified here at run time):
        .../Videos/{train,valid}/<sequence>/*.png
        .../Annotations/<sequence>/*.png      (0=background, 1=vein, 2=artery)
    Images and masks are paired by (sequence, filename stem)."""
    root = Path(root)
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    ann, vids = {}, []
    for p in files:
        parts = [s.lower() for s in p.parts]
        if "annotations" in parts:
            ann[(p.parent.name, p.stem)] = p
        elif "videos" in parts:
            vids.append(p)
    rows = []
    for p in vids:
        key = (p.parent.name, p.stem)
        if key not in ann:
            continue
        split = p.parent.parent.name.lower()
        nums = re.findall(r"\d+", p.stem)
        rows.append(dict(image_path=str(p), mask_path=str(ann[key]), group=p.parent.name,
                         frame=int(nums[-1]) if nums else 0,
                         official_split=split if split in ("train", "valid") else "unknown"))
    df = pd.DataFrame(rows)
    if df.empty:
        top = sorted({str(p.relative_to(root).parts[:3]) for p in files})[:20]
        raise RuntimeError(
            f"No Videos/Annotations pairs found under {root}. Found {len(files)} image files; "
            f"first path prefixes: {top}. Adapt index_musv() to the real layout.")
    print(f"[musv] {len(df)} pairs, {df.group.nunique()} sequences, "
          f"{len(vids) - len(df)} frames without annotation, "
          f"official split counts: {df.official_split.value_counts().to_dict()}")
    return df


def label_value_census(df: pd.DataFrame, n: int = 200, seed: int = 0) -> dict:
    """Count which raw label values occur (on a sample) - never assume label meanings."""
    sub = df.sample(min(n, len(df)), random_state=seed)
    counts: dict[int, int] = {}
    for p in sub.mask_path:
        for v in np.unique(read_label(p)):
            counts[int(v)] = counts.get(int(v), 0) + 1
    return dict(sorted(counts.items()))


def make_target_fn(dataset: str, target: str = "vein"):
    """Map a raw label map to a binary {0,1} target."""
    if dataset == "cca":
        return lambda m: (m > 127).astype(np.uint8)          # artery lumen (0/255 masks)
    if dataset == "musv":
        if target == "vein":
            return lambda m: (m == 1).astype(np.uint8)       # vein only; artery -> background
        if target == "artery":
            return lambda m: (m == 2).astype(np.uint8)
        if target == "vessel":
            return lambda m: (m > 0).astype(np.uint8)
    raise ValueError(f"unknown dataset/target {dataset}/{target}")


# --------------------------------------------------------------------- splitting
def split_by_group(df: pd.DataFrame, val_frac=0.15, test_frac=0.15, seed=42,
                   block_size=1, use_official_test=False) -> pd.DataFrame:
    """Leakage-safe split: every frame of a recording/sequence goes to exactly one split.

    block_size > 1 keeps chronologically adjacent recordings together (sorted by name,
    which starts with an acquisition timestamp). Without subject ids this reduces - but
    cannot eliminate - the chance that one person's left/right scans land in different
    splits.

    use_official_test: (Mus-V) the authors' 'valid' sequences become our held-out TEST
    set; validation is carved from the official 'train' sequences.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = "train"
    pool = df
    target_test = test_frac * len(df)
    if use_official_test and "official_split" in df and (df.official_split == "valid").any():
        df.loc[df.official_split == "valid", "split"] = "test"
        pool = df[df.split == "train"]
        target_test = 0

    groups = sorted(pool.group.unique())
    blocks = [groups[i:i + block_size] for i in range(0, len(groups), block_size)]
    order = rng.permutation(len(blocks))
    sizes = pool.groupby("group").size()
    target_val = val_frac * len(df)
    n_test = n_val = 0
    for bi in order:
        blk = blocks[bi]
        n = int(sizes[blk].sum())
        if n_test < target_test:
            df.loc[df.group.isin(blk), "split"] = "test"; n_test += n
        elif n_val < target_val:
            df.loc[df.group.isin(blk), "split"] = "val"; n_val += n
    assert_no_leakage(df)
    return df


def assert_no_leakage(df: pd.DataFrame) -> None:
    g = {s: set(df.loc[df.split == s, "group"]) for s in ("train", "val", "test")}
    assert not (g["train"] & g["val"]), "train/val share groups"
    assert not (g["train"] & g["test"]), "train/test share groups"
    assert not (g["val"] & g["test"]), "val/test share groups"
    p = {s: set(df.loc[df.split == s, "image_path"]) for s in ("train", "val", "test")}
    assert not (p["train"] & p["test"]) and not (p["val"] & p["test"]), "image reused across splits"


# ------------------------------------------------------------ preprocessing/aug
def normalize(img_u8: np.ndarray) -> np.ndarray:
    """Per-image z-score. Ultrasound gain/TGC/depth settings change global brightness
    between recordings; per-image standardisation removes that nuisance factor."""
    x = img_u8.astype(np.float32) / 255.0 if img_u8.dtype == np.uint8 else img_u8
    return (x - x.mean()) / (x.std() + 1e-6)


def augment(img: np.ndarray, msk: np.ndarray, rng: np.random.Generator):
    """Ultrasound-plausible augmentation. Geometry is applied identically to image
    (bilinear) and mask (NEAREST, so labels stay {0,1}). No vertical flip: the vertical
    axis is depth from the probe, and flipping it creates anatomy that never occurs."""
    h, w = img.shape
    if rng.random() < 0.5:                                   # probe orientation L/R
        img, msk = img[:, ::-1], msk[:, ::-1]
    if rng.random() < 0.7:                                   # small rotate/scale/shift
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
        M[:, 2] += rng.uniform(-0.05, 0.05, 2) * (w, h)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        msk = cv2.warpAffine(np.ascontiguousarray(msk), M, (w, h), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.5:                                   # gain / brightness
        x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.08, 0.08)
    if rng.random() < 0.3:                                   # gamma (display curve)
        x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.5)
    if rng.random() < 0.3:                                   # multiplicative speckle-like noise
        x = x * (1 + rng.normal(0, 0.08, x.shape).astype(np.float32))
    return np.clip(x, 0, 1).astype(np.float32), np.ascontiguousarray(msk)


class SegDataset(Dataset):
    """Loads every pair once, binarises the label at ORIGINAL resolution, then resizes
    image (INTER_AREA) and mask (INTER_NEAREST) to img_size and caches uint8 arrays in
    RAM (~65 KB/image at 256 px) so epochs are not I/O bound on Colab."""

    def __init__(self, df: pd.DataFrame, img_size: int, target_fn, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.size, self.aug = img_size, augment
        self.images, self.masks = [], []
        for r in self.df.itertuples():
            img = read_gray(r.image_path)
            tgt = target_fn(read_label(r.mask_path))
            if tgt.shape != img.shape:
                tgt = cv2.resize(tgt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.images.append(cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA))
            self.masks.append(cv2.resize(tgt, (img_size, img_size), interpolation=cv2.INTER_NEAREST))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img, msk = self.images[i], self.masks[i]
        if self.aug:
            # seed from torch RNG: reproducible under torch.manual_seed and different
            # per epoch / per DataLoader worker
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            img, msk = augment(img, msk, rng)
        x = normalize(img)
        return (torch.from_numpy(np.ascontiguousarray(x))[None],
                torch.from_numpy(msk.astype(np.float32))[None], i)


def preprocess_for_inference(img_u8: np.ndarray, img_size: int) -> torch.Tensor:
    x = cv2.resize(img_u8, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(normalize(x))[None, None]
