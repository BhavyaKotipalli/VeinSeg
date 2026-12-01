"""Seeding, training/validation loops, checkpointing and original-resolution evaluation."""
from __future__ import annotations

import json
import os
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import preprocess_for_inference, read_gray, read_label
from .metrics import per_image


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def make_loader(ds, batch_size, shuffle, seed, num_workers=2):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=False, persistent_workers=num_workers > 0)


def _batch_dice(logits, target, thr=0.5):
    """Hard Dice per image (used only for monitoring/model selection on validation)."""
    pred = (torch.sigmoid(logits) > thr).float().flatten(1)
    t = target.flatten(1)
    inter = (pred * t).sum(1)
    den = pred.sum(1) + t.sum(1)
    return torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den))


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler=None):
    model.train()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(x)                       # forward
            loss = loss_fn(logits.float(), y)
        if scaler is not None:                      # mixed precision on GPU
            scaler.scale(loss).backward()           # backprop
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / n


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total, n, dices = 0.0, 0, []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss_fn(logits, y).item() * x.size(0)
        n += x.size(0)
        dices.append(_batch_dice(logits, y).cpu())
    return total / n, torch.cat(dices).mean().item()


def fit(model, train_loader, val_loader, loss_fn, device, out_dir, epochs=30, lr=1e-3,
        weight_decay=1e-5, patience=8, config: dict | None = None):
    """Adam + ReduceLROnPlateau. Best checkpoint chosen on VALIDATION hard Dice only."""
    os.makedirs(out_dir, exist_ok=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    hist, best, best_ep, bad = [], -1.0, -1, 0
    ckpt = os.path.join(out_dir, "best_model.pt")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, loss_fn, opt, device, scaler)
        va_loss, va_dice = validate(model, val_loader, loss_fn, device)
        sched.step(va_dice)
        hist.append(dict(epoch=ep, train_loss=tr, val_loss=va_loss, val_dice=va_dice,
                         lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        flag = ""
        if va_dice > best:
            best, best_ep, bad, flag = va_dice, ep, 0, "  * saved"
            torch.save(dict(model_state=model.state_dict(), epoch=ep, val_dice=va_dice,
                            config=config or {}), ckpt)
        else:
            bad += 1
        print(f"ep {ep:3d} | train {tr:.4f} | val {va_loss:.4f} | val Dice {va_dice:.4f} "
              f"| lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:5.1f}s{flag}")
        if bad >= patience:
            print(f"early stop: no val Dice improvement for {patience} epochs")
            break
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    print(f"best val Dice {best:.4f} at epoch {best_ep} -> {ckpt}")
    return pd.DataFrame(hist), ckpt


def load_checkpoint(model, path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    return ck


@torch.no_grad()
def predict_prob(model, img_u8: np.ndarray, img_size: int, device) -> np.ndarray:
    """Probability map at the ORIGINAL image resolution (bilinear upsampling of logits)."""
    x = preprocess_for_inference(img_u8, img_size).to(device)
    logits = model(x)
    logits = F.interpolate(logits, size=img_u8.shape[:2], mode="bilinear", align_corners=False)
    return torch.sigmoid(logits)[0, 0].cpu().numpy()


def predict_split(model, df, img_size, device, target_fn):
    """Returns list of (image, gt, prob) at original resolution."""
    out = []
    for r in df.itertuples():
        img = read_gray(r.image_path)
        gt = target_fn(read_label(r.mask_path))
        if gt.shape != img.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        out.append((img, gt, predict_prob(model, img, img_size, device)))
    return out


def score_predictions(preds, df, threshold=0.5) -> pd.DataFrame:
    rows = []
    for (img, gt, prob), r in zip(preds, df.itertuples()):
        d = per_image(prob > threshold, gt > 0)
        d.update(image_path=r.image_path, group=r.group)
        rows.append(d)
    return pd.DataFrame(rows)


def tune_threshold(preds, df, grid=np.round(np.arange(0.2, 0.81, 0.05), 2)):
    """Pick the probability threshold on the VALIDATION set (never on test)."""
    res = {float(t): score_predictions(preds, df, t).dice.mean() for t in grid}
    best = max(res, key=res.get)
    return best, res


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
