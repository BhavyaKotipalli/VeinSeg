"""Plotting helpers (matplotlib only)."""
from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np


def overlay(img_u8, pred=None, gt=None, alpha=0.35):
    """Grey image + predicted mask filled red + GT contour green (pred contour yellow)."""
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)
    if pred is not None:
        p = pred.astype(bool)
        rgb[p] = (1 - alpha) * rgb[p] + alpha * np.array([255, 0, 0], np.float32)
    rgb = rgb.astype(np.uint8)
    t = max(1, img_u8.shape[0] // 250)
    if gt is not None:
        cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (0, 255, 0), t)
    if pred is not None:
        cs, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cs, -1, (255, 255, 0), t)
    return rgb


def show_pairs(images, masks, titles=None, n=4, path=None):
    n = min(n, len(images))
    fig, ax = plt.subplots(2, n, figsize=(4 * n, 8))
    ax = np.array(ax).reshape(2, n)
    for i in range(n):
        ax[0, i].imshow(images[i], cmap="gray"); ax[0, i].axis("off")
        ax[1, i].imshow(overlay(images[i], gt=masks[i])); ax[1, i].axis("off")
        if titles:
            ax[0, i].set_title(titles[i], fontsize=8)
    ax[0, 0].set_ylabel("image"); ax[1, 0].set_ylabel("GT contour")
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=110)
    plt.show()


def plot_curves(hist, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train loss")
    ax[0].plot(hist.epoch, hist.val_loss, label="val loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE + Dice loss"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.val_dice, color="C2", label="val Dice @0.5")
    best = hist.val_dice.idxmax()
    ax[1].scatter(hist.epoch[best], hist.val_dice[best], color="C3", zorder=3,
                  label=f"best ep {int(hist.epoch[best])}")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("Dice"); ax[1].legend()
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=110)
    plt.show()


def show_predictions(preds, scores, idxs, threshold, path=None, title=""):
    """Rows: image | probability map | binary prediction | overlay vs GT."""
    n = len(idxs)
    fig, ax = plt.subplots(n, 4, figsize=(16, 4 * n))
    ax = np.array(ax).reshape(n, 4)
    for row, i in enumerate(idxs):
        img, gt, prob = preds[i]
        pred = prob > threshold
        s = scores.iloc[i]
        ax[row, 0].imshow(img, cmap="gray"); ax[row, 0].set_title(f"#{i} {s.group[:22]}", fontsize=8)
        im = ax[row, 1].imshow(prob, cmap="magma", vmin=0, vmax=1); ax[row, 1].set_title("P(vessel)")
        ax[row, 2].imshow(pred, cmap="gray"); ax[row, 2].set_title(f"binary @ {threshold}")
        ax[row, 3].imshow(overlay(img, pred, gt > 0))
        ax[row, 3].set_title(f"Dice {s.dice:.3f}  IoU {s.iou:.3f}\nred/yellow=pred, green=GT", fontsize=9)
        for a in ax[row]:
            a.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=100)
    plt.show()
