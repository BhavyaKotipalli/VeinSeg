"""BCE + soft Dice. BCE gives stable per-pixel gradients; Dice optimises region overlap
directly and is insensitive to the ~97:3 background:vessel pixel imbalance."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """1 - soft Dice, computed PER IMAGE then averaged, so small vessels count as much
    as large ones. `smooth` keeps the loss defined when a mask is empty (it then
    pushes predicted probabilities toward 0)."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        p = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        inter = (p * t).sum(1)
        dice = (2 * inter + self.smooth) / (p.sum(1) + t.sum(1) + self.smooth)
        return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.wb, self.wd = bce_weight, dice_weight
        self.dice = SoftDiceLoss()

    def forward(self, logits, target):
        # BCEWithLogits = sigmoid + BCE in one numerically stable op (log-sum-exp)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return self.wb * bce + self.wd * self.dice(logits, target)
