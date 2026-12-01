"""U-Net (Ronneberger et al., 2015) implemented from scratch, with BatchNorm and
'same' padding so the output mask has the same H x W as the input."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv3x3 -> BN -> ReLU) x 2. bias=False because BN's beta already adds a bias."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2x2 (halves H, W) then DoubleConv (changes channels)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(c_in, c_out)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """ConvTranspose 2x2 stride 2 (doubles H, W, halves channels), concatenate the
    encoder skip feature map (same H, W), then DoubleConv."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(c_in, c_in // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(c_in // 2 + c_out, c_out)

    def forward(self, x, skip):
        x = self.up(x)
        dy, dx = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        if dy or dx:  # only needed when H or W is not divisible by 2**depth
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """depth=4, base=32, 256x256 grey input:
        enc0 [B,32,256,256] -> enc1 [B,64,128,128] -> enc2 [B,128,64,64]
        -> enc3 [B,256,32,32] -> bottleneck [B,512,16,16]
        -> dec3 [B,256,32,32] -> dec2 [B,128,64,64] -> dec1 [B,64,128,128]
        -> dec0 [B,32,256,256] -> head [B,1,256,256] (logits)
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32, depth: int = 4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.depth = depth
        self.inc = DoubleConv(in_ch, ch[0])
        self.downs = nn.ModuleList([Down(ch[i], ch[i + 1]) for i in range(depth - 1)])
        self.bottleneck = Down(ch[depth - 1], ch[depth])
        self.ups = nn.ModuleList([Up(ch[i + 1], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], out_ch, kernel_size=1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        x = self.bottleneck(skips[-1])
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.head(x)  # raw logits; sigmoid is applied in the loss / at inference


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def trace_shapes(model: UNet, size: int = 256, in_ch: int = 1) -> list[tuple[str, tuple]]:
    """Run a dummy batch and record the output shape of every stage."""
    out, hooks = [], []
    names = ["inc"] + [f"downs.{i}" for i in range(len(model.downs))] + ["bottleneck"] + \
            [f"ups.{i}" for i in range(len(model.ups))] + ["head"]
    mods = dict(model.named_modules())
    for n in names:
        hooks.append(mods[n].register_forward_hook(
            lambda m, i, o, n=n: out.append((n, tuple(o.shape)))))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, in_ch, size, size, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return out
