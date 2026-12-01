# Technical architecture

## Pipeline

```
PNG frames + masks
  -> index (one row per frame, group = recording / sequence id)
  -> group-level split (train / val / test, asserted disjoint)
  -> SegDataset: grey conversion, binarise label at native res,
                 resize (image: INTER_AREA, mask: INTER_NEAREST), cache in RAM
  -> train-time augmentation  -> per-image z-score
  -> U-Net (logits) -> BCE + soft-Dice loss -> Adam -> backprop
  -> per-epoch validation Dice -> best checkpoint (val only)
  -> threshold chosen on val -> ONE test evaluation at original resolution
  -> metrics (per image, macro / micro / per recording) + visual analysis
```

Code: `veinseg/data.py`, `model.py`, `losses.py`, `metrics.py`, `engine.py`, `viz.py`.
The notebook is generated from these files (`scripts/build_notebook.py`), so there is one source of truth.

## U-Net

Building block `DoubleConv` = (Conv 3×3, padding 1, no bias → BatchNorm → ReLU) × 2.
Padding 1 keeps H × W, so skip connections line up without cropping (unlike the 2015 paper's
"valid" convolutions). `bias=False` because BatchNorm's shift makes a conv bias redundant.

Tensor shapes for the `full` preset (input 1 × 256 × 256, base = 32, depth = 4; printed by `trace_shapes`):

| Stage | Operation | Output [B, C, H, W] |
|---|---|---|
| input | grey frame | [B, 1, 256, 256] |
| enc0 `inc` | DoubleConv 1→32 | [B, 32, 256, 256] |
| enc1 `downs.0` | MaxPool 2 + DoubleConv 32→64 | [B, 64, 128, 128] |
| enc2 `downs.1` | MaxPool 2 + DoubleConv 64→128 | [B, 128, 64, 64] |
| enc3 `downs.2` | MaxPool 2 + DoubleConv 128→256 | [B, 256, 32, 32] |
| bottleneck | MaxPool 2 + DoubleConv 256→512 | [B, 512, 16, 16] |
| dec3 `ups.0` | ConvT 2×2 s2 512→256, concat enc3 (→512), DoubleConv →256 | [B, 256, 32, 32] |
| dec2 `ups.1` | ConvT 256→128, concat enc2 (→256), DoubleConv →128 | [B, 128, 64, 64] |
| dec1 `ups.2` | ConvT 128→64, concat enc1 (→128), DoubleConv →64 | [B, 64, 128, 128] |
| dec0 `ups.3` | ConvT 64→32, concat enc0 (→64), DoubleConv →32 | [B, 32, 256, 256] |
| head | Conv 1×1 32→1 | [B, 1, 256, 256] logits |

Parameters: 7.76 M (base 32) and 1.94 M (base 16, the `quick` preset at 192 px, where every H/W above scales by 0.75).
Receptive field at the bottleneck covers about 140 px of the input: enough to see a whole vessel cross-section plus its surroundings at 192–256 px.

Why each part:
* **Encoder** – each level doubles channels while halving resolution, trading "where" for "what".
* **Bottleneck** – most context per pixel; decides *which* dark blob is the vessel.
* **Transposed convolution** – learnable 2× upsampling (bilinear + conv is the common alternative and avoids checkerboard artefacts).
* **Skip connections** – re-inject high-resolution encoder features so vessel *boundaries* are sharp; without them the output is blurry.
* **1×1 head + sigmoid** – one logit per pixel; sigmoid applied inside `BCEWithLogits` (numerically stable) and at inference.

## Loss
`0.5 · BCE + 0.5 · (1 − softDice)`, Dice computed per image with smoothing 1.
BCE alone, with ~97 % background, lets the model score well by predicting background;
Dice targets overlap directly and is scale-free; BCE keeps gradients smooth early in training.

## Optimisation
Adam (lr 1e-3, weight decay 1e-5), ReduceLROnPlateau on val Dice (factor 0.5, patience 3),
early stopping (patience 8), mixed precision on GPU. Seeds fixed for Python/NumPy/torch,
cuDNN deterministic, seeded DataLoader generator; augmentation RNG drawn from torch's RNG.

## Evaluation protocol
1. Checkpoint = best **validation** hard Dice at model resolution.
2. Threshold swept 0.20–0.80 on **validation** at original resolution.
3. **Test** evaluated once with that checkpoint and threshold; probabilities bilinearly
   upsampled to the native 749 × 709 grid and compared with the original mask.
4. Metrics per image, then macro mean/std/median, pixel-pooled micro, and per-recording mean.
   Empty-mask rules are in `veinseg/metrics.py`; F1 equals Dice for binary masks.

## Leakage controls
* Split by recording/sequence, never by frame; `assert_no_leakage` checks groups and paths.
* CCA: blocks of 3 chronologically adjacent recordings move together (subject ids unknown).
* Mus-V: authors' `valid` sequences become test; validation comes from their `train` sequences.
* Remaining risk: without subject ids, one volunteer may appear in train and test (CCA: 11
  subjects across 38 recordings). Reported results are therefore *recording-level*, not
  guaranteed *subject-level*, generalisation.
