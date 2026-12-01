# 35 technical interview questions with answers

## Dataset and problem framing
**1. Why didn't you train on Mus-V?**
The Kaggle entry holds only an index spreadsheet; images and masks are released by e-mail on request. I checked this with Kaggle's API, parsed the index (105 videos, 80/25 official split, no subject ids), and built the Mus-V loader so it runs once the files arrive. Meanwhile I validated the pipeline on a public carotid ultrasound dataset.

**2. So does your model segment veins?**
No. The trained model segments the **carotid artery lumen**, because that is what the public masks label. Switching to vein is one config line (`DATASET="musv"`, vein = label 1), but I have no vein results yet and I don't claim any.

**3. Why is carotid a reasonable stand-in?**
Same modality (B-mode), same task type (a dark, roughly elliptical, anechoic lumen surrounded by brighter tissue), same imbalance (~2–3 % foreground). What does **not** transfer: veins are compressible and change shape with probe pressure, have thinner walls, can collapse completely (empty masks), and lie next to arteries that look similar.

**4. What did you check before trusting the data?**
Raw label values (exactly {0, 255}), image sizes (749×709), channels (3 non-identical → greyscale), foreground fraction, frames per recording, and visual overlays. I also rejected a Kaggle "jugular vein" dataset after inspection showed camera photos of the neck, not ultrasound, with rotated copies of the same frames in train and test.

**5. What is data leakage here and how do you prevent it?**
Neighbouring video frames are nearly identical. A random frame split puts near-duplicates in train and test and inflates scores. I split by recording, keep blocks of 3 chronologically adjacent recordings together, and assert that no group or file appears in two splits.

**6. What leakage risk remains?**
Subject-level leakage. CCA has 11 subjects over 38 recordings but no subject ids, so one person may appear in both train and test. My numbers show generalisation to new recordings, not proven generalisation to new patients.

**7. How would you split Mus-V?**
Use the authors' `valid` videos as my held-out test set, and carve validation from their `train` videos by sequence. If subject ids can be obtained, split by subject.

## Preprocessing and augmentation
**8. Why nearest-neighbour for masks?**
Bilinear would create values between classes (e.g. 0.5, or 1.5 between vein = 1 and artery = 2), which are not valid labels. I binarise at native resolution first, then resize with INTER_NEAREST.

**9. Why per-image z-score normalisation?**
Gain, depth and time-gain compensation vary between recordings and change global brightness. Per-image standardisation removes that nuisance; the trade-off is losing absolute echogenicity.

**10. Why no vertical flip?**
The vertical axis is depth from the probe. Flipping it creates anatomy that never occurs (skin at the bottom). A horizontal flip only mirrors the probe orientation, which is plausible.

**11. What augmentations did you use and why?**
Horizontal flip, ±10° rotation, ±10 % scale, ±5 % shift (probe placement), gain/gamma (machine settings), and multiplicative noise (speckle-like). They are applied identically to image and mask, with nearest interpolation for the mask.

**12. Resizing 749×709 to a square distorts the image. Does it matter?**
The aspect change is about 5 %, so it is minor. Predictions are resized back to native resolution before scoring. For wider frames I would letterbox (pad) instead.

## Model
**13. Walk me through U-Net.**
An encoder of DoubleConv blocks and max-pools halves resolution and doubles channels (32→512). The bottleneck has the most context. The decoder upsamples with transposed convs and concatenates the encoder feature map at the same scale (skip connection), then applies a DoubleConv. A 1×1 conv gives one logit per pixel.

**14. Why skip connections?**
Pooling discards spatial detail. Skips restore high-resolution features so boundaries are precise, and they shorten gradient paths.

**15. Why BatchNorm, and why `bias=False`?**
BN stabilises and speeds training and allows higher learning rates. Its learned shift β makes a conv bias redundant.

**16. Transposed convolution vs bilinear upsampling?**
Transposed conv is learnable but can produce checkerboard artefacts when kernel and stride don't divide evenly (2×2 with stride 2 is safe). Bilinear + 3×3 conv is a common, smoother alternative with fewer parameters.

**17. How big is the model, and what is the receptive field?**
1.94 M parameters (base 16) or 7.76 M (base 32). The receptive field at the bottleneck is about 140 px, enough to cover a vessel and its context at 192–256 px input.

**18. Why `padding=1`, unlike the original paper?**
Output stays the same size as the input, so no cropping is needed and every pixel gets a prediction.

## Loss and training
**19. Why BCE + Dice?**
With ~97 % background, BCE alone is dominated by easy background pixels. Dice measures overlap directly and is insensitive to the imbalance. BCE gives smooth, well-behaved gradients early on, so the combination trains stably and optimises the metric I care about.

**20. Why compute Dice per image?**
So small vessels count as much as large ones. A batch-pooled Dice lets large objects dominate.

**21. Why BCEWithLogits instead of sigmoid + BCE?**
It fuses both with the log-sum-exp trick, which is numerically stable for large-magnitude logits and safe under mixed precision.

**22. How did you choose the checkpoint and threshold without touching test?**
The checkpoint is chosen on best validation Dice. The threshold is swept on validation. The test set is scored exactly once, afterwards.

**23. How did you make it reproducible?**
Fixed seeds for Python, NumPy and torch; cuDNN deterministic; a seeded DataLoader generator; augmentation randomness drawn from torch's RNG (so each worker and epoch gets a different but reproducible seed). GPU atomics can still cause tiny run-to-run differences.

**24. How do you detect overfitting?**
Compare train and val loss curves: a widening gap while val Dice plateaus or falls signals overfitting. Early stopping and checkpointing on validation limit the damage. Comparing val with test Dice shows how much threshold/model selection overfit to validation.

## Metrics
**25. Dice vs IoU?**
Dice = 2|A∩B|/(|A|+|B|); IoU = |A∩B|/|A∪B|; Dice = 2·IoU/(1+IoU). They rank models identically, but IoU penalises errors more.

**26. Why report F1 if it equals Dice?**
For binary pixel masks F1 and Dice are algebraically identical. I report it because it was asked for and I say explicitly that it is redundant.

**27. How do you handle empty masks?**
Both empty: all metrics = 1. GT empty but prediction not: Dice = IoU = precision = 0, recall = 1. GT present but prediction empty: Dice = IoU = recall = 0, precision = 1. This matters for veins, which can fully collapse under probe pressure.

**28. Macro vs micro aggregation?**
Macro averages per-image scores (what a user experiences frame by frame). Micro pools pixels (large vessels dominate). I also report a per-recording mean so long videos don't dominate.

**29. Precision vs recall in this task?**
For needle guidance, a false-positive vein (high recall, low precision) risks an arterial puncture. So I'd tune for precision and add artery-confusion metrics when artery labels exist.

## Analysis and next steps
**30. Where does the model fail?**
I check this in the worst-3 test cases and the Dice-vs-area plot. Typical causes in vascular ultrasound are adjacent dark structures (the jugular vein next to the carotid), shadowing, weak walls, and small or oblique vessels. My actual failure cases are in `outputs/.../test_worst3.png`.

**31. How would you use the temporal information?**
Add a temporal model: ConvLSTM/ConvGRU on encoder features, a 3-D/(2+1)-D U-Net over short clips, or post-hoc temporal smoothing/tracking. This reduces frame-to-frame flicker and helps when a vein collapses briefly.

**32. How would you use Mus-V's force data?**
As multimodal fusion: encode the 6-axis force/torque vector with an MLP and inject it via FiLM (feature-wise scale and shift) into the bottleneck. Veins deform under force while arteries stay round and pulsate, so force is a strong artery/vein cue. That is the core idea of the Mus-V paper.

**33. Attention U-Net, U-Net++, ResNet encoder: what would each buy you?**
Attention gates suppress irrelevant skip features (useful with look-alike dark structures). U-Net++ uses nested dense skips for better multi-scale fusion. An ImageNet-pretrained ResNet encoder converges faster and generalises better with small data. I would compare them under the same split and seed.

**34. Dice-Focal loss?**
Focal loss down-weights easy pixels ((1−p)^γ), focusing training on hard boundary pixels. Combined with Dice it often helps small or thin vessels.

**35. What would you need before this could be used clinically?**
Subject-level and multi-site/multi-device validation, a prospectively defined test protocol, uncertainty estimation and failure detection, real-time latency on target hardware, clinician-in-the-loop evaluation, and a regulatory pathway (e.g. IEC 62304 software lifecycle, ISO 14971 risk management, a quality management system). This prototype has none of these.

**36. How would you deploy it for real-time video?**
Export to ONNX/TensorRT, run at reduced resolution, use FP16, process a ROI, and measure end-to-end latency. A base-16 U-Net at 192 px should be fast enough for real-time on a modest GPU, but I have not benchmarked latency, so I wouldn't claim it.
