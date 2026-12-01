# 3-minute demo script

Have open: the notebook (scrolled to the top), `outputs/cca_baseline_cpu/test_best3.png`,
`test_worst3.png`, and `loss_curves.png`.

---

**0:00–0:25 | Motivation and honest scope**
"VeinSeg is a self-initiated prototype I built to understand ultrasound vessel segmentation, the
first step of vein localisation. It's a U-Net written from scratch in PyTorch. I want to be clear
about the scope: my target dataset, Mus-V, has artery and vein masks, but only its index file is public.
The images come from the authors on request. So I validated the full pipeline on a public carotid
ultrasound dataset. The model you'll see segments the **carotid artery lumen**, not veins. Switching
to Mus-V veins is one configuration line once I have the data."

**0:25–0:55 | Data and leakage (show cells 5–6)**
"1,100 B-mode frames from 38 recordings. The vessel is only about 2.4 % of the pixels, which is a
heavy class imbalance. Consecutive frames are nearly identical, so I split **by recording, never by
frame**, and an assertion fails if any recording appears in two splits. There are no subject ids,
so I keep adjacent recordings together. I'm upfront that subject-level leakage can't be fully excluded."

**0:55–1:30 | Model and training (show cells 8–9)**
"Standard U-Net: a four-level encoder from 16 to 256 channels, then a decoder with transposed
convolutions and skip connections that restore sharp boundaries. That's 1.9 million parameters for
this baseline. The loss is BCE plus Dice: BCE for stable gradients, Dice because it ignores the 97 %
background. I used Adam with learning-rate decay. The checkpoint is chosen on validation Dice
only, and seeds are fixed. Masks are resized with nearest neighbour so labels stay binary. Augmentations
match the physics: horizontal flips and gain changes, but no vertical flips, because that axis is depth."

**1:30–2:15 | Results (show metric table and best/worst figures)**
"I picked the threshold on validation, then scored the test set exactly once, on 202 images from 11
unseen recordings, at native resolution. Mean Dice is 0.943, IoU 0.89, precision 0.96, recall 0.93.
Averaged per recording, Dice is 0.934. Here are the best cases. The worst case is Dice 0.76, where
the prediction is larger than the expert contour. In another, the vessel is cut off by the image edge.
The errors are at the boundary; the model never picks the wrong structure in these examples. Overall
it slightly under-segments, which is why precision is higher than recall."

**2:15–2:40 | Limitations**
"There's no sign of overfitting: train and validation loss end at 0.030 and 0.035. Validation Dice
was unstable at the initial learning rate. But this is 11 people on one scanner, and arteries are
round and incompressible. Veins collapse under probe pressure, sit next to look-alike arteries,
and can disappear entirely. So these numbers come from the easier version of the problem; they are not a vein result."

**2:40–3:00 | Next steps**
"Next: run it on Mus-V with a three-class vein/artery head and an artery-confusion metric. Then
temporal models for video stability, and fusing the probe-force signal Mus-V provides, since veins
deform under force and arteries don't. Clinical use would need subject-level, multi-device validation,
which this prototype doesn't claim."
