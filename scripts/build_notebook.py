"""Builds VeinSeg_Colab.ipynb from the veinseg/ package so code exists in one place.
Run from the project root:  python scripts/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# VeinSeg — U-Net baseline for vessel segmentation in B-mode ultrasound (PyTorch, from scratch)

**Self-initiated practice prototype** inspired by AI-assisted ultrasound vein localisation.
It is **not** a clinical tool, is **not** clinically validated, and does **not** reproduce
any company's proprietary software.

### Dataset status (checked 2 Dec 2026, see `docs/DATASET_AUDIT.md`)
| Dataset | What is publicly downloadable | Used here as |
|---|---|---|
| **Mus-V** (Kaggle `among22/multimodal-ultrasound-vascular-segmentation`, CC BY-NC 4.0) | Only `datasets_info.xlsx` (105 videos, 2203 train / 911 valid frames). Images + masks are released by the authors **on e-mail request**. | Target dataset. `DATASET="musv"` once you have the files. Vein = label 1 (checked at run time). |
| **Common Carotid Artery Ultrasound Images** (Momot 2022, Mendeley, CC BY 4.0) | 1100 B-mode images + expert masks, direct download | Default runnable dataset. Mask = **carotid artery lumen**, so results are *vessel-lumen* segmentation, **not vein**. |

Run all cells top to bottom (`Runtime → Change runtime type → T4 GPU` first). The default
`RUN_MODE="quick"` is the small baseline (~5–10 min on a T4).
""")

code("""
# 0. Environment check (Colab already ships torch, opencv, numpy, pandas, matplotlib)
import sys, os, platform, torch, cv2, numpy as np, pandas as pd, matplotlib
print("python", platform.python_version(), "| torch", torch.__version__, "| opencv", cv2.__version__)
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(CPU only - use quick mode)")
""")

md("""
## 1. Configuration
Every experimental choice is in this one cell. `quick` = the small baseline I ran first;
`full` = larger model/resolution once the pipeline is proven.
""")
code("""
DATASET   = "cca"      # "cca" (public, artery lumen)  |  "musv" (needs the authors' files)
MUSV_ZIP  = "/content/drive/MyDrive/Mus-V.zip"   # only used when DATASET == "musv"
TARGET    = "vein"     # musv only: "vein" (label 1) | "artery" (2) | "vessel" (>0)
RUN_MODE  = "quick"    # "quick" | "full"
SEED      = 42

PRESETS = {
    "quick": dict(img_size=192, base=16, batch=8,  epochs=25, lr=1e-3, patience=8),
    "full":  dict(img_size=256, base=32, batch=16, epochs=40, lr=1e-3, patience=10),
}
CFG = dict(dataset=DATASET, target=TARGET, seed=SEED, val_frac=0.15, test_frac=0.15,
           workers=2, **PRESETS[RUN_MODE])
OUT = f"/content/outputs/{DATASET}_{TARGET if DATASET=='musv' else 'artery'}_{RUN_MODE}"
os.makedirs(OUT, exist_ok=True)
CFG
""")

md("## 2. Project code (modular package written to `veinseg/`)\nThe same files are in the project folder; the notebook writes them so it is self-contained.")
code("os.makedirs('veinseg', exist_ok=True)")
for name in ["__init__", "data", "model", "losses", "metrics", "engine", "viz"]:
    src = (ROOT / "veinseg" / f"{name}.py").read_text(encoding="utf-8")
    code(f"%%writefile veinseg/{name}.py\n{src}")
code("""
import importlib, veinseg
from veinseg import data as D, model as M, losses as L, metrics as MT, engine as E, viz as V
for m in (D, M, L, MT, E, V): importlib.reload(m)
E.set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); device
""")

md("""
## 3. Mus-V availability check (genuine, no login)
Kaggle's public API lists the files in the Mus-V dataset. It contains only an index
spreadsheet; this cell downloads and summarises it so the claim is verifiable.
""")
code("""
import json, subprocess
REF = "among22/multimodal-ultrasound-vascular-segmentation"
# curl, not urllib/requests: in testing Kaggle returned 404 to Python HTTP clients but 200 to curl
get = lambda url: subprocess.run(["curl", "-sfL", "-m", "60", "-A", "Mozilla/5.0", url],
                                 capture_output=True, check=True).stdout
musv_info = None
try:
    files = json.loads(get(f"https://www.kaggle.com/api/v1/datasets/list/{REF}"))["datasetFiles"]
    print("Files in the Kaggle Mus-V dataset:", [(f["name"], f["totalBytes"]) for f in files])
    open("musv_datasets_info.xlsx", "wb").write(get(f"https://www.kaggle.com/api/v1/datasets/download/{REF}/datasets_info.xlsx"))
    musv_info = pd.read_excel("musv_datasets_info.xlsx").iloc[:, :3].dropna()
    musv_info = musv_info[musv_info.split.isin(["train", "valid"])]
    print(musv_info.groupby("split").agg(videos=("video", "size"), frames=("frame_num", "sum")))
except Exception as e:   # Kaggle API changes should not break the rest of the notebook
    print("Could not query Kaggle:", repr(e), "- see docs/DATASET_AUDIT.md for the recorded check.")
""")

md("## 4. Get the data")
code("""
if DATASET == "cca":
    DATA_ROOT = "/content/data/cca"
    if not os.path.exists(DATA_ROOT):
        os.makedirs(DATA_ROOT, exist_ok=True)
        !curl -fL --retry 3 -o /content/data/cca.zip "https://data.mendeley.com/public-api/zip/d4xt63mgjm/download/1"
        !unzip -q /content/data/cca.zip -d {DATA_ROOT}
else:
    # Mus-V: obtain the files from the authors (see Kaggle page), put the zip on Google Drive.
    from google.colab import drive; drive.mount("/content/drive")
    DATA_ROOT = "/content/data/musv"
    if not os.path.exists(DATA_ROOT):
        assert os.path.exists(MUSV_ZIP), f"Mus-V zip not found at {MUSV_ZIP}"
        os.makedirs(DATA_ROOT, exist_ok=True)
        !unzip -q "{MUSV_ZIP}" -d {DATA_ROOT}
!find {DATA_ROOT} -maxdepth 3 -type d | head -20
""")

md("""
## 5. Data exploration
Nothing about labels is assumed: the label census prints the raw values that actually occur.
""")
code("""
df = D.index_cca(DATA_ROOT) if DATASET == "cca" else D.index_musv(DATA_ROOT)
print("raw label values -> #masks containing them (sample of 200):", D.label_value_census(df))
if DATASET == "musv" and musv_info is not None:   # cross-check sequences against the official index
    seq = df.groupby("group").size()
    off = musv_info.set_index("video").frame_num
    print("sequences in files:", len(seq), "| in official index:", len(off),
          "| missing:", sorted(set(off.index.astype(str)) - set(seq.index))[:10])

import collections
shapes, chans = collections.Counter(), collections.Counter()
for p in df.sample(min(100, len(df)), random_state=0).image_path:
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED); shapes[a.shape[:2]] += 1; chans[1 if a.ndim == 2 else a.shape[2]] += 1
print("image HxW:", dict(shapes), "| channels:", dict(chans))
print(df.groupby("group").size().describe().round(1).to_dict())
""")
code("""
tfn = D.make_target_fn(DATASET, TARGET)
sample = df.sample(200, random_state=0) if len(df) > 200 else df
fg = np.array([tfn(D.read_label(p)).mean() for p in sample.mask_path])
print(f"foreground fraction: mean {fg.mean():.4f}, median {np.median(fg):.4f}, min {fg.min():.4f}, max {fg.max():.4f}; empty masks {np.sum(fg==0)}/{len(fg)}")
import matplotlib.pyplot as plt
plt.figure(figsize=(5,3)); plt.hist(fg*100, bins=30); plt.xlabel("% of pixels labelled vessel"); plt.ylabel("#images"); plt.title("Class imbalance"); plt.tight_layout(); plt.savefig(f"{OUT}/foreground_hist.png"); plt.show()
ex = df.sample(4, random_state=1)
V.show_pairs([D.read_gray(p) for p in ex.image_path], [tfn(D.read_label(p)) for p in ex.mask_path],
             [os.path.basename(p) for p in ex.image_path], path=f"{OUT}/examples.png")
""")

md("""
## 6. Leakage-safe split
Consecutive video frames are almost identical, so a random frame split would leak.
Splits are made **by recording/sequence** (`group`). For CCA, blocks of 3 chronologically
adjacent recordings stay together because subject ids are not published (11 subjects,
38 recordings). For Mus-V the authors' `valid` sequences become our **test** set and
validation is carved out of their `train` sequences. The assertion fails if any group or
image appears in two splits.
""")
code("""
if DATASET == "cca":
    df = D.split_by_group(df, CFG["val_frac"], CFG["test_frac"], seed=SEED, block_size=3)
else:
    df = D.split_by_group(df, CFG["val_frac"], 0.0, seed=SEED, use_official_test=True)
D.assert_no_leakage(df)
df.to_csv(f"{OUT}/split.csv", index=False)
df.groupby("split").agg(images=("image_path", "size"), groups=("group", "nunique"))
""")

md("""
## 7. Dataset, DataLoader and augmentation
* Labels are binarised at **original** resolution, then masks resized with **nearest neighbour** (images with area interpolation).
* RGB/RGBA exports are converted to one grey channel; per-image z-score normalisation.
* Augmentation (train only): horizontal flip, ±10° rotation, ±10 % scale, ±5 % shift, gain/gamma, speckle-like noise. **No vertical flip** (depth axis).
""")
code("""
tr_ds = D.SegDataset(df[df.split=="train"], CFG["img_size"], tfn, augment=True)
va_ds = D.SegDataset(df[df.split=="val"],   CFG["img_size"], tfn, augment=False)
tr_dl = E.make_loader(tr_ds, CFG["batch"], True,  SEED, CFG["workers"])
va_dl = E.make_loader(va_ds, CFG["batch"], False, SEED, CFG["workers"])
x, y, _ = next(iter(tr_dl))
print("batch image", tuple(x.shape), x.dtype, "| mask", tuple(y.shape), "unique mask values", torch.unique(y).tolist())
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for i in range(4):
    ax[0,i].imshow(x[i,0], cmap="gray"); ax[0,i].axis("off"); ax[0,i].set_title("augmented, z-scored")
    ax[1,i].imshow(y[i,0], cmap="gray"); ax[1,i].axis("off")
plt.tight_layout(); plt.show()
""")

md("## 8. U-Net (from scratch) and tensor shapes")
code("""
model = M.UNet(in_ch=1, out_ch=1, base=CFG["base"], depth=4).to(device)
print(f"trainable parameters: {M.count_params(model):,}")
for name, shape in M.trace_shapes(model, CFG["img_size"]):
    print(f"{name:11s} -> {shape}")
""")

md("## 9. Training (BCE + Dice, Adam, best checkpoint chosen on validation Dice only)")
code("""
E.set_seed(SEED)
model = M.UNet(1, 1, base=CFG["base"]).to(device)
hist, CKPT = E.fit(model, tr_dl, va_dl, L.BCEDiceLoss(0.5, 0.5), device, OUT,
                   epochs=CFG["epochs"], lr=CFG["lr"], patience=CFG["patience"], config=CFG)
V.plot_curves(hist, f"{OUT}/loss_curves.png")
""")

md("""
## 10. Threshold selection on validation, then a single test evaluation
Predictions are upsampled to the **original** image size and compared with the original
mask. The threshold is chosen on validation only; the test set is evaluated once.
""")
code("""
ck = E.load_checkpoint(model, CKPT, device)
print("loaded epoch", ck["epoch"], "val Dice", round(ck["val_dice"], 4))
dv, dt = df[df.split=="val"], df[df.split=="test"]
val_preds = E.predict_split(model, dv, CFG["img_size"], device, tfn)
THR, sweep = E.tune_threshold(val_preds, dv)
print("val Dice by threshold:", {k: round(v, 4) for k, v in sweep.items()}, "\\nchosen threshold:", THR)
""")
code("""
test_preds = E.predict_split(model, dt, CFG["img_size"], device, tfn)
test_scores = E.score_predictions(test_preds, dt, THR)
val_scores = E.score_predictions(val_preds, dv, THR)
test_agg = MT.aggregate(test_scores)
print(f"TEST: {len(test_scores)} images, {dt.group.nunique()} groups, {int(test_scores.gt_empty.sum())} empty GT masks, threshold {THR}")
display(test_agg.round(4))
test_scores.to_csv(f"{OUT}/per_image_test.csv", index=False)
E.save_json({"best_epoch": ck["epoch"], "threshold": THR, "config": CFG,
             "val": MT.aggregate(val_scores).to_dict(orient="index"),
             "test": test_agg.to_dict(orient="index")}, f"{OUT}/results.json")
""")

md("## 11. Inference on unseen images (fresh model loaded from the checkpoint)")
code("""
infer = M.UNet(1, 1, base=CFG["base"]); E.load_checkpoint(infer, CKPT, device)
rng = np.random.default_rng(0)
pick = rng.choice(len(dt), size=min(4, len(dt)), replace=False)
V.show_predictions(test_preds, test_scores, list(pick), THR, f"{OUT}/test_random4.png",
                   "Random unseen test images: image | probability | binary | overlay")
# single-image API, e.g. for a new frame:
img = D.read_gray(dt.image_path.iloc[0]); prob = E.predict_prob(infer, img, CFG["img_size"], device)
print("prob map", prob.shape, prob.dtype, "range", prob.min().round(3), prob.max().round(3))
""")

md("## 12. Analysis: successes, failures, imbalance, over-fitting, generalisation")
code("""
order = test_scores.dice.sort_values().index.tolist()
V.show_predictions(test_preds, test_scores, order[-3:][::-1], THR, f"{OUT}/test_best3.png", "Best test cases")
V.show_predictions(test_preds, test_scores, order[:3], THR, f"{OUT}/test_worst3.png", "Worst test cases")
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].hist(test_scores.dice, bins=25); ax[0].set_xlabel("per-image Dice"); ax[0].set_title("Test Dice distribution")
ax[1].scatter(test_scores.gt_area, test_scores.dice, s=8); ax[1].set_xscale("log")
ax[1].set_xlabel("GT vessel area (px, log)"); ax[1].set_ylabel("Dice"); ax[1].set_title("Small vessels are harder?")
g = test_scores.groupby("group").dice.mean().sort_values()
ax[2].barh(range(len(g)), g.values); ax[2].set_yticks(range(len(g))); ax[2].set_yticklabels([s[:18] for s in g.index], fontsize=7)
ax[2].set_xlabel("mean Dice"); ax[2].set_title("Per test recording")
plt.tight_layout(); plt.savefig(f"{OUT}/analysis.png", dpi=110); plt.show()
best = hist.loc[hist.val_dice.idxmax()]
print(f"over-fitting check @best epoch {int(best.epoch)}: train loss {best.train_loss:.4f} vs val loss {best.val_loss:.4f}; "
      f"last epoch train {hist.train_loss.iloc[-1]:.4f} / val {hist.val_loss.iloc[-1]:.4f}")
print(f"val Dice {val_scores.dice.mean():.4f} vs test Dice {test_scores.dice.mean():.4f}  (gap = generalisation to new recordings)")
print("over-segmentation (FP>FN) images:", int((test_scores.fp > test_scores.fn).sum()), "| under-segmentation:", int((test_scores.fn > test_scores.fp).sum()))
""")
code("""
# Mus-V only: how often are predicted 'vein' pixels actually artery? (artery confusion)
if DATASET == "musv" and TARGET == "vein":
    conf = []
    for (img, gt, prob), p in zip(test_preds, dt.mask_path):
        raw = D.read_label(p); pred = prob > THR
        conf.append((pred & (raw == 2)).sum() / max(pred.sum(), 1))
    print(f"mean fraction of predicted-vein pixels lying on artery labels: {np.mean(conf):.4f}")
else:
    print("skipped: needs vein + artery labels (Mus-V)")
""")

md("## 13. Save outputs")
code("""
!cp veinseg/*.py {OUT}/ 2>/dev/null; ls -la {OUT}
!cd /content/outputs && zip -qr veinseg_outputs.zip . && ls -la veinseg_outputs.zip
# from google.colab import files; files.download("/content/outputs/veinseg_outputs.zip")
""")

md("""
## 14. How to read the results
* **Dice / IoU (macro)**: average overlap per image — the main number. IoU is always ≤ Dice.
* **Precision < recall** → the model over-segments (bleeds into surrounding tissue); the reverse → it misses vessel pixels.
* **micro vs macro**: micro pools pixels, so large vessels dominate; a large macro–micro gap means small vessels are handled worse.
* **per_group_mean**: average over recordings — the honest number when some recordings have many more frames.
* **F1 equals Dice** for binary pixel masks (algebraically identical); it is shown only for completeness.
* With CCA the target is the **carotid artery lumen**: these numbers say nothing about vein segmentation or artery/vein discrimination.
""")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, ROOT / "VeinSeg_Colab.ipynb")
print("wrote", ROOT / "VeinSeg_Colab.ipynb", "cells:", len(C))
