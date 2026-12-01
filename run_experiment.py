"""End-to-end experiment (same steps as the notebook, non-interactive).

Example:
    python run_experiment.py --dataset cca --data-root data/cca --out outputs/cca_baseline
    python run_experiment.py --dataset musv --data-root data/Mus-V --target vein --out outputs/musv_vein
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch

from veinseg import data as D
from veinseg import engine as E
from veinseg import viz as V
from veinseg.losses import BCEDiceLoss
from veinseg.metrics import aggregate
from veinseg.model import UNet, count_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cca", "musv"], default="cca")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--target", default="vein", help="musv only: vein | artery | vessel")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--img-size", type=int, default=192)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E.set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    # ---- index + split (group-level, leakage-safe)
    if a.dataset == "cca":
        df = D.index_cca(a.data_root)
        df = D.split_by_group(df, 0.15, 0.15, seed=a.seed, block_size=3)
    else:
        df = D.index_musv(a.data_root)
        df = D.split_by_group(df, 0.15, 0.0, seed=a.seed, use_official_test=True)
    print("label values (sample):", D.label_value_census(df))
    print(df.groupby("split").agg(images=("image_path", "size"), groups=("group", "nunique")))
    df.to_csv(os.path.join(a.out, "split.csv"), index=False)
    tfn = D.make_target_fn(a.dataset, a.target)

    tr = D.SegDataset(df[df.split == "train"], a.img_size, tfn, augment=True)
    va = D.SegDataset(df[df.split == "val"], a.img_size, tfn, augment=False)
    fg = np.mean([m.mean() for m in tr.masks])
    print(f"train foreground fraction {fg:.4f}; empty train masks "
          f"{sum(int(m.max() == 0) for m in tr.masks)}")
    tl = E.make_loader(tr, a.batch, True, a.seed, a.workers)
    vl = E.make_loader(va, a.batch, False, a.seed, a.workers)

    model = UNet(1, 1, base=a.base).to(dev)
    print("params:", count_params(model))
    hist, ckpt = E.fit(model, tl, vl, BCEDiceLoss(), dev, a.out, epochs=a.epochs, lr=a.lr,
                       patience=a.patience, config=vars(a))
    V.plot_curves(hist, os.path.join(a.out, "loss_curves.png"))

    # ---- threshold on validation, then ONE evaluation on test
    ck = E.load_checkpoint(model, ckpt, dev)
    dv, dt = df[df.split == "val"], df[df.split == "test"]
    pv = E.predict_split(model, dv, a.img_size, dev, tfn)
    thr, curve = E.tune_threshold(pv, dv)
    print("val threshold sweep:", {k: round(v, 4) for k, v in curve.items()}, "-> chosen", thr)
    res = {"best_epoch": ck["epoch"], "best_val_dice_at_model_res": ck["val_dice"],
           "threshold": thr, "config": vars(a)}
    for name, sub, preds in [("val", dv, pv), ("test", dt, None)]:
        if sub.empty:
            continue
        preds = preds or E.predict_split(model, sub, a.img_size, dev, tfn)
        sc = E.score_predictions(preds, sub, thr)
        sc.to_csv(os.path.join(a.out, f"per_image_{name}.csv"), index=False)
        agg = aggregate(sc)
        print(f"\n=== {name.upper()} ({len(sc)} images, {sub.group.nunique()} groups, "
              f"{int(sc.gt_empty.sum())} empty GT) @ thr {thr}\n{agg.round(4)}")
        res[name] = {"n_images": len(sc), "n_groups": int(sub.group.nunique()),
                     "n_empty_gt": int(sc.gt_empty.sum()), **{k: agg.loc[k].to_dict() for k in agg.index}}
        if name == "test":
            order = sc.dice.sort_values().index.tolist()
            V.show_predictions(preds, sc, order[-3:][::-1], thr,
                               os.path.join(a.out, "test_best3.png"), "Best test cases")
            V.show_predictions(preds, sc, order[:3], thr,
                               os.path.join(a.out, "test_worst3.png"), "Worst test cases")
            sc.groupby("group").dice.agg(["mean", "min", "count"]).to_csv(
                os.path.join(a.out, "test_per_group.csv"))
    E.save_json(res, os.path.join(a.out, "results.json"))
    print("\nsaved to", a.out)


if __name__ == "__main__":
    main()
