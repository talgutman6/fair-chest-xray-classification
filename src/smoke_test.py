"""
smoke_test.py - end-to-end check that the preprocessed data runs through the project's networks.

Steps:
  1. make_loaders() on one ratio: batch shapes / dtypes / value ranges, labels and sex agree with the CSV
     (via 'index'), DataLoader works with worker processes.
  2. DenseNet-121 (torchvision, ImageNet weights, 14 outputs): BCE-with-logits loss on a small fixed
     subset must drop clearly within a few steps (the model can learn from the data); the 1024-d
     penultimate features (for PCA / t-SNE / sex probe) are extracted.
  3. ViT-S/16 (timm, ImageNet weights) with ITS OWN normalisation: forward/backward and the 384-d CLS
     features.
  Also reports seconds per training batch on this machine (only indicative; train on a GPU).

Usage:
  python smoke_test.py --img-dir data/NIH/preproc_224x224 --splits splits --ratio f43
  add --subset-existing to run on whatever images are already resized (partial data).
"""
import argparse
import os
import tempfile
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision

from nih_dataset import CLASSES, NIHDataset, make_loaders


def filtered_copy(splits, ratio, seed, img_dir, out):
    """Copy the CSVs needed by make_loaders, keeping only rows whose image exists."""
    have = set(os.listdir(img_dir))
    for rel in ["test.csv", f"seed{seed}/{ratio}/train.csv", f"seed{seed}/{ratio}/val.csv"]:
        df = pd.read_csv(os.path.join(splits, rel))
        df = df[df["path_preproc"].isin(have)]
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        df.to_csv(os.path.join(out, rel), index=False)
        print(f"  {rel}: {len(df)} rows with images")
    return out


def check_batch(batch, ds, name):
    x, y, s, idx = batch["image"], batch["label"], batch["sex"], batch["index"]
    B = x.shape[0]
    assert x.shape == (B, 3, 224, 224) and x.dtype == torch.float32, (name, x.shape, x.dtype)
    assert y.shape == (B, 14) and y.dtype == torch.float32 and set(y.unique().tolist()) <= {0.0, 1.0}
    assert s.shape == (B,) and s.dtype == torch.int64 and set(s.unique().tolist()) <= {0, 1}
    rows = ds.data.iloc[idx.numpy()]
    assert np.array_equal(rows[CLASSES].to_numpy(dtype="float32"), y.numpy()), "labels do not match CSV"
    assert np.array_equal(rows["sex_label"].to_numpy(), s.numpy()), "sex does not match CSV"
    assert ((rows["Patient Gender"] == "F").astype(int).to_numpy() == s.numpy()).all()
    print(f"  {name}: image {tuple(x.shape)} range [{x.min():.2f}, {x.max():.2f}] mean {x.mean():.2f} | "
          f"label {tuple(y.shape)} positives {int(y.sum())} | sex {tuple(s.shape)} women {int(s.sum())}/{B}")


def overfit(model, xs, ys, steps, lr, name):
    """Train on one fixed small batch; the loss must fall well below its start."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    losses, t0 = [], time.time()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(model(xs), ys)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    sec = (time.time() - t0) / steps
    print(f"  {name}: loss {losses[0]:.4f} -> {losses[-1]:.4f} in {steps} steps "
          f"({sec:.2f} s per step of {len(xs)} images on this CPU)")
    assert np.isfinite(losses).all() and losses[-1] < 0.5 * losses[0], "loss did not decrease"
    return sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--ratio", default="f43")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--subset-existing", action="store_true")
    ap.add_argument("--skip-vit", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)

    splits = a.splits
    if a.subset_existing:
        print("[0] subset of the CSVs whose images already exist")
        splits = filtered_copy(a.splits, a.ratio, a.seed, a.img_dir, tempfile.mkdtemp())

    print("[1] data loaders")
    tr, va, te = make_loaders(splits, a.ratio, a.img_dir, seed=a.seed,
                              batch_size=a.batch_size, num_workers=a.workers)
    print(f"  sizes: train {len(tr.dataset)} val {len(va.dataset)} test {len(te.dataset)} | "
          f"train female share {tr.dataset.sex.mean():.3f}")
    for name, dl in (("train (augmented)", tr), ("val", va), ("test", te)):
        check_batch(next(iter(dl)), dl.dataset, name)

    # one fixed batch, without augmentation, for the learning checks
    xs_ds = NIHDataset(os.path.join(splits, f"seed{a.seed}", a.ratio, "train.csv"), a.img_dir)
    sel = list(range(min(32, len(xs_ds))))
    xs = torch.stack([xs_ds[i]["image"] for i in sel])
    ys = torch.stack([xs_ds[i]["label"] for i in sel])

    print("[2] DenseNet-121 (torchvision, IMAGENET1K_V1)")
    dn = torchvision.models.densenet121(weights="IMAGENET1K_V1")
    dn.classifier = nn.Linear(dn.classifier.in_features, 14)
    out = dn(xs[:4])
    assert out.shape == (4, 14)
    overfit(dn, xs, ys, a.steps, 1e-4, "DenseNet-121")
    dn.eval()
    with torch.no_grad():
        f = dn.features(xs[:4])
        feats = torch.flatten(nn.functional.adaptive_avg_pool2d(nn.functional.relu(f), 1), 1)
    assert feats.shape == (4, 1024)
    print(f"  penultimate features {tuple(feats.shape)}")

    if not a.skip_vit:
        name = "vit_small_patch16_224.augreg_in21k_ft_in1k"
        print(f"[3] ViT-S/16 (timm {name})")
        vit = timm.create_model(name, pretrained=True, num_classes=14)
        cfg = timm.data.resolve_data_config(model=vit)
        print(f"  timm normalisation: mean {cfg['mean']} std {cfg['std']} input {cfg['input_size']}")
        vds = NIHDataset(os.path.join(splits, f"seed{a.seed}", a.ratio, "train.csv"), a.img_dir,
                         mean=cfg["mean"], std=cfg["std"])
        vx = torch.stack([vds[i]["image"] for i in sel])
        print(f"  ViT input range [{vx.min():.2f}, {vx.max():.2f}] (expected about [-1, 1])")
        assert vx.min() >= -1.001 and vx.max() <= 1.001
        overfit(vit, vx, ys, a.steps, 1e-4, "ViT-S/16")
        vit.eval()
        with torch.no_grad():
            cls = vit.forward_head(vit.forward_features(vx[:4]), pre_logits=True)
        assert cls.shape == (4, 384)
        print(f"  CLS features {tuple(cls.shape)}")

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
