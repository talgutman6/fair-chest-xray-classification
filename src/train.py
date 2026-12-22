"""
train.py - the shared training loop. Every method and both backbones run through this file unchanged;
a method only plugs in through src/methods/ (see methods/base.py).

Example:
  python src/train.py --ratio f10 --seed 0 --backbone densenet121 --method baseline
  python src/train.py --ratio f10 --seed 0 --backbone vit_s16 --method baseline
  quick CPU check:  ... --limit-train 256 --limit-eval 256 --epochs 1

Output: outputs/<backbone>/<method>[-<tag>]/<ratio>/seed<seed>/
  config.json            all settings, versions, git commit, best epoch, timings
  log.csv                one row per epoch: train loss, val loss, val macro-AUC, lr, seconds, method extras
  best.pt                checkpoint with the lowest validation BCE (not in git)
  predictions_val.csv    Image Index, Patient ID, sex_label, label_<c>, prob_<c>, logit_<c> for the 14 findings
  predictions_test.csv   same for the fixed test set (splits/test.csv)
  features_val.npy, features_test.npy   penultimate features (float16), same row order as the predictions
Evaluate with:  python src/evaluate.py outputs/<...>/seed<seed>
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from image_cache import ImageCache
from methods import METHODS, get_method
from models import BACKBONES, Classifier
from nih_dataset import CLASSES, NIHDataset

# Starting hyper-parameters per backbone (to be confirmed by the team, then frozen for all methods).
DEFAULTS = {
    "densenet121": dict(optimizer="adam", lr=1e-4, weight_decay=0.0, schedule="plateau"),
    "vit_s16": dict(optimizer="adamw", lr=5e-5, weight_decay=0.05, schedule="warmup_cosine"),
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratio", required=True, choices=["full", "f43", "f30", "f20", "f10", "f05"])
    ap.add_argument("--seed", type=int, default=0, help="split seed (splits/seed<k>) and training seed")
    ap.add_argument("--backbone", default="densenet121", choices=BACKBONES)
    ap.add_argument("--method", default="baseline", choices=sorted(METHODS))
    ap.add_argument("--method-args", default="{}", help='JSON with method knobs, e.g. \'{"lam": 0.1}\'')
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. a hyper-parameter variant")
    ap.add_argument("--img-dir", default="data/NIH/preproc_224x224")
    ap.add_argument("--cache-dir", default=None,
                    help="read images from an image_cache.py cache instead of the PNGs (speed only)")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--early-stop", type=int, default=3, help="stop after this many epochs without val improvement")
    ap.add_argument("--lr-patience", type=int, default=1, help="plateau schedule: epochs before lr x0.1")
    ap.add_argument("--warmup-epochs", type=float, default=1.0, help="warmup_cosine schedule")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default depends on the backbone")
    ap.add_argument("--weight-decay", type=float, default=None, help="default depends on the backbone")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision (it is used on GPU only)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (only for debugging)")
    ap.add_argument("--limit-train", type=int, default=None, help="debug: random subset of N training images")
    ap.add_argument("--limit-eval", type=int, default=None, help="debug: random subset of N val / test images")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop each epoch after N steps")
    return ap.parse_args(argv)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def restrict(ds, n, seed):
    """Debug helper: keep a fixed random subset of n rows of an NIHDataset (in place)."""
    if n is None or n >= len(ds):
        return ds
    idx = np.sort(np.random.default_rng(seed).choice(len(ds), n, replace=False))
    ds.data = ds.data.iloc[idx].reset_index(drop=True)
    ds.paths = [ds.paths[i] for i in idx]
    ds.labels, ds.sex = ds.labels[idx], ds.sex[idx]
    if ds.cache_rows is not None:
        ds.cache_rows = ds.cache_rows[idx]
    return ds


def build_loaders(a, method, mean, std):
    d = os.path.join(a.splits, f"seed{a.seed}", a.ratio)
    cache = ImageCache(a.cache_dir) if a.cache_dir else None
    kw_ds = dict(mean=mean, std=std, cache=cache)
    train = NIHDataset(os.path.join(d, "train.csv"), a.img_dir, augmentation=True, **kw_ds)
    val = NIHDataset(os.path.join(d, "val.csv"), a.img_dir, **kw_ds)
    test = NIHDataset(os.path.join(a.splits, "test.csv"), a.img_dir, **kw_ds)
    restrict(train, a.limit_train, a.seed)
    restrict(val, a.limit_eval, a.seed)
    restrict(test, a.limit_eval, a.seed)

    method.setup(train)
    sampler = method.train_sampler(train)            # None -> plain shuffle
    train_ds = method.wrap_train_dataset(train)      # must keep the length and the row order
    kw = dict(batch_size=a.batch_size, num_workers=a.workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, drop_last=True,
                          generator=torch.Generator().manual_seed(a.seed), **kw)
    val_dl = DataLoader(val, shuffle=False, **kw)
    test_dl = DataLoader(test, shuffle=False, **kw)
    return train_dl, val_dl, test_dl, train, val, test


@torch.no_grad()
def predict(model, dl, device, amp):
    """Logits and penultimate features for a whole (unshuffled) loader, in dataset row order."""
    model.eval()
    logits, feats, idx = [], [], []
    for b in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(b["image"].to(device, non_blocking=True))
        logits.append(out["logits"].float().cpu())
        feats.append(out["features"].float().cpu())
        idx.append(b["index"])
    idx = torch.cat(idx).numpy()
    order = np.argsort(idx)
    return torch.cat(logits).numpy()[order], torch.cat(feats).numpy()[order], idx[order]


def val_metrics(logits, labels):
    loss = F.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(labels)).item()
    aucs = [roc_auc_score(labels[:, k], logits[:, k]) for k in range(labels.shape[1])
            if 0 < labels[:, k].sum() < len(labels)]
    return loss, float(np.mean(aucs)) if aucs else float("nan")


def write_predictions(path, ds, logits, idx):
    rows = ds.data.iloc[idx]
    probs = 1.0 / (1.0 + np.exp(-logits))
    cols = {"Image Index": rows["Image Index"].to_numpy(), "Patient ID": rows["Patient ID"].to_numpy(),
            "sex_label": rows["sex_label"].to_numpy()}
    cols.update({f"label_{c}": rows[c].to_numpy() for c in CLASSES})
    cols.update({f"prob_{c}": probs[:, k] for k, c in enumerate(CLASSES)})
    cols.update({f"logit_{c}": logits[:, k] for k, c in enumerate(CLASSES)})
    pd.DataFrame(cols).to_csv(path, index=False)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main(argv=None):
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    seed_everything(a.seed)
    torch.backends.cudnn.benchmark = True

    method = get_method(a.method, json.loads(a.method_args))
    model = Classifier(a.backbone, pretrained=not a.no_pretrained).to(device)
    hp = dict(DEFAULTS[a.backbone])
    if a.lr is not None:
        hp["lr"] = a.lr
    if a.weight_decay is not None:
        hp["weight_decay"] = a.weight_decay

    train_dl, val_dl, test_dl, train, val, test = build_loaders(a, method, model.mean, model.std)
    modules = method.extra_modules(model.feat_dim).to(device)
    params = list(model.parameters()) + list(modules.parameters())
    opt_cls = torch.optim.Adam if hp["optimizer"] == "adam" else torch.optim.AdamW
    opt = opt_cls(params, lr=hp["lr"], weight_decay=hp["weight_decay"])

    steps_per_epoch = len(train_dl) if a.max_steps is None else min(len(train_dl), a.max_steps)
    total_steps = steps_per_epoch * a.epochs
    if hp["schedule"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=a.lr_patience)
    else:
        warm = max(1, int(steps_per_epoch * a.warmup_epochs))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    run_name = a.method + (f"-{a.tag}" if a.tag else "")
    run_dir = os.path.join(a.out, a.backbone, run_name, a.ratio, f"seed{a.seed}")
    os.makedirs(run_dir, exist_ok=True)
    config = {"args": vars(a), "hyperparameters": hp, "device": str(device), "amp": amp,
              "git_commit": git_commit(), "torch": torch.__version__, "python": sys.version.split()[0],
              "n_train": len(train), "n_val": len(val), "n_test": len(test),
              "train_female_share": float(train.sex.mean()), "steps_per_epoch": steps_per_epoch,
              "status": "running"}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"run {run_dir} | {device} amp={amp} | train {len(train)} (women {train.sex.mean():.3f}) "
          f"val {len(val)} test {len(test)} | {steps_per_epoch} steps/epoch | {hp}")

    best_loss, best_epoch, bad, log, t_start = float("inf"), 0, 0, [], time.time()
    ckpt = os.path.join(run_dir, "best.pt")
    for epoch in range(a.epochs):
        model.train()
        modules.train()
        t0, sums, n = time.time(), {}, 0
        for step, b in enumerate(train_dl):
            if step >= steps_per_epoch:
                break
            b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
            b = method.transform_batch(b)
            progress = (epoch + step / steps_per_epoch) / a.epochs
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(b["image"])
                res = method.loss(b, out, modules, progress)
            loss, parts = res if isinstance(res, tuple) else (res, {})
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if hp["schedule"] != "plateau":
                sched.step()
            for k, v in {"train_loss": loss, **parts}.items():
                sums[k] = sums.get(k, 0.0) + (v.detach().item() if torch.is_tensor(v) else float(v))
            n += 1
        train_seconds = time.time() - t0

        v_logits, _, v_idx = predict(model, val_dl, device, amp)
        v_loss, v_auc = val_metrics(v_logits, val.labels[v_idx])
        if hp["schedule"] == "plateau":
            sched.step(v_loss)
        row = {"epoch": epoch + 1, **{k: s / max(n, 1) for k, s in sums.items()}, "val_loss": v_loss,
               "val_auc": v_auc, "lr": opt.param_groups[0]["lr"], "train_seconds": train_seconds,
               "epoch_seconds": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(run_dir, "log.csv"), index=False)
        print(f"epoch {epoch + 1}/{a.epochs}  train {row['train_loss']:.4f}  val {v_loss:.4f}  "
              f"val AUC {v_auc:.4f}  lr {row['lr']:.2e}  {row['epoch_seconds']:.0f}s")

        if v_loss < best_loss - 1e-4:
            best_loss, best_epoch, bad = v_loss, epoch + 1, 0
            torch.save({"model": model.state_dict(), "modules": modules.state_dict(),
                        "epoch": best_epoch, "val_loss": v_loss}, ckpt)
        else:
            bad += 1
            if bad >= a.early_stop:
                print(f"early stop: no val improvement for {bad} epochs")
                break

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    for name, ds, dl in (("val", val, val_dl), ("test", test, test_dl)):
        logits, feats, idx = predict(model, dl, device, amp)
        write_predictions(os.path.join(run_dir, f"predictions_{name}.csv"), ds, logits, idx)
        np.save(os.path.join(run_dir, f"features_{name}.npy"), feats.astype(np.float16))

    config.update({"status": "done", "best_epoch": best_epoch, "best_val_loss": best_loss,
                   "epochs_run": len(log), "total_seconds": time.time() - t_start})
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"done: best epoch {best_epoch} (val BCE {best_loss:.4f}) -> {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
