"""
test_plugin.py - proves a new method plugs into train.py through src/methods/ only, using every plug-in point:
a 50/50 sex-balanced sampler, a dataset wrapper, a batch transform, an extra sex head and a two-part loss.
It is also a worked example for writing a method. Runs a tiny CPU training (needs the resized images).

Run:  python tests/test_plugin.py [--img-dir data/NIH/preproc_224x224] [--backbone densenet121|vit_s16]
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import train  # noqa: E402
from methods import METHODS  # noqa: E402
from methods.base import Method, bce_per_sample  # noqa: E402


class Tagged(Dataset):
    """Example wrapper: keeps length and row order, adds a field to each sample."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        item["wrapped"] = torch.tensor(1)
        return item


class PluginCheck(Method):
    name = "plugin_check"
    seen_sex = []                                    # share of women per training batch (checked below)

    def setup(self, train_dataset):
        self.n_women = int(train_dataset.sex.sum())

    def train_sampler(self, dataset):
        w = np.where(dataset.sex == 1, 0.5 / dataset.sex.sum(), 0.5 / (1 - dataset.sex).sum())
        return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(dataset),
                                     replacement=True, generator=torch.Generator().manual_seed(0))

    def wrap_train_dataset(self, dataset):
        return Tagged(dataset)

    def transform_batch(self, batch):
        assert bool((batch["wrapped"] == 1).all()), "wrapper not applied"
        self.seen_sex.append(batch["sex"].float().mean().item())
        return batch

    def extra_modules(self, feat_dim):
        return nn.ModuleDict({"sex_head": nn.Sequential(nn.Linear(feat_dim, 64), nn.ReLU(), nn.Linear(64, 2))})

    def loss(self, batch, outputs, modules, progress):
        disease = bce_per_sample(outputs["logits"], batch["label"]).mean()
        sex = F.cross_entropy(modules["sex_head"](outputs["features"]).float(), batch["sex"])
        return disease + self.args.get("lam", 0.1) * sex, {"disease_loss": disease, "sex_loss": sex}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default="data/NIH/preproc_224x224")
    ap.add_argument("--backbone", default="densenet121")
    a = ap.parse_args()
    METHODS[PluginCheck.name] = PluginCheck
    with tempfile.TemporaryDirectory() as out:
        check(out, a)


def check(out, a):
    run = train.main(["--ratio", "f05", "--backbone", a.backbone, "--method", "plugin_check",
                      "--method-args", '{"lam": 0.5}', "--img-dir", a.img_dir, "--out", out,
                      "--limit-train", "512", "--limit-eval", "128", "--max-steps", "6",
                      "--batch-size", "32", "--epochs", "1", "--workers", "0"])
    share = float(np.mean(PluginCheck.seen_sex))
    assert 0.35 < share < 0.65, f"sampler not balancing: women share {share:.2f} (f05 has 0.05)"
    print(f"women per batch with the 50/50 sampler: {share:.2f} (f05 training set: 0.05)")
    log = pd.read_csv(os.path.join(run, "log.csv"))
    assert {"disease_loss", "sex_loss"} <= set(log.columns), log.columns
    state = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    assert any(k.startswith("sex_head") for k in state["modules"]), "extra module not trained / saved"
    for f in ("predictions_val.csv", "predictions_test.csv", "features_val.npy", "features_test.npy"):
        assert os.path.exists(os.path.join(run, f)), f
    print(f"log columns: {list(log.columns)}")
    print(f"PLUGIN TEST PASSED ({PluginCheck.name}, {a.backbone})")


if __name__ == "__main__":
    main()
