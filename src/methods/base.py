"""
base.py - the Method interface. A method may change ONLY these plug-in points; train.py stays the same.

    setup(train_dataset)                  once, before training (e.g. count women / men for loss weights)
    wrap_train_dataset(dataset)           data level: e.g. extra per-image augmentation for women
    train_sampler(dataset)                data level: e.g. 50/50 weighted sampler (keep the epoch length)
    transform_batch(batch)                data level: batch-wise changes on the device, e.g. mixup
    extra_modules(feat_dim)               architecture level: e.g. a sex head on the shared features
    loss(batch, outputs, modules, progress)
                                          all methods: the training loss (scalar), or (loss, {name: value})
                                          to log extra numbers. progress goes 0 -> 1 over training
                                          (e.g. for the gradient-reversal lambda ramp).

The checkpoint is chosen by the plain validation BCE of the disease head, the same for every method,
so methods are compared on equal terms.

Method knobs come from --method-args '{"lam": 0.1}' and are available as self.args (a dict).
"""
import torch.nn as nn
import torch.nn.functional as F


def bce_per_sample(logits, labels):
    """BCE averaged over the 14 labels, one value per image (B,). Useful for weighting / Group DRO."""
    return F.binary_cross_entropy_with_logits(logits.float(), labels, reduction="none").mean(dim=1)


class Method:
    name = "base"

    def __init__(self, args=None):
        self.args = dict(args or {})

    def setup(self, train_dataset):
        pass

    def wrap_train_dataset(self, dataset):
        return dataset

    def train_sampler(self, dataset):
        return None                                   # None = plain shuffling

    def transform_batch(self, batch):
        return batch

    def extra_modules(self, feat_dim):
        return nn.ModuleDict()

    def loss(self, batch, outputs, modules, progress):
        raise NotImplementedError
