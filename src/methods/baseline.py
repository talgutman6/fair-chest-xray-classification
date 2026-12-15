"""baseline.py - plain training on the imbalanced set: mean binary cross-entropy over the 14 labels."""
from methods.base import Method, bce_per_sample


class Baseline(Method):
    name = "baseline"

    def loss(self, batch, outputs, modules, progress):
        return bce_per_sample(outputs["logits"], batch["label"]).mean()
