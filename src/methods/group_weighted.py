"""Inverse-frequency weighting with unit mean weight over the training set."""
import torch

from methods.base import Method, bce_per_sample


class GroupWeighted(Method):
    name = "group_weighted"

    def setup(self, train_dataset):
        alpha = float(self.args.get("alpha", 0.5))
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        counts = torch.bincount(torch.as_tensor(train_dataset.sex), minlength=2).double()
        if counts.numel() != 2 or (counts == 0).any():
            raise ValueError("group_weighted requires both training sex groups (0 and 1)")
        self.weights = counts.sum() * counts.pow(-alpha) / counts.pow(1 - alpha).sum()

    def loss(self, batch, outputs, modules, progress):
        per_sample = bce_per_sample(outputs["logits"], batch["label"])
        sex = batch["sex"]
        self.weights = self.weights.to(per_sample)
        extras = {"w_male": self.weights[0], "w_female": self.weights[1]}
        for index, name in enumerate(("male", "female")):
            group = per_sample.detach()[sex == index]
            if group.numel():
                extras[f"bce_{name}"] = group.mean()
        return (self.weights[sex] * per_sample).mean(), extras