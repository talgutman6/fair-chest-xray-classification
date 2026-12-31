"""Exponentiated-gradient group DRO over recorded sex groups."""
import math

import torch

from methods.base import Method, bce_per_sample


class GroupDRO(Method):
    name = "group_dro"

    def setup(self, train_dataset):
        self.eta = float(self.args.get("eta", 0.01))
        if not math.isfinite(self.eta) or self.eta < 0:
            raise ValueError("eta must be finite and nonnegative")
        self.log_q = None

    def loss(self, batch, outputs, modules, progress):
        per_sample = bce_per_sample(outputs["logits"], batch["label"])
        group_losses = []
        extras = {}
        for index, name in enumerate(("male", "female")):
            group = per_sample[batch["sex"] == index]
            if group.numel():
                group_mean = group.mean()
                extras[f"bce_{name}"] = group_mean.detach()
            else:
                group_mean = per_sample.new_zeros(())
            group_losses.append(group_mean)
        costs = torch.stack(group_losses)

        with torch.no_grad():
            if self.log_q is None:
                self.log_q = costs.new_full((2,), -math.log(2))
            updated = self.log_q.to(costs) + self.eta * costs.detach()
            self.log_q = updated.log_softmax(dim=0)
            q = self.log_q.exp()
        extras["q_female"] = q[1]
        return (q * costs).sum(), extras