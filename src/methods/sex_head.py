"""
sex_head.py - a linear sex head on the shared DenseNet features, behind a gradient-scaling layer.

    features z ──► disease head (unchanged) ──► L_dis
               └─► GradScale(lam) ──► sex head (Linear feat_dim -> 1) ──► L_sex

    loss = L_dis + L_sex
    - the sex head always gets the normal gradient of L_sex (it always learns to predict sex);
    - the backbone gets dL_dis + lam * dL_sex (GradScale is identity forward, scales the gradient backward).

    lam = 0  -> control: the sex head is only a probe, the backbone learns from L_dis alone (= z.detach()).

Run (control):
    python src/train.py --method sex_head --method-args '{"lam": 0}' --ratio f10 --seed 0
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.base import Method, bce_per_sample


class GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)                          # identity in the forward pass

    @staticmethod
    def backward(ctx, grad):
        return ctx.lam * grad, None                  # scale the gradient going back into the backbone


class SexHead(Method):
    name = "sex_head"

    def extra_modules(self, feat_dim):
        return nn.ModuleDict({"sex_head": nn.Linear(feat_dim, 1)})

    def loss(self, batch, outputs, modules, progress):
        lam = float(self.args.get("lam", 0.0))
        l_dis = bce_per_sample(outputs["logits"], batch["label"]).mean()   # same as the baseline
        sex_logit = modules["sex_head"](GradScale.apply(outputs["features"], lam)).squeeze(1).float()
        y_sex = batch["sex"].float()                                       # 1 = female, 0 = male
        l_sex = F.binary_cross_entropy_with_logits(sex_logit, y_sex)
        with torch.no_grad():
            sex_acc = ((sex_logit > 0).float() == y_sex).float().mean()
        return l_dis + l_sex, {"disease_loss": l_dis, "sex_loss": l_sex, "sex_acc": sex_acc, "lam": lam}
