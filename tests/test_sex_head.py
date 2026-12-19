"""
test_sex_head.py - checks the sex_head method on fake data (no images, no GPU needed).

With lam = 0 the sex head must learn (it gets a gradient) while the backbone gets NO gradient from the sex loss.
With lam < 0 the backbone gradient from the sex loss must be flipped compared with lam > 0.

Run:  python tests/test_sex_head.py
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from methods import get_method  # noqa: E402


def sex_grads(lam):
    """Backbone and sex-head gradients coming from the sex loss only (the disease logits are not tied to the backbone)."""
    torch.manual_seed(0)
    backbone = nn.Linear(8, 16)                      # stand-in for DenseNet-121
    method = get_method("sex_head", {"lam": lam})
    modules = method.extra_modules(16)
    z = backbone(torch.randn(4, 8))
    outputs = {"features": z, "logits": torch.zeros(4, 14, requires_grad=True)}
    batch = {"label": torch.zeros(4, 14), "sex": torch.tensor([0, 1, 1, 0])}
    loss, parts = method.loss(batch, outputs, modules, 0.0)
    loss.backward()
    return backbone.weight.grad.clone(), modules["sex_head"].weight.grad.clone(), parts


def main():
    bb0, head0, parts = sex_grads(0.0)
    print("lam = 0 | backbone grad from sex:", bb0.abs().sum().item(), "| sex head grad:", head0.abs().sum().item())
    print("logged:", {k: round(float(v.detach() if torch.is_tensor(v) else v), 4) for k, v in parts.items()})
    assert bb0.abs().sum() == 0, "lam = 0 must block the sex gradient into the backbone"
    assert head0.abs().sum() > 0, "the sex head must still learn"

    bb_pos, head_pos, _ = sex_grads(1.0)
    bb_neg, head_neg, _ = sex_grads(-1.0)
    assert torch.allclose(bb_neg, -bb_pos), "lam < 0 must flip the backbone gradient"
    assert torch.allclose(head_neg, head_pos) and torch.allclose(head_pos, head0), "lam must not change the head's gradient"
    print("SEX HEAD TEST PASSED")


if __name__ == "__main__":
    main()
