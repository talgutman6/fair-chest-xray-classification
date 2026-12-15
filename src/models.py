"""
models.py - backbones and the disease classifier shared by every method.

The backbone is the only part that changes between architectures; heads, losses and methods stay the same.
  densenet121 : torchvision DenseNet-121, ImageNet weights (IMAGENET1K_V1), 1024-d penultimate features
  vit_s16     : timm ViT-S/16 'augreg' (ImageNet-21k pre-trained, ImageNet-1k fine-tuned), 384-d CLS token

Each backbone comes with the input normalisation of its own pre-trained weights; pass it to NIHDataset.
"""
import timm
import torch.nn as nn
import torchvision

from nih_dataset import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TIMM_NAMES = {"vit_s16": "vit_small_patch16_224.augreg_in21k_ft_in1k"}
BACKBONES = ("densenet121", "vit_s16")


def build_backbone(name, pretrained=True):
    """Return (backbone, feature_dim, mean, std). The backbone maps B x 3 x 224 x 224 -> B x feature_dim."""
    if name == "densenet121":
        net = torchvision.models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
        dim = net.classifier.in_features            # 1024
        net.classifier = nn.Identity()               # forward = features -> ReLU -> global avg pool -> flatten
        return net, dim, IMAGENET_MEAN, IMAGENET_STD
    if name in TIMM_NAMES:
        net = timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=0)  # returns the CLS token
        cfg = timm.data.resolve_data_config(model=net)
        return net, net.num_features, tuple(cfg["mean"]), tuple(cfg["std"])
    raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")


class Classifier(nn.Module):
    """Backbone + linear 14-way disease head. forward() returns the logits AND the features,
    so methods can attach extra heads (e.g. a sex head) to the same feature vector."""

    def __init__(self, backbone, pretrained=True, num_classes=len(CLASSES)):
        super().__init__()
        self.backbone_name = backbone
        self.backbone, self.feat_dim, self.mean, self.std = build_backbone(backbone, pretrained)
        self.head = nn.Linear(self.feat_dim, num_classes)
        if backbone in TIMM_NAMES:                   # ViT paper: zero-initialised head for fine-tuning
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        features = self.backbone(x)
        return {"features": features, "logits": self.head(features)}
