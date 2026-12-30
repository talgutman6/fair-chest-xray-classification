"""
models.py - backbones and the disease classifier shared by every method.

  densenet121 : torchvision DenseNet-121, ImageNet weights (IMAGENET1K_V1), 1024-d penultimate features

The backbone comes with the input normalisation of its pre-trained weights (ImageNet mean/std);
pass it to NIHDataset. Heads, losses and methods attach to the feature vector, not to the backbone.
"""
import torch.nn as nn
import torchvision

from nih_dataset import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONES = ("densenet121",)


def build_backbone(name, pretrained=True):
    """Return (backbone, feature_dim, mean, std). The backbone maps B x 3 x 224 x 224 -> B x feature_dim."""
    if name == "densenet121":
        net = torchvision.models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
        dim = net.classifier.in_features            # 1024
        net.classifier = nn.Identity()               # forward = features -> ReLU -> global avg pool -> flatten
        return net, dim, IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")


class Classifier(nn.Module):
    """Backbone + linear 14-way disease head. forward() returns the logits AND the features,
    so methods can attach extra heads (e.g. a sex head) to the same feature vector."""

    def __init__(self, backbone, pretrained=True, num_classes=len(CLASSES)):
        super().__init__()
        self.backbone_name = backbone
        self.backbone, self.feat_dim, self.mean, self.std = build_backbone(backbone, pretrained)
        self.head = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        return {"features": features, "logits": self.head(features)}
