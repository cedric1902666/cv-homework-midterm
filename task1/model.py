from __future__ import annotations

import inspect
import warnings

import torch
import torch.nn as nn
from torchvision import models


class SELayer(nn.Module):
    """Channel squeeze-excitation."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.avg_pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


def _infer_backbone_spec(pretrained: bool, arch: str):

    arch = arch.lower()
    if arch not in {"resnet18", "resnet34"}:
        raise ValueError(f"unsupported backbone: {arch}")
    if not pretrained:
        return "none"

    enum_cls_name = "ResNet18_Weights" if arch == "resnet18" else "ResNet34_Weights"
    weights_enum_cls = getattr(models, enum_cls_name, None)
    if weights_enum_cls is not None and hasattr(weights_enum_cls, "IMAGENET1K_V1"):
        return ("weights_enum", weights_enum_cls.IMAGENET1K_V1)
    return "legacy_pretrained"


class PetClassifier(nn.Module):
    """ResNet-18/34 backbone with optional SE before pooling."""

    def __init__(
        self,
        arch: str = "resnet18",
        num_classes: int = 37,
        pretrained: bool = True,
        use_se: bool = False,
    ):
        super().__init__()
        arch = arch.lower()
        pretrained_spec = _infer_backbone_spec(pretrained, arch)
        ctor = {"resnet18": models.resnet18, "resnet34": models.resnet34}[arch]

        ctor_sig = inspect.signature(ctor)
        if pretrained_spec == "none":
            if "weights" in ctor_sig.parameters:
                m = ctor(weights=None)
            else:
                m = ctor(pretrained=False)
        elif isinstance(pretrained_spec, tuple) and pretrained_spec[0] == "weights_enum":
            weights = pretrained_spec[1]
            if "weights" not in ctor_sig.parameters:
                m = ctor(pretrained=True)
            else:
                m = ctor(weights=weights)
        elif pretrained_spec == "legacy_pretrained":
            if "pretrained" in ctor_sig.parameters:
                m = ctor(pretrained=True)
            elif "weights" in ctor_sig.parameters:
                warnings.warn(
                    "torchvision ResNet pretrained API mismatch; falling back to random init. "
                    "Upgrade torchvision if you need ImageNet weights.",
                )
                m = ctor(weights=None)
            else:
                m = ctor(pretrained=True)
        else:  # pragma: no cover
            raise RuntimeError(f"unexpected pretrained_spec: {pretrained_spec}")
        feat_dim = m.fc.in_features

        self.use_se = use_se
        self.se = SELayer(feat_dim) if use_se else None

        self.conv1 = m.conv1
        self.bn1 = m.bn1
        self.relu = m.relu
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4
        self.avgpool = m.avgpool
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.use_se:
            assert self.se is not None
            x = self.se(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
