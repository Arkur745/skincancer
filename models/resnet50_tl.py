import torch
import torch.nn as nn
from torchvision import models


class ResNet50_TL(nn.Module):
    def __init__(self, num_classes=7, pretrained=True, p_drop=0.3, freeze_until_layer3=True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.model = models.resnet50(weights=weights)

        if freeze_until_layer3:
            for name, param in self.model.named_parameters():
                # Freeze everything up to layer3
                if not name.startswith("layer4") and not name.startswith("fc"):
                    param.requires_grad = False

        in_feats = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p_drop),
            nn.Linear(in_feats, num_classes)
        )

    def forward(self, x):
        return self.model(x)
