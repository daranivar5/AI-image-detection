import torch.nn as nn
import timm
from config import NUM_CLASSES


class SwinClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True
        )

        self.model.head = nn.Linear(
            self.model.head.in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)
