# model_loader.py — REPLACE ENTIRE FILE

import torch
import torch.nn as nn
import timm
import os

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class DeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=False,      # weights loaded from file
            num_classes=0,
            global_pool='avg'
        )
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.backbone.num_features, 1)
        )

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)


def load_model(device='cpu'):
    weights_path = 'models/efficientnet_b4.pth'
    model = DeepfakeDetector()
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"[PRISM] Loaded fine-tuned weights from {weights_path}")
    else:
        print("[PRISM] WARNING: No weights found. Run train.py first.")
    model.to(device)
    model.eval()
    return model

MODEL = load_model(DEVICE)