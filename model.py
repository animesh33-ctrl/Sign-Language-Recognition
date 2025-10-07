from torchvision import models
import torch.nn as nn
import torch


class SignEfficientNetConv(nn.Module):
    def __init__(self, num_classes, pretrained=True, freeze_backbone=False):
        super().__init__()
        
        # Load EfficientNet-B0 backbone
        backbone = models.efficientnet_b0(weights = models.EfficientNet_B0_Weights.DEFAULT)
        
        # Extract only the feature extractor (no classifier head)
        self.feature_extractor = backbone.features
        
        # Optionally freeze EfficientNet backbone
        if freeze_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        
        # 🔥 Add your own Conv2D layers AFTER EfficientNet features
        self.custom_conv = nn.Sequential(
            nn.Conv2d(1280, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),   # reduce spatial size
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # global pooling
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.feature_extractor(x)   # Step 1: Extract EfficientNet features
        x = self.custom_conv(x)         # Step 2: Refine with Conv2D layers
        x = torch.flatten(x, 1)         # Step 3: Flatten
        x = self.classifier(x)          # Step 4: Classify
        return x


num_class = 39
model = SignEfficientNetConv(num_classes=num_class)