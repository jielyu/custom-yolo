"""Detection head for object detection."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_head("DetectionHead")
class DetectionHead(nn.Module):
    """YOLO-style detection head.

    Takes multi-scale features from the neck and predicts bounding boxes and classes.
    """

    def __init__(self, in_channels_list, num_classes: int = 10, num_anchors: int = 3):
        """
        Args:
            in_channels_list: List of channel counts from neck features.
            num_classes: Number of object classes.
            num_anchors: Number of anchors per scale.
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_outputs = 5 + num_classes  # (x, y, w, h, obj) + classes

        # Prediction layers for each scale
        self.pred_layers = nn.ModuleList([
            nn.Conv2d(in_ch, num_anchors * self.num_outputs, kernel_size=1)
            for in_ch in in_channels_list
        ])

    def forward(self, features):
        """Predict boxes for each feature scale.

        Args:
            features: List of feature maps from neck.

        Returns:
            Dict with 'predictions': list of raw predictions per scale.
        """
        predictions = []
        for feat, pred_layer in zip(features, self.pred_layers):
            pred = pred_layer(feat)  # (B, num_anchors * num_outputs, H, W)
            B, _, H, W = pred.shape
            pred = pred.view(B, -1, self.num_outputs, H, W)
            predictions.append(pred)

        return {"predictions": predictions}
