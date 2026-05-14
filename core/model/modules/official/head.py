"""Official Ultralytics detection head modules.

Contains Detect, v10Detect, and related classes.
Registered via ModelRegistry for YAML-based model construction.
"""

import math

import torch
import torch.nn as nn

from core.model.registry import ModelRegistry
from core.model.modules.official.conv import Conv, DWConv
from core.model.modules.official.block import DFL


@ModelRegistry.register_module("Detect")
class Detect(nn.Module):
    """YOLO Detect head for object detection models.

    Simplified version that produces raw feature maps compatible with
    the project's loss/eval code.
    """

    def __init__(self, nc=80, ch=()):
        """Initialize Detect head.

        Args:
            nc: Number of classes.
            ch: Tuple of input channels from each scale.
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)  # number of detection layers
        self.reg_max = 16  # DFL channels
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)

        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """Forward pass. Returns dict with bbox_preds and cls_preds for loss compatibility."""
        bbox_preds = []
        cls_preds = []
        for i in range(self.nl):
            bbox_preds.append(self.cv2[i](x[i]))
            cls_preds.append(self.cv3[i](x[i]))
        return {"bbox_preds": bbox_preds, "cls_preds": cls_preds}

    def bias_init(self):
        """Initialize Detect() biases."""
        m = self
        for a, b, s in zip(m.cv2, m.cv3, m.stride):
            a[-1].bias.data[:] = 1.0  # box
            b[-1].bias.data[: m.nc] = math.log(5 / m.nc / (640 / s) ** 2)


@ModelRegistry.register_module("v10Detect")
class v10Detect(Detect):
    """YOLOv10 detection head with one-to-many and one-to-one branches."""

    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)
        c3 = max(ch[0], min(self.nc, 100))
        # One-to-one branch
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )

    def forward(self, x):
        """Forward pass for YOLOv10 with dual branch output."""
        bbox_preds = []
        cls_preds = []
        one2one_cls = []
        for i in range(self.nl):
            bbox_preds.append(self.cv2[i](x[i]))
            cls_preds.append(self.cv3[i](x[i]))
            one2one_cls.append(self.cv4[i](x[i]))
        return {
            "bbox_preds": bbox_preds,
            "cls_preds": cls_preds,
            "one2one_cls": one2one_cls,
        }


@ModelRegistry.register_module("Segment")
class Segment(Detect):
    """YOLO Segment head for instance segmentation models."""

    def __init__(self, nc=80, nm=32, npr=256, ch=()):
        super().__init__(nc, ch)
        self.nm = nm  # number of masks
        self.npr = npr  # number of protos
        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1)) for x in ch)
