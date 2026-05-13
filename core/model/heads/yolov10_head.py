"""YOLOv10 NMS-free dual-branch detection head."""

import torch
import torch.nn as nn

from core.model.modules.conv_block import ConvBlock
from core.model.registry import ModelRegistry


@ModelRegistry.register_head("YOLOv10DetectHead")
class YOLOv10DetectHead(nn.Module):
    """YOLOv10 NMS-free detection head with dual branches.

    - one-to-many branch: standard decoupled head for training
    - one-to-one branch: parallel decoupled head for NMS-free inference

    During training, both branches produce predictions. During inference,
    only the one-to-one branch is used (no NMS needed).
    """

    def __init__(self, in_channels_list, num_classes: int = 80):
        """
        Args:
            in_channels_list: List of input channel counts from neck.
            num_classes: Number of object classes.
        """
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = 16
        self.hidden_channels = max(16, in_channels_list[0] // 4)

        # One-to-many branch (for training)
        self.one2many_reg = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_ch, self.hidden_channels, kernel_size=3),
                ConvBlock(self.hidden_channels, self.hidden_channels, kernel_size=3),
                nn.Conv2d(self.hidden_channels, 4 * self.reg_max, kernel_size=1),
            )
            for in_ch in in_channels_list
        ])
        self.one2many_cls = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_ch, self.hidden_channels, kernel_size=3),
                ConvBlock(self.hidden_channels, self.hidden_channels, kernel_size=3),
                nn.Conv2d(self.hidden_channels, num_classes, kernel_size=1),
            )
            for in_ch in in_channels_list
        ])

        # One-to-one branch (for inference)
        self.one2one_reg = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_ch, self.hidden_channels, kernel_size=3),
                ConvBlock(self.hidden_channels, self.hidden_channels, kernel_size=3),
                nn.Conv2d(self.hidden_channels, 4 * self.reg_max, kernel_size=1),
            )
            for in_ch in in_channels_list
        ])
        self.one2one_cls = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_ch, self.hidden_channels, kernel_size=3),
                ConvBlock(self.hidden_channels, self.hidden_channels, kernel_size=3),
                nn.Conv2d(self.hidden_channels, num_classes, kernel_size=1),
            )
            for in_ch in in_channels_list
        ])

    def forward(self, features, use_one2one: bool = False):
        """Predict boxes and class scores from both branches.

        Args:
            features: List of feature maps from neck.
            use_one2one: If True, only use one-to-one branch (inference mode).

        Returns:
            Dict with bbox_preds/cls_preds from both branches.
        """
        one2many_result = self._forward_branch(features, self.one2many_reg,
                                                self.one2many_cls)
        one2one_result = self._forward_branch(features, self.one2one_reg,
                                               self.one2one_cls)

        if use_one2one:
            return one2one_result
        return {
            "one2many_bbox": one2many_result["bbox_preds"],
            "one2many_cls": one2many_result["cls_preds"],
            "one2one_bbox": one2one_result["bbox_preds"],
            "one2one_cls": one2one_result["cls_preds"],
        }

    @staticmethod
    def _forward_branch(features, reg_branch, cls_branch):
        bbox_preds = []
        cls_preds = []
        for feat, reg, cls in zip(features, reg_branch, cls_branch):
            bbox_preds.append(reg(feat))
            cls_preds.append(cls(feat))
        return {"bbox_preds": bbox_preds, "cls_preds": cls_preds}
