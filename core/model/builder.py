"""Model assembler that builds models from YAML configuration."""

from typing import Dict, Any, Optional

import torch
import torch.nn as nn

from core.model.registry import ModelRegistry

# Import to trigger decorator registrations
# Existing backbones
import core.model.backbones.cspdarknet  # noqa: F401
import core.model.backbones.resnet  # noqa: F401
import core.model.backbones.mobilenet  # noqa: F401

# Existing necks
import core.model.necks.fpn  # noqa: F401
import core.model.necks.panet  # noqa: F401
import core.model.necks.bifpn  # noqa: F401

# Existing heads
import core.model.heads.detection_head  # noqa: F401
import core.model.heads.segmentation_head  # noqa: F401
import core.model.heads.pose_head  # noqa: F401


class YOLOModel(nn.Module):
    """Complete YOLO model assembled from backbone, neck, and head.

    Forward pass: backbone(x) -> list[features] -> neck(features) -> list[features] -> head(features) -> dict
    """

    def __init__(self, backbone: nn.Module, neck: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        features = self.neck(features)
        return self.head(features)


class ModelAssembler:
    """Assemble a model from a configuration dictionary.

    Reads component types from config and instantiates them through ModelRegistry.
    """

    # Maps backbone types to their accepted kwargs
    _BACKBONE_KWARGS = {
        "CSPDarknet": {"input_channels", "base_width", "base_depth"},
        "ResNet": {"input_channels", "layers", "base_width"},
        "MobileNet": {"input_channels", "base_width"},
    }
    _NECK_KWARGS = {
        "FPN": {"in_channels_list", "out_channels"},
        "PANet": {"in_channels_list", "out_channels"},
        "BiFPN": {"in_channels_list", "out_channels", "num_layers"},
    }
    _HEAD_KWARGS = {
        "DetectionHead": {"in_channels_list", "num_classes", "num_anchors"},
        "SegmentationHead": {"in_channels_list", "num_classes"},
        "PoseHead": {"in_channels_list", "num_keypoints"},
        "YOLOv8DetectHead": {"in_channels_list", "num_classes"},
        "YOLOv10DetectHead": {"in_channels_list", "num_classes"},
    }

    @staticmethod
    def _filter_kwargs(component_type: str, kwargs: dict) -> dict:
        """Filter kwargs to only pass accepted params to a component.

        Checks backbones, necks, and heads registries.
        """
        for registry in [
            ModelAssembler._BACKBONE_KWARGS,
            ModelAssembler._NECK_KWARGS,
            ModelAssembler._HEAD_KWARGS,
        ]:
            if component_type in registry:
                return {
                    k: v for k, v in kwargs.items() if k in registry[component_type]
                }
        return kwargs  # Don't filter if type unknown

    @staticmethod
    def from_config(config: Dict[str, Any]) -> YOLOModel:
        """Build a complete YOLO model from configuration.

        Supports two modes:
        1. Official YAML mode (recommended for v8/v10/v11/v12):
           model:
             official_yaml: "configs/official/v8/yolov8.yaml"
             input_channels: 3
             num_classes: 80
             scale: "n"

        2. Legacy three-section mode:
           model:
             input_channels: 3
             backbone:
               type: "CSPDarknet"
               params:
                 base_width: 8
                 base_depth: 1
             neck:
               type: "FPN"
               params:
                 out_channels: 128
             head:
               type: "DetectionHead"
               params:
                 num_classes: 10

        Args:
            config: Full configuration dict with 'model' section.

        Returns:
            YOLOModel instance.
        """
        model_config = config["model"]

        # Official YAML mode: use OfficialModelParser
        from core.model.parser import build_model_from_official

        return build_model_from_official(
            yaml_path=model_config["official_yaml"],
            num_classes=model_config.get("num_classes", 80),
            input_channels=model_config.get("input_channels", 3),
            scale=model_config.get("scale", "n"),
        )


def build_model_from_config(config: Dict[str, Any]) -> YOLOModel:
    """Convenience function to build a model from a YAML configuration dict.

    Args:
        config: Configuration dictionary (parsed from YAML).

    Returns:
        YOLOModel instance ready for training/inference.
    """
    return ModelAssembler.from_config(config)
