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
# Version backbones
import core.model.backbones.yolov5_backbone  # noqa: F401
import core.model.backbones.yolov8_backbone  # noqa: F401
import core.model.backbones.yolov9_backbone  # noqa: F401
import core.model.backbones.yolov10_backbone  # noqa: F401
import core.model.backbones.yolov11_backbone  # noqa: F401
import core.model.backbones.yolov12_backbone  # noqa: F401
# Existing necks
import core.model.necks.fpn  # noqa: F401
import core.model.necks.panet  # noqa: F401
import core.model.necks.bifpn  # noqa: F401
# Version necks
import core.model.necks.yolov5_neck  # noqa: F401
import core.model.necks.yolov8_neck  # noqa: F401
import core.model.necks.yolov9_neck  # noqa: F401
import core.model.necks.yolov10_neck  # noqa: F401
import core.model.necks.yolov11_neck  # noqa: F401
import core.model.necks.yolov12_neck  # noqa: F401
# Existing heads
import core.model.heads.detection_head  # noqa: F401
import core.model.heads.segmentation_head  # noqa: F401
import core.model.heads.pose_head  # noqa: F401
# Version heads
import core.model.heads.yolov8_head  # noqa: F401
import core.model.heads.yolov10_head  # noqa: F401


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
        "YOLOv5Backbone": {"input_channels", "width_multiple", "depth_multiple"},
        "YOLOv8Backbone": {"input_channels", "width_multiple", "depth_multiple", "max_channels"},
        "YOLOv9Backbone": {"input_channels", "width_multiple", "depth_multiple", "use_aux_branch"},
        "YOLOv10Backbone": {"input_channels", "width_multiple", "depth_multiple", "max_channels"},
        "YOLOv11Backbone": {"input_channels", "width_multiple", "depth_multiple"},
        "YOLOv12Backbone": {"input_channels", "width_multiple", "depth_multiple", "area_kernel"},
    }
    _NECK_KWARGS = {
        "FPN": {"in_channels_list", "out_channels"},
        "PANet": {"in_channels_list", "out_channels"},
        "BiFPN": {"in_channels_list", "out_channels", "num_layers"},
        "YOLOv5Neck": {"in_channels_list", "out_channels"},
        "YOLOv8Neck": {"in_channels_list", "out_channels"},
        "YOLOv9Neck": {"in_channels_list", "out_channels"},
        "YOLOv10Neck": {"in_channels_list", "out_channels"},
        "YOLOv11Neck": {"in_channels_list", "out_channels"},
        "YOLOv12Neck": {"in_channels_list", "out_channels", "area_kernel"},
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
        for registry in [ModelAssembler._BACKBONE_KWARGS, ModelAssembler._NECK_KWARGS,
                         ModelAssembler._HEAD_KWARGS]:
            if component_type in registry:
                return {k: v for k, v in kwargs.items() if k in registry[component_type]}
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
        if "official_yaml" in model_config:
            from core.model.parser import build_model_from_official
            return build_model_from_official(
                yaml_path=model_config["official_yaml"],
                num_classes=model_config.get("num_classes", 80),
                input_channels=model_config.get("input_channels", 3),
                scale=model_config.get("scale", "n"),
            )

        # Legacy mode: three-section config
        input_channels = model_config.get("input_channels", 3)

        # Build backbone
        backbone_type = model_config["backbone"]["type"]
        backbone_params = dict(model_config["backbone"].get("params", {}))
        backbone_params["input_channels"] = input_channels
        # Filter: only pass relevant params to backbone
        backbone = ModelRegistry.get_backbone(backbone_type, **ModelAssembler._filter_kwargs(
            backbone_type, backbone_params))

        # Build neck
        neck_type = model_config["neck"]["type"]
        neck_params = dict(model_config["neck"].get("params", {}))
        # Auto-fill in_channels_list from backbone output channels
        neck_params["in_channels_list"] = backbone.out_channels
        neck = ModelRegistry.get_neck(neck_type, **ModelAssembler._filter_kwargs(neck_type, neck_params))

        # Build head
        head_type = model_config["head"]["type"]
        head_params = dict(model_config["head"].get("params", {}))
        # Auto-fill in_channels_list from neck output channels
        if hasattr(neck, 'out_channels'):
            neck_out_channels = neck.out_channels
            if isinstance(neck_out_channels, int):
                neck_channels = [neck_out_channels] * len(backbone.out_channels)
            else:
                neck_channels = neck_out_channels
        else:
            neck_channels = backbone.out_channels
        head_params["in_channels_list"] = neck_channels
        head = ModelRegistry.get_head(head_type, **ModelAssembler._filter_kwargs(head_type, head_params))

        return YOLOModel(backbone, neck, head)


def build_model_from_config(config: Dict[str, Any]) -> YOLOModel:
    """Convenience function to build a model from a YAML configuration dict.

    Args:
        config: Configuration dictionary (parsed from YAML).

    Returns:
        YOLOModel instance ready for training/inference.
    """
    return ModelAssembler.from_config(config)
