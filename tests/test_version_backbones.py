"""Tests for all YOLO version backbones (v5/v8/v9/v10/v11/v12)."""

import torch
import pytest

from core.model.backbones.yolov5_backbone import YOLOv5Backbone
from core.model.backbones.yolov8_backbone import YOLOv8Backbone
from core.model.backbones.yolov9_backbone import YOLOv9Backbone
from core.model.backbones.yolov10_backbone import YOLOv10Backbone
from core.model.backbones.yolov11_backbone import YOLOv11Backbone
from core.model.backbones.yolov12_backbone import YOLOv12Backbone


class TestYOLOv5Backbone:
    def test_default_forward(self):
        bb = YOLOv5Backbone(input_channels=3, width_multiple=0.50, depth_multiple=0.33)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3
        assert features[0].shape[1] == 128   # w(256) = 128
        assert features[1].shape[1] == 256   # w(512) = 256

    def test_output_channels(self):
        bb = YOLOv5Backbone(input_channels=3, width_multiple=0.50)
        assert len(bb.out_channels) == 3
        assert all(isinstance(c, int) for c in bb.out_channels)

    def test_6_channel_input(self):
        bb = YOLOv5Backbone(input_channels=6, width_multiple=0.50)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_nano_scale(self):
        bb = YOLOv5Backbone(width_multiple=0.25, depth_multiple=0.33)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3
        assert bb.out_channels == [64, 128, 256]


class TestYOLOv8Backbone:
    def test_default_forward(self):
        bb = YOLOv8Backbone(input_channels=3, width_multiple=0.50)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = YOLOv8Backbone(input_channels=6, width_multiple=0.50)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_nano_scale(self):
        bb = YOLOv8Backbone(width_multiple=0.25, depth_multiple=0.33)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3
        assert bb.out_channels == [64, 128, 256]


class TestYOLOv9Backbone:
    def test_default_forward(self):
        bb = YOLOv9Backbone(input_channels=3, width_multiple=0.50)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = YOLOv9Backbone(input_channels=6, width_multiple=0.50)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_with_aux_branch(self):
        bb = YOLOv9Backbone(width_multiple=0.50, use_aux_branch=True)
        x = torch.randn(2, 3, 320, 320)
        result = bb(x)
        assert len(result) == 2  # (features, aux)
        assert len(result[0]) == 3


class TestYOLOv10Backbone:
    def test_default_forward(self):
        bb = YOLOv10Backbone(input_channels=3, width_multiple=0.50)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = YOLOv10Backbone(input_channels=6, width_multiple=0.50)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_nano_scale(self):
        bb = YOLOv10Backbone(width_multiple=0.25, depth_multiple=0.33)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3


class TestYOLOv11Backbone:
    def test_default_forward(self):
        bb = YOLOv11Backbone(input_channels=3, width_multiple=0.50)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = YOLOv11Backbone(input_channels=6, width_multiple=0.50)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_nano_scale(self):
        bb = YOLOv11Backbone(width_multiple=0.25, depth_multiple=0.33)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3


class TestYOLOv12Backbone:
    def test_default_forward(self):
        bb = YOLOv12Backbone(input_channels=3, width_multiple=0.50)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = YOLOv12Backbone(input_channels=6, width_multiple=0.50)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_nano_scale(self):
        bb = YOLOv12Backbone(width_multiple=0.25, depth_multiple=0.33)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3


class TestRegisteredVersionBackbones:
    def test_all_registered(self):
        from core.model.registry import ModelRegistry
        backbones = ModelRegistry.list_backbones()
        for name in ["YOLOv5Backbone", "YOLOv8Backbone", "YOLOv9Backbone",
                      "YOLOv10Backbone", "YOLOv11Backbone", "YOLOv12Backbone"]:
            assert name in backbones, f"{name} not registered"
