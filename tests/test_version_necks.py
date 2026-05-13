"""Tests for all YOLO version necks (v5/v8/v9/v10/v11/v12)."""

import torch
import pytest

from core.model.necks.yolov5_neck import YOLOv5Neck
from core.model.necks.yolov8_neck import YOLOv8Neck
from core.model.necks.yolov9_neck import YOLOv9Neck
from core.model.necks.yolov10_neck import YOLOv10Neck
from core.model.necks.yolov11_neck import YOLOv11Neck
from core.model.necks.yolov12_neck import YOLOv12Neck


# Shared channel config: simulate typical backbone out_channels for nano scale
IN_CHANNELS = [64, 128, 256]   # stride 8, 16, 32 features

# Simulated backbone features at 320x320 input
def make_features(batch=2, channels=None):
    if channels is None:
        channels = IN_CHANNELS
    sizes = [40, 20, 10]  # H,W for strides 8, 16, 32
    return [torch.randn(batch, c, s, s) for c, s in zip(channels, sizes)]


class TestYOLOv5Neck:
    def test_default_forward(self):
        neck = YOLOv5Neck(in_channels_list=IN_CHANNELS, out_channels=128)
        features = make_features()
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 128 for o in out)

    def test_scaled_channels(self):
        scaled_channels = [128, 256, 512]
        neck = YOLOv5Neck(in_channels_list=scaled_channels, out_channels=256)
        features = make_features(channels=scaled_channels)
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 256 for o in out)


class TestYOLOv8Neck:
    def test_default_forward(self):
        neck = YOLOv8Neck(in_channels_list=IN_CHANNELS, out_channels=128)
        features = make_features()
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 128 for o in out)


class TestYOLOv9Neck:
    def test_default_forward(self):
        neck = YOLOv9Neck(in_channels_list=IN_CHANNELS, out_channels=128)
        features = make_features()
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 128 for o in out)


class TestYOLOv10Neck:
    def test_default_forward(self):
        neck = YOLOv10Neck(in_channels_list=IN_CHANNELS, out_channels=128)
        features = make_features()
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 128 for o in out)


class TestYOLOv11Neck:
    def test_default_forward(self):
        neck = YOLOv11Neck(in_channels_list=IN_CHANNELS, out_channels=128)
        features = make_features()
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 128 for o in out)


class TestYOLOv12Neck:
    def test_default_forward(self):
        neck = YOLOv12Neck(in_channels_list=IN_CHANNELS, out_channels=128)
        features = make_features()
        out = neck(features)
        assert len(out) == 3
        assert all(o.shape[1] == 128 for o in out)


class TestRegisteredVersionNecks:
    def test_all_registered(self):
        from core.model.registry import ModelRegistry
        necks = ModelRegistry.list_necks()
        for name in ["YOLOv5Neck", "YOLOv8Neck", "YOLOv9Neck",
                      "YOLOv10Neck", "YOLOv11Neck", "YOLOv12Neck"]:
            assert name in necks, f"{name} not registered"
