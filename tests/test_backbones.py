"""Tests for backbone implementations."""

import torch
import pytest

from core.model.backbones.cspdarknet import CSPDarknet
from core.model.backbones.resnet import ResNet
from core.model.backbones.mobilenet import MobileNet


class TestCSPDarknet:
    def test_default_forward(self):
        bb = CSPDarknet(input_channels=3, base_width=4, base_depth=1)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3
        assert isinstance(features, list)

    def test_output_channels(self):
        bb = CSPDarknet(input_channels=3, base_width=4, base_depth=1)
        assert len(bb.out_channels) == 3
        assert all(isinstance(c, int) for c in bb.out_channels)

    def test_6_channel_input(self):
        bb = CSPDarknet(input_channels=6, base_width=4, base_depth=1)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_1_channel_input(self):
        bb = CSPDarknet(input_channels=1, base_width=4, base_depth=1)
        x = torch.randn(2, 1, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_feature_shapes_decreasing(self):
        bb = CSPDarknet(input_channels=3, base_width=4, base_depth=1)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        # Each subsequent feature map should be smaller spatially
        for i in range(len(features) - 1):
            assert features[i].shape[2] > features[i + 1].shape[2]
            assert features[i].shape[3] > features[i + 1].shape[3]


class TestResNet:
    def test_default_forward(self):
        bb = ResNet(input_channels=3, base_width=4)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = ResNet(input_channels=6, base_width=4)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3


class TestMobileNet:
    def test_default_forward(self):
        bb = MobileNet(input_channels=3, base_width=4)
        x = torch.randn(2, 3, 320, 320)
        features = bb(x)
        assert len(features) == 3

    def test_6_channel_input(self):
        bb = MobileNet(input_channels=6, base_width=4)
        x = torch.randn(2, 6, 320, 320)
        features = bb(x)
        assert len(features) == 3


class TestRegisteredBackbones:
    def test_cspdarknet_registered(self):
        from core.model.registry import ModelRegistry
        assert "CSPDarknet" in ModelRegistry.list_backbones()

    def test_resnet_registered(self):
        from core.model.registry import ModelRegistry
        assert "ResNet" in ModelRegistry.list_backbones()

    def test_mobilenet_registered(self):
        from core.model.registry import ModelRegistry
        assert "MobileNet" in ModelRegistry.list_backbones()
