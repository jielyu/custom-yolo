"""Tests for neck implementations."""

import torch
import pytest

from core.model.necks.fpn import FPN
from core.model.necks.panet import PANet
from core.model.necks.bifpn import BiFPN


class TestFPN:
    def test_default_forward(self):
        in_channels_list = [64, 128, 256]
        neck = FPN(in_channels_list, out_channels=128)
        # Create fake backbone features: decreasing spatial sizes
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 256, 10, 10),
        ]
        output = neck(features)
        assert len(output) == 3
        for feat in output:
            assert feat.shape[1] == 128

    def test_output_same_spatial_dims(self):
        in_channels_list = [64, 128, 256]
        neck = FPN(in_channels_list, out_channels=64)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 256, 10, 10),
        ]
        output = neck(features)
        # Each output retains its input spatial size
        for out, feat in zip(output, features):
            assert out.shape[2:] == feat.shape[2:]

    def test_2_levels(self):
        neck = FPN([64, 128], out_channels=64)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
        ]
        output = neck(features)
        assert len(output) == 2


class TestPANet:
    def test_default_forward(self):
        in_channels_list = [64, 128, 256]
        neck = PANet(in_channels_list, out_channels=128)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 256, 10, 10),
        ]
        output = neck(features)
        assert len(output) == 3

    def test_output_channels(self):
        neck = PANet([64, 128], out_channels=128)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
        ]
        output = neck(features)
        for feat in output:
            assert feat.shape[1] == 128


class TestBiFPN:
    def test_default_forward(self):
        in_channels_list = [64, 128, 256]
        neck = BiFPN(in_channels_list, out_channels=128, num_layers=1)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 256, 10, 10),
        ]
        output = neck(features)
        assert len(output) == 3
        for feat in output:
            assert feat.shape[1] == 128

    def test_multiple_layers(self):
        neck = BiFPN([64, 128], out_channels=64, num_layers=2)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
        ]
        output = neck(features)
        assert len(output) == 2


class TestRegisteredNecks:
    def test_fpn_registered(self):
        from core.model.registry import ModelRegistry
        assert "FPN" in ModelRegistry.list_necks()

    def test_panet_registered(self):
        from core.model.registry import ModelRegistry
        assert "PANet" in ModelRegistry.list_necks()

    def test_bifpn_registered(self):
        from core.model.registry import ModelRegistry
        assert "BiFPN" in ModelRegistry.list_necks()
