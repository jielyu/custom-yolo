"""Tests for model builder and assembler."""

import torch
import pytest

from core.model.builder import ModelAssembler, build_model_from_config, YOLOModel
from core.model.registry import ModelRegistry


class TestModelAssembler:
    def test_from_config_default(self, default_config):
        model = ModelAssembler.from_config(default_config)
        assert isinstance(model, YOLOModel)
        assert hasattr(model, 'backbone')
        assert hasattr(model, 'neck')
        assert hasattr(model, 'head')

    def test_forward_3_channels(self, default_config):
        model = ModelAssembler.from_config(default_config)
        x = torch.randn(2, 3, 320, 320)
        output = model(x)
        assert isinstance(output, dict)
        assert "predictions" in output

    def test_forward_6_channels(self, multichannel_config):
        model = ModelAssembler.from_config(multichannel_config)
        x = torch.randn(2, 6, 320, 320)
        output = model(x)
        assert isinstance(output, dict)
        assert "predictions" in output

    def test_input_channels_adaptation(self, multichannel_config):
        """Verify that the first conv layer adapts to input_channels=6."""
        model = ModelAssembler.from_config(multichannel_config)
        # First Conv2d in stem should have in_channels=6
        first_conv = model.backbone.stem.conv
        assert first_conv.in_channels == 6

    def test_build_with_different_backbones(self, default_config):
        for bb_type in ["CSPDarknet", "ResNet", "MobileNet"]:
            default_config["model"]["backbone"]["type"] = bb_type
            model = ModelAssembler.from_config(default_config)
            x = torch.randn(1, 3, 320, 320)
            output = model(x)
            assert "predictions" in output

    def test_build_with_different_necks(self, default_config):
        for neck_type in ["FPN", "PANet", "BiFPN"]:
            default_config["model"]["neck"]["type"] = neck_type
            model = ModelAssembler.from_config(default_config)
            x = torch.randn(1, 3, 320, 320)
            output = model(x)
            assert "predictions" in output

    def test_build_with_different_heads(self, default_config):
        for head_type in ["DetectionHead", "SegmentationHead", "PoseHead"]:
            default_config["model"]["head"]["type"] = head_type
            model = ModelAssembler.from_config(default_config)
            x = torch.randn(1, 3, 320, 320)
            output = model(x)
            assert isinstance(output, dict)

    def test_build_model_from_config(self, default_config):
        model = build_model_from_config(default_config)
        assert isinstance(model, YOLOModel)

    def test_raises_on_invalid_config(self):
        with pytest.raises(Exception):
            build_model_from_config({})
