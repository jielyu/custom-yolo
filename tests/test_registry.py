"""Tests for ModelRegistry."""

import torch
import torch.nn as nn
import pytest

from core.model.registry import ModelRegistry


class TestModelRegistry:
    """Registry tests — does NOT clear registry to avoid affecting other tests."""

    def test_register_backbone_decorator(self):
        @ModelRegistry.register_backbone("TestBB_X1")
        class TestBackboneX1(nn.Module):
            def __init__(self, input_channels=3):
                super().__init__()
                self.conv = nn.Conv2d(input_channels, 64, 3)

        assert "TestBB_X1" in ModelRegistry.list_backbones()
        inst = ModelRegistry.get_backbone("TestBB_X1", input_channels=3)
        assert isinstance(inst, TestBackboneX1)

    def test_register_neck_decorator(self):
        @ModelRegistry.register_neck("TestNeck_X2")
        class TestNeckX2(nn.Module):
            def __init__(self, in_channels_list, out_channels=128):
                super().__init__()
                self.conv = nn.Conv2d(in_channels_list[0], out_channels, 1)

        assert "TestNeck_X2" in ModelRegistry.list_necks()

    def test_register_head_decorator(self):
        @ModelRegistry.register_head("TestHead_X3")
        class TestHeadX3(nn.Module):
            def __init__(self, in_channels_list, num_classes=10):
                super().__init__()
                self.conv = nn.Conv2d(in_channels_list[0], num_classes, 1)

        assert "TestHead_X3" in ModelRegistry.list_heads()

    def test_get_unregistered_raises(self):
        with pytest.raises(KeyError):
            ModelRegistry.get_backbone("NonexistentBB_XYZ")

    def test_list_methods(self):
        assert isinstance(ModelRegistry.list_backbones(), list)
        assert isinstance(ModelRegistry.list_necks(), list)
        assert isinstance(ModelRegistry.list_heads(), list)

    def test_multiple_backbones(self):
        @ModelRegistry.register_backbone("BB_X4_1")
        class BB41(nn.Module):
            pass

        @ModelRegistry.register_backbone("BB_X4_2")
        class BB42(nn.Module):
            pass

        assert "BB_X4_1" in ModelRegistry.list_backbones()
        assert "BB_X4_2" in ModelRegistry.list_backbones()
