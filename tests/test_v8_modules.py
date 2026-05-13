"""Tests for YOLOv8 modules: C2f."""

import torch
import pytest

from core.model.modules.v8_modules import C2f


class TestC2f:
    def test_default_forward(self):
        c2f = C2f(in_channels=64, out_channels=64, num_bottlenecks=1)
        x = torch.randn(2, 64, 80, 80)
        out = c2f(x)
        assert out.shape == (2, 64, 80, 80)

    def test_multiple_bottlenecks(self):
        c2f = C2f(in_channels=128, out_channels=128, num_bottlenecks=3)
        x = torch.randn(2, 128, 40, 40)
        out = c2f(x)
        assert out.shape == (2, 128, 40, 40)

    def test_no_shortcut(self):
        c2f = C2f(in_channels=64, out_channels=64, num_bottlenecks=2, shortcut=False)
        x = torch.randn(2, 64, 40, 40)
        out = c2f(x)
        assert out.shape == (2, 64, 40, 40)

    def test_channel_change(self):
        c2f = C2f(in_channels=64, out_channels=128, num_bottlenecks=2)
        x = torch.randn(2, 64, 32, 32)
        out = c2f(x)
        assert out.shape == (2, 128, 32, 32)
