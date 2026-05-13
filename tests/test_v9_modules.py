"""Tests for YOLOv9 modules: RepNCSPELAN4."""

import torch
import pytest

from core.model.modules.v9_modules import RepNCSPELAN4


class TestRepNCSPELAN4:
    def test_default_forward(self):
        m = RepNCSPELAN4(in_channels=64, out_channels=64, bottleneck_channels=32)
        x = torch.randn(2, 64, 80, 80)
        out = m(x)
        assert out.shape == (2, 64, 80, 80)

    def test_channel_change(self):
        m = RepNCSPELAN4(in_channels=64, out_channels=128, bottleneck_channels=64)
        x = torch.randn(2, 64, 40, 40)
        out = m(x)
        assert out.shape == (2, 128, 40, 40)

    def test_multiple_bottlenecks(self):
        m = RepNCSPELAN4(in_channels=128, out_channels=128, bottleneck_channels=64,
                         num_bottlenecks=3)
        x = torch.randn(2, 128, 20, 20)
        out = m(x)
        assert out.shape == (2, 128, 20, 20)

    def test_no_shortcut(self):
        m = RepNCSPELAN4(in_channels=128, out_channels=128, bottleneck_channels=64,
                         shortcut=False)
        x = torch.randn(2, 128, 32, 32)
        out = m(x)
        assert out.shape == (2, 128, 32, 32)
