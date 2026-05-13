"""Tests for YOLOv12 modules: AreaAttention."""

import torch
import pytest

from core.model.modules.v12_modules import AreaAttention


class TestAreaAttention:
    def test_default_forward(self):
        m = AreaAttention(in_channels=128, out_channels=128, area_kernel=7)
        x = torch.randn(2, 128, 40, 40)
        out = m(x)
        assert out.shape == (2, 128, 40, 40)

    def test_no_shortcut(self):
        m = AreaAttention(in_channels=64, out_channels=128, shortcut=False)
        x = torch.randn(2, 64, 32, 32)
        out = m(x)
        assert out.shape == (2, 128, 32, 32)

    def test_spatial_preservation(self):
        m = AreaAttention(in_channels=64, out_channels=64, area_kernel=5)
        x = torch.randn(2, 64, 80, 80)
        out = m(x)
        assert out.shape[2:] == (80, 80)

    def test_scaled_input(self):
        m = AreaAttention(in_channels=256, out_channels=256)
        x = torch.randn(2, 256, 20, 20)
        out = m(x)
        assert out.shape == (2, 256, 20, 20)
