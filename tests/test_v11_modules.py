"""Tests for YOLOv11 modules: C3k, C3k2."""

import torch
import pytest

from core.model.modules.v11_modules import C3k, C3k2


class TestC3k:
    def test_default_forward(self):
        m = C3k(in_channels=64, out_channels=64, num_bottlenecks=1)
        x = torch.randn(2, 64, 80, 80)
        out = m(x)
        assert out.shape == (2, 64, 80, 80)

    def test_channel_change(self):
        m = C3k(in_channels=64, out_channels=128, num_bottlenecks=2)
        x = torch.randn(2, 64, 40, 40)
        out = m(x)
        assert out.shape == (2, 128, 40, 40)


class TestC3k2:
    def test_default_forward(self):
        m = C3k2(in_channels=128, out_channels=128, num_blocks=1)
        x = torch.randn(2, 128, 40, 40)
        out = m(x)
        assert out.shape == (2, 128, 40, 40)

    def test_multiple_blocks(self):
        m = C3k2(in_channels=64, out_channels=64, num_blocks=3)
        x = torch.randn(2, 64, 80, 80)
        out = m(x)
        assert out.shape == (2, 64, 80, 80)

    def test_channel_change(self):
        m = C3k2(in_channels=64, out_channels=128, num_blocks=2)
        x = torch.randn(2, 64, 32, 32)
        out = m(x)
        assert out.shape == (2, 128, 32, 32)
