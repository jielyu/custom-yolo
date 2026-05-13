"""Tests for YOLOv10 modules: SCDown, CIB, C2fCIB."""

import torch
import pytest

from core.model.modules.v10_modules import SCDown, CIB, C2fCIB


class TestSCDown:
    def test_default_forward(self):
        m = SCDown(in_channels=256, out_channels=512)
        x = torch.randn(2, 256, 80, 80)
        out = m(x)
        assert out.shape == (2, 512, 40, 40)

    def test_odd_channels(self):
        m = SCDown(in_channels=128, out_channels=256)
        x = torch.randn(2, 128, 40, 40)
        out = m(x)
        assert out.shape == (2, 256, 20, 20)


class TestCIB:
    def test_default_forward(self):
        m = CIB(in_channels=64, out_channels=64)
        x = torch.randn(2, 64, 40, 40)
        out = m(x)
        assert out.shape == (2, 64, 40, 40)

    def test_channel_change(self):
        m = CIB(in_channels=64, out_channels=128, expansion=2.0)
        x = torch.randn(2, 64, 32, 32)
        out = m(x)
        assert out.shape == (2, 128, 32, 32)

    def test_no_shortcut(self):
        m = CIB(in_channels=64, out_channels=128, shortcut=False)
        x = torch.randn(2, 64, 20, 20)
        out = m(x)
        assert out.shape == (2, 128, 20, 20)


class TestC2fCIB:
    def test_default_forward(self):
        m = C2fCIB(in_channels=128, out_channels=128, num_blocks=2)
        x = torch.randn(2, 128, 40, 40)
        out = m(x)
        assert out.shape == (2, 128, 40, 40)

    def test_channel_change(self):
        m = C2fCIB(in_channels=128, out_channels=256, num_blocks=3)
        x = torch.randn(2, 128, 20, 20)
        out = m(x)
        assert out.shape == (2, 256, 20, 20)
