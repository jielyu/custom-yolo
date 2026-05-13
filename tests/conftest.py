"""Shared pytest fixtures."""

import os
import sys
import tempfile

import pytest
import torch
import yaml

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def default_config():
    """Default 3-channel configuration dict."""
    return {
        "model": {
            "input_channels": 3,
            "backbone": {"type": "CSPDarknet", "params": {"base_width": 4, "base_depth": 1}},
            "neck": {"type": "FPN", "params": {"out_channels": 64}},
            "head": {"type": "DetectionHead", "params": {"num_classes": 5}},
        },
        "data": {
            "image_size": [320, 320],
            "num_classes": 5,
            "num_channels": 3,
            "batch_size": 4,
            "num_workers": 0,
            "train_samples": 20,
            "val_samples": 8,
        },
        "training": {
            "epochs": 2,
            "lr": 0.001,
            "device": "cpu",
            "save_dir": "./checkpoints_test",
            "early_stopping_patience": 5,
        },
    }


@pytest.fixture
def multichannel_config():
    """6-channel configuration dict."""
    return {
        "model": {
            "input_channels": 6,
            "backbone": {"type": "CSPDarknet", "params": {"base_width": 4, "base_depth": 1}},
            "neck": {"type": "FPN", "params": {"out_channels": 64}},
            "head": {"type": "DetectionHead", "params": {"num_classes": 5}},
        },
        "data": {
            "image_size": [320, 320],
            "num_classes": 5,
            "num_channels": 6,
            "batch_size": 4,
            "num_workers": 0,
            "train_samples": 20,
            "val_samples": 8,
            "augmentation": {
                "augmentations": [
                    {"type": "ResizeAug", "params": {"target_size": [320, 320]}},
                    {"type": "NormalizeAug", "params": {}},
                ]
            },
        },
        "training": {
            "epochs": 2,
            "lr": 0.001,
            "device": "cpu",
            "save_dir": "./checkpoints_test_multi",
            "early_stopping_patience": 5,
        },
    }


@pytest.fixture
def dual_image_config():
    """Dual-image configuration dict."""
    return {
        "model": {
            "input_channels": 6,
            "backbone": {"type": "CSPDarknet", "params": {"base_width": 4, "base_depth": 1}},
            "neck": {"type": "FPN", "params": {"out_channels": 64}},
            "head": {"type": "DetectionHead", "params": {"num_classes": 5}},
        },
        "data": {
            "image_size": [320, 320],
            "num_classes": 5,
            "num_channels": 6,
            "batch_size": 4,
            "num_workers": 0,
            "train_samples": 20,
            "val_samples": 8,
            "use_dual_image": True,
            "augmentation": {
                "augmentations": [
                    {"type": "ImagePairConcat", "params": {}},
                    {"type": "ResizeAug", "params": {"target_size": [320, 320]}},
                    {"type": "NormalizeAug", "params": {}},
                ]
            },
        },
        "training": {
            "epochs": 2,
            "lr": 0.001,
            "device": "cpu",
            "save_dir": "./checkpoints_test_dual",
            "early_stopping_patience": 5,
        },
    }


@pytest.fixture
def sample_data():
    """Single sample data dict."""
    return {
        "image": torch.rand(3, 320, 320),
        "bboxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 200.0, 200.0]]),
        "labels": torch.tensor([0, 1], dtype=torch.long),
    }


@pytest.fixture
def sample_dual_data():
    """Dual-image sample data dict."""
    return {
        "image_rgb": torch.rand(3, 320, 320),
        "image_nir": torch.rand(3, 320, 320),
        "bboxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
        "labels": torch.tensor([0], dtype=torch.long),
    }


@pytest.fixture
def sample_batch():
    """Sample batch dict."""
    return {
        "image": torch.rand(4, 3, 320, 320),
        "bboxes": torch.randint(0, 320, (4, 3, 4), dtype=torch.float32),
        "labels": torch.randint(0, 5, (4, 3)),
    }


@pytest.fixture
def temp_save_dir():
    """Temporary directory for checkpoints."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir
