"""Tests for dataloader factory."""

import torch
import pytest

from core.data.dataloader import create_dataloader, build_dataloaders_from_config, default_dict_collate
from core.data.dataset import DetectionDataset, DualImageDataset


class TestDefaultDictCollate:
    def test_collates_tensors(self):
        batch = [
            {"image": torch.rand(3, 320, 320), "labels": torch.tensor([0])},
            {"image": torch.rand(3, 320, 320), "labels": torch.tensor([1])},
        ]
        result = default_dict_collate(batch)
        assert result["image"].shape == (2, 3, 320, 320)
        assert result["labels"].shape == (2, 1)

    def test_collates_variable_size_bboxes(self):
        batch = [
            {"bboxes": torch.rand(2, 4), "labels": torch.tensor([0, 1])},
            {"bboxes": torch.rand(3, 4), "labels": torch.tensor([2, 3, 4])},
        ]
        result = default_dict_collate(batch)
        assert result["bboxes"].shape == (2, 3, 4)
        assert result["labels"].shape == (2, 3)

    def test_empty_batch(self):
        result = default_dict_collate([])
        assert result == {}


class TestCreateDataLoader:
    def test_creates_loader(self):
        ds = DetectionDataset(num_samples=10)
        loader = create_dataloader(ds, batch_size=4, shuffle=False)
        assert len(loader) > 0

    def test_batch_size(self):
        ds = DetectionDataset(num_samples=10)
        loader = create_dataloader(ds, batch_size=4, shuffle=False)
        batch = next(iter(loader))
        assert batch["image"].shape[0] in (4, 2)  # Last batch may be smaller

    def test_shuffle_works(self):
        ds = DetectionDataset(num_samples=20)
        loader = create_dataloader(ds, batch_size=4, shuffle=True)
        batch = next(iter(loader))
        assert batch["image"].shape[0] == 4


class TestBuildDataLoadersFromConfig:
    def test_train_only(self, default_config):
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        assert train_loader is not None

    def test_train_and_val(self, default_config):
        default_config["data"]["val_samples"] = 8
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        assert train_loader is not None
        assert val_loader is not None

    def test_dual_image_mode(self, dual_image_config):
        train_loader, val_loader = build_dataloaders_from_config(dual_image_config)
        assert train_loader is not None
        batch = next(iter(train_loader))
        # With ImagePairConcat in pipeline, "image" should be present
        assert "image" in batch

    def test_multichannel_config(self, multichannel_config):
        train_loader, _ = build_dataloaders_from_config(multichannel_config)
        batch = next(iter(train_loader))
        assert batch["image"].shape[1] == 6  # Channel dimension
