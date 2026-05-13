"""Tests for dataset classes."""

import torch

from core.data.dataset import DetectionDataset, DualImageDataset


class TestDetectionDataset:
    def test_length(self):
        ds = DetectionDataset(num_samples=50)
        assert len(ds) == 50

    def test_sample_structure(self):
        ds = DetectionDataset(num_samples=5, num_channels=3)
        sample = ds[0]
        assert "image" in sample
        assert "bboxes" in sample
        assert "labels" in sample

    def test_image_shape(self):
        ds = DetectionDataset(num_samples=5, image_size=(640, 480), num_channels=3)
        sample = ds[0]
        assert sample["image"].shape == (3, 640, 480)

    def test_multichannel_image(self):
        ds = DetectionDataset(num_samples=5, num_channels=6, image_size=(320, 320))
        sample = ds[0]
        assert sample["image"].shape == (6, 320, 320)

    def test_bboxes_shape(self):
        ds = DetectionDataset(num_samples=5)
        sample = ds[0]
        assert sample["bboxes"].dim() == 2
        assert sample["bboxes"].shape[1] == 4

    def test_labels_type(self):
        ds = DetectionDataset(num_samples=5, num_classes=10)
        sample = ds[0]
        assert sample["labels"].dtype == torch.long
        assert sample["labels"].max() < 10

    def test_transform_applied(self):
        """Test that transform is applied when provided."""
        called = []

        class DummyTransform:
            def __call__(self, data):
                called.append(True)
                data["image"] = data["image"] * 2
                return data

        ds = DetectionDataset(num_samples=5, transform=DummyTransform())
        sample = ds[0]
        assert len(called) > 0
        assert sample["image"].max() <= 2.0


class TestDualImageDataset:
    def test_length(self):
        ds = DualImageDataset(num_samples=30)
        assert len(ds) == 30

    def test_has_both_images(self):
        ds = DualImageDataset(num_samples=5)
        sample = ds[0]
        assert "image_rgb" in sample
        assert "image_nir" in sample

    def test_image_shapes(self):
        ds = DualImageDataset(num_samples=5, image_size=(320, 256))
        sample = ds[0]
        assert sample["image_rgb"].shape == (3, 320, 256)
        assert sample["image_nir"].shape == (3, 320, 256)

    def test_with_concat_transform(self):
        from core.data.augmentations import ImagePairConcat
        ds = DualImageDataset(num_samples=5, transform=ImagePairConcat())
        sample = ds[0]
        assert "image" in sample
        assert sample["image"].shape == (6, 640, 640)
