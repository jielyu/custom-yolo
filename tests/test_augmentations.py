"""Tests for augmentation classes."""

import torch
import pytest

from core.data.augmentations import (
    BaseAugmentation,
    AugmentationPipeline,
    ResizeAug,
    NormalizeAug,
    ImagePairConcat,
    ChannelReducer,
    MosaicAugmentation,
    build_augmentation_pipeline,
)


class TestBaseAugmentation:
    def test_base_is_abstract(self):
        with pytest.raises(TypeError):
            BaseAugmentation()


class TestAugmentationPipeline:
    def test_empty_pipeline(self):
        pipeline = AugmentationPipeline([])
        data = {"image": torch.rand(3, 320, 320)}
        result = pipeline(data)
        assert "image" in result
        assert result["image"].shape == (3, 320, 320)

    def test_multiple_augmentations(self, sample_data):
        pipeline = AugmentationPipeline([
            ResizeAug((160, 160)),
            NormalizeAug(),
        ])
        result = pipeline(sample_data)
        assert result["image"].shape == (3, 160, 160)

    def test_repr(self):
        pipeline = AugmentationPipeline([ResizeAug((320, 320))])
        assert "AugmentationPipeline" in repr(pipeline)


class TestResizeAug:
    def test_resize_tensor(self):
        aug = ResizeAug((160, 160))
        data = {"image": torch.rand(3, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (3, 160, 160)

    def test_preserves_other_keys(self, sample_data):
        aug = ResizeAug((160, 160))
        result = aug(sample_data)
        assert "bboxes" in result
        assert "labels" in result


class TestNormalizeAug:
    def test_normalize_tensor(self):
        aug = NormalizeAug()
        data = {"image": torch.ones(3, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (3, 320, 320)

    def test_normalize_multichannel(self):
        aug = NormalizeAug()
        data = {"image": torch.ones(6, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (6, 320, 320)


class TestImagePairConcat:
    def test_concat_basic(self, sample_dual_data):
        aug = ImagePairConcat()
        result = aug(sample_dual_data)
        assert "image" in result
        assert result["image"].shape == (6, 320, 320)

    def test_concat_output_shape(self):
        """Verify dual-image concat produces (H, W, 6) equivalent."""
        aug = ImagePairConcat()
        data = {
            "image_rgb": torch.rand(3, 640, 640),
            "image_nir": torch.rand(3, 640, 640),
        }
        result = aug(data)
        # Output is (6, H, W) in channel-first format
        assert result["image"].shape == (6, 640, 640)

    def test_missing_keys_raises(self):
        aug = ImagePairConcat()
        data = {"image": torch.rand(3, 320, 320)}
        with pytest.raises(KeyError):
            aug(data)

    def test_normalizes_values(self):
        aug = ImagePairConcat()
        data = {
            "image_rgb": torch.rand(3, 320, 320) * 255,
            "image_nir": torch.rand(3, 320, 320) * 255,
        }
        result = aug(data)
        assert result["image"].max() <= 1.0


class TestChannelReducer:
    def test_reduce_to_grayscale(self):
        aug = ChannelReducer(target=1, method="mean")
        data = {"image": torch.rand(3, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (1, 320, 320)

    def test_reduce_first_method(self):
        aug = ChannelReducer(target=1, method="first")
        data = {"image": torch.rand(6, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (1, 320, 320)

    def test_no_change_when_same_channels(self):
        aug = ChannelReducer(target=3)
        data = {"image": torch.rand(3, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (3, 320, 320)


class TestMosaicAugmentation:
    def test_mosaic_basic(self):
        aug = MosaicAugmentation((640, 640))
        data = {"image": torch.rand(3, 320, 320)}
        result = aug(data)
        assert result["image"].shape == (3, 640, 640)


class TestBuildAugmentationPipeline:
    def test_default_pipeline(self):
        pipeline = build_augmentation_pipeline()
        assert isinstance(pipeline, AugmentationPipeline)
        assert len(pipeline.augmentations) == 2

    def test_from_config(self):
        config = {
            "augmentations": [
                {"type": "ResizeAug", "params": {"target_size": [320, 320]}},
                {"type": "NormalizeAug", "params": {}},
            ]
        }
        pipeline = build_augmentation_pipeline(config)
        assert len(pipeline.augmentations) == 2
        assert isinstance(pipeline.augmentations[0], ResizeAug)
        assert isinstance(pipeline.augmentations[1], NormalizeAug)

    def test_unknown_type_raises(self):
        config = {
            "augmentations": [
                {"type": "UnknownAug", "params": {}},
            ]
        }
        with pytest.raises(ValueError):
            build_augmentation_pipeline(config)
