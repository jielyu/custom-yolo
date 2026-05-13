"""Tests for head implementations."""

import torch
import pytest

from core.model.heads.detection_head import DetectionHead
from core.model.heads.segmentation_head import SegmentationHead
from core.model.heads.pose_head import PoseHead


class TestDetectionHead:
    def test_default_forward(self):
        in_channels_list = [128, 128, 128]
        head = DetectionHead(in_channels_list, num_classes=5, num_anchors=3)
        features = [
            torch.randn(2, 128, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 128, 10, 10),
        ]
        output = head(features)
        assert "predictions" in output
        predictions = output["predictions"]
        assert len(predictions) == 3
        # Shape: (B, na, 5+num_classes, H, W)
        assert predictions[0].shape == (2, 3, 10, 40, 40)

    def test_num_classes(self):
        head = DetectionHead([64], num_classes=20, num_anchors=2)
        features = [torch.randn(2, 64, 20, 20)]
        output = head(features)
        # 5 + 20 = 25 outputs per anchor
        assert output["predictions"][0].shape[2] == 25

    def test_multiple_scales(self):
        head = DetectionHead([64, 128, 256], num_classes=10)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 256, 10, 10),
        ]
        output = head(features)
        assert len(output["predictions"]) == 3


class TestSegmentationHead:
    def test_default_forward(self):
        in_channels_list = [64, 128, 256]
        head = SegmentationHead(in_channels_list, num_classes=21)
        features = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 128, 20, 20),
            torch.randn(2, 256, 10, 10),
        ]
        output = head(features)
        assert "masks" in output
        # Output should be upsampled to the largest feature size
        assert output["masks"].shape[2:] == features[0].shape[2:]
        assert output["masks"].shape[1] == 21  # num_classes


class TestPoseHead:
    def test_default_forward(self):
        in_channels_list = [64, 128]
        head = PoseHead(in_channels_list, num_keypoints=17)
        features = [
            torch.randn(2, 64, 20, 20),
            torch.randn(2, 128, 10, 10),
        ]
        output = head(features)
        assert "keypoints" in output
        # Shape: (B, num_keypoints, 3, H, W)
        assert output["keypoints"].shape[1] == 17
        assert output["keypoints"].shape[2] == 3  # x, y, visibility

    def test_keypoint_count(self):
        head = PoseHead([64], num_keypoints=13)
        features = [torch.randn(2, 64, 10, 10)]
        output = head(features)
        assert output["keypoints"].shape[1] == 13


class TestRegisteredHeads:
    def test_detection_head_registered(self):
        from core.model.registry import ModelRegistry
        assert "DetectionHead" in ModelRegistry.list_heads()

    def test_segmentation_head_registered(self):
        from core.model.registry import ModelRegistry
        assert "SegmentationHead" in ModelRegistry.list_heads()

    def test_pose_head_registered(self):
        from core.model.registry import ModelRegistry
        assert "PoseHead" in ModelRegistry.list_heads()
