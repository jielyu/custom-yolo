"""Detection/segmentation/pose head implementations."""

from core.model.heads.detection_head import DetectionHead
from core.model.heads.segmentation_head import SegmentationHead
from core.model.heads.pose_head import PoseHead
from core.model.heads.yolov8_head import YOLOv8DetectHead
from core.model.heads.yolov10_head import YOLOv10DetectHead

__all__ = [
    "DetectionHead", "SegmentationHead", "PoseHead",
    "YOLOv8DetectHead", "YOLOv10DetectHead",
]
