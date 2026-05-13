"""Evaluation module."""

from core.evaluation.evaluator import Evaluator
from core.evaluation.metrics import compute_coco_map

__all__ = ["Evaluator", "compute_coco_map"]
