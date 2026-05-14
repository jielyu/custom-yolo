"""Neck implementations."""

from core.model.necks.fpn import FPN
from core.model.necks.panet import PANet
from core.model.necks.bifpn import BiFPN

__all__ = [
    "FPN", "PANet", "BiFPN",
]
