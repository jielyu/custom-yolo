"""Model module: backbones, necks, heads, and builder."""

from core.model.registry import ModelRegistry
from core.model.builder import ModelAssembler, build_model_from_config

__all__ = ["ModelRegistry", "ModelAssembler", "build_model_from_config"]
