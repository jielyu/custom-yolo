"""Model component registry using decorator pattern.

Usage:
    from core.model.registry import ModelRegistry

    @ModelRegistry.register_backbone("CSPDarknet")
    class CSPDarknet(nn.Module):
        ...

    backbone = ModelRegistry.get_backbone("CSPDarknet", input_channels=3, ...)
"""

from typing import Dict, Type, Callable, Any
import torch.nn as nn


class ModelRegistry:
    """Central registry for model components.

    Manages registration and retrieval of backbones, necks, and heads.
    Components can be registered via decorators or direct method calls.
    """

    _backbones: Dict[str, Type[nn.Module]] = {}
    _necks: Dict[str, Type[nn.Module]] = {}
    _heads: Dict[str, Type[nn.Module]] = {}
    _modules: Dict[str, Type[nn.Module]] = {}

    @classmethod
    def register_backbone(cls, name: str):
        """Decorator to register a backbone class.

        Usage:
            @ModelRegistry.register_backbone("CSPDarknet")
            class CSPDarknet(nn.Module): ...
        """
        def wrapper(module_cls: Type[nn.Module]):
            cls._backbones[name] = module_cls
            return module_cls
        return wrapper

    @classmethod
    def register_neck(cls, name: str):
        """Decorator to register a neck class."""
        def wrapper(module_cls: Type[nn.Module]):
            cls._necks[name] = module_cls
            return module_cls
        return wrapper

    @classmethod
    def register_head(cls, name: str):
        """Decorator to register a detection head class."""
        def wrapper(module_cls: Type[nn.Module]):
            cls._heads[name] = module_cls
            return module_cls
        return wrapper

    @classmethod
    def register_module(cls, name: str):
        """Decorator to register a generic module."""
        def wrapper(module_cls: Type[nn.Module]):
            cls._modules[name] = module_cls
            return module_cls
        return wrapper

    @classmethod
    def get_backbone(cls, name: str, **kwargs) -> nn.Module:
        """Get a backbone instance by name.

        Args:
            name: Registered backbone name (e.g., "CSPDarknet").
            **kwargs: Arguments to pass to the backbone constructor.

        Returns:
            Instantiated backbone module.

        Raises:
            KeyError: If the backbone name is not registered.
        """
        if name not in cls._backbones:
            available = list(cls._backbones.keys())
            raise KeyError(f"Backbone '{name}' not found. Available: {available}")
        return cls._backbones[name](**kwargs)

    @classmethod
    def get_neck(cls, name: str, **kwargs) -> nn.Module:
        """Get a neck instance by name."""
        if name not in cls._necks:
            available = list(cls._necks.keys())
            raise KeyError(f"Neck '{name}' not found. Available: {available}")
        return cls._necks[name](**kwargs)

    @classmethod
    def get_head(cls, name: str, **kwargs) -> nn.Module:
        """Get a detection head instance by name."""
        if name not in cls._heads:
            available = list(cls._heads.keys())
            raise KeyError(f"Head '{name}' not found. Available: {available}")
        return cls._heads[name](**kwargs)

    @classmethod
    def list_backbones(cls):
        """List all registered backbone names."""
        return list(cls._backbones.keys())

    @classmethod
    def list_necks(cls):
        """List all registered neck names."""
        return list(cls._necks.keys())

    @classmethod
    def list_heads(cls):
        """List all registered head names."""
        return list(cls._heads.keys())

    @classmethod
    def clear(cls):
        """Clear all registries (useful for testing)."""
        cls._backbones.clear()
        cls._necks.clear()
        cls._heads.clear()
        cls._modules.clear()
