"""Official Ultralytics YAML model parser.

Parses ultralytics-style YAML model configs and builds YOLOModel instances
using ModelRegistry-registered official modules.
"""

import ast
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import yaml

from core.model.builder import YOLOModel
from core.model.registry import ModelRegistry

# Import official modules to trigger ModelRegistry registration
import core.model.modules.official  # noqa: F401
import core.model.heads.yolov8_head  # noqa: F401


def _make_divisible(x: int, divisor: int) -> int:
    """Return the nearest number divisible by divisor."""
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())
    return math.ceil(x / divisor) * divisor


class _OfficialFeatureExtractor(nn.Module):
    """Combined backbone + neck feature extractor built from official YAML layers.

    Maintains a dict of per-layer outputs indexed by layer number,
    allowing cross-layer references (e.g., Concat from backbone layer 6).

    Args:
        layers: List of (from_idx, module) pairs.
        head_from_indices: Layer indices whose outputs feed into the detection head.
    """

    def __init__(
        self,
        layers: List[Tuple[Any, nn.Module]],
        head_from_indices: List[int],
    ):
        super().__init__()
        self._layers = nn.ModuleList([m for _, m in layers])
        self._from_indices = [f for f, _ in layers]
        self._head_from_indices = head_from_indices

    @property
    def out_channels(self) -> List[int]:
        """Compute output channels for layers referenced by head_indices."""
        # We determine output channels on first forward pass or by inspection
        # For now, store them after build
        return getattr(self, "_out_channels", [])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass: execute all layers, return features at head indices.

        Uses ultralytics-style ch-indexing: after processing layer i,
        ch[i] = output of layer i.  Initially, ch is a single element (input),
        reset to empty after the first layer is processed.

        The YAML 'from' field uses these ch indices directly.
        -1 means the last entry in ch.
        """
        from core.model.modules.official.conv import Concat

        saved: Dict[int, torch.Tensor] = {-1: x}  # initial input at index -1
        for i, (layer, from_idx) in enumerate(zip(self._layers, self._from_indices)):
            # Resolve input source and compute output
            if isinstance(from_idx, list):
                # Multi-source: collect tensor parts
                parts = []
                for idx in from_idx:
                    if idx == -1:
                        parts.append(saved[max(saved.keys())])
                    else:
                        parts.append(saved[idx])
                # Concat module expects list input; others get concatenated
                if isinstance(layer, Concat):
                    x = layer(parts)
                else:
                    x = layer(torch.cat(parts, 1))
            elif from_idx == -1:
                # -1 means last saved output
                x = layer(saved[max(saved.keys())])
            else:
                # Reference to a specific ch index
                x = layer(saved[from_idx])

            # Reset dict on first layer to match ultralytics indexing:
            # ch[0] = layer 0 output, ch[i] = layer i output
            if i == 0:
                saved.clear()
            saved[i] = x

        return [saved[i] for i in self._head_from_indices]


class OfficialModelParser:
    """Parses ultralytics official YAML configs and builds YOLOModel instances.

    Usage:
        model = OfficialModelParser.build_model_from_official(
            "configs/official/v8/yolov8.yaml",
            num_classes=80,
            input_channels=3,
            scale="n",
        )
    """

    # Modules whose first arg is output channels (scaled by width)
    _BASE_MODULES = {
        "Conv", "DWConv", "LightConv", "GhostConv", "RepConv",
        "Bottleneck", "GhostBottleneck",
        "C2f", "C3", "C3x", "C3k", "C3k2",
        "C2fAttn", "C2fPSA", "C2fCIB",
        "SPP", "SPPF",
        "PSA", "C2PSA", "SCDown", "CIB",
        "AConv", "ADown", "A2C2f",
        "RepNCSPELAN4", "ELAN1", "SPPELAN",
    }

    # Modules with repeat count inserted as an arg
    _REPEAT_MODULES = {
        "C2f", "C3", "C3x", "C3k", "C3k2",
        "C2fAttn", "C2fPSA", "C2fCIB",
        "C2PSA", "A2C2f",
    }

    @staticmethod
    def parse_yaml(
        yaml_path: str, scale: str = "n"
    ) -> Dict[str, Any]:
        """Read and parse a YAML file, applying scale parameters.

        Args:
            yaml_path: Path to the ultralytics-style YAML config.
            scale: Scale name ('n', 's', 'm', 'l', 'x').

        Returns:
            Dict with parsed structure:
                - nc: number of classes
                - backbone: list of layer definitions
                - head: list of layer definitions
                - depth_multiple: scaling factor for layer repeats
                - width_multiple: scaling factor for channel width
                - max_channels: upper bound for channel count
                - scale: the selected scale name
                - head_from: indices for head inputs (from Detect layer)
                - head_type: 'Detect' or 'v10Detect'
        """
        with open(yaml_path, "r") as f:
            d = yaml.safe_load(f)

        # Extract scale parameters
        scales = d.get("scales", {})
        if scale not in scales:
            # Auto-detect: use the first available scale
            available = list(scales.keys())
            if available:
                scale = available[0]
            else:
                scale = "n"

        depth, width, max_channels = scales.get(scale, [1.0, 1.0, float("inf")])

        return {
            "nc": d.get("nc", 80),
            "backbone": d.get("backbone", []),
            "head": d.get("head", []),
            "depth_multiple": depth,
            "width_multiple": width,
            "max_channels": max_channels,
            "scale": scale,
        }

    @staticmethod
    def _parse_layers(
        backbone_defs: List,
        head_defs: List,
        nc: int,
        input_channels: int,
        depth_multiple: float,
        width_multiple: float,
        max_channels: float,
        scale: str,
    ) -> Tuple[List[Tuple[Any, nn.Module]], List[int], str]:
        """Parse backbone and head layer definitions into module instances.

        Returns:
            Tuple of:
                - layers: list of (from_idx, module) for all non-head layers
                - head_from_indices: indices of layers feeding into head
                - head_type: 'Detect' or 'v10Detect'
        """
        all_defs = list(backbone_defs) + list(head_defs)
        layers: List[Tuple[Any, nn.Module]] = []
        # Track output channels per layer following ultralytics convention:
        # initially [input_channels], reset to [] after first layer so
        # ch[i] = output channels of layer i
        ch: List[int] = [input_channels]
        head_from_indices: List[int] = []
        head_type = "Detect"

        for i, (f, n, m_name, args) in enumerate(all_defs):
            # Resolve module
            if m_name.startswith("nn."):
                # e.g. nn.Upsample, nn.ConvTranspose2d
                module_cls = getattr(torch.nn, m_name[3:])
            else:
                module_cls = ModelRegistry._modules.get(m_name)
                if module_cls is None:
                    raise KeyError(
                        f"Module '{m_name}' not found in ModelRegistry. "
                        f"Available: {list(ModelRegistry._modules.keys())}"
                    )

            # Resolve string args: evaluate literals (e.g., "None" → None),
            # substitute "nc" with actual num_classes
            resolved_args = list(args)
            for j, a in enumerate(resolved_args):
                if isinstance(a, str):
                    if a == "nc":
                        resolved_args[j] = nc
                    else:
                        try:
                            resolved_args[j] = ast.literal_eval(a)
                        except (ValueError, SyntaxError):
                            pass  # keep as string (e.g. "nearest" for Upsample mode)

            # Apply depth scaling to repeat count
            n_repeats = max(round(n * depth_multiple), 1) if n > 1 else n
            n_layers = n_repeats

            if module_cls in [getattr(torch.nn, x) for x in ["Upsample", "ConvTranspose2d"]] or m_name.startswith("nn."):
                # Non-registered nn modules like nn.Upsample
                if m_name == "nn.Upsample":
                    module = nn.Upsample(*resolved_args)
                    c2 = ch[f]  # same channels
                elif m_name == "nn.ConvTranspose2d":
                    module = nn.ConvTranspose2d(*resolved_args)
                    c2 = resolved_args[0] if len(resolved_args) > 1 else ch[f]
                else:
                    module = module_cls(*resolved_args)
                    c2 = ch[f]  # assume channel-preserving
            elif m_name == "Concat":
                # Concat: sum of input channels from source layers
                if isinstance(f, list):
                    c2 = sum(ch[x] for x in f)
                else:
                    c2 = ch[f]
                module = module_cls(*resolved_args)
            elif m_name in OfficialModelParser._BASE_MODULES:
                # Standard block: first arg is output channels, scaled by width
                c1 = ch[f]  # input channels from 'from' layer
                c2 = resolved_args[0]
                if c2 != nc:  # don't scale if output is num_classes
                    c2 = _make_divisible(min(c2, max_channels) * width_multiple, 8)
                resolved_args[0] = c2

                if m_name in OfficialModelParser._REPEAT_MODULES:
                    # Insert repeat count after c2 (at position 1 of resolved_args)
                    # resolved_args = [c2, ...extra...]
                    resolved_args.insert(1, n_layers)
                    n_layers = 1

                # Handle C3k2: set c3k flag for M/L/X scales
                # Before prepending c1, resolved_args = [c2, n, c3k, e], index 2 = c3k
                if m_name == "C3k2":
                    if scale in ("m", "l", "x"):
                        resolved_args[2] = True
                if m_name == "A2C2f":
                    if scale in ("l", "x"):
                        resolved_args.extend([True, 1.2])

                resolved_args = [c1] + resolved_args
                module = module_cls(*resolved_args)
            elif m_name in ("Detect", "v10Detect", "Segment"):
                # Detection head: record the 'from' indices and skip building
                head_from_indices = f if isinstance(f, list) else [f]
                head_type = m_name
                # Don't add to layers — handled separately
                continue
            elif m_name == "ImagePoolingAttn":
                c1 = ch[f]
                resolved_args.insert(1, [ch[x] for x in f])
                resolved_args = [c1] + resolved_args
                module = module_cls(*resolved_args)
                c2 = ch[f]  # preserves channels (typically)
            elif m_name == "CBLinear":
                c2s = resolved_args[0]
                c1 = ch[f]
                resolved_args = [c1, c2s] + resolved_args[1:]
                c2 = sum(c2s) if isinstance(c2s, list) else c2s
                module = module_cls(*resolved_args)
            elif m_name == "CBFuse":
                c2 = ch[f[-1]] if isinstance(f, list) else ch[f]
                module = module_cls(*resolved_args)
            else:
                # Fallback
                c1 = ch[f] if isinstance(f, int) and f >= 0 else (ch[-1] if ch else 3)
                c2 = c1
                module = module_cls(*resolved_args)

            # Wrap repeated layers in Sequential
            if n_layers > 1:
                module = nn.Sequential(*[module_cls(*resolved_args) for _ in range(n_layers)])

            # Store output channels on the module for later channel inference
            module.c2 = c2
            layers.append((f, module))
            # Ultralytics convention: reset ch after first layer so that
            # ch[i] = output channels of layer i (not input channels)
            if i == 0:
                ch = []
            ch.append(c2)

        if not head_from_indices:
            raise ValueError("No Detect/v10Detect layer found in head definitions")

        return layers, head_from_indices, head_type

    @staticmethod
    def build_model_from_official(
        yaml_path: str,
        num_classes: int = 80,
        input_channels: int = 3,
        scale: str = "n",
    ) -> YOLOModel:
        """Build a complete YOLOModel from an official ultralytics YAML config.

        Args:
            yaml_path: Path to ultralytics-style YAML (e.g., configs/official/v8/yolov8.yaml).
            num_classes: Number of detection classes.
            input_channels: Number of input image channels.
            scale: Model scale ('n', 's', 'm', 'l', 'x').

        Returns:
            YOLOModel(backbone+neck combined, identity neck, YOLOv8DetectHead)
        """
        # 1. Parse YAML
        parsed = OfficialModelParser.parse_yaml(yaml_path, scale)

        nc = parsed["nc"]
        if num_classes != 80:
            nc = num_classes

        # 2. Build layers
        layers, head_from_indices, head_type = OfficialModelParser._parse_layers(
            parsed["backbone"],
            parsed["head"],
            nc,
            input_channels,
            parsed["depth_multiple"],
            parsed["width_multiple"],
            parsed["max_channels"],
            parsed["scale"],
        )

        # 3. Build feature extractor (combined backbone + neck)
        feature_extractor = _OfficialFeatureExtractor(layers, head_from_indices)

        # 4. Compute output channels of the feature extractor
        # We run a dummy forward to determine output channels
        # Use a deterministic approach: track channels through the build
        # The head from indices tell us which layer outputs go to the head
        # We need to compute the output channels of those layers
        # Track channels through the build
        ch_out = _compute_output_channels(layers, input_channels, head_from_indices)
        feature_extractor._out_channels = ch_out

        # 5. Create YOLOv8DetectHead
        try:
            head = ModelRegistry.get_head(
                "YOLOv8DetectHead",
                in_channels_list=ch_out,
                num_classes=nc,
            )
        except KeyError:
            raise RuntimeError(
                "YOLOv8DetectHead not registered. "
                "Make sure core.model.heads.yolov8_head is imported."
            )

        # 6. Assemble:backbone+neck in feature_extractor, identity neck, head
        return YOLOModel(feature_extractor, nn.Identity(), head)


def _compute_output_channels(
    layers: List[Tuple[Any, nn.Module]],
    input_channels: int,
    head_indices: List[int],
) -> List[int]:
    """Compute output channels at head indices by simulating channel flow.

    We can't run a full forward pass (no weights loaded), so we simulate
    the channel dimensions through each layer.

    For simple modules we track c_in → c_out. For concat layers we sum channels.
    """
    ch: List[int] = [input_channels]  # start: input channels

    for i, (f, module) in enumerate(layers):
        if isinstance(module, nn.Identity):
            c2 = ch[f]
        elif isinstance(f, list):
            c1 = sum(ch[idx] for idx in f)
            c2 = _infer_out_channels(module, c1)
        else:
            c1 = ch[f]
            c2 = _infer_out_channels(module, c1)

        # Ultralytics convention: reset after first layer
        if i == 0:
            ch = []
        ch.append(c2)

    return [ch[i] for i in head_indices]


def _infer_out_channels(module: nn.Module, c_in: int) -> int:
    """Infer the output channels of a module given input channels.

    Tries common attributes (out_channels, c2), then inspects the first
    Conv2d or BatchNorm2d layer.
    """
    if isinstance(module, nn.Sequential):
        # For sequential, track through each submodule
        c = c_in
        for m in module:
            c = _infer_out_channels(m, c)
        return c

    if hasattr(module, "out_channels"):
        out = module.out_channels
        if isinstance(out, list):
            return out[0]
        return out
    if hasattr(module, "c2"):
        return module.c2
    if hasattr(module, "out_channels"):
        return module.out_channels

    # Inspect Conv2d
    if isinstance(module, nn.Conv2d):
        return module.out_channels
    if isinstance(module, nn.BatchNorm2d):
        return module.num_features
    if isinstance(module, nn.Upsample):
        return c_in
    if isinstance(module, nn.MaxPool2d):
        return c_in

    # Try to find Conv2d or BatchNorm2d inside
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            return child.out_channels
        if isinstance(child, nn.BatchNorm2d):
            return child.num_features

    # Default: assume input == output
    return c_in


def build_model_from_official(
    yaml_path: str,
    num_classes: int = 80,
    input_channels: int = 3,
    scale: str = "n",
) -> YOLOModel:
    """Convenience function to build a YOLOModel from an official YAML.

    Args:
        yaml_path: Path to ultralytics-style YAML config.
        num_classes: Number of detection classes.
        input_channels: Number of input image channels.
        scale: Model scale ('n', 's', 'm', 'l', 'x').

    Returns:
        YOLOModel instance.
    """
    return OfficialModelParser.build_model_from_official(
        yaml_path, num_classes, input_channels, scale
    )
