# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Custom YOLO detection framework that decouples Ultralytics YOLO into four independent modules: data augmentation, model assembly, training engine, and evaluation. Supports 9 backbones (CSPDarknet, ResNet, MobileNet, YOLOv5-v12), 9 necks (FPN, PANet, BiFPN, YOLOv5-v12), and 5 heads (anchor-based, anchor-free, NMS-free dual-branch, segmentation, pose). Multi-channel input (3/6/N channels) and dual-image (RGB+NIR) are first-class features.

## Environment & Commands

**Package manager**: `uv` with Python 3.10+. Virtual env at `.venv/`.
```bash
source .venv/bin/activate
uv pip install -e ".[dev]"   # install with dev deps (pytest, ruff, black)
```

**Run tests** (all CPU-only, no GPU or external dataset needed):
```bash
pytest                          # run all tests
pytest tests/test_builder.py    # single test file
pytest -k "test_forward"        # run tests matching keyword
pytest --cov=core --cov-report=term-missing  # with coverage
```

**Train**:
```bash
python scripts/train.py --config configs/default.yaml
python scripts/train.py --config configs/multichannel.yaml --device cuda
python scripts/train.py --config configs/v8/yolov8n.yaml --resume checkpoints/last.pt
```

**Evaluate**:
```bash
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pt
```

**Lint/format** (no config in pyproject.toml, use default settings):
```bash
ruff check .
black --check .
```

## Architecture

### Config-driven assembly

Everything flows from YAML config files. A config has four top-level sections: `model`, `data`, `training`, `evaluation`. The `model` section specifies `backbone.type/params`, `neck.type/params`, `head.type/params` — these names map to registered components via `ModelRegistry`.

**Auto-wiring**: `ModelAssembler.from_config()` reads the YAML tree, instantiates backbone → reads `backbone.out_channels` → passes it as `neck.in_channels_list` → reads neck's `out_channels` (or falls back to backbone's) → passes it as `head.in_channels_list`. This means any backbone/neck/head that respects the `in_channels_list`/`out_channels` convention will auto-wire correctly.

The assembled model is `YOLOModel(backbone, neck, head)` — a plain `nn.Module` that chains `head(neck(backbone(x)))`.

### ModelRegistry decorator pattern

All components register themselves at import time using classmethod decorators:
```python
@ModelRegistry.register_backbone("CSPDarknet")
class CSPDarknet(nn.Module): ...

# Retrieval:
backbone = ModelRegistry.get_backbone("CSPDarknet", input_channels=3, ...)
```
Four registries: `_backbones`, `_necks`, `_heads`, `_modules`. Version-specific components (e.g. `YOLOv8Backbone`, `YOLOv8Neck`) are registered the same way. Importing the module (e.g., `from core.model.backbones import *`) is necessary before the registry can find them. The `scripts/train.py` entry point does this via the `build_model_from_config` import chain.

### Multi-channel / dual-image support

- `DetectionDataset`: standard single-image dataset (returns `{"image": (C,H,W), "bboxes": ..., "labels": ...}`)
- `DualImageDataset`: returns `{"image_rgb": ..., "image_nir": ..., ...}` — used with `ImagePairConcat` augmentation which concatenates them along channel dim to produce (6, H, W)
- Model adapts via `model.input_channels` in the first conv layer — no other code changes needed

### Loss function dispatch

`detection_loss()` in `core/engine/loss.py` auto-detects head type. If the head has `no` attribute (v8/v10/v12 decoupled heads), it uses `v8DetectionLoss` (TaskAlignedAssigner + DFL + CIoU). Otherwise falls back to legacy anchor-based loss.

### Callback system

Callbacks hook into: `on_train_begin`, `on_epoch_begin`, `on_epoch_end`, `on_batch_end`, `on_train_end`. They receive the `Trainer` instance and can access `trainer.model`, `trainer.current_epoch`, `trainer.train_losses`, `trainer.val_losses`, `trainer.best_loss`.

Three built-in callbacks: `ModelCheckpoint` (saves `last.pt`/`best.pt`), `EarlyStopping`, `EvaluationCallback`.

### Augmentation pipeline

`AugmentationPipeline` executes a list of `BaseAugmentation` instances sequentially. Each augmentation receives and returns a data dict. `build_augmentation_pipeline()` maps config type strings to classes. Custom augmentations just implement `__call__(self, data: dict) -> dict`.

## Test conventions

- Tests use CPU-only small models (tiny width/depth, small image sizes like 320x320, 1-2 epochs)
- All data is synthetic (`train_samples`, `val_samples` in config), no external files needed
- Shared fixtures in `tests/conftest.py`: `default_config`, `multichannel_config`, `dual_image_config`, `sample_data`, `sample_batch`, `temp_save_dir`
- Fixtures use dicts (not YAML files) except `TestConfigFiles` in integration tests
- `ModelRegistry.clear()` available for test isolation
- Test classes use `Test*` naming, tests use `test_*` method naming

## Key files

- `core/data/dataloader.py:build_dataloaders_from_config()` — entry point for data pipeline
- `core/model/builder.py:ModelAssembler.from_config()` — entry point for model construction
- `core/model/registry.py:ModelRegistry` — component registry
- `core/model/builder.py:YOLOModel` — assembled model container
- `core/engine/trainer.py:Trainer.fit()` — training loop
- `core/engine/loss.py:v8DetectionLoss` — anchor-free loss with TaskAlignedAssigner
- `core/engine/callbacks.py` — callback base and implementations
- `core/evaluation/evaluator.py:Evaluator` — standalone evaluation
- `configs/default.yaml` — baseline config; version-specific configs in `configs/v5/`-`v12/`
