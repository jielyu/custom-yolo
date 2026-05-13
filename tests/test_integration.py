"""End-to-end integration tests."""

import os
import yaml
import torch
import pytest

from core.data.dataloader import build_dataloaders_from_config, create_dataloader
from core.data.dataset import DetectionDataset, DualImageDataset
from core.data.augmentations import ImagePairConcat, build_augmentation_pipeline
from core.model.builder import build_model_from_config
from core.engine.trainer import Trainer
from core.engine.callbacks import ModelCheckpoint, EarlyStopping, EvaluationCallback
from core.evaluation.evaluator import Evaluator


class TestEndToEndDefaultConfig:
    """Full training + evaluation pipeline with default 3-channel config."""

    def test_full_pipeline(self, default_config, temp_save_dir):
        default_config["training"]["save_dir"] = temp_save_dir

        # 1. Build dataloaders
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        assert train_loader is not None
        assert val_loader is not None

        # 2. Build model
        model = build_model_from_config(default_config)
        params = sum(p.numel() for p in model.parameters())
        assert params > 0

        # 3. Forward pass check
        batch = next(iter(train_loader))
        with torch.no_grad():
            output = model(batch["image"])
        assert isinstance(output, dict)
        assert "predictions" in output

        # 4. Train
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=2,
            device="cpu",
            callbacks=[
                ModelCheckpoint(save_dir=temp_save_dir),
                EarlyStopping(patience=5),
                EvaluationCallback(),
            ],
        )
        history = trainer.fit()
        assert len(trainer.train_losses) == 2

        # 5. Check model saved
        best_path = os.path.join(temp_save_dir, "best.pt")
        last_path = os.path.join(temp_save_dir, "last.pt")
        assert os.path.exists(best_path)
        assert os.path.exists(last_path)

        # 6. Load and evaluate
        checkpoint = torch.load(best_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])

        evaluator = Evaluator(model, device="cpu")
        metrics = evaluator.evaluate(val_loader, num_classes=5)
        assert metrics["accuracy"] >= 0.0
        assert "report" in metrics


class TestEndToEndMultichannel:
    """Full pipeline with 6-channel input."""

    def test_6channel_e2e(self, multichannel_config, temp_save_dir):
        multichannel_config["training"]["save_dir"] = temp_save_dir

        train_loader, val_loader = build_dataloaders_from_config(multichannel_config)
        model = build_model_from_config(multichannel_config)

        # Verify 6-channel adaptation
        first_conv = model.backbone.stem.conv
        assert first_conv.in_channels == 6

        # Forward pass with 6-channel data
        batch = next(iter(train_loader))
        assert batch["image"].shape[1] == 6
        with torch.no_grad():
            output = model(batch["image"])
        assert "predictions" in output

        # Quick training (1 epoch for speed)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=1,
            device="cpu",
            callbacks=[
                ModelCheckpoint(save_dir=temp_save_dir),
                EarlyStopping(patience=5),
            ],
        )
        trainer.fit()

        # Evaluate
        evaluator = Evaluator(model, device="cpu")
        metrics = evaluator.evaluate(val_loader, num_classes=5)
        assert "accuracy" in metrics


class TestEndToEndDualImage:
    """Full pipeline with dual-image (RGB + NIR) concatenation."""

    def test_dual_image_e2e(self, dual_image_config, temp_save_dir):
        dual_image_config["training"]["save_dir"] = temp_save_dir

        # Build with dual-image pipeline
        pipeline = build_augmentation_pipeline(dual_image_config["data"]["augmentation"])
        train_loader, val_loader = build_dataloaders_from_config(
            dual_image_config, augmentation_pipeline=pipeline
        )

        # Verify concatenated image shape
        batch = next(iter(train_loader))
        assert "image" in batch
        assert batch["image"].shape[1] == 6  # 3 + 3 channels

        model = build_model_from_config(dual_image_config)

        # Forward pass
        with torch.no_grad():
            output = model(batch["image"])
        assert "predictions" in output

        # Quick training
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=1,
            device="cpu",
            callbacks=[
                ModelCheckpoint(save_dir=temp_save_dir),
                EarlyStopping(patience=5),
            ],
        )
        trainer.fit()


class TestConfigFiles:
    """Test that YAML config files are valid and produce working models."""

    def test_default_yaml(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "configs", "default.yaml"
        )
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert "model" in config
        assert "data" in config
        assert "training" in config
        assert config["model"]["input_channels"] == 3

        model = build_model_from_config(config)
        assert model is not None

    def test_multichannel_yaml(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "configs", "multichannel.yaml"
        )
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert config["model"]["input_channels"] == 6
        model = build_model_from_config(config)
        assert model is not None

    def test_dual_image_yaml(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "configs", "dual_image.yaml"
        )
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        assert config["data"]["use_dual_image"] is True
        model = build_model_from_config(config)
        assert model is not None


class TestModuleIntegration:
    """Test that modules interact correctly."""

    def test_augmentation_to_dataloader(self):
        """Augmentation pipeline works end-to-end with DataLoader."""
        pipeline = build_augmentation_pipeline({
            "augmentations": [
                {"type": "ImagePairConcat", "params": {}},
                {"type": "ResizeAug", "params": {"target_size": [320, 320]}},
                {"type": "NormalizeAug", "params": {}},
            ]
        })
        ds = DualImageDataset(
            num_samples=10,
            image_size=(320, 320),
            transform=pipeline,
        )
        loader = create_dataloader(ds, batch_size=4)
        batch = next(iter(loader))
        # Pipeline with ImagePairConcat should produce "image" key with 6 channels
        assert "image" in batch
        assert batch["image"].shape[1] == 6

    def test_yaml_config_to_trainer(self, default_config, temp_save_dir):
        """Full flow from YAML config to model training."""
        from core.data.dataloader import build_dataloaders_from_config
        from core.model.builder import build_model_from_config

        default_config["training"]["save_dir"] = temp_save_dir
        default_config["training"]["epochs"] = 1

        train_loader, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=1,
            device="cpu",
            callbacks=[
                ModelCheckpoint(save_dir=temp_save_dir),
                EarlyStopping(patience=5),
                EvaluationCallback(),
            ],
        )
        history = trainer.fit()
        assert isinstance(history, dict)
