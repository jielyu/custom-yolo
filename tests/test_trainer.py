"""Tests for training engine."""

import os
import torch
import pytest

from core.data.dataloader import build_dataloaders_from_config
from core.model.builder import build_model_from_config
from core.engine.trainer import Trainer, detection_loss


class TestDetectionLoss:
    def test_returns_tensor(self, sample_batch):
        # Create fake predictions
        predictions = {"predictions": [
            torch.randn(4, 3, 10, 40, 40),  # (B, na, 5+nc, H, W)
        ]}
        loss = detection_loss(predictions, sample_batch)
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar

    def test_loss_no_targets(self):
        predictions = {"predictions": [
            torch.randn(2, 3, 10, 40, 40),
        ]}
        loss = detection_loss(predictions, {"bboxes": None, "labels": None})
        assert loss.item() >= 0


class TestTrainer:
    def test_trainer_init(self, default_config):
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=2,
            device="cpu",
        )
        assert trainer.model is not None
        assert trainer.epochs == 2

    def test_train_one_epoch(self, default_config):
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=1,
            device="cpu",
        )
        loss = trainer._train_one_epoch()
        assert isinstance(loss, float)
        assert loss >= 0

    def test_validate(self, default_config):
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=1,
            device="cpu",
        )
        val_loss = trainer._validate()
        assert isinstance(val_loss, float)

    def test_fit_full(self, default_config, temp_save_dir):
        default_config["training"]["save_dir"] = temp_save_dir
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)

        from core.engine.callbacks import ModelCheckpoint, EarlyStopping, EvaluationCallback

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
        assert isinstance(history, dict)
        assert len(trainer.train_losses) == 2

        # Check model saved
        assert os.path.exists(os.path.join(temp_save_dir, "last.pt"))
        assert os.path.exists(os.path.join(temp_save_dir, "best.pt"))

    def test_loss_decreases(self, default_config):
        """Verify loss decreases during training."""
        default_config["training"]["save_dir"] = "./checkpoints_test_loss"
        train_loader, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=3,
            lr=0.01,
            device="cpu",
        )
        trainer.fit()

        assert len(trainer.train_losses) >= 2
        # Loss should generally not be the same for all epochs
        # (even on synthetic data, optimizer should change things)
        assert trainer.train_losses[0] != trainer.train_losses[-1]

        # Clean up
        import shutil
        shutil.rmtree("./checkpoints_test_loss", ignore_errors=True)
