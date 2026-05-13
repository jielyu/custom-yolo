"""Tests for training callbacks."""

import os
import tempfile
from unittest.mock import Mock

import torch
import pytest

from core.engine.callbacks import (
    Callback,
    CallbackList,
    ModelCheckpoint,
    EarlyStopping,
    EvaluationCallback,
)


class MockTrainer:
    """Minimal mock trainer for callback testing."""

    def __init__(self):
        self.current_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.history = {}
        self.model = Mock()
        self.optimizer = Mock()
        self.optimizer.state_dict = Mock(return_value={})


class TestCallback:
    def test_base_callback_all_methods(self):
        """Base callback should not raise on any method."""
        cb = Callback()
        trainer = MockTrainer()
        cb.on_train_begin(trainer)
        cb.on_epoch_begin(trainer)
        cb.on_epoch_end(trainer)
        cb.on_batch_end(trainer)
        cb.on_train_end(trainer)


class TestCallbackList:
    def test_invokes_all_callbacks(self):
        calls = []

        class TestCB(Callback):
            def on_epoch_end(self, trainer):
                calls.append("epoch_end")

        cb_list = CallbackList([TestCB(), TestCB()])
        trainer = MockTrainer()
        cb_list.on_epoch_end(trainer)
        assert len(calls) == 2

    def test_on_train_begin(self):
        calls = []

        class TestCB(Callback):
            def on_train_begin(self, trainer):
                calls.append("begin")

        cb_list = CallbackList([TestCB()])
        cb_list.on_train_begin(MockTrainer())
        assert calls == ["begin"]


class TestModelCheckpoint:
    def test_saves_checkpoint(self, temp_save_dir):
        trainer = MockTrainer()
        trainer.current_epoch = 1
        trainer.val_losses = [0.5]
        trainer.train_losses = [0.8]
        trainer.model.state_dict = Mock(return_value={"weight": torch.zeros(1)})
        trainer.optimizer.state_dict = Mock(return_value={"lr": 0.001})

        checkpoint = ModelCheckpoint(save_dir=temp_save_dir, monitor="val_loss")
        checkpoint.on_epoch_end(trainer)

        last_path = os.path.join(temp_save_dir, "last.pt")
        best_path = os.path.join(temp_save_dir, "best.pt")
        assert os.path.exists(last_path)
        assert os.path.exists(best_path)

    def test_best_score_improved(self, temp_save_dir):
        trainer = MockTrainer()
        trainer.model.state_dict = Mock(return_value={})
        trainer.optimizer.state_dict = Mock(return_value={})

        checkpoint = ModelCheckpoint(save_dir=temp_save_dir, monitor="val_loss", mode="min")

        # Epoch 1: loss 1.0 (best so far)
        trainer.current_epoch = 1
        trainer.val_losses = [1.0]
        checkpoint.on_epoch_end(trainer)
        assert checkpoint.best_score == 1.0

        # Epoch 2: loss 0.5 (improved)
        trainer.current_epoch = 2
        trainer.val_losses = [1.0, 0.5]
        checkpoint.on_epoch_end(trainer)
        assert checkpoint.best_score == 0.5

    def test_monitor_train_loss(self, temp_save_dir):
        trainer = MockTrainer()
        trainer.current_epoch = 1
        trainer.train_losses = [0.3]
        trainer.model.state_dict = Mock(return_value={})
        trainer.optimizer.state_dict = Mock(return_value={})

        checkpoint = ModelCheckpoint(save_dir=temp_save_dir, monitor="train_loss")
        checkpoint.on_epoch_end(trainer)
        assert os.path.exists(os.path.join(temp_save_dir, "best.pt"))


class TestEarlyStopping:
    def test_should_not_stop_early(self):
        trainer = MockTrainer()
        es = EarlyStopping(patience=3, monitor="val_loss")

        for i in range(3):
            trainer.current_epoch = i + 1
            trainer.val_losses = list(range(i + 1, 0, -1))  # Decreasing loss
            es.on_epoch_end(trainer)
            assert not es.should_stop

    def test_should_stop_after_patience(self):
        trainer = MockTrainer()
        es = EarlyStopping(patience=2, monitor="val_loss")

        for i in range(5):
            trainer.current_epoch = i + 1
            trainer.val_losses = [0.5] * (i + 1)  # No improvement
            es.on_epoch_end(trainer)

        assert es.should_stop
        assert es.counter >= 2

    def test_resets_counter_on_improvement(self):
        trainer = MockTrainer()
        es = EarlyStopping(patience=3, monitor="val_loss")

        # Epoch 1: loss 1.0
        trainer.val_losses = [1.0]
        es.on_epoch_end(trainer)
        assert es.counter == 0

        # Epoch 2: loss 1.1 (worse)
        trainer.val_losses = [1.0, 1.1]
        es.on_epoch_end(trainer)
        assert es.counter == 1

        # Epoch 3: loss 0.8 (improved)
        trainer.val_losses = [1.0, 1.1, 0.8]
        es.on_epoch_end(trainer)
        assert es.counter == 0

    def test_max_mode(self):
        trainer = MockTrainer()
        es = EarlyStopping(patience=2, monitor="val_loss", mode="max")

        # Epoch 1: 0.5
        trainer.val_losses = [0.5]
        es.on_epoch_end(trainer)
        assert es.best_score == 0.5

        # Epoch 2: 0.4 (worse in max mode)
        trainer.val_losses = [0.5, 0.4]
        es.on_epoch_end(trainer)
        assert es.counter == 1


class TestEvaluationCallback:
    def test_records_history(self):
        trainer = MockTrainer()
        trainer.current_epoch = 1
        trainer.train_losses = [0.5]
        trainer.val_losses = [0.6]

        cb = EvaluationCallback()
        cb.on_epoch_end(trainer)
        assert trainer.history.get("epoch") == [1]
        assert trainer.history.get("train_loss") == [0.5]

    def test_multiple_epochs(self):
        trainer = MockTrainer()
        cb = EvaluationCallback()

        for epoch in range(1, 4):
            trainer.current_epoch = epoch
            trainer.train_losses = [0.5 * epoch]
            trainer.val_losses = [0.6 * epoch]
            cb.on_epoch_end(trainer)

        assert len(trainer.history.get("train_loss", [])) == 3
