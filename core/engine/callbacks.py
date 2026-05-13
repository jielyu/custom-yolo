"""Training callbacks: checkpointing, early stopping, evaluation."""

from abc import ABC, abstractmethod
import os
from typing import Optional, Dict, Any, List

import torch


class Callback(ABC):
    """Abstract base class for training callbacks."""

    def on_train_begin(self, trainer) -> None:
        """Called before training starts."""
        pass

    def on_epoch_begin(self, trainer) -> None:
        """Called at the beginning of each epoch."""
        pass

    def on_epoch_end(self, trainer) -> None:
        """Called at the end of each epoch."""
        pass

    def on_batch_end(self, trainer) -> None:
        """Called after each training batch."""
        pass

    def on_train_end(self, trainer) -> None:
        """Called after training finishes."""
        pass


class CallbackList:
    """Container that invokes callbacks in order."""

    def __init__(self, callbacks: List[Callback]):
        self.callbacks = callbacks

    def _call(self, method: str, trainer):
        for cb in self.callbacks:
            getattr(cb, method)(trainer)

    def on_train_begin(self, trainer):
        self._call("on_train_begin", trainer)

    def on_epoch_begin(self, trainer):
        self._call("on_epoch_begin", trainer)

    def on_epoch_end(self, trainer):
        self._call("on_epoch_end", trainer)

    def on_batch_end(self, trainer):
        self._call("on_batch_end", trainer)

    def on_train_end(self, trainer):
        self._call("on_train_end", trainer)


class ModelCheckpoint(Callback):
    """Save model checkpoints during training.

    Monitors validation loss and saves best.pt and last.pt.
    """

    def __init__(self, save_dir: str = ".", save_best_only: bool = True,
                 monitor: str = "val_loss", mode: str = "min"):
        self.save_dir = save_dir
        self.save_best_only = save_best_only
        self.monitor = monitor
        self.mode = mode
        self.best_score = float("inf") if mode == "min" else float("-inf")
        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, trainer) -> None:
        # Save last checkpoint
        torch.save(
            {"epoch": trainer.current_epoch, "model": trainer.model.state_dict(),
             "optimizer": trainer.optimizer.state_dict()},
            os.path.join(self.save_dir, "last.pt"),
        )

        # Check if current is best
        current_score = None
        if self.monitor in trainer.history and trainer.history[self.monitor]:
            current_score = trainer.history[self.monitor][-1]
        elif self.monitor == "val_loss" and trainer.val_losses:
            current_score = trainer.val_losses[-1]
        elif self.monitor == "train_loss" and trainer.train_losses:
            current_score = trainer.train_losses[-1]

        if current_score is None:
            return

        improved = (
            (self.mode == "min" and current_score < self.best_score)
            or (self.mode == "max" and current_score > self.best_score)
        )

        if improved:
            self.best_score = current_score
            torch.save(
                {"epoch": trainer.current_epoch, "model": trainer.model.state_dict(),
                 "optimizer": trainer.optimizer.state_dict(), "score": current_score},
                os.path.join(self.save_dir, "best.pt"),
            )


class EarlyStopping(Callback):
    """Stop training early if no improvement is observed for `patience` epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0,
                 monitor: str = "val_loss", mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.counter = 0
        self.best_score = float("inf") if mode == "min" else float("-inf")
        self.should_stop = False

    def on_epoch_end(self, trainer) -> None:
        current_score = None
        if self.monitor in trainer.history and trainer.history[self.monitor]:
            current_score = trainer.history[self.monitor][-1]
        elif self.monitor == "val_loss" and trainer.val_losses:
            current_score = trainer.val_losses[-1]
        elif self.monitor == "train_loss" and trainer.train_losses:
            current_score = trainer.train_losses[-1]

        if current_score is None:
            return

        improved = (
            (self.mode == "min" and current_score < self.best_score - self.min_delta)
            or (self.mode == "max" and current_score > self.best_score + self.min_delta)
        )

        if improved:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


class EvaluationCallback(Callback):
    """Record evaluation metrics into trainer history."""

    def __init__(self):
        self.last_metrics = {}

    def on_epoch_end(self, trainer) -> None:
        metrics = {
            "epoch": trainer.current_epoch,
            "train_loss": trainer.train_losses[-1] if trainer.train_losses else None,
            "val_loss": trainer.val_losses[-1] if trainer.val_losses else None,
        }
        for k, v in metrics.items():
            if v is not None:
                if k not in trainer.history:
                    trainer.history[k] = []
                trainer.history[k].append(v)
        self.last_metrics = metrics
