"""Generic training engine for YOLO models."""

from typing import Dict, Any, Optional, List
import time

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from core.engine.callbacks import Callback, CallbackList, ModelCheckpoint, EarlyStopping, EvaluationCallback
from core.engine.loss import detection_loss


class Trainer:
    """Generic model trainer.

    Trainer is agnostic to model internals and data sources — it interacts through
    standard model(x) and train_loader/val_loader interfaces.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader=None,
        epochs: int = 10,
        lr: float = 1e-3,
        device: str = "cpu",
        callbacks: Optional[List[Callback]] = None,
        loss_fn=None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Separate params: weights (with decay), biases/norm (no decay)
        pg0, pg1 = [], []
        for k, v in model.named_parameters():
            if not v.requires_grad:
                continue
            if '.bn.' in k or v.ndim < 2:
                pg1.append(v)  # biases & BN: no weight decay
            else:
                pg0.append(v)  # conv/linear weights

        param_groups = [{'params': pg0, 'lr': lr, 'momentum': 0.937, 'weight_decay': 5e-4, 'nesterov': True}]
        if pg1:
            param_groups.append({'params': pg1, 'lr': lr, 'momentum': 0.937, 'weight_decay': 0.0, 'nesterov': True})
        self.optimizer = torch.optim.SGD(param_groups)
        self.loss_fn = loss_fn or detection_loss

        self.callbacks = CallbackList(callbacks or [
            ModelCheckpoint(save_dir="."),
            EarlyStopping(patience=epochs),
            EvaluationCallback(),
        ])

        self.current_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.history: Dict[str, List[float]] = {}

        self.model.to(self.device)
        self.scaler = GradScaler()

    def fit(self) -> Dict[str, List[float]]:
        """Run the full training loop.

        Returns:
            Training history dict.
        """
        self.callbacks.on_train_begin(self)

        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            self.callbacks.on_epoch_begin(self)

            train_loss = self._train_one_epoch()
            self.train_losses.append(train_loss)

            val_loss = None
            if self.val_loader is not None:
                val_loss = self._validate()
                self.val_losses.append(val_loss)

            # Print epoch-level metrics
            val_str = f", val_loss={val_loss:.4f}" if val_loss is not None else ""
            print(f"\nEpoch {epoch}/{self.epochs} — train_loss={train_loss:.4f}{val_str}")

            self.callbacks.on_epoch_end(self)

            # Check early stopping
            for cb in self.callbacks.callbacks:
                if isinstance(cb, EarlyStopping) and cb.should_stop:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break

        self.callbacks.on_train_end(self)
        return self.history

    def _train_one_epoch(self) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        use_amp = self.device.type == "cuda"
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}/{self.epochs} [Train]")
        for batch in pbar:
            # Move data to device
            batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            image = batch["image"]
            targets = {"bboxes": batch.get("bboxes"), "labels": batch.get("labels")}

            self.optimizer.zero_grad(set_to_none=True)
            with autocast(self.device.type, enabled=use_amp):
                predictions = self.model(image)
                loss = self.loss_fn(predictions, targets)
            self.scaler.scale(loss).backward()
            # Gradient clipping (matches official ultralytics)
            if use_amp:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            self.callbacks.on_batch_end(self)

        return epoch_loss / max(num_batches, 1)

    def _validate(self) -> float:
        """Run validation. Returns average loss."""
        self.model.eval()
        val_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch}/{self.epochs} [Val]")
            for batch in pbar:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                image = batch["image"]
                targets = {"bboxes": batch.get("bboxes"), "labels": batch.get("labels")}

                predictions = self.model(image)
                loss = self.loss_fn(predictions, targets)

                val_loss += loss.item()
                num_batches += 1

        return val_loss / max(num_batches, 1)
