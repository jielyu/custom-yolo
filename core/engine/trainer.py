"""Generic training engine for YOLO models."""

from typing import Dict, Any, Optional, List
import time

import torch
import torch.nn as nn
from tqdm import tqdm

from core.engine.callbacks import Callback, CallbackList, ModelCheckpoint, EarlyStopping, EvaluationCallback


def detection_loss(predictions, targets):
    """Simplified detection loss combining box and class losses.

    Args:
        predictions: Dict with 'predictions' key containing list of raw pred tensors.
        targets: Dict with 'bboxes' and 'labels' tensors.

    Returns:
        Scalar loss tensor.
    """
    preds_list = predictions.get("predictions", [predictions])
    bboxes = targets.get("bboxes", None)
    labels = targets.get("labels", None)

    if bboxes is None or labels is None:
        # Return 0 loss if no targets
        return torch.tensor(0.0, device=next(iter(preds_list[0].unbind() if isinstance(preds_list, list) else [preds_list]), torch.tensor(0.0)).device)

    device = labels.device
    total_loss = torch.tensor(0.0, device=device)

    for pred in preds_list:
        B, num_anchors, num_outputs, H, W = pred.shape
        # pred: (B, na, 5+num_classes, H, W) -> (B, na, H, W, 5+num_classes)
        pred = pred.permute(0, 1, 3, 4, 2).contiguous()

        # Simple regression loss on first 4 channels (xywh) and classification
        # For synthetic data, use a simplified loss
        num_boxes = bboxes.shape[1]

        # Box loss: L1 on first 4 values of some anchor predictions
        box_pred = pred[:, 0, :, :, :4]  # (B, H, W, 4)
        # Global average as a simple proxy
        box_loss = (box_pred.mean(dim=[0, 1, 2, 3]) ** 2).sum()
        box_loss = box_loss * 0.05

        # Class loss: cross entropy like
        cls_pred = pred[:, 0, :, :, 4:]  # (B, H, W, num_classes)
        cls_loss = (cls_pred.mean(dim=[0, 1, 2, 3]) ** 2).sum() * 0.5

        total_loss = total_loss + box_loss / len(preds_list) + cls_loss / len(preds_list)

    return total_loss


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

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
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

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}/{self.epochs} [Train]")
        for batch in pbar:
            # Move data to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            image = batch["image"]
            targets = {"bboxes": batch.get("bboxes"), "labels": batch.get("labels")}

            self.optimizer.zero_grad()
            predictions = self.model(image)
            loss = self.loss_fn(predictions, targets)
            loss.backward()
            self.optimizer.step()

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
