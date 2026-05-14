"""Generic training engine for YOLO models."""

from typing import Dict, Any, Optional, List
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from core.engine.callbacks import Callback, CallbackList, ModelCheckpoint, EarlyStopping, EvaluationCallback
from core.engine.loss import detection_loss


class ModelEMA:
    """Exponential Moving Average of model weights.

    Accumulates moving averages of floating-point parameters and can swap
    them in for evaluation, producing more stable metrics than raw weights.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.num_updates = 0
        self.ema = {}
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.ema[k] = v.float().detach().clone()

    def update(self, model: nn.Module):
        """Update EMA using current model weights (call after optimizer.step)."""
        self.num_updates += 1
        # Ramp-up decay: starts lower, asymptotes to self.decay
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        model_sd = model.state_dict()
        for k in self.ema:
            if k in model_sd and model_sd[k].dtype.is_floating_point:
                self.ema[k].mul_(d).add_(model_sd[k].float(), alpha=1 - d)

    def state_dict(self):
        return {"ema": self.ema, "decay": self.decay, "num_updates": self.num_updates}

    def load_state_dict(self, state):
        self.ema = state["ema"]
        self.decay = state["decay"]
        self.num_updates = state["num_updates"]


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
        warmup_epochs: float = 3.0,
        warmup_bias_lr: float = 0.1,
        warmup_momentum: float = 0.8,
        lrf: float = 0.01,
        ema_decay: float = 0.9999,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Warmup & LR schedule params
        self.warmup_epochs = warmup_epochs
        self.warmup_bias_lr = warmup_bias_lr
        self.warmup_momentum = warmup_momentum
        self.lrf = lrf
        self.base_lr = lr
        self.base_momentum = 0.937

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
        self.num_batches = len(train_loader)

        self.model.to(self.device)
        self.scaler = GradScaler()

        # EMA (decay=0 disables)
        self.ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    def fit(self) -> Dict[str, List[float]]:
        """Run the full training loop.

        Returns:
            Training history dict.
        """
        self.callbacks.on_train_begin(self)

        for epoch in range(1, self.epochs + 1):
            self.current_epoch = epoch
            self.callbacks.on_epoch_begin(self)

            # Cosine LR schedule (after warmup)
            self._apply_cosine_lr()

            train_loss = self._train_one_epoch()
            self.train_losses.append(train_loss)

            val_loss = None
            if self.val_loader is not None:
                val_loss = self._validate()
                self.val_losses.append(val_loss)

            # Print epoch-level metrics
            lr = self.optimizer.param_groups[0]['lr']
            val_str = f", val_loss={val_loss:.4f}" if val_loss is not None else ""
            print(f"\nEpoch {epoch}/{self.epochs} — train_loss={train_loss:.4f}{val_str}, lr={lr:.6f}")

            self.callbacks.on_epoch_end(self)

            # Check early stopping
            for cb in self.callbacks.callbacks:
                if isinstance(cb, EarlyStopping) and cb.should_stop:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break

        # Apply EMA weights to model for final use
        if self.ema is not None:
            self._apply_ema()

        self.callbacks.on_train_end(self)
        return self.history

    def _apply_cosine_lr(self):
        """Apply cosine LR schedule (only after warmup epochs)."""
        if self.current_epoch <= self.warmup_epochs:
            return
        # Progress from 0 to 1 after warmup
        progress = (self.current_epoch - 1 - self.warmup_epochs) / max(1, self.epochs - 1 - self.warmup_epochs)
        lr = self.base_lr * (self.lrf + (1 - self.lrf) * 0.5 * (1 + math.cos(math.pi * progress)))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr

    def _apply_ema(self):
        """Copy EMA weights into model permanently."""
        sd = self.model.state_dict()
        for k in self.ema.ema:
            if k in sd and sd[k].dtype.is_floating_point:
                sd[k].copy_(self.ema.ema[k].to(sd[k].dtype))

    def _train_one_epoch(self) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0

        use_amp = self.device.type == "cuda"
        nw = max(1, int(self.warmup_epochs * self.num_batches)) if self.warmup_epochs > 0 else 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}/{self.epochs} [Train]")
        for batch_idx, batch in enumerate(pbar):
            # --- Warmup: per-batch LR & momentum schedule ---
            ni = (self.current_epoch - 1) * self.num_batches + batch_idx
            if ni < nw:
                xi = [0, nw]
                pg0_lr = np.interp(ni, xi, [0.0, self.base_lr])
                pg1_lr = np.interp(ni, xi, [self.warmup_bias_lr, self.base_lr])
                momentum = np.interp(ni, xi, [self.warmup_momentum, self.base_momentum])
                for i, pg in enumerate(self.optimizer.param_groups):
                    pg['lr'] = float(pg0_lr) if i == 0 else float(pg1_lr)
                    pg['momentum'] = float(momentum)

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

            # EMA update (after optimizer step)
            if self.ema is not None:
                self.ema.update(self.model)

            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            self.callbacks.on_batch_end(self)

        return epoch_loss / max(num_batches, 1)

    def _validate(self) -> float:
        """Run validation. Returns average loss.

        Temporarily applies EMA weights during validation for more stable
        metrics, then restores training weights.
        """
        # Save training weights and apply EMA
        training_sd = None
        if self.ema is not None:
            training_sd = {}
            ema_sd = self.model.state_dict()
            for k, v in self.ema.ema.items():
                if k in ema_sd and ema_sd[k].dtype.is_floating_point:
                    training_sd[k] = ema_sd[k].detach().clone()
                    ema_sd[k].copy_(v.to(ema_sd[k].dtype))

        self.model.eval()
        val_loss = 0.0
        num_batches = 0

        try:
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
        finally:
            # Restore training weights
            if training_sd is not None:
                sd = self.model.state_dict()
                for k, v in training_sd.items():
                    if k in sd:
                        sd[k].copy_(v)

        return val_loss / max(num_batches, 1)
