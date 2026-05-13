"""Tests for evaluator module."""

import torch
import pytest

from core.data.dataloader import build_dataloaders_from_config
from core.model.builder import build_model_from_config
from core.evaluation.evaluator import Evaluator


class TestEvaluator:
    def test_init(self, default_config):
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        assert evaluator.model is not None

    def test_evaluate_basic(self, default_config):
        _, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)

        evaluator = Evaluator(model, device="cpu")
        metrics = evaluator.evaluate(val_loader, num_classes=5)
        assert isinstance(metrics, dict)
        assert "accuracy" in metrics
        assert "map" in metrics
        assert "map50" in metrics
        assert "map75" in metrics
        assert "fps" in metrics
        assert "inference_time_ms" in metrics
        assert "num_params" in metrics
        assert "report" in metrics

    def test_count_params(self, default_config):
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        params = evaluator.count_params()
        assert params > 0

    def test_count_trainable_params(self, default_config):
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        trainable = evaluator.count_params(only_trainable=True)
        total = evaluator.count_params()
        assert trainable <= total

    def test_evaluate_speed(self, default_config):
        train_loader, _ = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        speed = evaluator.evaluate_speed(train_loader, warmup=2, num_iters=5)
        assert speed["fps"] > 0
        assert speed["inference_time_ms"] > 0

    def test_generate_report(self, default_config):
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        sample_metrics = {
            "accuracy": 0.85,
            "map": 0.72,
            "fps": 30.5,
            "inference_time_ms": 32.8,
            "num_params": 1234567,
            "trainable_params": 1234567,
        }
        report = evaluator.generate_report(sample_metrics)
        assert "0.8500" in report
        assert "0.7200" in report
        assert "30.50" in report
        assert "1,234,567" in report

    def test_evaluate_with_multichannel_model(self, multichannel_config):
        train_loader, _ = build_dataloaders_from_config(multichannel_config)
        model = build_model_from_config(multichannel_config)
        evaluator = Evaluator(model, device="cpu")
        metrics = evaluator.evaluate(train_loader, num_classes=5)
        assert "accuracy" in metrics

    def test_count_flops(self, default_config):
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        # FLOPs may be None if thop fails for some models
        flops = evaluator.count_flops()
        # Either None or a float
        assert flops is None or isinstance(flops, float)

    def test_evaluate_returns_all_keys(self, default_config):
        _, val_loader = build_dataloaders_from_config(default_config)
        model = build_model_from_config(default_config)
        evaluator = Evaluator(model, device="cpu")
        metrics = evaluator.evaluate(val_loader, num_classes=5)

        required_keys = ["accuracy", "map", "map50", "map75", "fps",
                         "inference_time_ms", "num_params", "trainable_params",
                         "flops", "report"]
        for key in required_keys:
            assert key in metrics, f"Missing key: {key}"
