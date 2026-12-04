"""Typed configuration loaded from YAML files in `configs/`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import yaml


def _flatten(d: dict, prefix: str = "") -> dict:
    """Recursively flatten nested dicts, joining keys with dots."""
    flat = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


Task = Literal["emotion"]
TASKS: tuple[Task, ...] = ("emotion",)

AugmentationStrategy = Literal["none", "balance", "multiply"]
AUGMENTATION_STRATEGIES: tuple[AugmentationStrategy, ...] = ("none", "balance", "multiply")


@dataclass
class ModelConfig:
    name: str = "roberta-base"
    dropout: float = 0.3
    hidden_dim: int = 64
    max_length: int = 128


@dataclass
class TrainingConfig:
    batch_size: int = 16
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    epochs: int = 10
    patience: int = 3
    min_delta: float = 0.001
    seed: int = 42
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0


@dataclass
class AugmentationConfig:
    strategy: AugmentationStrategy = "none"
    factor: int = 1
    n_replacements: int = 1


@dataclass
class Config:
    task: Task
    labels: list[str]
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    @property
    def num_labels(self) -> int:
        return len(self.labels)

    def to_dict(self) -> dict:
        return asdict(self)

    def flatten_dict(self) -> dict:
        """Flatten the config into a single-level dict with dotted keys (e.g. for MLflow params).

        `{"training": {"learning_rate": 1e-5}}` -> `{"training.learning_rate": 1e-5}`.
        """
        return _flatten(self.to_dict())

    @classmethod
    def from_dict(cls, raw: dict) -> Config:
        if raw.get("task") not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {raw.get('task')!r}")
        return cls(
            task=raw["task"],
            labels=list(raw["labels"]),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
            augmentation=AugmentationConfig(**raw.get("augmentation", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))
