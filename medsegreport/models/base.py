"""Backend contract: both nnU-Net v2 and a future 3D U-Net plug into the same interface."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from ..contracts import DatasetSpec, ModelSpec, SplitSpec, TrainConfig


@runtime_checkable
class SegBackend(Protocol):
    name: str

    def fit(
        self,
        dataset_dir: Path,
        splits: SplitSpec,
        spec: DatasetSpec,
        model_dir: Path,
        cfg: TrainConfig,
        workspace: Path,
    ) -> ModelSpec: ...

    def predict(
        self,
        image_paths: list[Path],
        weights_dir: Path,
        out_mask: Path,
        spec: ModelSpec,
    ) -> None: ...


def get_backend(name: str) -> SegBackend:
    if name == "nnunet":
        from .nnunet import NNUNetBackend

        return NNUNetBackend()
    if name == "unet3d":
        raise NotImplementedError("自研 3D U-Net 后端属于阶段 2，当前尚未开发")
    raise ValueError(f"未知分割后端: {name}")
