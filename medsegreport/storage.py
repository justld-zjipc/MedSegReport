"""Filesystem-only state layout: data/, models/, runs/."""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import data_dir, runs_dir
from .contracts import DatasetSpec, ModelSpec


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def new_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}-{os.urandom(2).hex()}"


def run_dir(run_id: str) -> Path:
    return runs_dir() / run_id


def dataset_root() -> Path:
    return data_dir() / "datasets"


def dataset_dir(name: str) -> Path:
    return dataset_root() / name


def model_root() -> Path:
    return data_dir() / "models"


def model_dir(name: str, version: str) -> Path:
    return model_root() / name / version


def samples_root() -> Path:
    """示例病例根目录：每个模型一个子目录，目录内文件按名称排序即通道顺序。"""
    return data_dir() / "samples"


def list_datasets() -> list[DatasetSpec]:
    root = dataset_root()
    if not root.exists():
        return []
    out = []
    for entry in sorted(root.iterdir()):
        spec = entry / "dataset.yaml"
        if entry.is_dir() and spec.exists():
            import yaml

            out.append(DatasetSpec.model_validate(yaml.safe_load(spec.read_text(encoding="utf-8"))))
    return out


def list_models() -> list[ModelSpec]:
    root = model_root()
    if not root.exists():
        return []
    out = []
    for name in sorted(root.iterdir()):
        if not name.is_dir():
            continue
        for version in sorted(name.iterdir()):
            spec = version / "model.yaml"
            if version.is_dir() and spec.exists():
                import yaml

                out.append(ModelSpec.model_validate(yaml.safe_load(spec.read_text(encoding="utf-8"))))
    return out


def load_dataset(name: str) -> tuple[DatasetSpec, Path]:
    import yaml

    d = dataset_dir(name)
    spec = d / "dataset.yaml"
    if not spec.exists():
        raise FileNotFoundError(f"未找到数据集: {name}（先运行 medsegreport prepare）")
    return DatasetSpec.model_validate(yaml.safe_load(spec.read_text(encoding="utf-8"))), d


def load_model(name: str, version: str) -> tuple[ModelSpec, Path]:
    import yaml

    d = model_dir(name, version)
    spec = d / "model.yaml"
    if not spec.exists():
        raise FileNotFoundError(f"未找到模型: {name}/{version}（先运行 medsegreport import-model 或 train）")
    return ModelSpec.model_validate(yaml.safe_load(spec.read_text(encoding="utf-8"))), d
