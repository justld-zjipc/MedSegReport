"""nnU-Net v2 backend: CLI-isolated training and direct Python inference."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import yaml

from ..contracts import DatasetSpec, ModelSpec, SplitSpec, TrainConfig
from ..data.dataset import save_mask
from ..storage import write_json_atomic


def _nnunet_cli(entry_name: str, args: list[str], env: dict[str, str]) -> None:
    """Resolve a console entry point and call it with the current interpreter."""
    ep = next((e for e in distribution("nnunetv2").entry_points if e.name == entry_name), None)
    if ep is None:
        raise RuntimeError(f"未找到 nnunetv2 入口 {entry_name}")
    module, func = ep.value.split(":")
    cmd = [sys.executable, "-c", f"from {module} import {func}; {func}()", *args]
    subprocess.run(cmd, env=env, check=True)


def _env(workspace: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        nnUNet_raw=str(workspace / "raw"),
        nnUNet_preprocessed=str(workspace / "preprocessed"),
        nnUNet_results=str(workspace / "results"),
        nnUNet_compile="false",
        nnUNet_n_proc_DA="4",
        nnUNet_def_n_proc="3",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.link(src.resolve(), dst)
    except OSError:
        if dst.is_symlink() or dst.exists():
            return
        dst.symlink_to(src.resolve())


def import_release(
    source: Path,
    name: str,
    version: str,
    dataset: str,
    dataset_id: str = "Dataset004_Hippocampus",
    folds: list[int] | None = None,
    checkpoint: str = "checkpoint_best.safetensors",
    note: str = "",
    display_name: str = "",
    device: str = "cuda",
) -> ModelSpec:
    """Import an nnU-Net v2 trained model folder as a versioned MedSegReport model."""
    source = Path(source).resolve()
    for required in ("plans.json", "dataset.json"):
        if not (source / required).exists():
            raise FileNotFoundError(f"权重目录缺少 {required}: {source}")
    folds = folds or sorted(
        int(p.name.split("_")[1]) for p in source.glob("fold_*") if p.is_dir() and p.name.split("_")[1].isdigit()
    )
    if not folds:
        raise ValueError(f"权重目录缺少 fold_* 子目录: {source}")
    for fold in folds:
        if not (source / f"fold_{fold}" / checkpoint).exists():
            raise FileNotFoundError(f"缺少检查点 fold_{fold}/{checkpoint}")

    from ..storage import model_dir

    target = model_dir(name, version)
    if (target / "model.yaml").exists():
        raise FileExistsError(f"模型 {name}/{version} 已存在")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "plans.json", target / "plans.json")
    shutil.copy2(source / "dataset.json", target / "dataset.json")
    for fold in folds:
        (target / f"fold_{fold}").mkdir(exist_ok=True)
        shutil.copy2(source / f"fold_{fold}" / checkpoint, target / f"fold_{fold}" / checkpoint)
    plans = json.loads((source / "plans.json").read_text(encoding="utf-8"))
    configuration = "3d_fullres" if "3d_fullres" in plans.get("configurations", {}) else next(
        iter(plans.get("configurations", {})), "3d_fullres"
    )
    labels = {str(k): int(v) for k, v in json.loads((source / "dataset.json").read_text())["labels"].items()}
    spec = ModelSpec(
        name=name,
        version=version,
        backend="nnunet",
        dataset=dataset,
        dataset_id=dataset_id,
        configuration=configuration,
        folds=folds,
        checkpoint=checkpoint,
        device=device,
        labels=labels,
        note=note,
        display_name=display_name,
    )
    (target / "model.yaml").write_text(yaml.safe_dump(spec.model_dump(), sort_keys=False), encoding="utf-8")
    return spec


class NNUNetBackend:
    name = "nnunet"

    def __init__(self) -> None:
        self._predictor_cache: dict[tuple, object] = {}

    def _get_predictor(self, weights_dir: Path, spec: ModelSpec):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = spec.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        key = (str(weights_dir), tuple(spec.folds), spec.checkpoint, device)
        if key not in self._predictor_cache:
            os.environ.setdefault("nnUNet_compile", "false")
            predictor = nnUNetPredictor(verbose=False, allow_tqdm=False, device=torch.device(device))
            predictor.initialize_from_trained_model_folder(
                str(weights_dir), use_folds=tuple(spec.folds), checkpoint_name=spec.checkpoint
            )
            self._predictor_cache[key] = predictor
        return self._predictor_cache[key]

    def fit(
        self,
        dataset_dir: Path,
        splits: SplitSpec,
        spec: DatasetSpec,
        model_dir: Path,
        cfg: TrainConfig,
        workspace: Path,
    ) -> ModelSpec:
        """Run nnU-Net v2 plan+preprocess+train inside an isolated run workspace."""
        dataset_id = spec.dataset_id or f"Dataset999_{spec.name}"
        raw = workspace / "raw" / dataset_id
        pre = workspace / "preprocessed"
        res = workspace / "results"
        env = _env(workspace)

        meta = {
            "channel_names": spec.channels,
            "labels": spec.labels,
            "numTraining": len(splits.train) + len(splits.val),
            "file_ending": ".nii.gz",
        }
        existing = raw / "dataset.json"
        if existing.exists():
            if json.loads(existing.read_text()) != meta:
                raise ValueError("工作区 dataset.json 与当前数据集不一致，请使用新的 run")
        else:
            write_json_atomic(existing, meta)

        n_channels = len(spec.channels)
        for case in splits.train + splits.val:
            for i in range(n_channels):
                _link(
                    dataset_dir / "images" / f"{case}_{i:03d}.nii.gz",
                    raw / "imagesTr" / f"{case}_{i:04d}.nii.gz",
                )
            _link(dataset_dir / "labels" / f"{case}.nii.gz", raw / "labelsTr" / f"{case}.nii.gz")
        for case in splits.test:
            for i in range(n_channels):
                _link(
                    dataset_dir / "images" / f"{case}_{i:03d}.nii.gz",
                    raw / "imagesTs" / f"{case}_{i:04d}.nii.gz",
                )

        if not (pre / dataset_id / "nnUNetPlans.json").exists():
            _nnunet_cli(
                "nnUNetv2_plan_and_preprocess",
                ["-d", dataset_id[7:10], "-c", cfg.configuration, "--verify_dataset_integrity", "-np", "3"],
                env,
            )

        model_folder = res / dataset_id / f"{cfg.trainer_class}__nnUNetPlans__{cfg.configuration}"
        has_ckpt = any((model_folder / f"fold_{cfg.fold}").glob("checkpoint_*"))
        if has_ckpt and not cfg.resume:
            raise FileExistsError("该折已有检查点，训练请加 --resume")
        args = [
            dataset_id, cfg.configuration, str(cfg.fold),
            "-device", cfg.device, "-tr", cfg.trainer_class,
        ]
        if cfg.resume:
            args.append("--c")
        _nnunet_cli("nnUNetv2_train", args, env)

        fold_dir = model_folder / f"fold_{cfg.fold}"
        checkpoint = "checkpoint_best.safetensors"
        if not (fold_dir / checkpoint).exists():
            checkpoint = "checkpoint_final.safetensors"
        if not (fold_dir / checkpoint).exists():
            raise FileNotFoundError(f"训练结束但未找到检查点: {fold_dir}")

        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_folder / "plans.json", model_dir / "plans.json")
        shutil.copy2(model_folder / "dataset.json", model_dir / "dataset.json")
        (model_dir / f"fold_{cfg.fold}").mkdir(exist_ok=True)
        shutil.copy2(fold_dir / checkpoint, model_dir / f"fold_{cfg.fold}" / checkpoint)
        spec_out = ModelSpec(
            name=f"{spec.name}-{cfg.configuration}",
            version="0.1.0",
            backend="nnunet",
            dataset=spec.name,
            dataset_id=dataset_id,
            configuration=cfg.configuration,
            folds=[cfg.fold],
            checkpoint=checkpoint,
            device=cfg.device,
            labels=spec.labels,
            note="由 medsegreport train 导出",
        )
        (model_dir / "model.yaml").write_text(
            yaml.safe_dump(spec_out.model_dump(), sort_keys=False), encoding="utf-8"
        )
        return spec_out

    def predict(
        self,
        image_paths: list[Path],
        weights_dir: Path,
        out_mask: Path,
        spec: ModelSpec,
    ) -> None:
        predictor = self._get_predictor(weights_dir, spec)
        with TemporaryDirectory() as tmp:
            inputs = []
            for i, path in enumerate(image_paths):
                dst = Path(tmp) / f"case_{i:04d}.nii.gz"
                _link(path, dst)
                inputs.append(str(dst))
            out_base = Path(tmp) / "case"
            predictor.predict_from_files_sequential([inputs], [str(out_base)], save_probabilities=False)
            result = nib.load(str(out_base.with_suffix(".nii.gz")))
            mask = np.asarray(result.dataobj, dtype=np.int16)
            save_mask(mask, result.affine, result.header, out_mask)
