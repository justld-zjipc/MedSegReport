"""Train and validate entry points; validation reuses the exact inference path."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

from ..config import load_config
from ..contracts import SplitSpec, TrainConfig, utc_now
from ..data.dataset import case_image_paths, load_label
from ..logging_conf import get_logger
from ..models.base import get_backend
from ..storage import load_dataset, load_model, new_run_id, read_json, run_dir, write_json_atomic
from .metrics import compute_metrics, summarize_metrics

log = get_logger("train.runner")


def train(
    dataset_name: str,
    run_id: str | None = None,
    version: str = "0.1.0",
    fold: int = 0,
    configuration: str = "3d_fullres",
    device: str | None = None,
    resume: bool = False,
    trainer_class: str = "nnUNetTrainer",
    backend_name: str | None = None,
) -> dict:
    cfg = load_config()
    run_id = run_id or new_run_id("train")
    rdir = run_dir(run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    spec, ddir = load_dataset(dataset_name)
    backend = get_backend(backend_name or cfg.get("default_backend", "nnunet"))
    tcfg = TrainConfig(
        fold=fold,
        configuration=configuration,
        device=device or cfg.get("default_device", "cuda"),
        trainer_class=trainer_class,
        resume=resume,
    )
    splits = SplitSpec.model_validate(read_json(ddir / "splits.json"))
    meta = {
        "run_id": run_id,
        "task": "train",
        "status": "running",
        "dataset": dataset_name,
        "backend": backend.name,
        "config": tcfg.model_dump(),
        "started_at": utc_now(),
    }
    write_json_atomic(rdir / "meta.json", meta)
    log.info("训练开始 run_id=%s dataset=%s backend=%s fold=%s version=%s",
             run_id, dataset_name, backend.name, fold, version)
    try:
        model_spec = backend.fit(
            ddir,
            splits,
            spec,
            rdir / "model" / version,
            tcfg,
            rdir / "nnunet",
        )
        meta.update(status="done", model=model_spec.name, version=version, finished_at=utc_now())
        write_json_atomic(rdir / "meta.json", meta)
        log.info("训练完成 run_id=%s model=%s/%s", run_id, model_spec.name, version)
    except Exception as exc:
        meta.update(status="failed", error=str(exc), finished_at=utc_now())
        write_json_atomic(rdir / "meta.json", meta)
        log.exception("训练失败 run_id=%s error=%s", run_id, exc)
        raise
    return meta


def validate(
    dataset_name: str,
    model_name: str,
    version: str,
    split: str = "val",
    run_id: str | None = None,
    metrics: list[str] | None = None,
) -> dict:
    cfg = load_config()
    spec, ddir = load_dataset(dataset_name)
    model_spec, weights_dir = load_model(model_name, version)
    splits = SplitSpec.model_validate(read_json(ddir / "splits.json"))
    cases = getattr(splits, split, [])
    if not cases:
        raise ValueError(f"数据集 {dataset_name} 的 {split} 划分为空")
    backend = get_backend(model_spec.backend)
    metric_names = metrics or cfg.get("metrics", ["dice", "iou", "hausdorff95"])
    run_id = run_id or new_run_id("validate")
    rdir = run_dir(run_id)
    rdir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "task": "validate",
        "status": "running",
        "dataset": dataset_name,
        "model": model_name,
        "version": version,
        "split": split,
        "started_at": utc_now(),
    }
    write_json_atomic(rdir / "meta.json", meta)
    log.info("验证开始 run_id=%s dataset=%s model=%s/%s split=%s cases=%d",
             run_id, dataset_name, model_name, version, split, len(cases))
    try:
        results = {}
        with TemporaryDirectory() as tmp:
            for i, case in enumerate(cases):
                images = case_image_paths(ddir / "images", case, len(spec.channels))
                spacing = [float(x) for x in nib.load(str(images[0])).header.get_zooms()[:3]]
                pred_path = Path(tmp) / f"{case}.nii.gz"
                backend.predict(images, weights_dir, pred_path, model_spec)
                truth, affine = load_label(ddir / "labels" / f"{case}.nii.gz")
                pred = np.asarray(nib.load(str(pred_path)).dataobj, dtype=np.int16)
                if not np.allclose(affine, nib.load(str(pred_path)).affine, atol=1e-4):
                    raise ValueError(f"预测与标签仿射不一致: {case}")
                results[case] = compute_metrics(truth, pred, spec.labels, spacing, metric_names)
                meta["progress"] = f"{i + 1}/{len(cases)}"
                write_json_atomic(rdir / "meta.json", meta)
        payload = {
            "dataset": dataset_name,
            "model": model_name,
            "version": version,
            "split": split,
            "count": len(results),
            "mean": summarize_metrics(results),
            "cases": results,
        }
        write_json_atomic(rdir / "metrics.json", payload)
        meta.update(status="done", metrics_file=str(rdir / "metrics.json"), finished_at=utc_now())
        write_json_atomic(rdir / "meta.json", meta)
        log.info("验证完成 run_id=%s cases=%d metrics=%s", run_id, len(results), rdir / "metrics.json")
    except Exception as exc:
        meta.update(status="failed", error=str(exc), finished_at=utc_now())
        write_json_atomic(rdir / "meta.json", meta)
        log.exception("验证失败 run_id=%s error=%s", run_id, exc)
        raise
    return meta
